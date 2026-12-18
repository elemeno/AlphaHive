"""AlphaZero self-play game generator with tree reuse & KataGo playout cap randomization."""

from __future__ import annotations

import random
import threading
from dataclasses import dataclass

import numpy as np

from alphahive.core.state import GameState
from alphahive.core.types import Color, GameConfig, GameResult, PieceType
from alphahive.mcts.evaluator import Evaluator
from alphahive.mcts.search import MCTS, MCTSConfig, MCTSNode
from alphahive.nn.evaluator import NeuralEvaluator
from alphahive.nn.features import EncodedActions, EncodedGraph, encode_actions, encode_state
from alphahive.nn.model import HiveGNN
from alphahive.training.buffer import TrainingSample
from alphahive.training.seed_games import sample_seed_state


@dataclass(frozen=True, slots=True)
class SelfPlayConfig:
    """Configuration for MCTS-guided pure tabula rasa self-play game generation."""

    num_simulations: int = 80
    fast_simulations: int = 16
    full_search_prob: float = 1.0  # Set < 1.0 (e.g. 0.25) for KataGo playout cap randomization
    record_fast_search_value: bool = False  # Opt-in: keep fast-search turns for value loss (policy_weight=0.0)
    fast_value_sample_prob: float = 1.0     # Subsample probability when record_fast_search_value=True
    reuse_tree: bool = True
    eval_batch_size: int = 1  # Set > 1 (e.g. 8) for Virtual-Loss batched MCTS
    c_puct: float = 1.5
    fpu_reduction: float = 0.1
    dirichlet_alpha: float = 0.3
    dirichlet_alpha_scale: float | None = None
    dirichlet_epsilon: float = 0.25
    temp_threshold_plies: int = 16
    opening_temperature: float = 1.0
    late_temperature: float = 0.1
    max_plies: int = 200
    mcts_device: str = "cpu"
    expansions: str = ""
    tournament_rule_no_first_turn_queen: bool = False
    seed_games_path: str | None = None
    seed_game_prob: float = 0.0
    seed_losses_only: bool = True
    seed_min_rating: float = 0.0
    seed_exclude_stages: tuple[str, ...] = ()
    seed_exclude_game_ids: frozenset[str] = frozenset()
    seed_endgame_only: bool = False
    seed_full_search_prob: float | None = None
    seed_runway_plies: int = 80
    endgame_seed_games_path: str | None = None
    endgame_seed_prob: float = 0.0
    endgame_seed_min_rating: float = 0.0
    endgame_seed_exclude_stages: tuple[str, ...] = ()
    endgame_seed_full_search_prob: float | None = None
    sharp_full_search_prob: float | None = None
    sharp_simulations: int | None = None
    value_discount: float = 1.0
    sparring_checkpoint: str | None = None
    sparring_prob: float = 0.0
    record_sparring_opponent_policy: bool = False


_SPARRING_EVAL_CACHE: dict[tuple[str, str], NeuralEvaluator] = {}
_SPARRING_CACHE_LOCK = threading.Lock()


def _load_sparring_evaluator(path: str, device: str = "cpu") -> NeuralEvaluator:
    """Load and cache a frozen sparring ``.pt`` checkpoint inside each worker process."""
    key = (path, device)
    cached = _SPARRING_EVAL_CACHE.get(key)
    if cached is not None:
        return cached
    with _SPARRING_CACHE_LOCK:
        cached = _SPARRING_EVAL_CACHE.get(key)
        if cached is not None:
            return cached
        from alphahive.training.trainer import load_checkpoint

        sparring_model, _ = load_checkpoint(path, device=device)
        sparring_model.eval()
        ev = NeuralEvaluator(sparring_model, device=device)
        _SPARRING_EVAL_CACHE[key] = ev
        return ev


def _is_sharp_position(state: GameState) -> bool:
    """Return True if the board is in a sharp tactical state (4/6+ Queen, covered Queen, or Pillbug by Queen)."""
    for color in (Color.WHITE, Color.BLACK):
        q_coord = state.queen_coords[color]
        if q_coord is None:
            continue
        q_node = state.graph.nodes[q_coord]
        if q_node.height > 1:
            return True
        occ_nbs = 0
        for nb in q_node.neighbors:
            if nb is not None and nb.is_occupied:
                occ_nbs += 1
                if (
                    nb.height == 1
                    and nb.top_piece is not None
                    and nb.top_piece.piece_type is PieceType.PILLBUG
                ):
                    return True
        if occ_nbs >= 4:
            return True
    return False


def _outcome_for_player(result: GameResult, player: Color) -> float:
    if result is GameResult.DRAW:
        return 0.0
    if result is GameResult.WHITE_WINS:
        return 1.0 if player is Color.WHITE else -1.0
    if result is GameResult.BLACK_WINS:
        return 1.0 if player is Color.BLACK else -1.0
    return 0.0


def run_self_play_game(
    model: HiveGNN | None,
    config: SelfPlayConfig | None = None,
    seed: int | None = None,
    *,
    evaluator_override: Evaluator | None = None,
    sparring_evaluator_override: Evaluator | None = None,
) -> tuple[list[TrainingSample], GameResult, int]:
    """Play one complete self-play game using ``model`` (or ``evaluator_override``) + PUCT MCTS.

    Supports:
    - **Subtree reuse** across consecutive plies (``config.reuse_tree``).
    - **KataGo Playout Cap Randomization** (``config.full_search_prob < 1.0``).
    - **Virtual-Loss Batched MCTS** (``config.eval_batch_size > 1``).

    Returns ``(samples, game_result, total_plies)``.
    """
    cfg = config or SelfPlayConfig()
    rng = random.Random(seed)
    retention_rng = random.Random((seed + 999_983) if seed is not None else None)
    game_cfg = GameConfig.from_expansions(
        cfg.expansions,
        tournament_rule_no_first_turn_queen=cfg.tournament_rule_no_first_turn_queen,
        max_plies=cfg.max_plies,
    )
    state: GameState | None = None
    effective_full_search_prob = cfg.full_search_prob
    p_primary = cfg.seed_game_prob if cfg.seed_games_path else 0.0
    p_endgame = cfg.endgame_seed_prob if cfg.endgame_seed_games_path else 0.0
    if p_primary > 0.0 or p_endgame > 0.0:
        u = rng.random()
        if p_primary > 0.0 and u < p_primary:
            assert cfg.seed_games_path is not None
            state = sample_seed_state(
                cfg.seed_games_path,
                game_cfg,
                rng,
                losses_only=cfg.seed_losses_only,
                min_rating=cfg.seed_min_rating,
                exclude_stages=cfg.seed_exclude_stages,
                exclude_game_ids=cfg.seed_exclude_game_ids or None,
                endgame_only=cfg.seed_endgame_only,
                runway_plies=cfg.seed_runway_plies,
            )
            if state is not None and cfg.seed_full_search_prob is not None:
                effective_full_search_prob = cfg.seed_full_search_prob
        elif p_endgame > 0.0 and u < p_primary + p_endgame:
            assert cfg.endgame_seed_games_path is not None
            state = sample_seed_state(
                cfg.endgame_seed_games_path,
                game_cfg,
                rng,
                losses_only=False,
                min_rating=cfg.endgame_seed_min_rating,
                exclude_stages=cfg.endgame_seed_exclude_stages,
                exclude_game_ids=cfg.seed_exclude_game_ids or None,
                endgame_only=True,
                runway_plies=cfg.seed_runway_plies,
            )
            if state is not None and cfg.endgame_seed_full_search_prob is not None:
                effective_full_search_prob = cfg.endgame_seed_full_search_prob
    if state is None:
        state = GameState(game_cfg)
    if evaluator_override is not None:
        evaluator: Evaluator = evaluator_override
    else:
        assert model is not None, "Either model or evaluator_override must be provided"
        evaluator = NeuralEvaluator(model, device=cfg.mcts_device)

    mcts_cfg = MCTSConfig(
        num_simulations=cfg.num_simulations,
        c_puct=cfg.c_puct,
        fpu_reduction=cfg.fpu_reduction,
        dirichlet_alpha=cfg.dirichlet_alpha,
        dirichlet_alpha_scale=cfg.dirichlet_alpha_scale,
        dirichlet_epsilon=cfg.dirichlet_epsilon,
        temperature=cfg.opening_temperature,
        eval_batch_size=cfg.eval_batch_size,
    )
    mcts = MCTS(evaluator=evaluator, config=mcts_cfg, seed=seed)

    # Optional sparring opponent (e.g. frozen prior-generation champion) for a fraction of games.
    sparring_mcts: MCTS | None = None
    sparring_color: Color | None = None
    has_sparring = sparring_evaluator_override is not None or cfg.sparring_checkpoint is not None
    if has_sparring and cfg.sparring_prob > 0.0 and rng.random() < cfg.sparring_prob:
        sparring_eval = (
            sparring_evaluator_override
            if sparring_evaluator_override is not None
            else _load_sparring_evaluator(cfg.sparring_checkpoint or "", device=cfg.mcts_device)
        )
        sparring_mcts = MCTS(
            evaluator=sparring_eval,
            config=mcts_cfg,
            seed=(seed + 777_777) if seed is not None else None,
        )
        sparring_color = Color.WHITE if rng.random() < 0.5 else Color.BLACK

    pending: list[tuple[EncodedGraph, EncodedActions, np.ndarray, Color, int, float]] = []
    current_root: MCTSNode | None = None
    sparring_root: MCTSNode | None = None

    while not state.is_terminal:
        temp = (
            cfg.opening_temperature
            if state.ply < cfg.temp_threshold_plies
            else cfg.late_temperature
        )
        is_sharp = cfg.sharp_full_search_prob is not None and _is_sharp_position(state)
        turn_full_prob = (
            max(effective_full_search_prob, cfg.sharp_full_search_prob)
            if is_sharp and cfg.sharp_full_search_prob is not None
            else effective_full_search_prob
        )
        turn_full_sims = (
            cfg.sharp_simulations
            if is_sharp and cfg.sharp_simulations is not None
            else cfg.num_simulations
        )
        is_full_search = (turn_full_prob >= 1.0) or (rng.random() < turn_full_prob)
        sims = turn_full_sims if is_full_search else cfg.fast_simulations

        legal_actions = state.legal_actions()
        use_sparring_turn = sparring_mcts is not None and state.current_player is sparring_color
        active_mcts = sparring_mcts if use_sparring_turn else mcts
        active_root = sparring_root if use_sparring_turn else current_root
        assert active_mcts is not None

        # Skip subtree reuse on full-search turns so root Dirichlet noise and
        # recorded policy targets are not diluted by prior un-noised fast visits.
        reuse_root = active_root if (cfg.reuse_tree and not is_full_search) else None
        chosen_action, pi_map, searched_root = active_mcts.search(
            state,
            root=reuse_root,
            num_simulations=sims,
            temperature=temp,
            add_dirichlet_noise=is_full_search,
        )

        keep_fast_value = (
            not is_full_search
            and cfg.record_fast_search_value
            and (
                cfg.fast_value_sample_prob >= 1.0
                or retention_rng.random() < cfg.fast_value_sample_prob
            )
        )
        if is_full_search or keep_fast_value:
            enc_graph = encode_state(state)
            enc_actions = encode_actions(enc_graph, legal_actions)
            pi_vec = np.array([pi_map.get(a, 0.0) for a in legal_actions], dtype=np.float32)
            pi_sum = float(pi_vec.sum())
            if pi_sum > 0:
                pi_vec /= pi_sum
            is_policy_turn = is_full_search and (
                not use_sparring_turn or cfg.record_sparring_opponent_policy
            )
            policy_weight = 1.0 if is_policy_turn else 0.0
            pending.append(
                (enc_graph, enc_actions, pi_vec, state.current_player, state.ply, policy_weight)
            )

        if cfg.reuse_tree:
            # Advance each tree independently (in pure self-play only current_root is used).
            if use_sparring_turn:
                if chosen_action in searched_root.children:
                    sparring_root = searched_root.children[chosen_action]
                    sparring_root.parent = None
                    sparring_root.action = None
                else:
                    sparring_root = None
                if current_root is not None and chosen_action in current_root.children:
                    current_root = current_root.children[chosen_action]
                    current_root.parent = None
                    current_root.action = None
                else:
                    current_root = None
            else:
                if chosen_action in searched_root.children:
                    current_root = searched_root.children[chosen_action]
                    current_root.parent = None
                    current_root.action = None
                else:
                    current_root = None
                if sparring_root is not None and chosen_action in sparring_root.children:
                    sparring_root = sparring_root.children[chosen_action]
                    sparring_root.parent = None
                    sparring_root.action = None
                else:
                    sparring_root = None
        else:
            current_root = None
            sparring_root = None

        state.apply_action(chosen_action, validate=False)

    result = state.result()
    final_ply = state.ply
    discount = cfg.value_discount
    samples = []
    for g, a, pi, player, sample_ply, pw in pending:
        raw_z = _outcome_for_player(result, player)
        outcome_wdl = 2 if raw_z > 0.0 else (0 if raw_z < 0.0 else 1)
        samples.append(
            TrainingSample(
                encoded_graph=g,
                encoded_actions=a,
                policy_target=pi,
                value_target=(
                    raw_z
                    * (discount ** max(0, final_ply - sample_ply) if discount < 1.0 else 1.0)
                ),
                policy_weight=pw,
                outcome_wdl=outcome_wdl,
            )
        )
    return samples, result, state.ply
