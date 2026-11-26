"""AlphaZero self-play game generator with tree reuse & KataGo playout cap randomization."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from alphahive.core.state import GameState
from alphahive.core.types import Color, GameConfig, GameResult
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
    reuse_tree: bool = True
    eval_batch_size: int = 1  # Set > 1 (e.g. 8) for Virtual-Loss batched MCTS
    c_puct: float = 1.5
    fpu_reduction: float = 0.1
    dirichlet_alpha: float = 0.3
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
    seed_endgame_only: bool = False
    seed_full_search_prob: float | None = None
    seed_runway_plies: int = 80
    endgame_seed_games_path: str | None = None
    endgame_seed_prob: float = 0.0
    endgame_seed_min_rating: float = 0.0
    endgame_seed_exclude_stages: tuple[str, ...] = ()
    endgame_seed_full_search_prob: float | None = None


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

    mcts = MCTS(
        evaluator=evaluator,
        config=MCTSConfig(
            num_simulations=cfg.num_simulations,
            c_puct=cfg.c_puct,
            fpu_reduction=cfg.fpu_reduction,
            dirichlet_alpha=cfg.dirichlet_alpha,
            dirichlet_epsilon=cfg.dirichlet_epsilon,
            temperature=cfg.opening_temperature,
            eval_batch_size=cfg.eval_batch_size,
        ),
        seed=seed,
    )

    pending: list[tuple[EncodedGraph, EncodedActions, np.ndarray, Color]] = []
    current_root: MCTSNode | None = None

    while not state.is_terminal:
        temp = (
            cfg.opening_temperature
            if state.ply < cfg.temp_threshold_plies
            else cfg.late_temperature
        )
        is_full_search = (effective_full_search_prob >= 1.0) or (
            rng.random() < effective_full_search_prob
        )
        sims = cfg.num_simulations if is_full_search else cfg.fast_simulations

        legal_actions = state.legal_actions()
        chosen_action, pi_map, searched_root = mcts.search(
            state,
            root=current_root if cfg.reuse_tree else None,
            num_simulations=sims,
            temperature=temp,
            add_dirichlet_noise=is_full_search,
        )

        if is_full_search:
            enc_graph = encode_state(state)
            enc_actions = encode_actions(enc_graph, legal_actions)
            pi_vec = np.array([pi_map.get(a, 0.0) for a in legal_actions], dtype=np.float32)
            pi_sum = float(pi_vec.sum())
            if pi_sum > 0:
                pi_vec /= pi_sum
            pending.append((enc_graph, enc_actions, pi_vec, state.current_player))

        if cfg.reuse_tree and chosen_action in searched_root.children:
            current_root = searched_root.children[chosen_action]
            current_root.parent = None
            current_root.action = None
        else:
            current_root = None

        state.apply_action(chosen_action, validate=False)

    result = state.result()
    samples = [
        TrainingSample(
            encoded_graph=g,
            encoded_actions=a,
            policy_target=pi,
            value_target=_outcome_for_player(result, player),
        )
        for g, a, pi, player in pending
    ]
    return samples, result, state.ply
