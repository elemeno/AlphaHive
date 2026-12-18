"""Policy-vs-Search Disagreement tactical puzzle generator for AlphaHive.

Mines sharp, non-intuitive Hive positions where a trained model's raw policy prior
P_theta(a|s) strongly disagrees with deep MCTS pi_MCTS(a|s), verifies each puzzle
with deterministic deep search, assigns a 1-5 star difficulty rating, and renders
a printable vector PDF workbook (one puzzle per page, Answer Key at the end).
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from alphahive.core.state import GameState
from alphahive.core.types import Action, ActionType, Color, GameConfig
from alphahive.engine.pdf_renderer import render_puzzles_pdf
from alphahive.mcts.search import MCTS, MCTSConfig, MCTSNode
from alphahive.nn.evaluator import NeuralEvaluator
from alphahive.nn.model import GNNConfig, HiveGNN, gnn_config_from_dict
from alphahive.training.trainer import load_checkpoint
from alphahive.web.serializer import serialize_state


@dataclass(slots=True)
class TacticalPuzzle:
    """A verified Policy-vs-Search disagreement Hive puzzle."""

    index: int
    state: GameState
    best_action: Action
    best_action_desc: str
    best_q: float
    best_mcts_prob: float
    best_raw_prior: float
    best_prior_rank: int
    trap_action: Action
    trap_action_desc: str
    trap_raw_prior: float
    trap_q: float
    second_best_action_desc: str
    second_best_q: float
    q_gap: float
    trap_q_drop: float
    kl_divergence: float
    raw_value: float
    num_legal_actions: int
    pv: list[str]
    difficulty_score: int
    difficulty_stars: int
    difficulty_label: str
    source_game: int
    ply: int
    puzzle_mode: str = "disagreement"
    stakes_tag: str = ""

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "mode": self.puzzle_mode,
            "stakes_tag": self.stakes_tag,
            "ply": self.ply,
            "source_game": self.source_game,
            "current_player": self.state.current_player.name,
            "difficulty_score": self.difficulty_score,
            "difficulty_stars": self.difficulty_stars,
            "difficulty_label": self.difficulty_label,
            "best_action": self.best_action_desc,
            "best_q": round(self.best_q, 4),
            "best_mcts_prob": round(self.best_mcts_prob, 4),
            "best_raw_prior": round(self.best_raw_prior, 4),
            "best_prior_rank": self.best_prior_rank,
            "trap_action": self.trap_action_desc,
            "trap_raw_prior": round(self.trap_raw_prior, 4),
            "trap_q": round(self.trap_q, 4),
            "second_best_action": self.second_best_action_desc,
            "second_best_q": round(self.second_best_q, 4),
            "q_gap": round(self.q_gap, 4),
            "trap_q_drop": round(self.trap_q_drop, 4),
            "kl_divergence": round(self.kl_divergence, 4),
            "raw_value": round(self.raw_value, 4),
            "num_legal_actions": self.num_legal_actions,
            "pv": self.pv,
            "state": serialize_state(self.state),
        }


@dataclass(slots=True)
class _RawCandidate:
    """Screened candidate position awaiting deep MCTS verification."""

    state: GameState
    zobrist: int
    source_game: int
    ply: int
    screen_score: float


def describe_action(state: GameState, action: Action) -> str:
    """Format an Action clearly with piece color & symbol (e.g. ``MOVE wA (-1,2) -> (2,-1)``)."""
    c = state.current_player.short_name
    if action.action_type is ActionType.PLACE:
        assert action.piece_type is not None and action.target is not None
        q, r = action.target
        return f"PLACE {c}{action.piece_type.symbol} ({q},{r})"
    if action.action_type is ActionType.MOVE:
        assert action.source is not None and action.target is not None
        node = state.graph.nodes.get(action.source)
        piece_tag = ""
        if node is not None and node.top_piece is not None:
            p = node.top_piece
            piece_tag = f"{p.color.short_name}{p.piece_type.symbol} "
        sq, sr = action.source
        tq, tr = action.target
        return f"MOVE {piece_tag}({sq},{sr}) -> ({tq},{tr})"
    return "PASS"


def _kl_divergence(pi: dict[Action, float], priors: dict[Action, float], eps: float = 1e-6) -> float:
    """Compute D_KL(pi || priors) in nats."""
    total = 0.0
    for act, p_mcts in pi.items():
        if p_mcts <= 0.0:
            continue
        p_raw = max(priors.get(act, 0.0), eps)
        total += p_mcts * math.log((p_mcts + eps) / p_raw)
    return max(0.0, total)


def _extract_pv(state: GameState, root: MCTSNode, max_plies: int = 3) -> list[str]:
    """Extract the principal variation (most-visited line) from a searched MCTS tree."""
    pv: list[str] = []
    sim_state = state.clone()
    node = root
    for _ in range(max_plies):
        if not node.children:
            break
        best_act, best_child = max(
            node.children.items(),
            key=lambda kv: (kv[1].visit_count, kv[1].q_value),
        )
        if best_child.visit_count == 0:
            break
        pv.append(describe_action(sim_state, best_act))
        sim_state.apply_action(best_act, validate=False)
        if sim_state.is_terminal:
            break
        node = best_child
    return pv


def _is_immediate_winning_move(state: GameState, action: Action) -> bool:
    """Return True if playing ``action`` wins on the spot."""
    nxt = state.clone()
    nxt.apply_action(action, validate=False)
    if not nxt.is_terminal:
        return False
    res = nxt.result().value
    return (state.current_player is Color.WHITE and res == "WHITE_WINS") or (
        state.current_player is Color.BLACK and res == "BLACK_WINS"
    )


def compute_difficulty(
    *,
    best_raw_prior: float,
    kl_div: float,
    num_legal_actions: int,
    best_q: float,
    raw_value: float,
    immediate_win: bool,
) -> tuple[int, int, str]:
    """Compute ``(score_1_to_100, stars_1_to_5, label)`` from policy-search disagreement signals."""
    # 1. Intuition blindness: how buried the true move was in the raw policy (0..40)
    surprisal_bits = -math.log2(max(best_raw_prior, 1e-4))
    hidden_pts = min(40.0, max(0.0, (surprisal_bits - 1.0) * 7.0))

    # 2. Distribution divergence between MCTS and raw policy (0..25)
    kl_pts = min(25.0, kl_div * 11.5)

    # 3. Decision-space complexity via branching factor (0..20)
    branch_pts = min(20.0, max(0.0, (math.log2(max(2, num_legal_actions)) - 2.5) * 6.5))

    # 4. Quietness & evaluation surprise (0..15)
    val_swing = abs(best_q - raw_value)
    quiet_pts = 0.0 if immediate_win else min(15.0, 5.0 + val_swing * 12.0)

    raw_score = int(round(max(1.0, min(100.0, hidden_pts + kl_pts + branch_pts + quiet_pts))))

    if raw_score < 36:
        return raw_score, 1, "Easy"
    if raw_score < 52:
        return raw_score, 2, "Medium"
    if raw_score < 68:
        return raw_score, 3, "Hard"
    if raw_score < 82:
        return raw_score, 4, "Expert"
    return raw_score, 5, "Master"


def _classify_turning_point(best_q: float, second_best_q: float) -> str:
    """Categorize a turning-point puzzle by its evaluation stakes."""
    if best_q >= 0.45 and second_best_q <= 0.15:
        return "Winning Strike"
    if best_q >= -0.15 and second_best_q <= -0.50:
        return "Only Defense"
    return "Critical Swing"


def compute_turning_point_difficulty(
    *,
    best_raw_prior: float,
    num_legal_actions: int,
    best_q: float,
    second_best_q: float,
    raw_value: float,
    stakes_tag: str,
) -> tuple[int, int, str]:
    """Compute ``(score_1_to_100, stars_1_to_5, label)`` for an only-move Turning Point puzzle."""
    # 1. Hiddenness in static intuition (0..42)
    surprisal_bits = -math.log2(max(best_raw_prior, 1e-4))
    hidden_pts = min(42.0, max(0.0, (surprisal_bits - 0.5) * 8.5))

    # 2. Decision-space complexity (0..24)
    branch_pts = min(24.0, max(0.0, (math.log2(max(2, num_legal_actions)) - 2.5) * 7.0))

    # 3. Evaluation surprise / calculation depth needed (0..22)
    val_swing = abs(best_q - raw_value)
    depth_pts = min(22.0, val_swing * 22.0 + max(0.0, (best_q - second_best_q) - 0.35) * 6.0)

    # 4. Defensive subtlety bonus (only-defense saves are notoriously harder than attacks) (0..12)
    defense_pts = 12.0 if stakes_tag == "Only Defense" else (6.0 if stakes_tag == "Critical Swing" else 2.0)

    raw_score = int(round(max(1.0, min(100.0, hidden_pts + branch_pts + depth_pts + defense_pts))))

    if raw_score < 36:
        return raw_score, 1, "Easy"
    if raw_score < 52:
        return raw_score, 2, "Medium"
    if raw_score < 68:
        return raw_score, 3, "Hard"
    if raw_score < 82:
        return raw_score, 4, "Expert"
    return raw_score, 5, "Master"


def _screen_single_game(
    evaluator: NeuralEvaluator,
    *,
    game_idx: int,
    screen_sims: int,
    min_ply: int,
    max_ply: int,
    min_legal_actions: int,
    max_per_game: int,
    tournament_rule: bool,
    mode: str,
    seed: int,
) -> list[_RawCandidate]:
    """Play one self-play game and return up to ``max_per_game`` puzzle candidates."""
    state = GameState(
        config=GameConfig(
            tournament_rule_no_first_turn_queen=tournament_rule,
            max_plies=max_ply + 8,
        )
    )
    mcts = MCTS(
        evaluator=evaluator,
        config=MCTSConfig(
            num_simulations=screen_sims,
            c_puct=1.5,
            fpu_reduction=0.1,
            dirichlet_alpha=0.3,
            dirichlet_epsilon=0.25,
            temperature=0.75,
        ),
        seed=seed,
    )
    game_cands: list[_RawCandidate] = []
    seen_local: set[int] = set()
    root: MCTSNode | None = None

    while not state.is_terminal and state.ply <= max_ply:
        legal = state.legal_actions()
        temp = 0.75 if state.ply < 12 else 0.25
        action, pi, searched_root = mcts.search(
            state,
            root=root,
            num_simulations=screen_sims,
            temperature=temp,
            add_dirichlet_noise=(state.ply < 20),
        )

        if state.ply >= min_ply and len(legal) >= min_legal_actions and len(searched_root.children) >= 2:
            raw_priors = {a: ch.raw_prior for a, ch in searched_root.children.items()}
            ranked_mcts = sorted(
                searched_root.children.items(),
                key=lambda kv: (kv[1].visit_count, kv[1].q_value),
                reverse=True,
            )
            best_act, best_node = ranked_mcts[0]

            if mode == "turning-point":
                # Find the strongest alternative among all other visited children
                alt_nodes = [n for a, n in searched_root.children.items() if a != best_act and n.visit_count >= 1]
                if alt_nodes and best_node.visit_count >= max(8, screen_sims // 3):
                    second_q = max(n.q_value for n in alt_nodes)
                    q_gap = best_node.q_value - second_q
                    if (
                        q_gap >= 0.20
                        and best_node.q_value >= -0.15
                        and second_q <= 0.35
                        and not _is_immediate_winning_move(state, best_act)
                    ):
                        zh = state.zobrist_hash()
                        if zh not in seen_local:
                            seen_local.add(zh)
                            # Favor huge only-move swings that flip the game outcome
                            flip_bonus = 0.4 if (best_node.q_value * second_q < 0) else 0.0
                            score = q_gap * 3.0 + flip_bonus
                            game_cands.append(
                                _RawCandidate(
                                    state=state.clone(),
                                    zobrist=zh,
                                    source_game=game_idx,
                                    ply=state.ply,
                                    screen_score=score,
                                )
                            )
            else:
                _, second_node = ranked_mcts[1]
                trap_act = max(raw_priors.items(), key=lambda kv: kv[1])[0]
                trap_node = searched_root.children[trap_act]

                if best_act != trap_act and best_node.visit_count >= max(6, screen_sims // 4):
                    q_gap = best_node.q_value - second_node.q_value
                    trap_q = trap_node.q_value if trap_node.visit_count > 0 else best_node.q_value - 0.15
                    trap_drop = best_node.q_value - trap_q
                    kl = _kl_divergence(pi, raw_priors)

                    if q_gap >= 0.03 and trap_drop >= 0.05 and -0.85 <= best_node.q_value <= 0.99:
                        zh = state.zobrist_hash()
                        if zh not in seen_local:
                            seen_local.add(zh)
                            score = kl + 2.5 * trap_drop + 1.8 * q_gap
                            game_cands.append(
                                _RawCandidate(
                                    state=state.clone(),
                                    zobrist=zh,
                                    source_game=game_idx,
                                    ply=state.ply,
                                    screen_score=score,
                                )
                            )

        next_root = searched_root.children.get(action)
        if next_root is not None:
            next_root.parent = None
            next_root.action = None
        root = next_root
        state.apply_action(action, validate=False)

    game_cands.sort(key=lambda c: c.screen_score, reverse=True)
    return game_cands[:max_per_game]


def _screen_games_worker(
    args: tuple[
        dict[str, Any],
        dict[str, torch.Tensor],
        list[tuple[int, int]],
        int,
        int,
        int,
        int,
        int,
        bool,
        str,
    ],
) -> list[_RawCandidate]:
    """Top-level picklable worker for parallel Stage-1 game screening."""
    (
        gnn_cfg_dict,
        state_dict,
        game_specs,
        screen_sims,
        min_ply,
        max_ply,
        min_legal_actions,
        max_per_game,
        tournament_rule,
        mode,
    ) = args
    torch.set_num_threads(1)
    model = HiveGNN(gnn_config_from_dict(gnn_cfg_dict, state_dict))
    model.load_state_dict(state_dict)
    model.eval()
    evaluator = NeuralEvaluator(model, device="cpu")

    out: list[_RawCandidate] = []
    for game_idx, g_seed in game_specs:
        out.extend(
            _screen_single_game(
                evaluator,
                game_idx=game_idx,
                screen_sims=screen_sims,
                min_ply=min_ply,
                max_ply=max_ply,
                min_legal_actions=min_legal_actions,
                max_per_game=max_per_game,
                tournament_rule=tournament_rule,
                mode=mode,
                seed=g_seed,
            )
        )
    return out


def _verify_batch_worker(
    args: tuple[
        dict[str, Any],
        dict[str, torch.Tensor],
        list[tuple[_RawCandidate, int]],
        int,
        str,
    ],
) -> list[TacticalPuzzle]:
    """Top-level picklable worker for parallel Stage-2 deep verification."""
    gnn_cfg_dict, state_dict, cand_specs, verify_sims, mode = args
    torch.set_num_threads(1)
    model = HiveGNN(gnn_config_from_dict(gnn_cfg_dict, state_dict))
    model.load_state_dict(state_dict)
    model.eval()
    evaluator = NeuralEvaluator(model, device="cpu")

    out: list[TacticalPuzzle] = []
    for cand, v_seed in cand_specs:
        p = verify_candidate(evaluator, cand, verify_sims=verify_sims, mode=mode, seed=v_seed)
        if p is not None:
            out.append(p)
    return out


def mine_candidates(
    evaluator: NeuralEvaluator,
    *,
    num_games: int = 36,
    screen_sims: int = 36,
    min_ply: int = 10,
    max_ply: int = 72,
    min_legal_actions: int = 6,
    max_per_game: int = 3,
    tournament_rule: bool = False,
    mode: str = "disagreement",
    seed: int = 42,
    verbose: bool = True,
) -> list[_RawCandidate]:
    """Play diverse self-play games sequentially and collect puzzle candidates."""
    candidates: list[_RawCandidate] = []
    seen_hashes: set[int] = set()

    for g in range(num_games):
        game_cands = _screen_single_game(
            evaluator,
            game_idx=g + 1,
            screen_sims=screen_sims,
            min_ply=min_ply,
            max_ply=max_ply,
            min_legal_actions=min_legal_actions,
            max_per_game=max_per_game,
            tournament_rule=tournament_rule,
            mode=mode,
            seed=seed + g * 97,
        )
        for c in game_cands:
            if c.zobrist not in seen_hashes:
                seen_hashes.add(c.zobrist)
                candidates.append(c)

        if verbose and ((g + 1) % 6 == 0 or g + 1 == num_games):
            print(f"  [Screen] Game {g + 1:2d}/{num_games} | screened candidates: {len(candidates)}")

    candidates.sort(key=lambda c: c.screen_score, reverse=True)
    return candidates


def verify_candidate(
    evaluator: NeuralEvaluator,
    cand: _RawCandidate,
    *,
    verify_sims: int = 240,
    mode: str = "disagreement",
    seed: int = 1000,
) -> TacticalPuzzle | None:
    """Run deterministic deep MCTS to verify a candidate puzzle and extract exact metrics."""
    state = cand.state
    legal = state.legal_actions()
    if len(legal) < 2:
        return None

    raw_priors, raw_val = evaluator.evaluate(state, legal)
    mcts = MCTS(
        evaluator=evaluator,
        config=MCTSConfig(
            num_simulations=verify_sims,
            c_puct=1.5,
            fpu_reduction=0.1,
            dirichlet_epsilon=0.0,
            temperature=0.0,
        ),
        seed=seed,
    )
    _, pi, root = mcts.search(
        state,
        num_simulations=verify_sims,
        temperature=0.0,
        add_dirichlet_noise=False,
    )

    ranked_mcts = sorted(
        root.children.items(),
        key=lambda kv: (kv[1].visit_count, kv[1].q_value),
        reverse=True,
    )
    if len(ranked_mcts) < 2:
        return None

    best_act, best_node = ranked_mcts[0]
    imm_win = _is_immediate_winning_move(state, best_act)

    # For turning-point puzzles, exclude trivial 1-move Queen-surround mates
    if mode == "turning-point" and imm_win:
        return None

    # Identify strongest alternative (by Q-value among all other visited children)
    visited_alts = [(a, n) for a, n in ranked_mcts[1:] if n.visit_count >= 2]
    if visited_alts:
        second_act, second_node = max(visited_alts, key=lambda kv: (kv[1].q_value, kv[1].visit_count))
    else:
        second_act, second_node = ranked_mcts[1]

    ranked_prior = sorted(raw_priors.items(), key=lambda kv: kv[1], reverse=True)
    trap_act, trap_raw_prior = ranked_prior[0]

    # Disagreement mode strictly requires MCTS to overturn the raw policy's #1 choice
    if mode == "disagreement" and best_act == trap_act:
        return None

    best_prior_rank = next(
        (idx for idx, (a, _) in enumerate(ranked_prior, start=1) if a == best_act),
        len(ranked_prior),
    )
    best_raw_prior = raw_priors[best_act]

    # Evaluate trap move accurately even if it received few/zero visits
    trap_node = root.children[trap_act]
    if trap_node.visit_count >= 5:
        trap_q = trap_node.q_value
    else:
        after_trap = state.clone()
        after_trap.apply_action(trap_act, validate=False)
        if after_trap.is_terminal:
            res = after_trap.result().value
            if res == "DRAW":
                trap_q = 0.0
            elif (state.current_player is Color.WHITE and res == "WHITE_WINS") or (
                state.current_player is Color.BLACK and res == "BLACK_WINS"
            ):
                trap_q = 1.0
            else:
                trap_q = -1.0
        else:
            _, opp_v = evaluator.evaluate(after_trap, after_trap.legal_actions())
            trap_q = -opp_v

    q_gap = best_node.q_value - second_node.q_value
    trap_q_drop = best_node.q_value - trap_q
    kl = _kl_divergence(pi, raw_priors)
    pv = _extract_pv(state, root, max_plies=3)

    if mode == "turning-point":
        stakes_tag = _classify_turning_point(best_node.q_value, second_node.q_value)
        diff_score, diff_stars, diff_label = compute_turning_point_difficulty(
            best_raw_prior=best_raw_prior,
            num_legal_actions=len(legal),
            best_q=best_node.q_value,
            second_best_q=second_node.q_value,
            raw_value=raw_val,
            stakes_tag=stakes_tag,
        )
    else:
        stakes_tag = ""
        diff_score, diff_stars, diff_label = compute_difficulty(
            best_raw_prior=best_raw_prior,
            kl_div=kl,
            num_legal_actions=len(legal),
            best_q=best_node.q_value,
            raw_value=raw_val,
            immediate_win=imm_win,
        )

    return TacticalPuzzle(
        index=0,
        state=state.clone(),
        best_action=best_act,
        best_action_desc=describe_action(state, best_act),
        best_q=best_node.q_value,
        best_mcts_prob=pi[best_act],
        best_raw_prior=best_raw_prior,
        best_prior_rank=best_prior_rank,
        trap_action=trap_act,
        trap_action_desc=describe_action(state, trap_act),
        trap_raw_prior=trap_raw_prior,
        trap_q=trap_q,
        second_best_action_desc=describe_action(state, second_act),
        second_best_q=second_node.q_value,
        q_gap=q_gap,
        trap_q_drop=trap_q_drop,
        kl_divergence=kl,
        raw_value=raw_val,
        num_legal_actions=len(legal),
        pv=pv,
        difficulty_score=diff_score,
        difficulty_stars=diff_stars,
        difficulty_label=diff_label,
        source_game=cand.source_game,
        ply=cand.ply,
        puzzle_mode=mode,
        stakes_tag=stakes_tag,
    )


def generate_puzzles(
    model: HiveGNN,
    *,
    mode: str = "disagreement",
    count: int = 20,
    num_games: int = 36,
    screen_sims: int = 36,
    verify_sims: int = 240,
    min_q_gap: float = 0.08,
    min_trap_drop: float = 0.10,
    tournament_rule: bool = False,
    workers: int = 1,
    seed: int = 42,
    verbose: bool = True,
) -> list[TacticalPuzzle]:
    """Generate ``count`` verified, difficulty-rated Hive tactical puzzles.

    Modes:
    - ``"disagreement"``: Policy-vs-Search disagreement puzzles (intuitive trap vs. MCTS).
    - ``"turning-point"``: Only-move turning-point puzzles (one move flips/saves the game).
    """
    if mode not in ("disagreement", "turning-point"):
        raise ValueError(f"Unsupported puzzle mode: {mode!r}")

    t0 = time.perf_counter()
    eff_workers = max(1, min(workers, num_games))
    mode_desc = (
        "Turning-Point (Only-Move) positions"
        if mode == "turning-point"
        else "Policy-vs-Search disagreements"
    )

    if verbose:
        print(
            f"Stage 1: Screening {num_games} self-play games "
            f"({screen_sims} sims/ply, {eff_workers} worker{'s' if eff_workers > 1 else ''}) "
            f"for {mode_desc}..."
        )

    if eff_workers == 1:
        evaluator = NeuralEvaluator(model, device="cpu")
        candidates = mine_candidates(
            evaluator,
            num_games=num_games,
            screen_sims=screen_sims,
            tournament_rule=tournament_rule,
            mode=mode,
            seed=seed,
            verbose=verbose,
        )
    else:
        gnn_cfg_dict = asdict(model.config)
        state_dict_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        chunks: list[list[tuple[int, int]]] = [[] for _ in range(eff_workers)]
        for g in range(num_games):
            chunks[g % eff_workers].append((g + 1, seed + g * 97))
        tasks = [
            (gnn_cfg_dict, state_dict_cpu, chunk, screen_sims, 10, 72, 6, 3, tournament_rule, mode)
            for chunk in chunks
            if chunk
        ]
        ctx = multiprocessing.get_context("spawn")
        raw_all: list[_RawCandidate] = []
        with ProcessPoolExecutor(max_workers=eff_workers, mp_context=ctx) as pool:
            for batch_res in pool.map(_screen_games_worker, tasks):
                raw_all.extend(batch_res)
        seen_hashes: set[int] = set()
        candidates = []
        for c in sorted(raw_all, key=lambda x: x.screen_score, reverse=True):
            if c.zobrist not in seen_hashes:
                seen_hashes.add(c.zobrist)
                candidates.append(c)
        if verbose:
            print(
                f"  [Screen] Finished {num_games} games in {time.perf_counter() - t0:.1f}s "
                f"| {len(candidates)} unique candidates"
            )

    pool_size = min(len(candidates), max(count * 3, 60))
    verify_workers = max(1, min(workers, max(1, pool_size)))
    t1 = time.perf_counter()
    if verbose:
        print(
            f"\nStage 2: Deep-verifying top {pool_size} candidates "
            f"({verify_sims} deterministic MCTS sims each, "
            f"{verify_workers} worker{'s' if verify_workers > 1 else ''})..."
        )

    verified_all: list[TacticalPuzzle] = []
    if pool_size == 0:
        return []

    if verify_workers == 1:
        evaluator = NeuralEvaluator(model, device="cpu")
        for i, cand in enumerate(candidates[:pool_size]):
            puzzle = verify_candidate(
                evaluator, cand, verify_sims=verify_sims, mode=mode, seed=seed + 10_000 + i
            )
            if puzzle is not None:
                verified_all.append(puzzle)
            if verbose and ((i + 1) % 10 == 0 or i + 1 == pool_size):
                print(f"  [Verify] {i + 1:2d}/{pool_size} checked | verified: {len(verified_all)}")
    else:
        gnn_cfg_dict = asdict(model.config)
        state_dict_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        v_chunks: list[list[tuple[_RawCandidate, int]]] = [[] for _ in range(verify_workers)]
        for i, cand in enumerate(candidates[:pool_size]):
            v_chunks[i % verify_workers].append((cand, seed + 10_000 + i))
        v_tasks = [
            (gnn_cfg_dict, state_dict_cpu, chunk, verify_sims, mode)
            for chunk in v_chunks
            if chunk
        ]
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=verify_workers, mp_context=ctx) as pool:
            for batch_res in pool.map(_verify_batch_worker, v_tasks):
                verified_all.extend(batch_res)
        if verbose:
            print(f"  [Verify] Finished {pool_size} candidates in {time.perf_counter() - t1:.1f}s")

    if mode == "turning-point":
        tp_min_gap = max(min_q_gap, 0.35)
        strict_verified = [
            p
            for p in verified_all
            if p.q_gap >= tp_min_gap and p.best_q >= -0.15 and p.second_best_q <= 0.35
        ]
        relaxed_verified = [
            p
            for p in verified_all
            if p not in strict_verified and p.q_gap >= 0.18 and p.best_q >= -0.25
        ]

        def quality_key(p: TacticalPuzzle) -> float:
            flip_bonus = 0.5 if (p.best_q * p.second_best_q < 0) else 0.0
            return p.q_gap * 3.0 + flip_bonus + min(0.4, abs(p.best_q - p.raw_value) * 0.5)
    else:
        strict_verified = [
            p for p in verified_all if p.q_gap >= min_q_gap and p.trap_q_drop >= min_trap_drop
        ]
        relaxed_verified = [
            p
            for p in verified_all
            if p not in strict_verified and p.q_gap >= 0.02 and p.trap_q_drop >= 0.04
        ]

        def quality_key(p: TacticalPuzzle) -> float:
            return p.trap_q_drop * 2.5 + p.q_gap * 2.0 + p.kl_divergence * 0.8

    strict_verified.sort(key=quality_key, reverse=True)
    relaxed_verified.sort(key=quality_key, reverse=True)

    selected = strict_verified[:count]
    if len(selected) < count:
        selected.extend(relaxed_verified[: count - len(selected)])

    # Sort final workbook Easy -> Master (like a real tactics book)
    selected.sort(key=lambda p: (p.difficulty_score, p.ply))
    for idx, p in enumerate(selected, start=1):
        p.index = idx

    elapsed = time.perf_counter() - t0
    if verbose:
        print(
            f"\nSelected {len(selected)} puzzles ({min(len(strict_verified), count)} strict) "
            f"in {elapsed:.1f}s (sorted Easy -> Master)."
        )
    return selected


def main() -> None:
    default_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    parser = argparse.ArgumentParser(
        description="Generate a PDF workbook of Hive tactical puzzles from a trained AlphaHive model."
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["disagreement", "turning-point"],
        default="disagreement",
        help="Puzzle style: 'disagreement' (policy vs. search traps) or 'turning-point' (only-move game changers)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints_v2/best_model.pt",
        help="Path to trained AlphaHive checkpoint (default: checkpoints_v2/best_model.pt)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=20,
        help="Number of tactical puzzles to generate (default: 20)",
    )
    parser.add_argument(
        "--games",
        type=int,
        default=36,
        help="Number of self-play games to screen for candidates (default: 36)",
    )
    parser.add_argument(
        "--screen-sims",
        type=int,
        default=36,
        help="MCTS simulations per ply during candidate screening (default: 36)",
    )
    parser.add_argument(
        "--verify-sims",
        type=int,
        default=240,
        help="Deterministic MCTS simulations per candidate for verification (default: 240)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers,
        help=f"Parallel CPU workers for screening & verification (default: {default_workers})",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="puzzles/alphahive_tactics_20.pdf",
        help="Output PDF file path (default: puzzles/alphahive_tactics_20.pdf)",
    )
    parser.add_argument(
        "--json-output",
        type=str,
        default="",
        help="Optional path to save puzzle metadata & serialized board states as JSON",
    )
    parser.add_argument(
        "--tournament-rule",
        action="store_true",
        help="Enable Hive tournament rule (no Turn-1 Queen placement)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()

    model, payload = load_checkpoint(args.checkpoint, device="cpu")
    ckpt_name = Path(args.checkpoint).name
    ckpt_iter = payload.get("iteration", "?")
    ckpt_label = f"{ckpt_name} (iter {ckpt_iter})"
    print(f"Loaded {args.checkpoint} | iteration={ckpt_iter} | mode={args.mode}\n")

    puzzles = generate_puzzles(
        model,
        mode=args.mode,
        count=args.count,
        num_games=args.games,
        screen_sims=args.screen_sims,
        verify_sims=args.verify_sims,
        tournament_rule=args.tournament_rule,
        workers=args.workers,
        seed=args.seed,
        verbose=True,
    )

    if not puzzles:
        print(f"No qualifying {args.mode} puzzles were found. Try increasing --games.")
        return

    pdf_path = render_puzzles_pdf(puzzles, args.output, checkpoint_label=ckpt_label)
    print(f"\nWrote vector PDF workbook: {pdf_path} ({len(puzzles)} puzzle pages + Answer Key)")

    if args.json_output:
        json_path = Path(args.json_output)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(
                {
                    "mode": args.mode,
                    "checkpoint": args.checkpoint,
                    "iteration": ckpt_iter,
                    "count": len(puzzles),
                    "puzzles": [p.to_summary_dict() for p in puzzles],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Wrote puzzle metadata JSON: {json_path}")

    print("\nSummary of generated puzzles:")
    if args.mode == "turning-point":
        print(f"{'#':<4} {'Diff':<12} {'Side':<6} {'Ply':<4} {'Only Move':<28} {'Q':>6} {'2nd Q':>6} {'Gap':>6} {'Stakes'}")
        print("-" * 98)
        for p in puzzles:
            side = "White" if p.state.current_player is Color.WHITE else "Black"
            stars_txt = "*" * p.difficulty_stars + "." * (5 - p.difficulty_stars)
            print(
                f"{p.index:02d}   {stars_txt} {p.difficulty_label:<6} {side:<6} {p.ply:<4d} "
                f"{p.best_action_desc:<28} {p.best_q:+6.2f} {p.second_best_q:+6.2f} {p.q_gap:+6.2f}  {p.stakes_tag}"
            )
    else:
        print(f"{'#':<4} {'Diff':<12} {'Side':<6} {'Ply':<4} {'Best Move':<28} {'Q':>6} {'Prior':>8} {'Trap Move'}")
        print("-" * 96)
        for p in puzzles:
            side = "White" if p.state.current_player is Color.WHITE else "Black"
            stars_txt = "*" * p.difficulty_stars + "." * (5 - p.difficulty_stars)
            print(
                f"{p.index:02d}   {stars_txt} {p.difficulty_label:<6} {side:<6} {p.ply:<4d} "
                f"{p.best_action_desc:<28} {p.best_q:+6.2f} {p.best_raw_prior * 100:6.1f}%  {p.trap_action_desc}"
            )


if __name__ == "__main__":
    main()
