"""Standalone model loader and MCTS move engine for the hivegame.com bot.

Intentionally imports only from ``alphahive.core.*``, ``alphahive.mcts.*``,
``alphahive.nn.*``, ``torch``, and the Python standard library.
"""

from __future__ import annotations

import hashlib
import logging
import random
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch

from alphahive.core.state import GameState
from alphahive.core.types import Action, ActionType, Color, Coord, GameResult, PieceType
from alphahive.mcts.search import MCTS, MCTSConfig, MCTSNode
from alphahive.nn.evaluator import NeuralEvaluator, get_best_device
from alphahive.nn.model import GNNConfig, HiveGNN, gnn_config_from_dict

logger = logging.getLogger(__name__)

_DEFAULT_SEC_PER_SIM = 0.015
_EMA_ALPHA = 0.25
_CHUNK_SIMS = 25
_SAFETY_RESERVE_S = 5.0
_DEFAULT_MAX_MOVE_TIME_S = 35.0
_MAX_CACHED_TREES = 16


def _queen_surround_counts(state: GameState) -> tuple[int, int]:
    """Return ``(my_queen_occupied_neighbors, opp_queen_occupied_neighbors)``."""
    me = state.current_player
    opp = me.opponent

    def _count(color: Color) -> int:
        q_coord = state.queen_coords[color]
        if q_coord is None:
            return 0
        node = state.graph.nodes[q_coord]
        return sum(1 for nb in node.neighbors if nb is not None and nb.is_occupied)

    return _count(me), _count(opp)


def _is_win_for(result: GameResult, color: Color) -> bool:
    return (
        (color is Color.WHITE and result is GameResult.WHITE_WINS)
        or (color is Color.BLACK and result is GameResult.BLACK_WINS)
    )


def _causes_repetition_draw(state: GameState, action: Action) -> bool:
    """Return True if playing ``action`` immediately triggers a 3-fold repetition draw."""
    nxt = state.clone()
    nxt.apply_action(action, validate=False)
    if nxt.result() is not GameResult.DRAW:
        return False
    return nxt.position_counts.get(nxt.zobrist_hash(), 0) >= 3


def _allows_opponent_mate_in_1(state: GameState, action: Action, me: Color) -> bool:
    """Return True if playing ``action`` lets the opponent win immediately on the next ply."""
    nxt = state.clone()
    nxt.apply_action(action, validate=False)
    if nxt.is_terminal:
        return _is_win_for(nxt.result(), me.opponent)

    my_q_coord = nxt.queen_coords[me]
    if my_q_coord is None:
        return False
    q_node = nxt.graph.nodes[my_q_coord]
    empty_nbs = [nb.coord for nb in q_node.neighbors if nb is not None and nb.is_empty]

    # Opponent can only win in 1 ply if our Queen has <= 1 liberty left (or is Pillbug-warped).
    if len(empty_nbs) > 1:
        return False

    critical_target = empty_nbs[0] if empty_nbs else None
    opp = me.opponent
    for opp_act in nxt.legal_actions():
        if opp_act.target == critical_target or opp_act.source == my_q_coord:
            after_opp = nxt.clone()
            after_opp.apply_action(opp_act, validate=False)
            if _is_win_for(after_opp.result(), opp):
                return True
    return False


def _find_immediate_win(state: GameState, legal_actions: list[Action]) -> Action | None:
    """Return a legal action that wins immediately (Mate-in-1), or ``None``."""
    me = state.current_player
    _, opp_q_nbs = _queen_surround_counts(state)
    if opp_q_nbs < 5:
        return None
    opp_q_coord = state.queen_coords[me.opponent]
    if opp_q_coord is None:
        return None
    q_node = state.graph.nodes[opp_q_coord]
    empty_nbs = {nb.coord for nb in q_node.neighbors if nb is not None and nb.is_empty}

    for act in legal_actions:
        if act.target in empty_nbs or act.source == opp_q_coord:
            nxt = state.clone()
            nxt.apply_action(act, validate=False)
            if _is_win_for(nxt.result(), me):
                return act
    return None


def _forcing_attack_actions(
    state: GameState,
    legal_actions: list[Action],
    victim: Color,
) -> list[Action]:
    """Return legal actions that directly pressure ``victim``'s Queen or adjacent Pillbug/Mosquito."""
    q_coord = state.queen_coords[victim]
    if q_coord is None:
        return []
    q_node = state.graph.nodes[q_coord]
    empty_nbs = {nb.coord for nb in q_node.neighbors if nb is not None and nb.is_empty}
    defensive_nbs = {
        nb.coord
        for nb in q_node.neighbors
        if nb is not None
        and nb.is_occupied
        and nb.top_piece is not None
        and nb.top_piece.color is victim
        and nb.top_piece.piece_type in (PieceType.PILLBUG, PieceType.MOSQUITO)
    }
    hot_targets = empty_nbs | defensive_nbs | {q_coord}
    return [
        act
        for act in legal_actions
        if act.target in hot_targets or act.source == q_coord
    ]


def _find_forced_mate_in_2(
    state: GameState,
    legal_actions: list[Action],
    *,
    time_cap_s: float = 0.25,
) -> Action | None:
    """Return a forcing action that guarantees a win on our next turn (Mate-in-2), or ``None``."""
    me = state.current_player
    _, opp_q_nbs = _queen_surround_counts(state)
    if opp_q_nbs < 4:
        return None

    forcing = _forcing_attack_actions(state, legal_actions, me.opponent)
    if not forcing:
        return None

    deadline = time.perf_counter() + time_cap_s
    for act in forcing:
        if time.perf_counter() >= deadline:
            break
        s1 = state.clone()
        s1.apply_action(act, validate=False)
        if s1.is_terminal:
            if _is_win_for(s1.result(), me):
                return act
            continue

        opp_legal = s1.legal_actions()
        if not opp_legal:
            continue

        all_replies_lose = True
        for opp_act in opp_legal:
            if time.perf_counter() >= deadline:
                all_replies_lose = False
                break
            s2 = s1.clone()
            s2.apply_action(opp_act, validate=False)
            if s2.is_terminal:
                if not _is_win_for(s2.result(), me):
                    all_replies_lose = False
                    break
                continue
            if _find_immediate_win(s2, s2.legal_actions()) is None:
                all_replies_lose = False
                break

        if all_replies_lose:
            return act
    return None


def _tactical_defensive_actions(
    state: GameState,
    legal_actions: list[Action],
    me: Color,
    *,
    killer_reply: Action | None = None,
) -> tuple[list[Action], list[Action]]:
    """Return ``(immediate_escapes, other_tactical_defenses)`` when ``me``'s Queen is threatened.

    - ``immediate_escapes`` (Tier 0): Queen escapes, moves/warps vacating a hex adjacent
      to ``me``'s Queen, Pillbug repositions/placements near Queen, and moves that directly
      block ``killer_reply.target`` or pin ``killer_reply.source``.
    - ``other_tactical_defenses`` (Tiers 1 & 2): Pillbug/Mosquito warps of opponent pieces,
      followed by pins and counter-threats on opponent's Queen.
    """
    my_q_coord = state.queen_coords[me]
    opp_q_coord = state.queen_coords[me.opponent]
    my_q_neighbors: set[Coord] = set()
    if my_q_coord is not None:
        q_node = state.graph.nodes[my_q_coord]
        my_q_neighbors = {nb.coord for nb in q_node.neighbors if nb is not None}

    opp_q_neighbors: set[Coord] = set()
    if opp_q_coord is not None:
        oq_node = state.graph.nodes[opp_q_coord]
        opp_q_neighbors = {nb.coord for nb in oq_node.neighbors if nb is not None}

    killer_target = killer_reply.target if killer_reply is not None else None
    killer_src_neighbors: set[Coord] = set()
    if killer_reply is not None and killer_reply.source is not None:
        ks_node = state.graph.nodes.get(killer_reply.source)
        if ks_node is not None:
            killer_src_neighbors = {nb.coord for nb in ks_node.neighbors if nb is not None}

    opp_occupied: set[Coord] = set()
    for coord in state.graph.occupied_coords:
        node = state.graph.nodes[coord]
        if node.top_color is me.opponent:
            opp_occupied.add(coord)

    # Precompute empty hexes adjacent to any opponent piece (for pinning / blocking).
    adj_to_opp: set[Coord] = set()
    for coord in opp_occupied:
        node = state.graph.nodes[coord]
        for nb in node.neighbors:
            if nb is not None and not nb.is_occupied:
                adj_to_opp.add(nb.coord)

    tier0: list[Action] = []
    tier1: list[Action] = []
    tier2: list[Action] = []

    for act in legal_actions:
        if act.action_type is ActionType.MOVE and act.source is not None:
            if act.source == my_q_coord or act.source in my_q_neighbors:
                tier0.append(act)
                continue
            if act.source in opp_occupied:
                tier1.append(act)
                continue
            src_node = state.graph.nodes[act.source]
            if src_node.top_piece is not None and src_node.top_piece.piece_type is PieceType.PILLBUG:
                tier0.append(act)
                continue
        if act.action_type is ActionType.PLACE and act.piece_type is PieceType.PILLBUG:
            if act.target in my_q_neighbors:
                tier0.append(act)
                continue
        if act.target is not None:
            if act.target == killer_target or act.target in killer_src_neighbors:
                tier0.append(act)
                continue
            if act.target in opp_q_neighbors or act.target in adj_to_opp:
                tier2.append(act)
    return tier0, tier1 + tier2


def _check_opponent_mate_in_2(
    state: GameState,
    action: Action,
    me: Color,
    *,
    deadline: float,
    killer_reply: Action | None = None,
) -> tuple[str, Action | None]:
    """Check whether ``action`` allows opponent Mate-in-2.

    Returns ``(status, refutation)`` where ``status`` is one of:
    - ``"proven_loss"``: opponent has a forcing reply ``refutation`` leading to Mate-in-2.
    - ``"verified_safe"``: every forcing opponent reply was checked and survived.
    - ``"timeout"``: ``deadline`` expired before all forcing replies could be checked.
    """
    s1 = state.clone()
    s1.apply_action(action, validate=False)
    if s1.is_terminal:
        if _is_win_for(s1.result(), me.opponent):
            return "proven_loss", action
        return "verified_safe", None

    # Opponent is to move in s1; check our Queen's surround count.
    opp_q_nbs, my_q_nbs = _queen_surround_counts(s1)
    del opp_q_nbs
    if my_q_nbs < 4:
        return "verified_safe", None

    opp_forcing = _forcing_attack_actions(s1, s1.legal_actions(), me)
    if killer_reply is not None and killer_reply in opp_forcing:
        opp_forcing = [killer_reply] + [a for a in opp_forcing if a != killer_reply]
    for opp_1 in opp_forcing:
        if time.perf_counter() >= deadline:
            return "timeout", None
        s2 = s1.clone()
        s2.apply_action(opp_1, validate=False)
        if s2.is_terminal:
            if _is_win_for(s2.result(), me.opponent):
                return "proven_loss", opp_1
            continue

        # Our turn in s2: if we have an immediate win or ANY reply that avoids opponent Mate-in-1,
        # then opp_1 does NOT force Mate-in-2.
        s2_legal = s2.legal_actions()
        if _find_immediate_win(s2, s2_legal) is not None:
            continue

        has_defense = False
        for reply in s2_legal:
            if time.perf_counter() >= deadline:
                return "timeout", None
            if not _allows_opponent_mate_in_1(s2, reply, me):
                has_defense = True
                break
        if not has_defense:
            return "proven_loss", opp_1

    return "verified_safe", None


def _allows_opponent_mate_in_2(
    state: GameState,
    action: Action,
    me: Color,
    *,
    deadline: float,
) -> Action | None:
    """Return an opponent forcing reply ``opp_1`` that forces Mate-in-2 against ``me``, or ``None``."""
    status, refutation = _check_opponent_mate_in_2(state, action, me, deadline=deadline)
    return refutation if status == "proven_loss" else None


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve ``"auto"``, ``"cpu"``, or ``"mps"`` into a ``torch.device``."""
    if isinstance(device, torch.device):
        return device
    norm = device.strip().lower()
    if norm == "auto":
        return get_best_device(prefer_mps=True)
    if norm == "cpu":
        return torch.device("cpu")
    if norm == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("Device 'mps' requested but Apple Silicon MPS is not available")
        return torch.device("mps")
    raise ValueError(f"Unsupported device {device!r}; expected 'auto', 'cpu', or 'mps'")


def load_model_checkpoint(
    path: str | Path,
    device: str | torch.device = "auto",
) -> tuple[HiveGNN, dict[str, Any], torch.device]:
    """Load an AlphaHive ``.pt`` checkpoint into an eval-mode ``HiveGNN``."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}")

    dev = resolve_device(device)
    payload = torch.load(ckpt_path, map_location=dev, weights_only=True)

    if not isinstance(payload, dict) or "gnn_config" not in payload or "model_state_dict" not in payload:
        raise ValueError(
            f"Invalid checkpoint format in {ckpt_path}: expected 'gnn_config' and 'model_state_dict'"
        )

    cfg = gnn_config_from_dict(payload["gnn_config"], payload.get("model_state_dict"))
    model = HiveGNN(cfg).to(dev)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    metadata: dict[str, Any] = {
        k: v
        for k, v in payload.items()
        if k not in ("model_state_dict", "optimizer_state_dict")
    }
    metadata["model_sha256"] = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()[:12]
    return model, metadata, dev


@dataclass(frozen=True)
class MoveStats:
    """Search diagnostics returned alongside a selected move."""

    action: Action
    simulations: int
    elapsed_s: float
    q_value: float
    top_moves: list[tuple[str, float, int, float]]
    shortcut: str | None = None


class MoveEngine(Protocol):
    """Protocol for any move-selection engine used by the bot runner."""

    def choose_move(
        self,
        state: GameState,
        *,
        time_left_s: float | None = None,
        increment_s: float | None = None,
        time_mode: str = "RealTime",
    ) -> tuple[Action, MoveStats]: ...


class AlphaHiveEngine:
    """Standalone PUCT MCTS engine backed by a loaded ``HiveGNN`` checkpoint."""

    def __init__(
        self,
        model: HiveGNN,
        device: torch.device | str = "cpu",
        sims: int = 100,
        min_sims: int = 25,
        max_sims: int = 12000,
        max_move_time_s: float = _DEFAULT_MAX_MOVE_TIME_S,
        c_puct: float = 1.5,
        use_clock_management: bool = True,
        opening_temperature: float = 0.45,
        opening_temp_plies: int = 4,
        use_ab_verify: bool = True,
        ab_top_k: int = 5,
        ab_reply_k: int = 4,
        ab_time_cap_s: float = 1.2,
        ab_extend_sharp: bool = True,
        eval_batch_size: int | None = None,
        use_fp16: bool = True,
        rng_seed: int | None = None,
        checkpoint_metadata: dict[str, Any] | None = None,
    ) -> None:
        self.device: torch.device = resolve_device(device)
        self.use_fp16: bool = bool(use_fp16) and self.device.type == "mps"
        self.eval_batch_size: int = (
            max(1, int(eval_batch_size))
            if eval_batch_size is not None
            else (8 if self.device.type == "mps" else 1)
        )
        self.model: HiveGNN = model.to(self.device)
        self.model.eval()
        self.sims: int = max(1, int(sims))
        self.min_sims: int = max(1, int(min_sims))
        self.max_sims: int = max(self.min_sims, int(max_sims))
        self.max_move_time_s: float = max(0.5, float(max_move_time_s))
        self.c_puct: float = float(c_puct)
        self.use_clock_management: bool = bool(use_clock_management)
        self.opening_temperature: float = max(0.0, float(opening_temperature))
        self.opening_temp_plies: int = max(0, int(opening_temp_plies))
        self.use_ab_verify: bool = bool(use_ab_verify)
        self.ab_top_k: int = max(2, int(ab_top_k))
        self.ab_reply_k: int = max(1, int(ab_reply_k))
        self.ab_time_cap_s: float = max(0.1, float(ab_time_cap_s))
        self.ab_extend_sharp: bool = bool(ab_extend_sharp)
        self._rng: random.Random = random.Random(rng_seed)
        self.checkpoint_metadata: dict[str, Any] = dict(checkpoint_metadata or {})

        self.evaluator = NeuralEvaluator(
            self.model, device=self.device, use_fp16=self.use_fp16
        )
        self.mcts = MCTS(
            evaluator=self.evaluator,
            config=MCTSConfig(
                num_simulations=self.sims,
                c_puct=self.c_puct,
                dirichlet_epsilon=0.0,
                temperature=0.0,
                eval_batch_size=self.eval_batch_size,
            ),
        )
        self._sec_per_sim: float = _DEFAULT_SEC_PER_SIM
        self._cached_trees: OrderedDict[str, tuple[int, MCTSNode]] = OrderedDict()

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        device: str | torch.device = "auto",
        **kwargs: Any,
    ) -> AlphaHiveEngine:
        """Load a ``.pt`` checkpoint and construct a ready-to-play engine."""
        model, metadata, dev = load_model_checkpoint(path, device=device)
        return cls(
            model=model,
            device=dev,
            checkpoint_metadata=metadata,
            **kwargs,
        )

    def compute_time_budget_s(
        self,
        *,
        time_left_s: float | None = None,
        increment_s: float | None = None,
        time_mode: str = "RealTime",
        ply: int = 0,
        max_queen_surround: int = 0,
        max_time_override_s: float | None = None,
    ) -> float | None:
        """Compute wall-clock think budget in seconds for RealTime games, or ``None`` for fixed-sim mode."""
        if not self.use_clock_management or time_mode != "RealTime" or time_left_s is None:
            return None

        inc = max(0.0, float(increment_s or 0.0))
        rem = max(0.0, float(time_left_s))
        moves_left = max(12.0, 28.0 - (ply / 2.0) * 0.4)
        base_s = rem / moves_left + inc * 0.8

        # Spend less time on the first two turns per player; save clock for tactical midgame.
        if ply < 4:
            base_s *= 0.35

        # Boost think time in sharp 4/6 and 5/6 Queen-surround endgame races.
        cap_mult = 1.0
        if max_queen_surround >= 5:
            base_s *= 2.0
            cap_mult = 1.5
        elif max_queen_surround == 4:
            base_s *= 1.4
            cap_mult = 1.25

        safe_cap_s = rem * 0.25 if rem < 8.0 else max(0.5, rem - _SAFETY_RESERVE_S)
        budget = min(base_s, safe_cap_s, self.max_move_time_s * cap_mult)
        if max_time_override_s is not None:
            budget = min(budget, max(0.25, float(max_time_override_s)))
        return max(0.25, budget)

    def compute_sim_budget(
        self,
        time_left_s: float | None = None,
        increment_s: float | None = None,
        time_mode: str = "RealTime",
        ply: int = 0,
        max_queen_surround: int = 0,
    ) -> int:
        """Estimate the MCTS simulation count for the current move."""
        move_budget_s = self.compute_time_budget_s(
            time_left_s=time_left_s,
            increment_s=increment_s,
            time_mode=time_mode,
            ply=ply,
            max_queen_surround=max_queen_surround,
        )
        if move_budget_s is None:
            return self.sims

        sec_per_sim = max(1e-4, self._sec_per_sim)
        estimated_sims = int(move_budget_s / sec_per_sim)
        return max(self.min_sims, min(self.max_sims, estimated_sims))

    def _pop_reused_root(
        self,
        game_id: str | None,
        state: GameState,
        last_opponent_action: Action | None,
    ) -> MCTSNode | None:
        if game_id is None:
            return None
        cached = self._cached_trees.pop(game_id, None)
        if cached is None or last_opponent_action is None:
            return None
        expected_ply, prev_chosen_child = cached
        if state.ply != expected_ply or not prev_chosen_child.is_expanded:
            return None
        candidate = prev_chosen_child.children.get(last_opponent_action)
        if candidate is None or candidate.player is not state.current_player:
            return None
        candidate.parent = None
        candidate.action = None
        return candidate

    def _cache_subtree(self, game_id: str | None, next_our_ply: int, child: MCTSNode | None) -> None:
        if game_id is None or child is None:
            return
        self._cached_trees[game_id] = (next_our_ply, child)
        self._cached_trees.move_to_end(game_id)
        while len(self._cached_trees) > _MAX_CACHED_TREES:
            self._cached_trees.popitem(last=False)

    def _select_final_action(
        self,
        root: MCTSNode,
        default_action: Action,
        allowed_actions: set[Action] | None,
        *,
        ply: int = 0,
    ) -> Action:
        """Select final action, with optional Q-guarded opening temperature sampling."""
        candidates = [
            (act, child)
            for act, child in root.children.items()
            if allowed_actions is None or act in allowed_actions
        ]
        if not candidates:
            return default_action

        # MCTS-Solver proven bounds: immediately take any proven win, and avoid proven losses.
        proven_wins = [(act, child) for act, child in candidates if child.proven_value == 1]
        if proven_wins:
            return max(proven_wins, key=lambda item: (item[1].visit_count, item[1].q_value))[0]
        non_losing = [(act, child) for act, child in candidates if child.proven_value != -1]
        if non_losing:
            candidates = non_losing

        # Prefer highest visit count; if a move has a clearly higher Q among top-visited moves
        # (e.g. proven win Q >= 0.99 vs shuffling), prefer the higher Q.
        max_visits = max(child.visit_count for _, child in candidates)
        best_act, best_child = max(
            candidates,
            key=lambda item: (
                1 if item[1].visit_count >= max(1, int(max_visits * 0.9)) and item[1].q_value >= 0.99 else 0,
                item[1].visit_count,
                item[1].q_value,
            ),
        )

        # Sample among strong opening moves when ply < opening_temp_plies to avoid repeating
        # identical deterministic lines against other bots, while guarding against blunders.
        if (
            self.opening_temperature > 1e-6
            and ply < self.opening_temp_plies
            and max_visits > 0
            and len(candidates) > 1
        ):
            min_visits = max(1, int(max_visits * 0.15))
            min_q = best_child.q_value - 0.10
            pool = [
                (act, child)
                for act, child in candidates
                if child.visit_count >= min_visits and child.q_value >= min_q
            ]
            if len(pool) > 1:
                inv_temp = 1.0 / self.opening_temperature
                # Normalize visits before exponentiation to avoid float overflow for small temps.
                weights = [(child.visit_count / max_visits) ** inv_temp for _, child in pool]
                if sum(weights) > 0.0:
                    return self._rng.choices([act for act, _ in pool], weights=weights, k=1)[0]

        return best_act

    def _select_critical_replies(
        self,
        opp_state: GameState,
        opp_legal: list[Action],
        opp_priors: dict[Action, float],
        my_color: Color,
    ) -> list[Action]:
        """Select opponent's top policy replies plus forcing Queen-climb / Pillbug-warp threats."""
        ordered_by_prior = sorted(opp_legal, key=lambda a: opp_priors.get(a, 0.0), reverse=True)
        selected: list[Action] = []
        seen: set[Action] = set()

        my_q = opp_state.queen_coords[my_color]
        # 1. Always include direct climbs onto our Queen (Beetle/Mosquito cover threats)
        #    and opponent Pillbug warps of our pieces.
        for act in ordered_by_prior:
            if len(selected) >= self.ab_reply_k + 2:
                break
            is_q_climb = my_q is not None and act.target == my_q
            is_pb_warp = False
            if act.source is not None:
                src_node = opp_state.graph.nodes.get(act.source)
                if src_node is not None and src_node.top_piece is not None:
                    is_pb_warp = src_node.top_piece.color is my_color
            if is_q_climb or is_pb_warp:
                selected.append(act)
                seen.add(act)

        # 2. Fill with top neural policy replies up to ab_reply_k + 2 total.
        limit = max(self.ab_reply_k, len(selected))
        limit = min(limit, self.ab_reply_k + 2)
        for act in ordered_by_prior:
            if len(selected) >= limit:
                break
            if act not in seen:
                selected.append(act)
                seen.add(act)
        return selected

    def _eval_batch(
        self,
        states: list[GameState],
        legal_actions_list: list[list[Action]],
    ) -> list[tuple[dict[Action, float], float]]:
        """Evaluate a batch of states, falling back cleanly if a custom/mock evaluator lacks ``evaluate_batch``."""
        if not states:
            return []
        if len(states) > 1 and hasattr(self.evaluator, "evaluate_batch"):
            return self.evaluator.evaluate_batch(states, legal_actions_list)
        return [self.evaluator.evaluate(s, acts) for s, acts in zip(states, legal_actions_list)]

    @staticmethod
    def _is_sharp_reply(
        prev_state: GameState,
        after_state: GameState,
        opp_act: Action,
        my_color: Color,
    ) -> bool:
        """Return True if ``opp_act`` is a forcing Queen-climb, Pillbug-warp, or leaves our Queen at 4/6+."""
        my_q = prev_state.queen_coords[my_color]
        if my_q is not None and opp_act.target == my_q:
            return True
        if opp_act.source is not None:
            src_node = prev_state.graph.nodes.get(opp_act.source)
            if src_node is not None and src_node.top_piece is not None and src_node.top_piece.color is my_color:
                return True
        my_q_after, _ = _queen_surround_counts(after_state)
        return my_q_after >= 4

    def _extend_sharp_node(
        self,
        s2: GameState,
        s2_legal: list[Action],
        s2_priors: dict[Action, float],
        me: Color,
        *,
        deadline: float,
    ) -> float:
        """Selective 3-to-4-ply tactical extension from a sharp opponent reply ``s2`` (our turn)."""
        # Pick our top 3 policy replies plus any Queen-escape move
        ordered = sorted(s2_legal, key=lambda a: s2_priors.get(a, 0.0), reverse=True)
        my_replies: list[Action] = []
        seen: set[Action] = set()
        my_q = s2.queen_coords[me]
        for a in ordered:
            if my_q is not None and a.source == my_q:
                my_replies.append(a)
                seen.add(a)
                break
        for a in ordered:
            if len(my_replies) >= 3:
                break
            if a not in seen:
                my_replies.append(a)
                seen.add(a)

        if not my_replies:
            return 0.0

        # Build ply-3 states (opponent to move at s3)
        s3_states: list[GameState] = []
        s3_legals: list[list[Action]] = []
        s3_indices: list[int] = []
        scores: list[float | None] = [None] * len(my_replies)

        for idx, my_act in enumerate(my_replies):
            s3 = s2.clone()
            s3.apply_action(my_act, validate=False)
            if s3.is_terminal:
                res3 = s3.result()
                scores[idx] = 1.0 if _is_win_for(res3, me) else (-1.0 if _is_win_for(res3, me.opponent) else 0.0)
                continue
            l3 = s3.legal_actions()
            if not l3:
                scores[idx] = 0.0
                continue
            if _find_immediate_win(s3, l3) is not None:
                scores[idx] = -1.0
                continue
            s3_states.append(s3)
            s3_legals.append(l3)
            s3_indices.append(idx)

        if s3_states and time.perf_counter() < deadline:
            evals3 = self._eval_batch(s3_states, s3_legals)
            # Check if we have time for 4-ply refutation check on our best ply-3 defenses
            ply4_candidates: list[tuple[int, GameState, list[Action], dict[Action, float], float]] = []
            for idx, s3, l3, (priors3, opp_val3) in zip(s3_indices, s3_states, s3_legals, evals3):
                my_val3 = -opp_val3  # s3 is opponent's turn
                scores[idx] = my_val3
                opp_q_s3, my_q_s3 = _queen_surround_counts(s3)
                if my_q_s3 >= 4 and my_val3 > -0.5:
                    ply4_candidates.append((idx, s3, l3, priors3, my_val3))

            # Optional ply-4 check on up to 2 sharp s3 nodes (top 2 opponent replies each, batched)
            if ply4_candidates and time.perf_counter() < deadline:
                ply4_candidates.sort(key=lambda item: item[4], reverse=True)
                s4_states: list[GameState] = []
                s4_legals: list[list[Action]] = []
                s4_owners: list[int] = []
                for idx, s3, l3, priors3, _ in ply4_candidates[:2]:
                    opp_top2 = self._select_critical_replies(s3, l3, priors3, me)[:2]
                    for o4 in opp_top2:
                        s4 = s3.clone()
                        s4.apply_action(o4, validate=False)
                        if s4.is_terminal:
                            res4 = s4.result()
                            v4 = 1.0 if _is_win_for(res4, me) else (-1.0 if _is_win_for(res4, me.opponent) else 0.0)
                            cur = scores[idx]
                            scores[idx] = v4 if cur is None else min(cur, v4)
                        else:
                            l4 = s4.legal_actions()
                            if _find_immediate_win(s4, l4) is not None:
                                continue
                            s4_states.append(s4)
                            s4_legals.append(l4)
                            s4_owners.append(idx)
                if s4_states and time.perf_counter() < deadline:
                    evals4 = self._eval_batch(s4_states, s4_legals)
                    min_by_owner: dict[int, float] = {}
                    for owner_idx, (_, v4) in zip(s4_owners, evals4):
                        prev = min_by_owner.get(owner_idx)
                        if prev is None or v4 < prev:
                            min_by_owner[owner_idx] = v4
                    for owner_idx, min_v4 in min_by_owner.items():
                        cur = scores[owner_idx]
                        scores[owner_idx] = min_v4 if cur is None else min(cur, min_v4)

        valid = [v for v in scores if v is not None]
        return max(valid) if valid else 0.0

    def _ab_verify_candidates(
        self,
        state: GameState,
        root: MCTSNode,
        mcts_action: Action,
        safe_set: set[Action] | None,
        *,
        time_cap_s: float,
        game_id: str | None = None,
    ) -> Action:
        """Run selective policy-pruned 2-ply (+3/4-ply sharp extension) Alpha-Beta over top-K MCTS moves."""
        ranked = sorted(
            (
                (act, child)
                for act, child in root.children.items()
                if (safe_set is None or act in safe_set) and child.proven_value != -1
            ),
            key=lambda item: (item[1].visit_count, item[1].q_value),
            reverse=True,
        )
        if len(ranked) < 2:
            return mcts_action

        mcts_child = root.children.get(mcts_action)
        if mcts_child is None or mcts_child.proven_value == 1:
            return mcts_action

        # Ensure MCTS's chosen move is evaluated first to establish alpha for pruning.
        top_cands: list[tuple[Action, MCTSNode]] = [(mcts_action, mcts_child)]
        for act, child in ranked:
            if act != mcts_action:
                top_cands.append((act, child))
            if len(top_cands) >= self.ab_top_k:
                break

        me = state.current_player
        mcts_q = float(mcts_child.q_value)
        deadline = time.perf_counter() + time_cap_s
        ab_scores: dict[Action, float] = {}
        refutations: dict[Action, Action | None] = {}
        alpha = -2.0

        for cand_act, _cand_child in top_cands:
            if time.perf_counter() >= deadline:
                break
            s1 = state.clone()
            s1.apply_action(cand_act, validate=False)
            if s1.is_terminal:
                res = s1.result()
                score = 1.0 if _is_win_for(res, me) else (-1.0 if _is_win_for(res, me.opponent) else 0.0)
                ab_scores[cand_act] = score
                refutations[cand_act] = None
                if score > alpha:
                    alpha = score
                continue

            opp_legal = s1.legal_actions()
            if not opp_legal:
                ab_scores[cand_act] = 0.0
                refutations[cand_act] = None
                continue

            # Immediate opponent Mate-in-1 check
            opp_win = _find_immediate_win(s1, opp_legal)
            if opp_win is not None:
                ab_scores[cand_act] = -1.0
                refutations[cand_act] = opp_win
                continue

            opp_priors, _ = self.evaluator.evaluate(s1, opp_legal)
            replies = self._select_critical_replies(s1, opp_legal, opp_priors, me)

            worst_for_us = 2.0
            worst_reply: Action | None = None
            pruned = False

            # Build ply-2 reply states and batch-evaluate all non-terminal leaves in one pass
            s2_eval_states: list[GameState] = []
            s2_eval_legals: list[list[Action]] = []
            s2_eval_acts: list[Action] = []

            for opp_act in replies:
                s2 = s1.clone()
                s2.apply_action(opp_act, validate=False)
                if s2.is_terminal:
                    res2 = s2.result()
                    my_val = 1.0 if _is_win_for(res2, me) else (-1.0 if _is_win_for(res2, me.opponent) else 0.0)
                    if my_val < worst_for_us:
                        worst_for_us = my_val
                        worst_reply = opp_act
                    if worst_for_us <= alpha:
                        break
                else:
                    s2_legal = s2.legal_actions()
                    if _find_immediate_win(s2, s2_legal) is not None:
                        my_val = 0.99
                        if my_val < worst_for_us:
                            worst_for_us = my_val
                            worst_reply = opp_act
                    else:
                        s2_eval_states.append(s2)
                        s2_eval_legals.append(s2_legal)
                        s2_eval_acts.append(opp_act)

            if worst_for_us > alpha and s2_eval_states:
                if time.perf_counter() >= deadline:
                    pruned = True
                else:
                    evals2 = self._eval_batch(s2_eval_states, s2_eval_legals)
                    for opp_act, s2, s2_legal, (s2_priors, my_val) in zip(
                        s2_eval_acts, s2_eval_states, s2_eval_legals, evals2
                    ):
                        # Selective 3-4 ply tactical extension on sharp forcing replies
                        if (
                            self.ab_extend_sharp
                            and time.perf_counter() < deadline
                            and (my_val <= alpha + 0.15 or my_val <= mcts_q - 0.15)
                            and self._is_sharp_reply(s1, s2, opp_act, me)
                        ):
                            my_val = self._extend_sharp_node(
                                s2, s2_legal, s2_priors, me, deadline=deadline
                            )
                        if my_val < worst_for_us:
                            worst_for_us = my_val
                            worst_reply = opp_act
                        if worst_for_us <= alpha:
                            break

            if not pruned or worst_for_us <= alpha:
                ab_scores[cand_act] = worst_for_us
                refutations[cand_act] = worst_reply
                if worst_for_us > alpha:
                    alpha = worst_for_us

        if mcts_action not in ab_scores or len(ab_scores) < 2:
            return mcts_action

        mcts_ab = ab_scores[mcts_action]
        mcts_q = float(mcts_child.q_value)
        # Strict refutation veto: only consider switching if 2-ply minimax actually refutes
        # MCTS's pick relative to its own MCTS Q (prevents shallow 2-ply optimism mirages
        # from overriding deeper MCTS search).
        if mcts_ab > mcts_q - 0.25:
            return mcts_action

        mcts_visits = max(1, mcts_child.visit_count)
        min_alt_visits = max(3, int(0.10 * mcts_visits))
        min_alt_q = mcts_q - 0.10

        best_alt: Action | None = None
        best_alt_ab = mcts_ab
        for act, child in top_cands[1:]:
            if act not in ab_scores:
                continue
            if child.visit_count < min_alt_visits and mcts_ab > -0.50:
                continue
            if child.q_value < min_alt_q and mcts_ab > -0.50:
                continue
            if ab_scores[act] > best_alt_ab:
                best_alt_ab = ab_scores[act]
                best_alt = act

        if best_alt is None or (best_alt_ab - mcts_ab) < 0.25:
            return mcts_action

        alt_child = root.children[best_alt]
        logger.info(
            "Tactical [%s]: AB-verify rejected %s (mctsQ=%+.3f, ab=%+.3f, reply=%s), "
            "switching to %s (mctsQ=%+.3f, ab=%+.3f)",
            game_id or "-",
            mcts_action,
            mcts_q,
            mcts_ab,
            refutations.get(mcts_action),
            best_alt,
            alt_child.q_value,
            best_alt_ab,
        )
        return best_alt

    def choose_move(
        self,
        state: GameState,
        *,
        time_left_s: float | None = None,
        increment_s: float | None = None,
        time_mode: str = "RealTime",
        game_id: str | None = None,
        last_opponent_action: Action | None = None,
        max_time_override_s: float | None = None,
    ) -> tuple[Action, MoveStats]:
        """Run deterministic MCTS with tactical Mate-in-1 guard, subtree reuse, and endgame clock boost."""
        start = time.perf_counter()
        legal_actions = state.legal_actions()

        # 1. Immediate Mate-in-1 shortcut: never miss a 1-ply win.
        immediate_win = _find_immediate_win(state, legal_actions)
        if immediate_win is not None:
            logger.info("Tactical [%s]: found Mate-in-1 (%s)", game_id or "-", immediate_win)
            if game_id:
                self._cached_trees.pop(game_id, None)
            elapsed_s = time.perf_counter() - start
            return immediate_win, MoveStats(
                action=immediate_win,
                simulations=1,
                elapsed_s=elapsed_s,
                q_value=1.0,
                top_moves=[(str(immediate_win), 1.0, 1, 1.0)],
                shortcut="mate_in_1",
            )

        my_q_nbs, opp_q_nbs = _queen_surround_counts(state)
        max_q_nbs = max(my_q_nbs, opp_q_nbs)

        # 2. Avoid-Mate-in-1 tactical filter when our Queen is threatened (>=4 neighbors).
        safe_set: set[Action] | None = None
        if my_q_nbs >= 4 and len(legal_actions) > 1:
            me = state.current_player
            safe_actions = [
                act for act in legal_actions if not _allows_opponent_mate_in_1(state, act, me)
            ]
            if 0 < len(safe_actions) < len(legal_actions):
                pruned = len(legal_actions) - len(safe_actions)
                logger.info(
                    "Tactical [%s]: pruned %d/%d moves allowing opponent Mate-in-1 (myQ=%d/6)",
                    game_id or "-",
                    pruned,
                    len(legal_actions),
                    my_q_nbs,
                )
                safe_set = set(safe_actions)
                if len(safe_actions) == 1:
                    only_safe = safe_actions[0]
                    logger.info(
                        "Tactical [%s]: only 1 move avoids opponent Mate-in-1 (%s)",
                        game_id or "-",
                        only_safe,
                    )
                    if game_id:
                        self._cached_trees.pop(game_id, None)
                    _, raw_val = self.evaluator.evaluate(state, [only_safe])
                    q_est = float(raw_val)
                    elapsed_s = time.perf_counter() - start
                    return only_safe, MoveStats(
                        action=only_safe,
                        simulations=1,
                        elapsed_s=elapsed_s,
                        q_value=q_est,
                        top_moves=[(str(only_safe), 1.0, 1, q_est)],
                        shortcut="only_safe_mate1",
                    )

        # 2b. Forced Mate-in-2 offensive shortcut when opponent's Queen has >=4 neighbors.
        if opp_q_nbs >= 4:
            mate2_pool = [a for a in legal_actions if safe_set is None or a in safe_set]
            forced_mate2 = _find_forced_mate_in_2(state, mate2_pool, time_cap_s=0.25)
            if forced_mate2 is not None:
                logger.info(
                    "Tactical [%s]: found forced Mate-in-2 (%s, oppQ=%d/6)",
                    game_id or "-",
                    forced_mate2,
                    opp_q_nbs,
                )
                if game_id:
                    self._cached_trees.pop(game_id, None)
                elapsed_s = time.perf_counter() - start
                return forced_mate2, MoveStats(
                    action=forced_mate2,
                    simulations=1,
                    elapsed_s=elapsed_s,
                    q_value=1.0,
                    top_moves=[(str(forced_mate2), 1.0, 1, 1.0)],
                    shortcut="mate_in_2",
                )

        # 3. Subtree reuse from our previous turn in this game (if opponent played an expected move).
        root = self._pop_reused_root(game_id, state, last_opponent_action)

        # 4. Compute phase + endgame-aware wall-clock budget and run MCTS.
        time_budget_s = self.compute_time_budget_s(
            time_left_s=time_left_s,
            increment_s=increment_s,
            time_mode=time_mode,
            ply=state.ply,
            max_queen_surround=max_q_nbs,
            max_time_override_s=max_time_override_s,
        )

        # If safe_set filtered out blunders, zero their priors on root (keeping all legal_actions
        # keys intact so MCTS.search preserves our root) and re-normalize safe priors.
        if safe_set is not None:
            if root is None or not root.is_expanded or set(root.children.keys()) != set(legal_actions):
                priors, _ = self.evaluator.evaluate(state, legal_actions)
                root = MCTSNode(player=state.current_player)
                root.expand(priors)
            safe_total = sum(root.children[a].raw_prior for a in safe_set)
            for act, child in root.children.items():
                if act in safe_set:
                    new_p = (child.raw_prior / safe_total) if safe_total > 0.0 else (1.0 / len(safe_set))
                    child.prior = new_p
                    child.raw_prior = new_p
                else:
                    child.prior = 0.0
                    child.raw_prior = 0.0

        if time_budget_s is None:
            target_sims = max(self.sims, (root.visit_count if root is not None else 0) + 1)
            action, policy_pi, root = self.mcts.search(
                state,
                root=root,
                num_simulations=target_sims,
                temperature=0.0,
                add_dirichlet_noise=False,
            )
        else:
            deadline = start + time_budget_s
            start_visits = root.visit_count if root is not None else 0
            chunk_sims = max(_CHUNK_SIMS, self.eval_batch_size * 4)
            target = max(self.min_sims, start_visits + chunk_sims)
            while True:
                action, policy_pi, root = self.mcts.search(
                    state,
                    root=root,
                    num_simulations=min(target, self.max_sims),
                    temperature=0.0,
                    add_dirichlet_noise=False,
                )
                now = time.perf_counter()
                elapsed = now - start
                if len(root.children) <= 1 or root.visit_count >= self.max_sims or now >= deadline:
                    break

                # Early stop if a single move has an insurmountable lead after >=50% budget spent.
                if elapsed >= time_budget_s * 0.5 and len(root.children) >= 2:
                    counts = sorted(
                        (child.visit_count for child in root.children.values()),
                        reverse=True,
                    )
                    new_visits = max(1, root.visit_count - start_visits)
                    sec_per_sim = elapsed / new_visits
                    rem_sims = int(max(0.0, deadline - now) / max(1e-4, sec_per_sim))
                    if counts[0] >= 0.85 * root.visit_count and (counts[0] - counts[1]) > rem_sims:
                        break

                target = root.visit_count + chunk_sims

        action = self._select_final_action(root, action, safe_set, ply=state.ply)

        # 4b. Selective policy-pruned 2-ply Alpha-Beta verification on top-K MCTS moves (mid/endgame).
        if (
            self.use_ab_verify
            and state.ply >= max(4, self.opening_temp_plies)
            and len(root.children) > 1
            and (time_left_s is None or time_left_s >= 15.0)
            and (max_time_override_s is None or max_time_override_s >= 2.0)
        ):
            ab_cap = min(self.ab_time_cap_s, 0.55) if (time_left_s is not None and time_left_s < 40.0) else self.ab_time_cap_s
            if max_time_override_s is not None:
                ab_cap = min(ab_cap, max(0.15, max_time_override_s * 0.25))
            action = self._ab_verify_candidates(
                state,
                root,
                action,
                safe_set,
                time_cap_s=ab_cap,
                game_id=game_id,
            )

        # 5. Post-MCTS Avoid-Mate-in-2 verification when our Queen is threatened (>=4 neighbors).
        if (
            my_q_nbs >= 4
            and len(root.children) > 1
            and (time_left_s is None or time_left_s >= 2.5)
        ):
            me = state.current_player
            ranked_candidates = sorted(
                (
                    (act, child)
                    for act, child in root.children.items()
                    if safe_set is None or act in safe_set
                ),
                key=lambda item: (item[1].visit_count, item[1].q_value, item[1].raw_prior),
                reverse=True,
            )
            rank_by_action = {act: idx for idx, (act, _) in enumerate(ranked_candidates, 1)}
            mate2_cap = 0.45 if (time_left_s is not None and time_left_s < 20.0) else 0.90
            if max_time_override_s is not None:
                mate2_cap = min(mate2_cap, max(0.15, max_time_override_s * 0.25))
            mate2_deadline = time.perf_counter() + mate2_cap

            # Check our currently selected action first; if verified safe, skip defensive expansion.
            first_status, first_ref = _check_opponent_mate_in_2(
                state, action, me, deadline=mate2_deadline
            )
            if first_status == "proven_loss":
                rejected: list[tuple[Action, Action | None]] = [(action, first_ref)]
                seen: set[Action] = {action}
                candidate_queue: list[tuple[Action, str]] = []

                # 1. Immediate Queen escapes / neighbor-vacating / Pillbug / killer-counter moves
                eligible_legal = [a for a in legal_actions if safe_set is None or a in safe_set]
                tier0_escapes, other_defenses = _tactical_defensive_actions(
                    state, eligible_legal, me, killer_reply=first_ref
                )
                for act in tier0_escapes:
                    if act not in seen:
                        candidate_queue.append((act, "tactical_escape"))
                        seen.add(act)

                # 2. Remaining top-10 MCTS candidates
                top10_added = 0
                for act, _ in ranked_candidates:
                    if act not in seen:
                        candidate_queue.append((act, "mcts_top10"))
                        seen.add(act)
                        top10_added += 1
                    if top10_added >= 9:
                        break

                # 3. Other tactical defensive moves (Pillbug/Mosquito warps, pins, counter-threats)
                for act in other_defenses:
                    if act not in seen:
                        candidate_queue.append((act, "tactical_defense"))
                        seen.add(act)

                # 4. Any remaining ranked moves as fallback
                for act, _ in ranked_candidates:
                    if act not in seen:
                        candidate_queue.append((act, "mcts_rest"))
                        seen.add(act)

                safe_pick: Action | None = None
                safe_source = ""
                timeout_fallback: Action | None = None
                checked = 1
                timed_out = 0
                active_killer = first_ref

                for cand, source in candidate_queue:
                    if time.perf_counter() >= mate2_deadline:
                        break
                    checked += 1
                    status, refutation = _check_opponent_mate_in_2(
                        state, cand, me, deadline=mate2_deadline, killer_reply=active_killer
                    )
                    if status == "verified_safe":
                        safe_pick = cand
                        safe_source = source
                        break
                    if status == "timeout":
                        timed_out += 1
                        if timeout_fallback is None:
                            timeout_fallback = cand
                    else:
                        rejected.append((cand, refutation))
                        if refutation is not None:
                            active_killer = refutation

                if safe_pick is not None and safe_pick != action:
                    logger.info(
                        "Tactical [%s]: rejected %s (allows opponent Mate-in-2 via %s), "
                        "switching to %s (source=%s, mcts_rank=%s, checked=%d/%d, timeouts=%d)",
                        game_id or "-",
                        rejected[0][0],
                        rejected[0][1],
                        safe_pick,
                        safe_source,
                        rank_by_action.get(safe_pick, "?"),
                        checked,
                        len(candidate_queue) + 1,
                        timed_out,
                    )
                    action = safe_pick
                elif timeout_fallback is not None and timeout_fallback != action:
                    logger.info(
                        "Tactical [%s]: rejected %s (allows opponent Mate-in-2 via %s), "
                        "switching to unverified fallback %s (checked=%d, timeouts=%d)",
                        game_id or "-",
                        rejected[0][0],
                        rejected[0][1],
                        timeout_fallback,
                        checked,
                        timed_out,
                    )
                    action = timeout_fallback
                else:
                    logger.info(
                        "Tactical [%s]: all %d checked candidates allow opponent Mate-in-2 "
                        "(timeouts=%d, keeping %s)",
                        game_id or "-",
                        len(rejected),
                        timed_out,
                        action,
                    )

        # 6. Avoid accidental 3-fold repetition draw when we believe we are winning.
        chosen_node = root.children.get(action)
        chosen_q = float(chosen_node.q_value) if chosen_node is not None else 0.0
        if chosen_q > 0.10 and _causes_repetition_draw(state, action) and len(root.children) > 1:
            me = state.current_player
            ranked_alt = sorted(
                (
                    (act, child)
                    for act, child in root.children.items()
                    if act != action and (safe_set is None or act in safe_set)
                ),
                key=lambda item: (item[1].visit_count, item[1].q_value),
                reverse=True,
            )
            rep_deadline = time.perf_counter() + 0.20
            for alt_act, alt_child in ranked_alt[:10]:
                if alt_child.q_value <= 0.0:
                    continue
                if _causes_repetition_draw(state, alt_act):
                    continue
                if my_q_nbs >= 4 and _allows_opponent_mate_in_2(
                    state, alt_act, me, deadline=rep_deadline
                ) is not None:
                    continue
                logger.info(
                    "Tactical [%s]: avoided 3-fold repetition draw on winning move %s (Q=%+.3f), "
                    "switching to %s (Q=%+.3f)",
                    game_id or "-",
                    action,
                    chosen_q,
                    alt_act,
                    alt_child.q_value,
                )
                action = alt_act
                break

        elapsed_s = time.perf_counter() - start

        # Cache chosen child subtree for next turn in this game.
        self._cache_subtree(game_id, state.ply + 2, root.children.get(action))

        actual_sims = root.visit_count
        if actual_sims > 1 and elapsed_s > 0.0:
            observed = elapsed_s / actual_sims
            self._sec_per_sim = (1.0 - _EMA_ALPHA) * self._sec_per_sim + _EMA_ALPHA * observed

        chosen_child = root.children.get(action)
        q_value = float(chosen_child.q_value) if chosen_child is not None else 0.0

        ranked = sorted(
            root.children.items(),
            key=lambda item: (item[1].visit_count, policy_pi.get(item[0], 0.0)),
            reverse=True,
        )
        top_moves: list[tuple[str, float, int, float]] = [
            (
                str(act),
                float(policy_pi.get(act, 0.0)),
                int(child.visit_count),
                float(child.q_value),
            )
            for act, child in ranked[:5]
        ]

        stats = MoveStats(
            action=action,
            simulations=actual_sims,
            elapsed_s=elapsed_s,
            q_value=q_value,
            top_moves=top_moves,
        )
        return action, stats
