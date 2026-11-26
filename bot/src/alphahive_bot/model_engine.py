"""Standalone model loader and MCTS move engine for the hivegame.com bot.

Intentionally imports only from ``alphahive.core.*``, ``alphahive.mcts.*``,
``alphahive.nn.*``, ``torch``, and the Python standard library.
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch

from alphahive.core.state import GameState
from alphahive.core.types import Action, Color, GameResult, PieceType
from alphahive.mcts.search import MCTS, MCTSConfig, MCTSNode
from alphahive.nn.evaluator import NeuralEvaluator, get_best_device
from alphahive.nn.model import GNNConfig, HiveGNN

logger = logging.getLogger(__name__)

_DEFAULT_SEC_PER_SIM = 0.015
_EMA_ALPHA = 0.25
_CHUNK_SIMS = 25
_SAFETY_RESERVE_S = 5.0
_DEFAULT_MAX_MOVE_TIME_S = 20.0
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


def _allows_opponent_mate_in_2(
    state: GameState,
    action: Action,
    me: Color,
    *,
    deadline: float,
) -> Action | None:
    """Return an opponent forcing reply ``opp_1`` that forces Mate-in-2 against ``me``, or ``None``."""
    s1 = state.clone()
    s1.apply_action(action, validate=False)
    if s1.is_terminal:
        return action if _is_win_for(s1.result(), me.opponent) else None

    # Opponent is to move in s1; check our Queen's surround count.
    opp_q_nbs, my_q_nbs = _queen_surround_counts(s1)
    del opp_q_nbs
    if my_q_nbs < 4:
        return None

    opp_forcing = _forcing_attack_actions(s1, s1.legal_actions(), me)
    for opp_1 in opp_forcing:
        if time.perf_counter() >= deadline:
            return None
        s2 = s1.clone()
        s2.apply_action(opp_1, validate=False)
        if s2.is_terminal:
            if _is_win_for(s2.result(), me.opponent):
                return opp_1
            continue

        # Our turn in s2: if we have an immediate win or ANY reply that avoids opponent Mate-in-1,
        # then opp_1 does NOT force Mate-in-2.
        s2_legal = s2.legal_actions()
        if _find_immediate_win(s2, s2_legal) is not None:
            continue

        has_defense = False
        for reply in s2_legal:
            if time.perf_counter() >= deadline:
                return None
            if not _allows_opponent_mate_in_1(s2, reply, me):
                has_defense = True
                break
        if not has_defense:
            return opp_1

    return None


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

    cfg_dict = dict(payload["gnn_config"])
    # Legacy pre-Pillbug checkpoints omitted node_feat_dim (originally 21 features).
    if "node_feat_dim" not in cfg_dict:
        cfg_dict["node_feat_dim"] = 21

    cfg = GNNConfig(**cfg_dict)
    model = HiveGNN(cfg).to(dev)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    metadata: dict[str, Any] = {
        k: v
        for k, v in payload.items()
        if k not in ("model_state_dict", "optimizer_state_dict")
    }
    return model, metadata, dev


@dataclass(frozen=True)
class MoveStats:
    """Search diagnostics returned alongside a selected move."""

    action: Action
    simulations: int
    elapsed_s: float
    q_value: float
    top_moves: list[tuple[str, float, int, float]]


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
        max_sims: int = 4000,
        max_move_time_s: float = _DEFAULT_MAX_MOVE_TIME_S,
        c_puct: float = 1.5,
        use_clock_management: bool = True,
        checkpoint_metadata: dict[str, Any] | None = None,
    ) -> None:
        self.device: torch.device = resolve_device(device)
        self.model: HiveGNN = model.to(self.device)
        self.model.eval()
        self.sims: int = max(1, int(sims))
        self.min_sims: int = max(1, int(min_sims))
        self.max_sims: int = max(self.min_sims, int(max_sims))
        self.max_move_time_s: float = max(0.5, float(max_move_time_s))
        self.c_puct: float = float(c_puct)
        self.use_clock_management: bool = bool(use_clock_management)
        self.checkpoint_metadata: dict[str, Any] = dict(checkpoint_metadata or {})

        self.evaluator = NeuralEvaluator(self.model, device=self.device)
        self.mcts = MCTS(
            evaluator=self.evaluator,
            config=MCTSConfig(
                num_simulations=self.sims,
                c_puct=self.c_puct,
                dirichlet_epsilon=0.0,
                temperature=0.0,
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
    ) -> Action:
        """Select final action, restricting to ``allowed_actions`` if set and breaking ties by Q-value."""
        candidates = [
            (act, child)
            for act, child in root.children.items()
            if allowed_actions is None or act in allowed_actions
        ]
        if not candidates:
            return default_action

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
        del best_child
        return best_act

    def choose_move(
        self,
        state: GameState,
        *,
        time_left_s: float | None = None,
        increment_s: float | None = None,
        time_mode: str = "RealTime",
        game_id: str | None = None,
        last_opponent_action: Action | None = None,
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
                    elapsed_s = time.perf_counter() - start
                    return only_safe, MoveStats(
                        action=only_safe,
                        simulations=1,
                        elapsed_s=elapsed_s,
                        q_value=0.0,
                        top_moves=[(str(only_safe), 1.0, 1, 0.0)],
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
            target = max(self.min_sims, start_visits + _CHUNK_SIMS)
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

                target = root.visit_count + _CHUNK_SIMS

        action = self._select_final_action(root, action, safe_set)

        # 5. Post-MCTS Avoid-Mate-in-2 verification when our Queen is threatened (>=4 neighbors).
        if my_q_nbs >= 4 and len(root.children) > 1:
            me = state.current_player
            ranked_candidates = sorted(
                (
                    (act, child)
                    for act, child in root.children.items()
                    if safe_set is None or act in safe_set
                ),
                key=lambda item: (item[1].visit_count, item[1].q_value),
                reverse=True,
            )
            # Ensure our currently selected action is checked first.
            ordered_acts = [action] + [act for act, _ in ranked_candidates if act != action]
            mate2_deadline = time.perf_counter() + 0.35
            rejected: list[tuple[Action, Action]] = []
            safe_pick: Action | None = None
            for cand in ordered_acts[:10]:
                if time.perf_counter() >= mate2_deadline:
                    break
                refutation = _allows_opponent_mate_in_2(state, cand, me, deadline=mate2_deadline)
                if refutation is None:
                    safe_pick = cand
                    break
                rejected.append((cand, refutation))

            if rejected:
                if safe_pick is not None and safe_pick != action:
                    logger.info(
                        "Tactical [%s]: rejected %s (allows opponent Mate-in-2 via %s), switching to %s",
                        game_id or "-",
                        rejected[0][0],
                        rejected[0][1],
                        safe_pick,
                    )
                    action = safe_pick
                elif safe_pick is None:
                    logger.info(
                        "Tactical [%s]: all top %d candidates allow opponent Mate-in-2 (keeping %s)",
                        game_id or "-",
                        len(rejected),
                        action,
                    )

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
