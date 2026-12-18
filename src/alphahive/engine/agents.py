"""Baseline agents and fast board evaluation heuristics for Hive."""

from __future__ import annotations

import math
import random
from typing import Protocol

from alphahive.core.state import GameState
from alphahive.core.topology import compute_articulation_points
from alphahive.core.types import Action, Color, GameResult


class Agent(Protocol):
    """Minimal interface implemented by all Hive players (Random, Heuristic, MCTS, AlphaZero)."""

    def select_action(self, state: GameState) -> Action:
        ...


def _queen_surrounded_count(state: GameState, color: Color) -> int:
    q_coord = state.queen_coords[color]
    if q_coord is None:
        return 0
    node = state.graph.nodes[q_coord]
    return sum(1 for nb in node.neighbors if nb is not None and nb.is_occupied)


def evaluate_heuristic(state: GameState, perspective: Color) -> float:
    """Fast hand-crafted board evaluation in ``[-1.0, 1.0]`` from ``perspective``'s viewpoint.

    Features:
    - Terminal win/loss/draw: ``+1.0 / -1.0 / 0.0``
    - Non-linear Queen pressure (surrounding opponent Queen vs protecting own Queen)
    - Beetle sitting on opponent Queen bonus
    - Active unpinned pieces on board (mobility/development)
    """
    res = state.result()
    if res is GameResult.DRAW:
        return 0.0
    if res is GameResult.WHITE_WINS:
        return 1.0 if perspective is Color.WHITE else -1.0
    if res is GameResult.BLACK_WINS:
        return 1.0 if perspective is Color.BLACK else -1.0

    opp = perspective.opponent
    my_q_surr = _queen_surrounded_count(state, perspective)
    opp_q_surr = _queen_surrounded_count(state, opp)

    # Quadratic pressure: going from 4->5 surrounded neighbors is much more critical than 0->1.
    score = (opp_q_surr * opp_q_surr - my_q_surr * my_q_surr) * 0.12

    # Bonus for having a Beetle on top of the opponent's Queen (blocks Queen & enables drop-ins)
    opp_q_coord = state.queen_coords[opp]
    if opp_q_coord is not None and state.graph.nodes[opp_q_coord].top_color is perspective:
        score += 0.35
    my_q_coord = state.queen_coords[perspective]
    if my_q_coord is not None and state.graph.nodes[my_q_coord].top_color is opp:
        score -= 0.35

    # Unpinned piece advantage on the board
    compute_articulation_points(state.graph)
    my_free = 0
    opp_free = 0
    for coord in state.graph.occupied_coords:
        node = state.graph.nodes[coord]
        is_free = (node.height > 1) or (not node.is_pinned)
        if not is_free:
            continue
        if node.top_color is perspective:
            my_free += 1
        elif node.top_color is opp:
            opp_free += 1

    score += (my_free - opp_free) * 0.05
    return math.tanh(score)


class RandomAgent:
    """Uniformly random legal move selector."""

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)

    def reseed(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def select_action(self, state: GameState) -> Action:
        actions = state.legal_actions()
        if not actions:
            raise ValueError("Cannot select action on a terminal GameState")
        return self._rng.choice(actions)


class HeuristicAgent:
    """1-ply greedy agent using ``evaluate_heuristic`` with optional epsilon exploration."""

    def __init__(self, seed: int | None = None, epsilon: float = 0.0) -> None:
        self._rng = random.Random(seed)
        self._epsilon = epsilon

    def reseed(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def select_action(self, state: GameState) -> Action:
        actions = state.legal_actions()
        if not actions:
            raise ValueError("Cannot select action on a terminal GameState")
        if len(actions) == 1:
            return actions[0]
        if self._epsilon > 0.0 and self._rng.random() < self._epsilon:
            return self._rng.choice(actions)

        player = state.current_player
        best_score = -2.0
        best_actions: list[Action] = []

        for action in actions:
            child = state.clone()
            child.apply_action(action, validate=False)
            val = evaluate_heuristic(child, player)
            if val > best_score + 1e-9:
                best_score = val
                best_actions = [action]
            elif abs(val - best_score) <= 1e-9:
                best_actions.append(action)

        return self._rng.choice(best_actions)
