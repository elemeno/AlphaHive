"""Pluggable leaf evaluators for MCTS (Heuristic, Rollout, and future GNN)."""

from __future__ import annotations

import math
import random
from typing import Protocol

from alphahive.core.state import GameState
from alphahive.core.types import Action, Color, GameResult
from alphahive.engine.agents import evaluate_heuristic


class Evaluator(Protocol):
    """Evaluates a non-terminal GameState for MCTS expansion.

    Returns ``(priors, value)`` where:
    - ``priors`` maps each action in ``legal_actions`` to a prior probability (summing to 1.0).
    - ``value`` is a scalar in ``[-1.0, 1.0]`` from ``state.current_player``'s perspective.
    """

    def evaluate(
        self, state: GameState, legal_actions: list[Action]
    ) -> tuple[dict[Action, float], float]:
        ...


def terminal_value(state: GameState) -> float:
    """Return exact terminal value in ``{-1.0, 0.0, +1.0}`` from ``state.current_player``'s view."""
    res = state.result()
    if res is GameResult.DRAW:
        return 0.0
    if res is GameResult.WHITE_WINS:
        return 1.0 if state.current_player is Color.WHITE else -1.0
    if res is GameResult.BLACK_WINS:
        return 1.0 if state.current_player is Color.BLACK else -1.0
    raise ValueError("terminal_value called on non-terminal state")


class HeuristicEvaluator:
    """Fast heuristic leaf evaluator with optional 1-ply softmax priors."""

    def __init__(self, *, use_heuristic_priors: bool = True, prior_temperature: float = 0.25) -> None:
        self._use_heuristic_priors = use_heuristic_priors
        self._prior_temperature = prior_temperature

    def evaluate(
        self, state: GameState, legal_actions: list[Action]
    ) -> tuple[dict[Action, float], float]:
        n = len(legal_actions)
        player = state.current_player
        value = evaluate_heuristic(state, player)

        if n == 0:
            return {}, value

        if not self._use_heuristic_priors or n == 1:
            prior = 1.0 / n
            return {a: prior for a in legal_actions}, value

        scores: list[float] = []
        for action in legal_actions:
            child = state.clone()
            child.apply_action(action, validate=False)
            scores.append(evaluate_heuristic(child, player))

        max_s = max(scores)
        inv_t = 1.0 / self._prior_temperature
        exps = [math.exp((s - max_s) * inv_t) for s in scores]
        total = sum(exps)
        priors = {a: e / total for a, e in zip(legal_actions, exps)}
        return priors, value


class UniformRolloutEvaluator:
    """Classic pure-MCTS random rollout evaluator (falls back to heuristic at cutoff)."""

    def __init__(self, max_rollout_plies: int = 30, seed: int | None = None) -> None:
        self._max_rollout_plies = max_rollout_plies
        self._rng = random.Random(seed)

    def evaluate(
        self, state: GameState, legal_actions: list[Action]
    ) -> tuple[dict[Action, float], float]:
        n = len(legal_actions)
        prior = 1.0 / n if n > 0 else 0.0
        priors = {a: prior for a in legal_actions}

        perspective = state.current_player
        sim = state.clone()
        for _ in range(self._max_rollout_plies):
            if sim.is_terminal:
                break
            acts = sim.legal_actions()
            sim.apply_action(self._rng.choice(acts), validate=False)

        value = evaluate_heuristic(sim, perspective)
        return priors, value
