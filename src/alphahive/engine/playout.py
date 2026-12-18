"""Playout loop and match runner for benchmarking and evaluation."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace

from alphahive.core.state import GameState
from alphahive.core.types import Action, Color, GameConfig, GameResult
from alphahive.engine.agents import Agent


@dataclass(slots=True)
class GameRecord:
    """Outcome and transcript of a single completed Hive game."""

    result: GameResult
    plies: int
    actions: list[Action]
    final_state: GameState


@dataclass(slots=True)
class MatchStats:
    """Aggregated statistics across a series of Hive games."""

    agent_a_wins: int = 0
    agent_b_wins: int = 0
    draws: int = 0
    total_games: int = 0
    total_plies: int = 0
    elapsed_seconds: float = 0.0
    pair_scores: list[float] = field(default_factory=list)

    @property
    def score_rate(self) -> float:
        return (self.agent_a_wins + 0.5 * self.draws) / self.total_games if self.total_games else 0.0

    @property
    def paired_se(self) -> float | None:
        """Standard error of mean score across paired color-swapped openings."""
        n = len(self.pair_scores)
        if n < 2:
            return None
        mean = sum(self.pair_scores) / n
        var = sum((x - mean) ** 2 for x in self.pair_scores) / (n - 1)
        return math.sqrt(var / n)

    @property
    def avg_plies(self) -> float:
        return self.total_plies / self.total_games if self.total_games else 0.0

    @property
    def games_per_second(self) -> float:
        return self.total_games / self.elapsed_seconds if self.elapsed_seconds > 0 else 0.0

    @property
    def plies_per_second(self) -> float:
        return self.total_plies / self.elapsed_seconds if self.elapsed_seconds > 0 else 0.0


def play_game(
    white: Agent,
    black: Agent,
    *,
    config: GameConfig | None = None,
    max_plies: int = 200,
    validate_each_ply: bool = False,
    initial_state: GameState | None = None,
) -> GameRecord:
    """Play a complete game between ``white`` and ``black`` agents."""
    if initial_state is not None:
        state = initial_state.clone()
    else:
        base_cfg = config or GameConfig()
        effective_cfg = (
            base_cfg if base_cfg.max_plies is not None else replace(base_cfg, max_plies=max_plies)
        )
        state = GameState(effective_cfg)
    actions_taken: list[Action] = []

    while not state.is_terminal:
        agent = white if state.current_player is Color.WHITE else black
        action = agent.select_action(state)
        state.apply_action(action, validate=validate_each_ply)
        actions_taken.append(action)
        if validate_each_ply:
            state.validate_state()

    return GameRecord(
        result=state.result(),
        plies=state.ply,
        actions=actions_taken,
        final_state=state,
    )


def run_match(
    agent_a: Agent,
    agent_b: Agent,
    num_games: int,
    *,
    config: GameConfig | None = None,
    max_plies: int = 200,
    swap_colors: bool = True,
) -> MatchStats:
    """Run ``num_games`` between ``agent_a`` and ``agent_b`` and collect throughput stats."""
    stats = MatchStats()
    t0 = time.perf_counter()

    for idx in range(num_games):
        a_is_white = (idx % 2 == 0) if swap_colors else True
        if a_is_white:
            record = play_game(agent_a, agent_b, config=config, max_plies=max_plies)
            if record.result is GameResult.WHITE_WINS:
                stats.agent_a_wins += 1
            elif record.result is GameResult.BLACK_WINS:
                stats.agent_b_wins += 1
            else:
                stats.draws += 1
        else:
            record = play_game(agent_b, agent_a, config=config, max_plies=max_plies)
            if record.result is GameResult.BLACK_WINS:
                stats.agent_a_wins += 1
            elif record.result is GameResult.WHITE_WINS:
                stats.agent_b_wins += 1
            else:
                stats.draws += 1

        stats.total_games += 1
        stats.total_plies += record.plies

    stats.elapsed_seconds = time.perf_counter() - t0
    return stats
