"""Arena evaluation pit for gating new AlphaZero model checkpoints."""

from __future__ import annotations

import copy
from dataclasses import dataclass

from alphahive.core.types import GameConfig
from alphahive.nn.model import HiveGNN
from alphahive.training.parallel import AgentSpec, SelfPlayPool


@dataclass(frozen=True, slots=True)
class ArenaConfig:
    """Configuration for head-to-head checkpoint arena evaluation."""

    num_games: int = 8
    num_simulations: int = 30
    c_puct: float = 1.5
    max_plies: int = 120
    win_threshold: float = 0.55
    device: str = "cpu"
    expansions: str = ""
    tournament_rule_no_first_turn_queen: bool = False
    num_workers: int = 1
    paired_openings: bool = True
    opening_plies: int = 4


@dataclass(slots=True)
class ArenaResult:
    """Outcome of a head-to-head arena match between challenger and champion."""

    challenger_wins: int
    champion_wins: int
    draws: int
    total_games: int
    score_rate: float
    promoted: bool
    elapsed_seconds: float


def evaluate_models(
    challenger: HiveGNN,
    champion: HiveGNN,
    config: ArenaConfig | None = None,
    seed: int = 42,
    *,
    pool: SelfPlayPool | None = None,
) -> ArenaResult:
    """Pit ``challenger`` against ``champion`` with balanced colors and greedy MCTS."""
    cfg = config or ArenaConfig()
    game_cfg = GameConfig.from_expansions(
        cfg.expansions,
        tournament_rule_no_first_turn_queen=cfg.tournament_rule_no_first_turn_queen,
        max_plies=cfg.max_plies,
    )
    spec_chal = AgentSpec.from_model(
        challenger, sims=cfg.num_simulations, c_puct=cfg.c_puct, device=cfg.device
    )
    spec_champ = AgentSpec.from_model(
        champion, sims=cfg.num_simulations, c_puct=cfg.c_puct, device=cfg.device
    )

    if pool is not None:
        stats = pool.run_match_parallel(
            spec_chal,
            spec_champ,
            cfg.num_games,
            game_cfg,
            swap_colors=True,
            base_seed=seed,
            paired_openings=cfg.paired_openings,
            opening_plies=cfg.opening_plies,
        )
    else:
        with SelfPlayPool(num_workers=cfg.num_workers) as temp_pool:
            stats = temp_pool.run_match_parallel(
                spec_chal,
                spec_champ,
                cfg.num_games,
                game_cfg,
                swap_colors=True,
                base_seed=seed,
                paired_openings=cfg.paired_openings,
                opening_plies=cfg.opening_plies,
            )

    score_rate = (
        (stats.agent_a_wins + 0.5 * stats.draws) / stats.total_games
        if stats.total_games > 0
        else 0.0
    )
    promoted = score_rate >= cfg.win_threshold

    return ArenaResult(
        challenger_wins=stats.agent_a_wins,
        champion_wins=stats.agent_b_wins,
        draws=stats.draws,
        total_games=stats.total_games,
        score_rate=score_rate,
        promoted=promoted,
        elapsed_seconds=stats.elapsed_seconds,
    )
