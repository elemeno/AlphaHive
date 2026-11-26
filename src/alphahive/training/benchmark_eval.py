"""Fixed baseline & milestone checkpoint strength benchmarks + JSONL telemetry logging."""

from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from alphahive.core.types import GameConfig
from alphahive.nn.model import HiveGNN
from alphahive.training.parallel import AgentSpec, SelfPlayPool


@dataclass(slots=True)
class BenchmarkResult:
    """Strength benchmark results against baselines and optional milestone champion."""

    vs_random_wins: int
    vs_random_losses: int
    vs_random_draws: int
    vs_random_score: float
    vs_heuristic_wins: int
    vs_heuristic_losses: int
    vs_heuristic_draws: int
    vs_heuristic_score: float
    elapsed_seconds: float
    vs_mcts_heuristic_wins: int = 0
    vs_mcts_heuristic_losses: int = 0
    vs_mcts_heuristic_draws: int = 0
    vs_mcts_heuristic_score: float | None = None
    vs_milestone_wins: int = 0
    vs_milestone_losses: int = 0
    vs_milestone_draws: int = 0
    vs_milestone_score: float | None = None
    milestone_label: str | None = None


def evaluate_against_baselines(
    model: HiveGNN,
    *,
    games_vs_random: int = 6,
    games_vs_heuristic: int = 6,
    games_vs_mcts_heuristic: int = 0,
    mcts_heuristic_sims: int = 40,
    milestone_model: HiveGNN | None = None,
    milestone_label: str | None = None,
    games_vs_milestone: int = 0,
    mcts_sims: int = 20,
    max_plies: int = 120,
    expansions: str = "",
    device: str = "cpu",
    seed: int = 1000,
    num_workers: int = 1,
    pool: SelfPlayPool | None = None,
) -> BenchmarkResult:
    """Evaluate ``model`` (+ greedy MCTS) against Random, 1-ply Heuristic, MCTS-Heuristic, & Milestone."""
    t0 = time.perf_counter()
    game_cfg = GameConfig.from_expansions(expansions, max_plies=max_plies)
    az_spec = AgentSpec.from_model(model, sims=mcts_sims, c_puct=1.5, device=device)

    def _run_all(active_pool: SelfPlayPool) -> BenchmarkResult:
        if games_vs_random > 0:
            rand_stats = active_pool.run_match_parallel(
                az_spec, AgentSpec(kind="random"), games_vs_random, game_cfg, base_seed=seed + 1
            )
            r_score = (rand_stats.agent_a_wins + 0.5 * rand_stats.draws) / rand_stats.total_games
        else:
            rand_stats = None
            r_score = 0.0

        if games_vs_heuristic > 0:
            heur_stats = active_pool.run_match_parallel(
                az_spec,
                AgentSpec(kind="heuristic", epsilon=0.05),
                games_vs_heuristic,
                game_cfg,
                base_seed=seed + 2,
            )
            h_score = (heur_stats.agent_a_wins + 0.5 * heur_stats.draws) / heur_stats.total_games
        else:
            heur_stats = None
            h_score = 0.0

        mh_stats = None
        mh_score: float | None = None
        if games_vs_mcts_heuristic > 0:
            mh_stats = active_pool.run_match_parallel(
                az_spec,
                AgentSpec(kind="mcts_heuristic", sims=mcts_heuristic_sims, c_puct=1.5),
                games_vs_mcts_heuristic,
                game_cfg,
                base_seed=seed + 3,
            )
            mh_score = round(
                (mh_stats.agent_a_wins + 0.5 * mh_stats.draws) / mh_stats.total_games, 4
            )

        ms_stats = None
        ms_score: float | None = None
        if milestone_model is not None and games_vs_milestone > 0:
            ms_spec = AgentSpec.from_model(
                milestone_model, sims=mcts_sims, c_puct=1.5, device=device
            )
            ms_stats = active_pool.run_match_parallel(
                az_spec, ms_spec, games_vs_milestone, game_cfg, base_seed=seed + 4
            )
            ms_score = round(
                (ms_stats.agent_a_wins + 0.5 * ms_stats.draws) / ms_stats.total_games, 4
            )

        return BenchmarkResult(
            vs_random_wins=rand_stats.agent_a_wins if rand_stats else 0,
            vs_random_losses=rand_stats.agent_b_wins if rand_stats else 0,
            vs_random_draws=rand_stats.draws if rand_stats else 0,
            vs_random_score=round(r_score, 4),
            vs_heuristic_wins=heur_stats.agent_a_wins if heur_stats else 0,
            vs_heuristic_losses=heur_stats.agent_b_wins if heur_stats else 0,
            vs_heuristic_draws=heur_stats.draws if heur_stats else 0,
            vs_heuristic_score=round(h_score, 4),
            elapsed_seconds=round(time.perf_counter() - t0, 3),
            vs_mcts_heuristic_wins=mh_stats.agent_a_wins if mh_stats else 0,
            vs_mcts_heuristic_losses=mh_stats.agent_b_wins if mh_stats else 0,
            vs_mcts_heuristic_draws=mh_stats.draws if mh_stats else 0,
            vs_mcts_heuristic_score=mh_score,
            vs_milestone_wins=ms_stats.agent_a_wins if ms_stats else 0,
            vs_milestone_losses=ms_stats.agent_b_wins if ms_stats else 0,
            vs_milestone_draws=ms_stats.draws if ms_stats else 0,
            vs_milestone_score=ms_score,
            milestone_label=milestone_label if ms_stats is not None else None,
        )

    if pool is not None:
        return _run_all(pool)
    with SelfPlayPool(num_workers=num_workers) as temp_pool:
        return _run_all(temp_pool)


def append_metrics_jsonl(path: str | Path, record: dict[str, Any]) -> Path:
    """Append a single JSON metrics line to ``path``."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    return out


def metrics_to_dict(obj: Any) -> dict[str, Any]:
    """Convert a dataclass metrics object (with nested dataclasses) to a JSON-safe dict."""
    return asdict(obj)
