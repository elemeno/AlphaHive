"""Fixed baseline & milestone checkpoint strength benchmarks + JSONL telemetry logging."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from alphahive.core.types import GameConfig
from alphahive.nn.model import HiveGNN
from alphahive.training.parallel import AgentSpec, SelfPlayPool


def score_to_elo_diff(score: float, *, clamp: float = 0.01) -> float:
    """Convert a match score in ``[0, 1]`` to an approximate Elo difference."""
    p = min(1.0 - clamp, max(clamp, float(score)))
    return round(-400.0 * math.log10((1.0 - p) / p), 1)


@dataclass(slots=True)
class LadderMatchResult:
    """Paired-opening match result against one frozen ladder checkpoint."""

    label: str
    wins: int
    losses: int
    draws: int
    score: float
    num_pairs: int = 0
    paired_se: float | None = None
    elo_diff: float = 0.0
    elo_ci95_low: float | None = None
    elo_ci95_high: float | None = None


@dataclass(slots=True)
class BenchmarkResult:
    """Strength benchmark results against baselines, milestone, and optional Elo ladder."""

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
    vs_milestone_paired_se: float | None = None
    vs_milestone_elo_diff: float | None = None
    ladder_results: list[LadderMatchResult] = field(default_factory=list)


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
    ladder_models: Sequence[tuple[str, HiveGNN]] = (),
    games_vs_ladder: int = 0,
    paired_openings: bool = True,
    opening_plies: int = 4,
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
        ms_se: float | None = None
        ms_elo: float | None = None
        if milestone_model is not None and games_vs_milestone > 0:
            ms_spec = AgentSpec.from_model(
                milestone_model, sims=mcts_sims, c_puct=1.5, device=device
            )
            ms_stats = active_pool.run_match_parallel(
                az_spec,
                ms_spec,
                games_vs_milestone,
                game_cfg,
                base_seed=seed + 4,
                paired_openings=paired_openings,
                opening_plies=opening_plies,
            )
            ms_score = round(ms_stats.score_rate, 4)
            ms_se = round(ms_stats.paired_se, 4) if ms_stats.paired_se is not None else None
            ms_elo = score_to_elo_diff(ms_stats.score_rate)

        ladder_out: list[LadderMatchResult] = []
        if ladder_models and games_vs_ladder > 0:
            for idx, (label, opp_model) in enumerate(ladder_models):
                opp_spec = AgentSpec.from_model(
                    opp_model, sims=mcts_sims, c_puct=1.5, device=device
                )
                l_stats = active_pool.run_match_parallel(
                    az_spec,
                    opp_spec,
                    games_vs_ladder,
                    game_cfg,
                    base_seed=seed + 100 + idx * 10_000,
                    paired_openings=paired_openings,
                    opening_plies=opening_plies,
                )
                se = l_stats.paired_se
                # Avoid collapsing CI to a misleading zero-width point when all pair scores tie
                has_nonzero_se = se is not None and se > 1e-9
                ladder_out.append(
                    LadderMatchResult(
                        label=label,
                        wins=l_stats.agent_a_wins,
                        losses=l_stats.agent_b_wins,
                        draws=l_stats.draws,
                        score=round(l_stats.score_rate, 4),
                        num_pairs=len(l_stats.pair_scores),
                        paired_se=round(se, 4) if se is not None else None,
                        elo_diff=score_to_elo_diff(l_stats.score_rate),
                        elo_ci95_low=(
                            score_to_elo_diff(l_stats.score_rate - 1.96 * se)
                            if has_nonzero_se
                            else None
                        ),
                        elo_ci95_high=(
                            score_to_elo_diff(l_stats.score_rate + 1.96 * se)
                            if has_nonzero_se
                            else None
                        ),
                    )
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
            vs_milestone_paired_se=ms_se,
            vs_milestone_elo_diff=ms_elo,
            ladder_results=ladder_out,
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


def main() -> None:
    """Standalone paired-opening Elo ladder CLI against one or more frozen checkpoints."""
    from alphahive.training.trainer import load_checkpoint

    parser = argparse.ArgumentParser(
        description="Run paired-opening Elo ladder matches against frozen checkpoints"
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Candidate .pt checkpoint")
    parser.add_argument(
        "--opponents",
        type=str,
        required=True,
        help="Comma-separated frozen opponent .pt checkpoints",
    )
    parser.add_argument("--games", type=int, default=32, help="Paired games per opponent (even)")
    parser.add_argument("--sims", type=int, default=50, help="MCTS simulations per move")
    parser.add_argument("--max-plies", type=int, default=200)
    parser.add_argument("--expansions", type=str, default="mlp")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cand_model, cand_payload = load_checkpoint(args.checkpoint, device="cpu")
    opp_paths = [Path(p.strip()) for p in args.opponents.split(",") if p.strip()]
    ladder_models: list[tuple[str, HiveGNN]] = []
    for p in opp_paths:
        m, pl = load_checkpoint(p, device="cpu")
        label = f"{p.name} (iter {pl.get('iteration', '?')})"
        ladder_models.append((label, m))

    res = evaluate_against_baselines(
        cand_model,
        games_vs_random=0,
        games_vs_heuristic=0,
        ladder_models=ladder_models,
        games_vs_ladder=args.games,
        paired_openings=True,
        mcts_sims=args.sims,
        max_plies=args.max_plies,
        expansions=args.expansions,
        seed=args.seed,
        num_workers=args.workers,
    )
    print(
        f"Candidate: {args.checkpoint} (iter={cand_payload.get('iteration', '?')}) | "
        f"{args.games} paired games/opp @ {args.sims} sims ({res.elapsed_seconds:.1f}s)"
    )
    for lr in res.ladder_results:
        pairs_str = f" ({lr.num_pairs}p)" if lr.num_pairs > 0 else ""
        se_str = f" ±{lr.paired_se * 100:.1f}%" if lr.paired_se is not None else ""
        if lr.elo_ci95_low is not None and lr.elo_ci95_high is not None:
            ci_str = f" [{lr.elo_ci95_low:+.0f}, {lr.elo_ci95_high:+.0f}]"
        elif lr.paired_se is not None and lr.paired_se <= 1e-9:
            ci_str = " [0-var pairs]"
        else:
            ci_str = ""
        print(
            f"  vs {lr.label:<30s}: {lr.wins}W-{lr.losses}L-{lr.draws}D{pairs_str} | "
            f"score={lr.score * 100:.1f}%{se_str} | elo={lr.elo_diff:+.1f}{ci_str}"
        )


if __name__ == "__main__":
    main()
