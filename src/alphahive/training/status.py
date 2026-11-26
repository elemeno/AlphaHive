"""CLI status inspector for a running or completed AlphaHive training directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def summarize_metrics_file(metrics_path: str | Path) -> str:
    """Read ``metrics.jsonl`` and return a concise progress report."""
    path = Path(metrics_path)
    if not path.exists():
        return f"No metrics found at {path}"

    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        return f"Metrics file {path} is empty"

    latest = records[-1]
    total_games = latest.get("total_games_played", sum(r["games_played"] for r in records))
    total_decisive = sum(r["white_wins"] + r["black_wins"] for r in records)
    total_recorded = sum(r["games_played"] for r in records)
    decisive_pct = (total_decisive / max(1, total_recorded)) * 100.0
    avg_gpm = sum(r.get("games_per_min", 0.0) for r in records) / len(records)

    lines = [
        f"=== AlphaHive Training Status ({path.parent}) ===",
        f"Iterations:     {latest['iteration']} (records: {len(records)})",
        f"Total Games:    {total_games} | Avg Speed: {avg_gpm:.1f} games/min",
        f"Buffer Size:    {latest['buffer_size']} samples",
        f"Decisive Rate:  {decisive_pct:.1f}% ({total_decisive}/{total_recorded})",
        f"Latest Loss:    {latest['avg_loss']:.4f} (pol={latest['avg_policy_loss']:.4f}, val={latest['avg_value_loss']:.4f})",
    ]

    bench_records = [r for r in records if r.get("benchmark_result") is not None]
    if bench_records:
        lines.append("\nBaseline Benchmark History:")
        for r in bench_records[-10:]:
            br = r["benchmark_result"]
            extra = ""
            if br.get("vs_mcts_heuristic_score") is not None:
                extra += (
                    f" | vsMCTS-H={br['vs_mcts_heuristic_score'] * 100:5.1f}% "
                    f"({br['vs_mcts_heuristic_wins']}W-{br['vs_mcts_heuristic_losses']}L-{br['vs_mcts_heuristic_draws']}D)"
                )
            if br.get("vs_milestone_score") is not None:
                extra += (
                    f" | vsMilestone={br['vs_milestone_score'] * 100:5.1f}% "
                    f"({br['vs_milestone_wins']}W-{br['vs_milestone_losses']}L-{br['vs_milestone_draws']}D)"
                )
            lines.append(
                f"  Iter {r['iteration']:03d} ({r.get('total_games_played', '?')}g): "
                f"vsRandom={br['vs_random_score'] * 100:5.1f}% "
                f"({br['vs_random_wins']}W-{br['vs_random_losses']}L-{br['vs_random_draws']}D) | "
                f"vsHeuristic={br['vs_heuristic_score'] * 100:5.1f}% "
                f"({br['vs_heuristic_wins']}W-{br['vs_heuristic_losses']}L-{br['vs_heuristic_draws']}D){extra}"
            )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect AlphaHive training progress")
    parser.add_argument("checkpoint_dir", nargs="?", default="checkpoints")
    args = parser.parse_args()
    print(summarize_metrics_file(Path(args.checkpoint_dir) / "metrics.jsonl"))


if __name__ == "__main__":
    main()
