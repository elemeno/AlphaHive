"""CLI benchmark for Hive engine playout speed and baseline agent strength."""

from __future__ import annotations

from alphahive.engine.agents import HeuristicAgent, RandomAgent
from alphahive.engine.playout import run_match


def main() -> None:
    print("=== AlphaHive Slice 3 Playout Benchmark ===")

    rand_stats = run_match(
        RandomAgent(seed=1),
        RandomAgent(seed=2),
        num_games=1000,
        max_plies=150,
    )
    print(
        f"1,000 Random vs Random games: "
        f"{rand_stats.elapsed_seconds:.2f}s | "
        f"{rand_stats.games_per_second:.1f} games/s | "
        f"{rand_stats.plies_per_second:,.0f} plies/s | "
        f"avg_plies={rand_stats.avg_plies:.1f} | "
        f"W/B/D={rand_stats.agent_a_wins}/{rand_stats.agent_b_wins}/{rand_stats.draws}"
    )

    heur_stats = run_match(
        HeuristicAgent(seed=10, epsilon=0.05),
        RandomAgent(seed=20),
        num_games=20,
        max_plies=120,
    )
    print(
        f"20 Heuristic vs Random games: "
        f"{heur_stats.elapsed_seconds:.2f}s | "
        f"Heuristic wins={heur_stats.agent_a_wins}, "
        f"Random wins={heur_stats.agent_b_wins}, "
        f"Draws={heur_stats.draws}"
    )


if __name__ == "__main__":
    main()
