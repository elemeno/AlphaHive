"""Tests for reproducible parallel match seeding and paired-opening evaluation."""

from __future__ import annotations

from alphahive.core.types import GameConfig
from alphahive.training.parallel import AgentSpec, SelfPlayPool


def test_parallel_match_is_reproducible_across_worker_counts() -> None:
    game_cfg = GameConfig(max_plies=16)
    spec_a = AgentSpec(kind="heuristic", epsilon=0.15)
    spec_b = AgentSpec(kind="random")

    with SelfPlayPool(num_workers=1) as pool1:
        s1 = pool1.run_match_parallel(
            spec_a,
            spec_b,
            num_games=6,
            game_cfg=game_cfg,
            swap_colors=True,
            base_seed=123,
            paired_openings=True,
            opening_plies=4,
        )

    with SelfPlayPool(num_workers=2) as pool2:
        s2 = pool2.run_match_parallel(
            spec_a,
            spec_b,
            num_games=6,
            game_cfg=game_cfg,
            swap_colors=True,
            base_seed=123,
            paired_openings=True,
            opening_plies=4,
        )

    assert s1.agent_a_wins == s2.agent_a_wins
    assert s1.agent_b_wins == s2.agent_b_wins
    assert s1.draws == s2.draws
    assert s1.total_plies == s2.total_plies
    assert s1.pair_scores == s2.pair_scores
    assert len(s1.pair_scores) == 3
    assert s1.paired_se is not None
