"""Unit & integration tests for Slice 8: Subtree Reuse, Playout Cap Randomization, Parallel Self-Play & Telemetry."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from alphahive.core.state import GameState
from alphahive.core.types import Action, PieceType
from alphahive.mcts.evaluator import HeuristicEvaluator
from alphahive.mcts.search import MCTS, MCTSConfig
from alphahive.nn.model import GNNConfig, HiveGNN
from alphahive.training.parallel import generate_self_play_games
from alphahive.training.selfplay import SelfPlayConfig, run_self_play_game
from alphahive.training.trainer import AlphaZeroTrainer, TrainConfig


class TestTreeReuseAndPlayoutCap:
    def test_mcts_subtree_reuse_preserves_visits_and_raw_priors(self) -> None:
        state = GameState()
        state.apply_action(Action.place(PieceType.QUEEN, (0, 0)))
        state.apply_action(Action.place(PieceType.QUEEN, (1, 0)))

        mcts = MCTS(
            evaluator=HeuristicEvaluator(use_heuristic_priors=False),
            config=MCTSConfig(num_simulations=20, dirichlet_epsilon=0.25, temperature=0.0),
            seed=42,
        )
        act1, _, root1 = mcts.search(state, add_dirichlet_noise=True)
        child_subtree = root1.children[act1]
        carried_visits = child_subtree.visit_count
        assert carried_visits > 0

        state.apply_action(act1, validate=True)
        act2, pi2, root2 = mcts.search(
            state,
            root=child_subtree,
            num_simulations=25,
            add_dirichlet_noise=False,
        )
        assert act2 in state.legal_actions()
        assert root2.visit_count >= 25
        assert abs(sum(pi2.values()) - 1.0) < 1e-6
        # When add_dirichlet_noise=False, priors should match raw_prior
        for child in root2.children.values():
            assert child.prior == child.raw_prior

    def test_playout_cap_randomization_records_subset_of_plies(self) -> None:
        torch.manual_seed(0)
        model = HiveGNN(GNNConfig(hidden_dim=24, num_layers=2))
        cfg = SelfPlayConfig(
            num_simulations=10,
            fast_simulations=3,
            full_search_prob=0.35,
            reuse_tree=True,
            max_plies=18,
        )
        samples, _, plies = run_self_play_game(model, config=cfg, seed=123)
        assert plies == 18 or plies > 0
        # Default record_fast_search_value=False records only full-search turns
        assert len(samples) < plies
        for s in samples:
            assert s.policy_weight == 1.0
            assert abs(float(s.policy_target.sum()) - 1.0) < 1e-5

        # Opt-in record_fast_search_value=True retains fast-search turns with policy_weight=0.0
        cfg_fast = SelfPlayConfig(
            num_simulations=10,
            fast_simulations=3,
            full_search_prob=0.35,
            record_fast_search_value=True,
            reuse_tree=True,
            max_plies=18,
        )
        samples_fast, _, plies_fast = run_self_play_game(model, config=cfg_fast, seed=123)
        assert len(samples_fast) == plies_fast
        assert 0 < sum(1 for s in samples_fast if s.policy_weight > 0.0) < plies_fast
        assert sum(1 for s in samples_fast if s.policy_weight == 0.0) > 0


class TestParallelSelfPlayAndTelemetry:
    def test_parallel_workers_generate_games_on_spawn(self) -> None:
        torch.manual_seed(1)
        model = HiveGNN(GNNConfig(hidden_dim=24, num_layers=2))
        cfg = SelfPlayConfig(
            num_simulations=6,
            fast_simulations=2,
            full_search_prob=0.5,
            reuse_tree=True,
            max_plies=10,
        )
        samples, results, plies = generate_self_play_games(
            model,
            num_games=4,
            config=cfg,
            num_workers=2,
            base_seed=42,
        )
        assert len(results) == 4
        assert len(plies) == 4
        assert len(samples) > 0

    def test_trainer_parallel_with_benchmark_and_jsonl_log(self, tmp_path: Path) -> None:
        torch.manual_seed(7)
        model = HiveGNN(GNNConfig(hidden_dim=24, num_layers=2))
        trainer = AlphaZeroTrainer(
            model=model,
            train_config=TrainConfig(
                num_iterations=1,
                games_per_iter=2,
                num_workers=2,
                train_steps_per_iter=2,
                batch_size=8,
                benchmark_every=1,
                benchmark_games=2,
                benchmark_sims=5,
                checkpoint_dir=str(tmp_path),
            ),
            selfplay_config=SelfPlayConfig(
                num_simulations=6,
                fast_simulations=2,
                full_search_prob=0.5,
                reuse_tree=True,
                max_plies=10,
            ),
        )
        metrics = trainer.run()
        assert len(metrics) == 1
        m = metrics[0]
        assert m.benchmark_result is not None
        assert m.games_per_min > 0

        jsonl_path = tmp_path / "metrics.jsonl"
        assert jsonl_path.exists()
        lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        rec = json.loads(lines[0])
        assert rec["iteration"] == 1
        assert rec["benchmark_result"]["vs_random_score"] >= 0.0
