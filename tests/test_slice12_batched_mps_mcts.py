"""Tests for Slice 12: Virtual-Loss Batched MCTS & Centralized MPS GPU Inference Server."""

from __future__ import annotations

from pathlib import Path

import torch

from alphahive.core.state import GameState
from alphahive.core.types import Action, GameConfig, PieceType
from alphahive.mcts.search import MCTS, MCTSConfig
from alphahive.nn.evaluator import NeuralEvaluator, get_best_device
from alphahive.nn.model import GNNConfig, HiveGNN
from alphahive.training.inference_server import GPUSelfPlayPool
from alphahive.training.selfplay import SelfPlayConfig
from alphahive.training.trainer import AlphaZeroTrainer, TrainConfig


class TestVirtualLossBatchedMCTS:
    def test_virtual_loss_mcts_exact_visits_and_valid_policy(self) -> None:
        torch.manual_seed(0)
        state = GameState(GameConfig.from_expansions("mlp"))
        state.apply_action(Action.place(PieceType.QUEEN, (0, 0)))
        state.apply_action(Action.place(PieceType.QUEEN, (1, 0)))

        model = HiveGNN(GNNConfig(hidden_dim=32, num_layers=2, use_global_attention=True))
        evaluator = NeuralEvaluator(model, device="cpu")
        mcts = MCTS(
            evaluator=evaluator,
            config=MCTSConfig(
                num_simulations=32,
                eval_batch_size=8,
                virtual_loss=1.0,
                dirichlet_epsilon=0.25,
                temperature=0.0,
            ),
            seed=42,
        )

        act, pi, root = mcts.search(state)
        assert act in state.legal_actions()
        assert root.visit_count == 32
        assert sum(c.visit_count for c in root.children.values()) == 32
        assert abs(sum(pi.values()) - 1.0) < 1e-6
        # Verify no leftover virtual loss corrupted Q values out of [-1, 1]
        for child in root.children.values():
            if child.visit_count > 0:
                assert -1.01 <= child.q_value <= 1.01


class TestGPUSelfPlayPool:
    def test_gpu_selfplay_pool_generates_mlp_games_on_mps_or_cpu(self) -> None:
        torch.manual_seed(7)
        device = get_best_device(prefer_mps=True)
        model = HiveGNN(
            GNNConfig(hidden_dim=32, num_layers=2, use_global_attention=True, num_heads=4)
        ).to(device)
        cfg = SelfPlayConfig(
            num_simulations=12,
            fast_simulations=4,
            full_search_prob=0.5,
            eval_batch_size=4,
            reuse_tree=True,
            max_plies=12,
            expansions="mlp",
        )

        with GPUSelfPlayPool(
            num_workers=2, max_batch_size=16, max_wait_ms=1.5, games_per_worker=2, use_fp16=True
        ) as pool:
            samples, results, plies = pool.generate(
                model, num_games=4, config=cfg, device=device, base_seed=100
            )

        # Training model weights must remain untouched in float32
        assert next(model.parameters()).dtype == torch.float32
        assert len(results) == 4
        assert len(plies) == 4
        assert len(samples) > 0
        for s in samples:
            assert abs(float(s.policy_target.sum()) - 1.0) < 1e-5

    def test_trainer_end_to_end_with_gpu_inference(self, tmp_path: Path) -> None:
        torch.manual_seed(11)
        model = HiveGNN(
            GNNConfig(hidden_dim=32, num_layers=2, use_global_attention=True, num_heads=4)
        )
        trainer = AlphaZeroTrainer(
            model=model,
            train_config=TrainConfig(
                num_iterations=1,
                games_per_iter=2,
                num_workers=2,
                use_gpu_inference=True,
                gpu_max_batch_size=16,
                train_steps_per_iter=2,
                batch_size=8,
                checkpoint_dir=str(tmp_path),
            ),
            selfplay_config=SelfPlayConfig(
                num_simulations=10,
                fast_simulations=4,
                full_search_prob=0.5,
                eval_batch_size=4,
                reuse_tree=True,
                max_plies=10,
                expansions="mlp",
            ),
        )
        metrics = trainer.run()
        assert len(metrics) == 1
        assert metrics[0].games_played == 2
        assert metrics[0].samples_generated > 0
        assert (tmp_path / "best_model.pt").exists()
