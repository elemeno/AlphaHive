"""Tests for Slice 9: Crash-Safe Resume, Persistent Pool, Status Report, and Model Hot-Reload."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from alphahive.core.state import GameState
from alphahive.nn.features import encode_actions, encode_state
from alphahive.nn.model import GNNConfig, HiveGNN
from alphahive.training.buffer import ReplayBuffer, TrainingSample
from alphahive.training.selfplay import SelfPlayConfig
from alphahive.training.status import summarize_metrics_file
from alphahive.training.trainer import (
    AlphaZeroTrainer,
    TrainConfig,
    prune_checkpoints,
    save_checkpoint,
)
from alphahive.web.server import HiveVisualizerSession


class TestResumableHarness:
    def test_replay_buffer_atomic_save_and_load(self, tmp_path: Path) -> None:
        state = GameState()
        g = encode_state(state)
        a = encode_actions(g, state.legal_actions())
        pi = np.full(a.num_actions, 1.0 / a.num_actions, dtype=np.float32)

        buf = ReplayBuffer(capacity=10)
        buf.add(TrainingSample(g, a, pi, 1.0))
        buf.add(TrainingSample(g, a, pi, -1.0))

        out = buf.save(tmp_path / "replay_buffer.pkl")
        loaded = ReplayBuffer.load(out)
        assert len(loaded) == 2
        assert loaded.capacity == 10
        assert {s.value_target for s in loaded.sample(2)} == {1.0, -1.0}

    def test_full_resume_across_trainer_instances_and_status_report(self, tmp_path: Path) -> None:
        torch.manual_seed(42)
        sp_cfg = SelfPlayConfig(num_simulations=5, fast_simulations=2, full_search_prob=0.5, max_plies=10)
        t_cfg = TrainConfig(
            num_iterations=1,
            games_per_iter=2,
            num_workers=1,
            train_steps_per_iter=2,
            batch_size=8,
            lr=1e-3,
            min_lr=1e-4,
            lr_decay_iters=10,
            benchmark_every=1,
            benchmark_games=2,
            benchmark_sims=4,
            checkpoint_dir=str(tmp_path),
        )

        # Run 1st iteration
        t1 = AlphaZeroTrainer(HiveGNN(GNNConfig(hidden_dim=24, num_layers=2)), t_cfg, sp_cfg)
        m1 = t1.run()
        assert len(m1) == 1
        assert t1.iteration == 1
        assert t1.total_games_played == 2
        buf_after_1 = len(t1.buffer)
        assert (tmp_path / "latest_state.pt").exists()
        assert (tmp_path / "replay_buffer.pkl").exists()

        # Resume in a brand-new trainer instance and run 2nd iteration
        t2 = AlphaZeroTrainer(HiveGNN(GNNConfig(hidden_dim=24, num_layers=2)), t_cfg, sp_cfg)
        assert t2.resume_from_dir(tmp_path) is True
        assert t2.iteration == 1
        assert t2.total_games_played == 2
        assert len(t2.buffer) == buf_after_1

        m2 = t2.run()
        assert len(m2) == 1
        assert m2[0].iteration == 2
        assert m2[0].total_games_played == 4
        assert m2[0].learning_rate < m1[0].learning_rate  # Cosine LR decayed cleanly

        # Verify status report summarizes both iterations and benchmark history
        report = summarize_metrics_file(tmp_path / "metrics.jsonl")
        assert "Iterations:     2" in report
        assert "Total Games:    4" in report
        assert "Baseline Benchmark History:" in report

    def test_unlimited_iterations_stops_cleanly_on_request_stop(self, tmp_path: Path) -> None:
        torch.manual_seed(9)
        t = AlphaZeroTrainer(
            HiveGNN(GNNConfig(hidden_dim=24, num_layers=2)),
            TrainConfig(
                num_iterations=0,  # Unlimited
                games_per_iter=1,
                num_workers=1,
                train_steps_per_iter=1,
                checkpoint_dir=str(tmp_path),
            ),
            SelfPlayConfig(num_simulations=4, fast_simulations=2, full_search_prob=0.5, max_plies=8),
        )
        history = t.run(on_iteration=lambda _m: t.request_stop())
        assert len(history) == 1
        assert (tmp_path / "latest_state.pt").exists()

    def test_web_visualizer_hot_reload_checkpoint(self, tmp_path: Path) -> None:
        m1 = HiveGNN(GNNConfig(hidden_dim=24, num_layers=2))
        ckpt = tmp_path / "best_model.pt"
        save_checkpoint(ckpt, m1, iteration=1)

        session = HiveVisualizerSession(
            neural_model=m1,
            checkpoint_label="best_model.pt (iter 1)",
            checkpoint_path=ckpt,
        )
        assert session.snapshot()["can_reload_checkpoint"] is True

        # Simulate trainer writing a newer iteration to best_model.pt
        save_checkpoint(ckpt, m1, iteration=5)
        reloaded = session.reload_checkpoint()
        assert reloaded["checkpoint_label"] == "best_model.pt (iter 5)"

    def test_cosine_lr_clamps_at_min_lr_and_resume_reset_lr_resizes_buffer(
        self, tmp_path: Path
    ) -> None:
        torch.manual_seed(11)
        t1 = AlphaZeroTrainer(
            HiveGNN(GNNConfig(hidden_dim=24, num_layers=2)),
            TrainConfig(
                lr=1e-3,
                min_lr=1e-4,
                lr_decay_iters=2,
                num_iterations=4,
                games_per_iter=1,
                num_workers=1,
                train_steps_per_iter=1,
                buffer_capacity=100,
                checkpoint_dir=str(tmp_path),
            ),
            SelfPlayConfig(num_simulations=4, fast_simulations=2, full_search_prob=1.0, max_plies=6),
        )
        hist = t1.run()
        assert len(hist) == 4
        # After lr_decay_iters=2, LR stays clamped at min_lr (never cycles back up to 1e-3)
        assert abs(hist[2].learning_rate - 1e-4) < 1e-7
        assert abs(hist[3].learning_rate - 1e-4) < 1e-7

        # Resume with reset_lr=True and larger buffer_capacity
        t2 = AlphaZeroTrainer(
            HiveGNN(GNNConfig(hidden_dim=24, num_layers=2)),
            TrainConfig(
                lr=3e-4,
                min_lr=5e-5,
                lr_decay_iters=10,
                num_iterations=1,
                games_per_iter=1,
                num_workers=1,
                train_steps_per_iter=1,
                buffer_capacity=500,
                checkpoint_dir=str(tmp_path),
            ),
            SelfPlayConfig(num_simulations=4, fast_simulations=2, full_search_prob=1.0, max_plies=6),
        )
        assert t2.resume_from_dir(tmp_path, reset_lr=True) is True
        assert t2.buffer.capacity == 500
        assert len(t2.buffer) == len(t1.buffer)
        assert abs(t2.optimizer.param_groups[0]["lr"] - 3e-4) < 1e-8
        assert t2.scheduler.T_max == 10

    def test_prune_checkpoints_keeps_recent_and_milestones(self, tmp_path: Path) -> None:
        for i in range(1, 13):
            (tmp_path / f"ckpt_iter_{i:04d}.pt").write_bytes(b"x")
        (tmp_path / "best_model.pt").write_bytes(b"keep")
        (tmp_path / "latest_state.pt").write_bytes(b"keep")

        # keep_last=0 disables pruning
        assert prune_checkpoints(tmp_path, keep_last=0, milestone_every=5) == []
        assert len(list(tmp_path.glob("ckpt_iter_*.pt"))) == 12

        deleted = prune_checkpoints(tmp_path, keep_last=3, milestone_every=5)
        assert len(deleted) == 8
        remaining = sorted(p.name for p in tmp_path.glob("ckpt_iter_*.pt"))
        assert remaining == [
            "ckpt_iter_0005.pt",
            "ckpt_iter_0010.pt",
            "ckpt_iter_0011.pt",
            "ckpt_iter_0012.pt",
        ]
        assert (tmp_path / "best_model.pt").exists()
        assert (tmp_path / "latest_state.pt").exists()

    def test_trainer_writes_weights_only_iter_ckpts_and_prunes(self, tmp_path: Path) -> None:
        torch.manual_seed(13)
        trainer = AlphaZeroTrainer(
            HiveGNN(GNNConfig(hidden_dim=24, num_layers=2)),
            TrainConfig(
                num_iterations=5,
                games_per_iter=1,
                num_workers=1,
                train_steps_per_iter=1,
                keep_last_checkpoints=2,
                milestone_every=2,
                checkpoint_dir=str(tmp_path),
            ),
            SelfPlayConfig(num_simulations=4, fast_simulations=2, full_search_prob=1.0, max_plies=6),
        )
        trainer.run()

        remaining = sorted(p.name for p in tmp_path.glob("ckpt_iter_*.pt"))
        assert remaining == ["ckpt_iter_0002.pt", "ckpt_iter_0004.pt", "ckpt_iter_0005.pt"]

        iter_payload = torch.load(tmp_path / "ckpt_iter_0005.pt", map_location="cpu", weights_only=True)
        assert "optimizer_state_dict" not in iter_payload

        latest_payload = torch.load(tmp_path / "latest_state.pt", map_location="cpu", weights_only=True)
        assert "optimizer_state_dict" in latest_payload

    def test_resumed_run_matches_uninterrupted_run(self, tmp_path: Path) -> None:
        sp_cfg = SelfPlayConfig(num_simulations=4, fast_simulations=2, full_search_prob=1.0, max_plies=6)
        gnn_cfg = GNNConfig(hidden_dim=16, num_layers=2)

        def _make_cfg(iters: int, ckpt_dir: Path) -> TrainConfig:
            return TrainConfig(
                num_iterations=iters,
                games_per_iter=2,
                num_workers=1,
                train_steps_per_iter=2,
                batch_size=4,
                lr=1e-3,
                min_lr=1e-4,
                lr_decay_iters=10,
                seed=77,
                train_device="cpu",
                checkpoint_dir=str(ckpt_dir),
            )

        # Uninterrupted 2-iteration run
        torch.manual_seed(1234)
        m_full = HiveGNN(gnn_cfg)
        t_full = AlphaZeroTrainer(m_full, _make_cfg(2, tmp_path / "full"), sp_cfg)
        t_full._sparring_disabled = True
        t_full._sparring_threshold_hits = 2
        h_full = t_full.run()

        # Split 1 + 1 resumed run from identical initial weights & torch seed
        torch.manual_seed(1234)
        m_split = HiveGNN(gnn_cfg)
        t_part1 = AlphaZeroTrainer(m_split, _make_cfg(1, tmp_path / "split"), sp_cfg)
        t_part1._sparring_disabled = True
        t_part1._sparring_threshold_hits = 2
        t_part1.run()

        t_part2 = AlphaZeroTrainer(HiveGNN(gnn_cfg), _make_cfg(1, tmp_path / "split"), sp_cfg)
        assert t_part2.resume_from_dir(tmp_path / "split") is True
        assert t_part2._sparring_disabled is True
        assert t_part2._sparring_threshold_hits == 2
        assert t_part2.best_model_iteration == 1
        assert t_part2._buffer_saved_iteration == 1
        h_part2 = t_part2.run()

        assert abs(h_part2[0].avg_loss - h_full[1].avg_loss) < 1e-6
        assert abs(h_part2[0].learning_rate - h_full[1].learning_rate) < 1e-9
        for k, v in t_full.best_model.state_dict().items():
            assert torch.allclose(v, t_part2.best_model.state_dict()[k], atol=1e-6)
