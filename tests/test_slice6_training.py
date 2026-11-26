"""Unit & integration tests for Slice 6: Self-Play, Replay Buffer, and AlphaZero Training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from alphahive.core.state import GameState
from alphahive.core.types import GameResult
from alphahive.nn.features import collate_graph_batch, encode_actions, encode_state
from alphahive.nn.model import GNNConfig, HiveGNN
from alphahive.training.buffer import ReplayBuffer, TrainingSample
from alphahive.training.selfplay import SelfPlayConfig, run_self_play_game
from alphahive.training.trainer import (
    AlphaZeroTrainer,
    TrainConfig,
    load_checkpoint,
    save_checkpoint,
)


def _dummy_sample(val: float = 0.0) -> TrainingSample:
    state = GameState()
    g = encode_state(state)
    a = encode_actions(g, state.legal_actions())
    pi = np.full(a.num_actions, 1.0 / a.num_actions, dtype=np.float32)
    return TrainingSample(encoded_graph=g, encoded_actions=a, policy_target=pi, value_target=val)


class TestReplayBuffer:
    def test_fifo_eviction_and_sampling(self) -> None:
        buf = ReplayBuffer(capacity=3)
        for v in (1.0, 2.0, 3.0, 4.0):
            buf.add(_dummy_sample(v))
        assert len(buf) == 3
        sampled = buf.sample(10)
        assert len(sampled) == 3
        assert {s.value_target for s in sampled} == {2.0, 3.0, 4.0}

    def test_empty_buffer_raises(self) -> None:
        buf = ReplayBuffer(capacity=5)
        with pytest.raises(ValueError):
            buf.sample(1)


class TestSelfPlayAndCheckpointing:
    def test_self_play_game_produces_valid_samples(self) -> None:
        torch.manual_seed(0)
        model = HiveGNN(GNNConfig(hidden_dim=24, num_layers=2))
        cfg = SelfPlayConfig(num_simulations=6, max_plies=14, temp_threshold_plies=6)

        samples, result, plies = run_self_play_game(model, config=cfg, seed=42)
        assert len(samples) == plies
        assert 1 <= plies <= 14

        for idx, s in enumerate(samples):
            assert s.policy_target.shape == (s.encoded_actions.num_actions,)
            assert abs(float(s.policy_target.sum()) - 1.0) < 1e-5
            assert s.value_target in (-1.0, 0.0, 1.0)
            if result is GameResult.DRAW:
                assert s.value_target == 0.0
            elif result is GameResult.WHITE_WINS:
                assert s.value_target == (1.0 if idx % 2 == 0 else -1.0)
            elif result is GameResult.BLACK_WINS:
                assert s.value_target == (-1.0 if idx % 2 == 0 else 1.0)

    def test_checkpoint_save_and_load_roundtrip(self, tmp_path: Path) -> None:
        torch.manual_seed(123)
        model = HiveGNN(GNNConfig(hidden_dim=32, num_layers=2))
        model.eval()

        ckpt_file = tmp_path / "test_ckpt.pt"
        save_checkpoint(ckpt_file, model, iteration=7, metadata={"tag": "unit"})
        loaded, payload = load_checkpoint(ckpt_file, device="cpu")

        assert payload["iteration"] == 7
        assert payload["metadata"]["tag"] == "unit"
        assert loaded.config == model.config

        state = GameState()
        g = encode_state(state)
        a = encode_actions(g, state.legal_actions())
        batch = collate_graph_batch([g], [a])
        with torch.inference_mode():
            l1, v1 = model(batch)
            l2, v2 = loaded(batch)
            assert torch.allclose(l1[0], l2[0])
            assert torch.allclose(v1, v2)


class TestAlphaZeroTrainer:
    def test_two_training_iterations_end_to_end(self, tmp_path: Path) -> None:
        """Full end-to-end AlphaZero loop (self-play -> replay buffer -> MPS/CPU train -> ckpt)."""
        torch.manual_seed(7)
        model = HiveGNN(GNNConfig(hidden_dim=24, num_layers=2))
        initial_param = next(model.parameters()).detach().cpu().clone()

        trainer = AlphaZeroTrainer(
            model=model,
            train_config=TrainConfig(
                num_iterations=2,
                games_per_iter=2,
                train_steps_per_iter=4,
                batch_size=8,
                checkpoint_dir=str(tmp_path),
                seed=7,
            ),
            selfplay_config=SelfPlayConfig(
                num_simulations=6,
                max_plies=12,
                mcts_device="cpu",
            ),
        )

        metrics = trainer.run()
        assert len(metrics) == 2
        assert metrics[0].iteration == 1
        assert metrics[1].iteration == 2
        assert metrics[1].buffer_size == metrics[0].samples_generated + metrics[1].samples_generated
        for m in metrics:
            assert m.games_played == 2
            assert m.samples_generated > 0
            assert np.isfinite(m.avg_loss)
            assert np.isfinite(m.avg_policy_loss)
            assert np.isfinite(m.avg_value_loss)

        # Verify weights actually changed during training
        updated_param = next(trainer.model.parameters()).detach().cpu()
        assert not torch.allclose(initial_param, updated_param)

        # Verify checkpoints exist and reload cleanly
        assert (tmp_path / "ckpt_iter_0001.pt").exists()
        assert (tmp_path / "ckpt_iter_0002.pt").exists()
        reloaded, _ = load_checkpoint(tmp_path / "ckpt_iter_0002.pt")
        assert reloaded.config == model.config
