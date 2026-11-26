"""Tests for Slice 10: Hex Graph Transformer, Replay-Buffer Transfer, & Stronger Benchmarks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from alphahive.core.state import GameState
from alphahive.core.types import Action, PieceType
from alphahive.nn.features import collate_graph_batch, encode_actions, encode_state
from alphahive.nn.model import GNNConfig, HiveGNN
from alphahive.training.buffer import ReplayBuffer, TrainingSample
from alphahive.training.selfplay import SelfPlayConfig
from alphahive.training.status import summarize_metrics_file
from alphahive.training.trainer import (
    AlphaZeroTrainer,
    TrainConfig,
    load_checkpoint,
    save_checkpoint,
)


def _sample_states() -> list[GameState]:
    s0 = GameState()
    s1 = s0.clone()
    s1.apply_action(Action.place(PieceType.QUEEN, (0, 0)))
    s2 = s1.clone()
    s2.apply_action(Action.place(PieceType.QUEEN, (1, 0)))
    s3 = s2.clone()
    s3.apply_action(Action.place(PieceType.BEETLE, (-1, 0)))
    s3.apply_action(Action.place(PieceType.ANT, (2, 0)))
    return [s0, s1, s2, s3]


class TestHexGraphTransformer:
    def test_global_attention_batched_vs_single_graph_equivalence(self) -> None:
        """Multi-head attention must not leak across different graphs in a batch."""
        torch.manual_seed(0)
        model = HiveGNN(
            GNNConfig(hidden_dim=32, num_layers=2, use_global_attention=True, num_heads=4)
        )
        model.eval()

        states = _sample_states()
        enc_g = [encode_state(s) for s in states]
        enc_a = [encode_actions(g, s.legal_actions()) for g, s in zip(enc_g, states)]

        with torch.inference_mode():
            batch_logits, batch_vals = model(collate_graph_batch(enc_g, enc_a))
            for i, (g, a) in enumerate(zip(enc_g, enc_a)):
                s_logits, s_val = model(collate_graph_batch([g], [a]))
                assert torch.allclose(batch_logits[i], s_logits[0], atol=1e-5)
                assert torch.allclose(batch_vals[i], s_val[0], atol=1e-5)

    @pytest.mark.parametrize(
        "device_name",
        ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []),
    )
    def test_global_attention_forward_backward_on_cpu_and_mps(self, device_name: str) -> None:
        torch.manual_seed(42)
        device = torch.device(device_name)
        model = HiveGNN(
            GNNConfig(hidden_dim=32, num_layers=2, use_global_attention=True, num_heads=4)
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

        states = _sample_states()
        enc_g = [encode_state(s) for s in states]
        enc_a = [encode_actions(g, s.legal_actions()) for g, s in zip(enc_g, states)]
        batch = collate_graph_batch(enc_g, enc_a).to(device)

        target_v = torch.tensor([0.5, -0.5, 1.0, -1.0], dtype=torch.float32, device=device)
        target_pis = [
            F.one_hot(torch.tensor(0, device=device), num_classes=a.num_actions).float()
            for a in enc_a
        ]

        losses: list[float] = []
        for _ in range(10):
            opt.zero_grad()
            logits_list, vals = model(batch)
            loss = F.mse_loss(vals, target_v) + sum(
                -(pi * F.log_softmax(logits, dim=-1)).sum()
                for pi, logits in zip(target_pis, logits_list)
            ) / len(states)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))

        assert all(np.isfinite(x) for x in losses)
        assert losses[-1] < losses[0] * 0.6

    def test_legacy_checkpoint_without_attention_fields_loads_cleanly(self, tmp_path: Path) -> None:
        """Simulates loading a Slice 6-9 checkpoint whose gnn_config lacks use_global_attention."""
        legacy_model = HiveGNN(GNNConfig(hidden_dim=24, num_layers=2, use_global_attention=False))
        ckpt = tmp_path / "legacy.pt"
        torch.save(
            {
                "gnn_config": {"hidden_dim": 24, "num_layers": 2, "dropout": 0.0},
                "model_state_dict": legacy_model.state_dict(),
                "iteration": 315,
                "metadata": {},
            },
            ckpt,
        )
        loaded, payload = load_checkpoint(ckpt, device="cpu")
        assert loaded.config.use_global_attention is False
        assert payload["iteration"] == 315


class TestBufferTransferAndStrongerBenchmarks:
    def test_pretrain_from_buffer_and_milestone_mcts_benchmarks(self, tmp_path: Path) -> None:
        torch.manual_seed(7)
        # 1) Create a frozen milestone checkpoint + replay buffer from an older/smaller model
        old_model = HiveGNN(GNNConfig(hidden_dim=24, num_layers=2, use_global_attention=False))
        milestone_path = save_checkpoint(tmp_path / "milestone.pt", old_model, iteration=315)

        buf = ReplayBuffer(capacity=100)
        for st in _sample_states():
            g = encode_state(st)
            a = encode_actions(g, st.legal_actions())
            pi = np.full(a.num_actions, 1.0 / a.num_actions, dtype=np.float32)
            buf.add(TrainingSample(g, a, pi, 0.5))
        buf_path = buf.save(tmp_path / "old_buffer.pkl")

        # 2) Bootstrap a brand-new Hex Graph Transformer from that buffer
        v2_dir = tmp_path / "v2_run"
        new_model = HiveGNN(
            GNNConfig(hidden_dim=32, num_layers=2, use_global_attention=True, num_heads=4)
        )
        trainer = AlphaZeroTrainer(
            model=new_model,
            train_config=TrainConfig(
                num_iterations=1,
                games_per_iter=2,
                num_workers=1,
                train_steps_per_iter=2,
                batch_size=4,
                benchmark_every=1,
                benchmark_games=2,
                benchmark_sims=4,
                benchmark_mcts_games=2,
                benchmark_mcts_sims=5,
                milestone_checkpoint=str(milestone_path),
                milestone_games=2,
                checkpoint_dir=str(v2_dir),
            ),
            selfplay_config=SelfPlayConfig(num_simulations=4, fast_simulations=2, full_search_prob=0.5, max_plies=8),
        )

        boot = trainer.pretrain_from_buffer(buf_path, steps=4, batch_size=4)
        assert boot["buffer_size"] == 4.0
        assert np.isfinite(boot["loss"])
        assert (v2_dir / "best_model.pt").exists()

        # 3) Run 1 iteration with MCTS-Heuristic & Milestone benchmarks
        metrics = trainer.run()
        br = metrics[0].benchmark_result
        assert br is not None
        assert br.vs_mcts_heuristic_score is not None
        assert br.vs_milestone_score is not None
        assert br.milestone_label == "milestone.pt (iter 315)"

        report = summarize_metrics_file(v2_dir / "metrics.jsonl")
        assert "vsMCTS-H=" in report
        assert "vsMilestone=" in report
