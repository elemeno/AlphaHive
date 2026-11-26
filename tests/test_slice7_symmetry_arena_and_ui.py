"""Unit & integration tests for Slice 7: D6 Symmetry, Arena Gating, and AlphaZero Web UI."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from alphahive.core.state import GameState
from alphahive.core.types import Action, PieceType
from alphahive.nn.features import collate_graph_batch, encode_actions, encode_state
from alphahive.nn.model import GNNConfig, HiveGNN
from alphahive.nn.symmetry import (
    NUM_SYMMETRIES,
    SYMMETRY_DIR_TABLES,
    apply_symmetry_to_graph,
)
from alphahive.training.arena import ArenaConfig, evaluate_models
from alphahive.training.selfplay import SelfPlayConfig
from alphahive.training.trainer import AlphaZeroTrainer, TrainConfig
from alphahive.web.server import HiveVisualizerSession


class TestD6Symmetry:
    def test_all_12_d6_permutations_are_distinct_and_preserve_hex_geometry(self) -> None:
        assert len(SYMMETRY_DIR_TABLES) == NUM_SYMMETRIES == 12
        as_tuples = [tuple(int(x) for x in tbl) for tbl in SYMMETRY_DIR_TABLES]
        assert len(set(as_tuples)) == 12

        for tbl in SYMMETRY_DIR_TABLES:
            # Must be a bijection on 0..5
            assert sorted(int(x) for x in tbl) == [0, 1, 2, 3, 4, 5]
            for d in range(6):
                # Preserves opposite directions
                assert int(tbl[(d + 3) % 6]) == (int(tbl[d]) + 3) % 6
                # Preserves flanking gate pairs
                orig_gates = {int(tbl[(d - 1) % 6]), int(tbl[(d + 1) % 6])}
                mapped_gates = {(int(tbl[d]) - 1) % 6, (int(tbl[d]) + 1) % 6}
                assert orig_gates == mapped_gates

    def test_apply_symmetry_to_encoded_graph_preserves_reciprocity_and_gnn_forward(self) -> None:
        state = GameState()
        state.apply_action(Action.place(PieceType.QUEEN, (0, 0)))
        state.apply_action(Action.place(PieceType.QUEEN, (1, 0)))
        state.apply_action(Action.place(PieceType.ANT, (-1, 0)))

        enc_g = encode_state(state)
        enc_a = encode_actions(enc_g, state.legal_actions())
        model = HiveGNN(GNNConfig(hidden_dim=24, num_layers=2))
        model.eval()

        for sym_id in range(NUM_SYMMETRIES):
            sym_g = apply_symmetry_to_graph(enc_g, sym_id)
            edge_map = {
                (int(u), int(v)): int(d)
                for u, v, d in zip(sym_g.edge_src, sym_g.edge_dst, sym_g.edge_dir)
            }
            for (u, v), d in edge_map.items():
                assert edge_map[(v, u)] == (d + 3) % 6

            with torch.inference_mode():
                logits, val = model(collate_graph_batch([sym_g], [enc_a]))
                assert logits[0].shape == (enc_a.num_actions,)
                assert -1.0 <= float(val[0].item()) <= 1.0


class TestArenaAndTrainerGating:
    def test_arena_evaluate_models_runs_cleanly(self) -> None:
        torch.manual_seed(0)
        chal = HiveGNN(GNNConfig(hidden_dim=24, num_layers=2))
        champ = HiveGNN(GNNConfig(hidden_dim=24, num_layers=2))

        res = evaluate_models(
            challenger=chal,
            champion=champ,
            config=ArenaConfig(num_games=2, num_simulations=5, max_plies=12, win_threshold=0.55),
            seed=11,
        )
        assert res.total_games == 2
        assert res.challenger_wins + res.champion_wins + res.draws == 2
        assert 0.0 <= res.score_rate <= 1.0

    def test_trainer_with_symmetry_and_arena_gating(self, tmp_path: Path) -> None:
        torch.manual_seed(42)
        model = HiveGNN(GNNConfig(hidden_dim=24, num_layers=2))
        trainer = AlphaZeroTrainer(
            model=model,
            train_config=TrainConfig(
                num_iterations=1,
                games_per_iter=2,
                train_steps_per_iter=3,
                batch_size=8,
                use_symmetry_augmentation=True,
                arena_games=2,
                arena_sims=5,
                arena_win_threshold=0.5,
                checkpoint_dir=str(tmp_path),
            ),
            selfplay_config=SelfPlayConfig(num_simulations=5, max_plies=12),
        )
        metrics = trainer.run()
        assert len(metrics) == 1
        assert metrics[0].arena_result is not None
        assert metrics[0].arena_result.total_games == 2
        assert (tmp_path / "ckpt_iter_0001.pt").exists()


class TestWebVisualizerAlphaZeroIntegration:
    def test_visualizer_session_with_loaded_gnn(self) -> None:
        torch.manual_seed(3)
        model = HiveGNN(GNNConfig(hidden_dim=24, num_layers=2))
        session = HiveVisualizerSession(neural_model=model, checkpoint_label="best_model.pt")

        snap = session.snapshot()
        assert snap["has_alphazero"] is True
        assert snap["checkpoint_label"] == "best_model.pt"

        after = session.ai_move(agent_kind="alphazero", sims=8)
        assert after["ply"] == 1
        assert after["ai_info"]["agent"] == "alphazero"
        assert len(after["ai_info"]["top_moves"]) >= 1

    def test_visualizer_session_without_gnn_rejects_alphazero_request(self) -> None:
        session = HiveVisualizerSession()
        assert session.snapshot()["has_alphazero"] is False
        with pytest.raises(ValueError, match="No AlphaZero checkpoint loaded"):
            session.ai_move(agent_kind="alphazero", sims=8)
