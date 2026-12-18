"""Tests for high-Elo supervised distillation (alphahive.training.distill)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from alphahive.nn.model import GNNConfig, HiveGNN
from alphahive.training.distill import load_distillation_samples
from alphahive.training.selfplay import SelfPlayConfig
from alphahive.training.trainer import AlphaZeroTrainer, TrainConfig


def _sample_mlp_game_record(
    *,
    game_id: str = "g1",
    white_rating: float = 1900.0,
    black_rating: float = 2500.0,
    winner: str = "Black",
) -> dict:
    # Valid 10-ply MLP opening sequence with tournament_queen_rule=True
    history = [
        ["wG1", ""],
        ["bP", "wG1-"],
        ["wQ", "-wG1"],
        ["bQ", "bP-"],
        ["wA1", "/wQ"],
        ["bA1", "bQ\\"],
        ["wB1", "\\wQ"],
        ["bB1", "bQ/"],
        ["wM", "-wQ"],
        ["bM", "bQ-"],
    ]
    return {
        "game_id": game_id,
        "game_type": "MLP",
        "tournament_queen_rule": True,
        "white_rating": white_rating,
        "black_rating": black_rating,
        "game_status": {"Finished": {"Winner": winner}},
        "history": history,
    }


def test_load_distillation_samples_filters_by_rating_and_smooths_policy(tmp_path: Path) -> None:
    jsonl = tmp_path / "games.jsonl"
    rec = _sample_mlp_game_record(white_rating=1900.0, black_rating=2500.0, winner="Black")
    jsonl.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    samples, stats = load_distillation_samples(
        [jsonl],
        expansions="mlp",
        min_rating=2200.0,
        policy_smoothing=0.05,
        value_discount=0.995,
    )

    assert stats["games_used"] == 1
    assert stats["games_skipped_error"] == 0
    # Only Black's moves (plies 1, 3, 5, 7, 9 -> 5 moves) qualify at >= 2200
    assert len(samples) == 5
    for s in samples:
        assert abs(float(s.policy_target.sum()) - 1.0) < 1e-5
        assert float(s.policy_target.max()) >= 0.95
        assert float(s.policy_target.min()) > 0.0
        # Black won, so all Black samples have positive discounted value targets
        assert 0.9 < s.value_target <= 1.0


def test_trainer_mixed_batch_and_warmup_with_distill(tmp_path: Path) -> None:
    jsonl = tmp_path / "games.jsonl"
    rec = _sample_mlp_game_record(white_rating=2450.0, black_rating=2500.0, winner="Black")
    jsonl.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    torch.manual_seed(0)
    model = HiveGNN(GNNConfig(hidden_dim=32, num_layers=2, use_global_attention=True, num_heads=4))
    trainer = AlphaZeroTrainer(
        model=model,
        train_config=TrainConfig(
            num_iterations=1,
            games_per_iter=2,
            num_workers=1,
            train_steps_per_iter=2,
            batch_size=8,
            distill_games_paths=(str(jsonl),),
            distill_min_rating=2200.0,
            distill_ratio=0.25,
            distill_policy_smoothing=0.05,
            checkpoint_dir=str(tmp_path / "ckpt"),
            train_device="cpu",
        ),
        selfplay_config=SelfPlayConfig(
            num_simulations=6,
            fast_simulations=2,
            full_search_prob=1.0,
            max_plies=8,
            expansions="mlp",
        ),
    )
    assert len(trainer._distill_samples) > 0

    wstats = trainer.warmup_from_distill(steps=2, batch_size=4)
    assert wstats["steps"] == 2
    assert np.isfinite(wstats["avg_loss"])
    assert wstats["replay_samples"] == 0
    assert wstats["distill_samples"] == 8

    # When update_best=False, warmup updates challenger (self.model) but keeps champion (best_model)
    champ_before = {k: v.clone() for k, v in trainer.best_model.state_dict().items()}
    trainer.warmup_from_distill(steps=2, batch_size=4, update_best=False)
    for k, v in champ_before.items():
        assert torch.equal(v, trainer.best_model.state_dict()[k])

    metrics = trainer.run()
    assert len(metrics) == 1
    assert np.isfinite(metrics[0].avg_loss)
