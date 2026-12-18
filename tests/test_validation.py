"""Tests for game-ID held-out validation split, exclusion manifest, and evaluator."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from alphahive.core.types import GameConfig
from alphahive.nn.model import GNNConfig, HiveGNN
from alphahive.training.distill import load_distillation_samples
from alphahive.training.seed_games import load_seed_candidates
from alphahive.training.validation import (
    evaluate_validation_set,
    load_exclusion_manifest,
    load_validation_samples,
    save_exclusion_manifest,
)


def _make_record(game_id: str, winner: str = "Black", rating: float = 2400.0) -> dict:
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
        "white_rating": rating,
        "black_rating": rating,
        "bot_result": "loss",
        "game_status": {"Finished": {"Winner": winner}},
        "history": history,
    }


def test_validation_split_and_manifest_prevent_leakage(tmp_path: Path) -> None:
    jsonl = tmp_path / "games.jsonl"
    records = [_make_record(f"game-{i:03d}") for i in range(20)]
    # Add a duplicate game_id to verify deduplication
    records.append(_make_record("game-000"))
    jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    val_samples, heldout_ids, stats = load_validation_samples(
        [jsonl],
        expansions="mlp",
        min_rating=2200.0,
        val_fraction=0.35,
        max_samples=500,
    )
    assert len(heldout_ids) > 0
    assert len(heldout_ids) < 20
    assert stats["games_used"] == len(heldout_ids)
    assert len(val_samples) > 0
    assert all(s.game_id in heldout_ids for s in val_samples)

    manifest = save_exclusion_manifest(tmp_path / "excluded.json", heldout_ids)
    reloaded_ids = load_exclusion_manifest(manifest)
    assert reloaded_ids == heldout_ids

    # Distillation excludes every held-out game ID
    distill_samples, d_stats = load_distillation_samples(
        [jsonl],
        expansions="mlp",
        min_rating=2200.0,
        exclude_game_ids=reloaded_ids,
    )
    assert d_stats["games_used"] == 20 - len(heldout_ids)
    assert len(distill_samples) > 0

    # Seed candidates also exclude every held-out game ID
    cfg = GameConfig.from_expansions("mlp", tournament_rule_no_first_turn_queen=True)
    seed_cands = load_seed_candidates(
        jsonl, cfg, losses_only=True, exclude_game_ids=reloaded_ids
    )
    assert all(c.game_id not in reloaded_ids for c in seed_cands)
    assert len(seed_cands) == 20 - len(heldout_ids)

    # Batched validation evaluator runs cleanly and restores model mode
    torch.manual_seed(0)
    model = HiveGNN(GNNConfig(hidden_dim=24, num_layers=2))
    model.train()
    res = evaluate_validation_set(model, val_samples, device="cpu", batch_size=16)
    assert model.training is True
    assert res.num_positions == len(val_samples)
    assert res.policy_ce > 0.0
    assert 0.0 <= res.top1_acc <= res.top3_acc <= res.top5_acc <= 1.0
    assert res.value_mse >= 0.0
    assert 0.0 <= res.value_sign_acc <= 1.0


def test_trainer_runs_validation_ladder_and_phase_timing(tmp_path: Path) -> None:
    from alphahive.training.selfplay import SelfPlayConfig
    from alphahive.training.trainer import AlphaZeroTrainer, TrainConfig, save_checkpoint

    jsonl = tmp_path / "games.jsonl"
    records = [_make_record(f"game-{i:03d}") for i in range(15)]
    jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    torch.manual_seed(0)
    gnn_cfg = GNNConfig(hidden_dim=16, num_layers=2)
    ladder_path = tmp_path / "frozen_opp.pt"
    save_checkpoint(ladder_path, HiveGNN(gnn_cfg), iteration=0)

    trainer = AlphaZeroTrainer(
        model=HiveGNN(gnn_cfg),
        train_config=TrainConfig(
            num_iterations=1,
            games_per_iter=2,
            num_workers=1,
            train_steps_per_iter=2,
            batch_size=4,
            benchmark_every=1,
            benchmark_games=0,
            benchmark_sims=4,
            ladder_checkpoints=(str(ladder_path),),
            ladder_games=2,
            distill_games_paths=(str(jsonl),),
            val_games_paths=(str(jsonl),),
            val_min_rating=2200.0,
            val_fraction=0.35,
            val_every=1,
            checkpoint_dir=str(tmp_path / "ckpt"),
            train_device="cpu",
        ),
        selfplay_config=SelfPlayConfig(
            num_simulations=4,
            fast_simulations=2,
            full_search_prob=1.0,
            max_plies=8,
            expansions="mlp",
        ),
    )

    # Validation game IDs were automatically excluded from distillation
    assert len(trainer._val_samples) > 0
    assert len(trainer._distill_samples) > 0
    assert trainer._val_stats["games_used"] + trainer._distill_stats["games_used"] == 15

    history = trainer.run()
    assert len(history) == 1
    m = history[0]
    assert m.validation_result is not None
    assert m.validation_result.num_positions == len(trainer._val_samples)
    assert m.benchmark_result is not None
    assert len(m.benchmark_result.ladder_results) == 1
    assert m.selfplay_seconds >= 0.0
    assert m.train_seconds >= 0.0
    assert m.checkpoint_seconds >= 0.0
    assert m.best_model_iteration == 1

    # Verify metrics.jsonl serialized cleanly
    logged = json.loads((tmp_path / "ckpt" / "metrics.jsonl").read_text(encoding="utf-8").strip())
    assert logged["validation_result"]["num_positions"] == len(trainer._val_samples)
    assert len(logged["benchmark_result"]["ladder_results"]) == 1
    assert "selfplay_seconds" in logged

