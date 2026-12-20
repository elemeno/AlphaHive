"""Unit tests for middlegame turning-point calibration benchmark and seed targeting."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from alphahive.nn.model import GNNConfig, HiveGNN
from alphahive.training.seed_games import _choose_candidate_plies
from alphahive.training.turning_point_eval import (
    evaluate_turning_points,
    find_loss_turning_point_ply,
    load_turning_point_samples,
)


def _make_loss_record(game_id: str) -> dict:
    # 18-ply valid MLP sequence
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
        ["wS1", "/wA1"],
        ["bS1", "bA1\\"],
        ["wL", "\\wB1"],
        ["bL", "bB1/"],
        ["wG2", "-wM"],
        ["bG2", "bM-"],
        ["wA2", "/wS1"],
        ["bA2", "bS1\\"],
    ]
    bot_moves = [
        {"turn": 0, "q_value": 0.10, "simulations": 500},
        {"turn": 2, "q_value": 0.15, "simulations": 500},
        {"turn": 4, "q_value": 0.05, "simulations": 500},
        {"turn": 6, "q_value": -0.35, "simulations": 500},  # transient dip
        {"turn": 8, "q_value": 0.02, "simulations": 500},   # recovered
        {"turn": 10, "q_value": -0.32, "simulations": 500}, # sustained turning point!
        {"turn": 12, "q_value": -0.60, "simulations": 500},
        {"turn": 14, "q_value": -0.90, "simulations": 500},
        {"turn": 16, "q_value": 0.00, "simulations": 1, "shortcut": "only_safe_mate1"},  # ignored!
    ]
    return {
        "game_id": game_id,
        "game_type": "MLP",
        "tournament_queen_rule": True,
        "bot_result": "loss",
        "bot_color": "White",
        "history": history,
        "bot_moves": bot_moves,
    }


def test_find_turning_point_ignores_shortcuts_and_transient_dips() -> None:
    rec = _make_loss_record("tp-1")
    # Turn 16 shortcut (sims=1) is ignored; turn 6 was transient; turn 10 is sustained <= -0.30
    assert find_loss_turning_point_ply(rec) == 10

    plies = _choose_candidate_plies(rec)
    # Must include tp - 4 (ply 6) and pre-defeat offsets (e.g. 18-4=14, 18-6=12, 18-10=8)
    assert 6 in plies
    assert 8 in plies
    assert 12 in plies
    assert 14 in plies


def test_load_and_evaluate_turning_point_samples(tmp_path: Path) -> None:
    jsonl = tmp_path / "online.jsonl"
    jsonl.write_text(json.dumps(_make_loss_record("tp-eval-1")) + "\n", encoding="utf-8")

    samples, heldout_ids, stats = load_turning_point_samples(
        jsonl,
        expansions="mlp",
        val_fraction=1.0,
        offsets_bot_moves=(1, 2, 3),
    )
    assert "tp-eval-1" in heldout_ids
    assert stats["games_used"] == 1
    assert len(samples) >= 2
    assert all(s.turning_point_ply == 10 for s in samples)

    torch.manual_seed(0)
    model = HiveGNN(GNNConfig(hidden_dim=16, num_layers=1))
    res = evaluate_turning_points(model, samples, device="cpu", batch_size=8)
    assert res.num_games == 1
    assert res.num_positions == len(samples)
    assert -1.0 <= res.mean_pred_value <= 1.0
    assert res.value_mse >= 0.0
    assert 0.0 <= res.over_optimism_rate <= 1.0


def test_queen_safety_auxiliary_head_trains_and_reloads(tmp_path: Path) -> None:
    import numpy as np

    from alphahive.core.state import GameState
    from alphahive.core.types import Action, PieceType
    from alphahive.nn.features import encode_actions, encode_state
    from alphahive.training.buffer import TrainingSample
    from alphahive.training.trainer import load_checkpoint, save_checkpoint, train_step

    torch.manual_seed(0)
    model = HiveGNN(GNNConfig(hidden_dim=16, num_layers=1, use_queen_safety_head=True))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    st = GameState()
    st.apply_action(Action.place(PieceType.QUEEN, (0, 0)))
    st.apply_action(Action.place(PieceType.QUEEN, (1, 0)))
    g = encode_state(st)
    acts = st.legal_actions()
    a = encode_actions(g, acts)
    pi = np.full(len(acts), 1.0 / len(acts), dtype=np.float32)

    stats = train_step(model, opt, [TrainingSample(g, a, pi, 1.0)], "cpu")
    assert stats["loss"] > stats["policy_loss"] + stats["value_loss"]
    assert model._last_queen_safety_logits is not None
    assert model._last_queen_safety_logits.shape == (1, 4)

    ckpt = tmp_path / "qs.pt"
    save_checkpoint(ckpt, model, iteration=1)
    loaded, _ = load_checkpoint(ckpt, device="cpu")
    assert loaded.config.use_queen_safety_head is True
