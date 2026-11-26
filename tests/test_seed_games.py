"""Tests for seeding self-play games from online_games.jsonl loss positions."""

from __future__ import annotations

import json
import random
from pathlib import Path

from alphahive.core.types import GameConfig
from alphahive.nn.model import GNNConfig, HiveGNN
from alphahive.training.seed_games import load_seed_candidates, sample_seed_state
from alphahive.training.selfplay import SelfPlayConfig, run_self_play_game


def _write_sample_jsonl(path: Path) -> None:
    history = [
        ["wG1", ""],
        ["bA1", "wG1-"],
        ["wB1", "\\wG1"],
        ["bQ", "bA1-"],
        ["wQ", "-wG1"],
        ["bB1", "bQ/"],
        ["wP", "/wQ"],
        ["bM", "bB1-"],
        ["wM", "wB1/"],
        ["bL", "bM\\"],
    ]
    records = [
        {
            "game_id": "mlp-loss-1",
            "game_type": "MLP",
            "tournament_queen_rule": True,
            "conclusion": "Board",
            "bot_result": "loss",
            "history": history,
            "bot_moves": [
                {"turn": 4, "q_value": 0.65},
                {"turn": 6, "q_value": 0.72},
                {"turn": 8, "q_value": -0.45},
            ],
        },
        {
            "game_id": "mlp-win-1",
            "game_type": "MLP",
            "tournament_queen_rule": True,
            "conclusion": "Board",
            "bot_result": "win",
            "history": history,
            "bot_moves": [],
        },
        {
            "game_id": "mlp-timeout-1",
            "game_type": "MLP",
            "tournament_queen_rule": True,
            "conclusion": "Timeout",
            "bot_result": "loss",
            "history": history,
            "bot_moves": [],
        },
        {
            "game_id": "base-loss-1",
            "game_type": "Base",
            "tournament_queen_rule": True,
            "conclusion": "Board",
            "bot_result": "loss",
            "history": history[:8],
            "bot_moves": [],
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")


def test_load_seed_candidates_filters_expansions_conclusion_and_losses(tmp_path: Path) -> None:
    log_path = tmp_path / "online_games.jsonl"
    _write_sample_jsonl(log_path)

    mlp_cfg = GameConfig.from_expansions("mlp")
    cands = load_seed_candidates(log_path, mlp_cfg, losses_only=True)
    assert [c.game_id for c in cands] == ["mlp-loss-1"]
    assert 6 in cands[0].candidate_plies  # Cliff turn included
    assert 4 in cands[0].candidate_plies  # Offset before cliff included

    all_mlp = load_seed_candidates(log_path, mlp_cfg, losses_only=False)
    assert [c.game_id for c in all_mlp] == ["mlp-loss-1", "mlp-win-1"]


def test_sample_seed_state_and_seeded_selfplay(tmp_path: Path) -> None:
    log_path = tmp_path / "online_games.jsonl"
    _write_sample_jsonl(log_path)

    mlp_cfg = GameConfig.from_expansions("mlp", max_plies=30)
    rng = random.Random(7)
    state = sample_seed_state(log_path, mlp_cfg, rng, losses_only=True)
    assert state is not None
    assert not state.is_terminal
    assert 4 <= state.ply <= 8

    model = HiveGNN(GNNConfig(hidden_dim=16, num_layers=1))
    samples, result, plies = run_self_play_game(
        model,
        config=SelfPlayConfig(
            num_simulations=4,
            fast_simulations=2,
            full_search_prob=1.0,
            max_plies=16,
            expansions="mlp",
            seed_games_path=str(log_path),
            seed_game_prob=1.0,
        ),
        seed=42,
    )
    assert len(samples) > 0
    assert plies >= state.ply


def test_endgame_seeding_filters_stage_rating_and_evaluates(tmp_path: Path) -> None:
    from alphahive.training.endgame_eval import evaluate_checkpoint_endgames

    # 20-ply valid MLP sequence
    history = [
        ["wG1", ""],
        ["bA1", "wG1-"],
        ["wB1", "\\wG1"],
        ["bQ", "bA1-"],
        ["wQ", "-wG1"],
        ["bB1", "bQ/"],
        ["wP", "/wQ"],
        ["bM", "bB1-"],
        ["wM", "wB1/"],
        ["bL", "bM\\"],
        ["wL", "wM/"],
        ["bG1", "bL-"],
        ["wA1", "-wP"],
        ["bG2", "bG1-"],
        ["wG2", "wL/"],
        ["bS1", "bG2-"],
        ["wS1", "-wA1"],
        ["bS2", "bS1-"],
        ["wA2", "-wS1"],
        ["bP", "bS2-"],
    ]
    records = [
        {
            "game_id": "ko-1",
            "stage": "knockout",
            "game_type": "MLP",
            "tournament_queen_rule": True,
            "conclusion": "Board",
            "winner": "White",
            "white_rating": 2010.0,
            "black_rating": 1980.0,
            "history": history,
        },
        {
            "game_id": "rr-strong",
            "stage": "round-robin",
            "game_type": "MLP",
            "tournament_queen_rule": True,
            "conclusion": "Board",
            "winner": "Black",
            "white_rating": 1850.0,
            "black_rating": 1820.0,
            "history": history,
        },
        {
            "game_id": "qual-weak",
            "stage": "qualifier",
            "game_type": "MLP",
            "tournament_queen_rule": True,
            "conclusion": "Board",
            "winner": "White",
            "white_rating": 1400.0,
            "black_rating": 1450.0,
            "history": history,
        },
    ]
    log_path = tmp_path / "wc2026.jsonl"
    log_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    mlp_cfg = GameConfig.from_expansions("mlp", max_plies=200)
    cands = load_seed_candidates(
        log_path,
        mlp_cfg,
        losses_only=False,
        min_rating=1750.0,
        exclude_stages=("knockout",),
        endgame_only=True,
    )
    assert [c.game_id for c in cands] == ["rr-strong"]
    assert all(10 <= p <= 18 for p in cands[0].candidate_plies)

    model = HiveGNN(GNNConfig(hidden_dim=16, num_layers=1))
    res = evaluate_checkpoint_endgames(
        model,
        log_path,
        stages=("knockout",),
        offsets=(3, 4),
        device="cpu",
    )
    assert res.num_games == 1
    assert res.num_positions == 2
    assert res.overall.winner_positions == 1


def test_dual_seed_sources_online_and_wc_endgames(tmp_path: Path) -> None:
    online_path = tmp_path / "online.jsonl"
    _write_sample_jsonl(online_path)

    wc_history = [
        ["wG1", ""], ["bA1", "wG1-"], ["wB1", "\\wG1"], ["bQ", "bA1-"],
        ["wQ", "-wG1"], ["bB1", "bQ/"], ["wP", "/wQ"], ["bM", "bB1-"],
        ["wM", "wB1/"], ["bL", "bM\\"], ["wL", "wM/"], ["bG1", "bL-"],
        ["wA1", "-wP"], ["bG2", "bG1-"], ["wG2", "wL/"], ["bS1", "bG2-"],
        ["wS1", "-wA1"], ["bS2", "bS1-"], ["wA2", "-wS1"], ["bP", "bS2-"],
    ]
    wc_path = tmp_path / "wc2026.jsonl"
    wc_path.write_text(
        json.dumps(
            {
                "game_id": "rr-1",
                "stage": "round-robin",
                "game_type": "MLP",
                "tournament_queen_rule": True,
                "conclusion": "Board",
                "winner": "White",
                "white_rating": 1900.0,
                "black_rating": 1850.0,
                "history": wc_history,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    model = HiveGNN(GNNConfig(hidden_dim=16, num_layers=1))
    # Force secondary endgame slot (primary=0.0, endgame=1.0)
    samples, _result, plies = run_self_play_game(
        model,
        config=SelfPlayConfig(
            num_simulations=4,
            fast_simulations=2,
            full_search_prob=0.1,
            max_plies=30,
            expansions="mlp",
            seed_games_path=str(online_path),
            seed_game_prob=0.0,
            endgame_seed_games_path=str(wc_path),
            endgame_seed_prob=1.0,
            endgame_seed_min_rating=1750.0,
            endgame_seed_exclude_stages=("knockout",),
            endgame_seed_full_search_prob=1.0,
        ),
        seed=11,
    )
    assert len(samples) > 0
    assert plies >= 10
