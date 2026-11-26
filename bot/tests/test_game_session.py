"""Unit tests for game_session.py."""

from __future__ import annotations

from typing import Any

import pytest

from alphahive_bot.game_session import (
    GameSessionManager,
    ParsedGame,
    build_game_config,
    parse_game_payload,
    parse_rust_duration,
)


def _sample_game_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "game-123",
        "turn": 2,
        "finished": False,
        "game_type": "Base",
        "tournament_queen_rule": False,
        "current_player_id": "uid-white",
        "white_player": {"uid": "uid-white", "username": "AlphaBot"},
        "black_player": {"uid": "uid-black", "username": "HumanPlayer"},
        "history": [["wA1", ""], ["bQ", "wA1-"]],
        "time_mode": "RealTime",
        "time_base": 300,
        "time_increment": 3,
        "white_time_left": {"secs": 295, "nanos": 500_000_000},
        "black_time_left": {"secs": 298, "nanos": 250_000_000},
        "rated": True,
    }
    base.update(overrides)
    return base


def test_parse_rust_duration() -> None:
    assert parse_rust_duration({"secs": 120, "nanos": 500_000_000}) == pytest.approx(120.5)
    assert parse_rust_duration({"secs": 0, "nanos": 0}) == 0.0
    assert parse_rust_duration(42) == 42.0
    assert parse_rust_duration(12.75) == 12.75
    assert parse_rust_duration("33.5") == 33.5
    assert parse_rust_duration(None) is None
    assert parse_rust_duration(True) is None
    assert parse_rust_duration({"secs": True, "nanos": 0}) is None
    assert parse_rust_duration("not-a-number") is None
    assert parse_rust_duration({"other": 1}) is None


def test_parse_raw_game_response() -> None:
    raw = _sample_game_dict()
    game = parse_game_payload(raw)

    assert isinstance(game, ParsedGame)
    assert game.game_id == "game-123"
    assert game.turn == 2
    assert game.finished is False
    assert game.game_type == "Base"
    assert game.tournament_queen_rule is False
    assert game.current_player_id == "uid-white"
    assert game.white_uid == "uid-white"
    assert game.black_uid == "uid-black"
    assert game.white_username == "AlphaBot"
    assert game.black_username == "HumanPlayer"
    assert game.history == (("wA1", ""), ("bQ", "wA1-"))
    assert game.time_mode == "RealTime"
    assert game.time_base == 300
    assert game.time_increment == 3
    assert game.white_time_left_s == pytest.approx(295.5)
    assert game.black_time_left_s == pytest.approx(298.25)
    assert game.rated is True

    assert game.my_color("uid-white") == "White"
    assert game.my_color("uid-black") == "Black"
    assert game.my_color("uid-other") is None
    assert game.my_time_left_s("uid-white") == pytest.approx(295.5)
    assert game.my_time_left_s("uid-black") == pytest.approx(298.25)
    assert game.my_time_left_s("uid-other") is None
    assert game.opponent_username("uid-white") == "HumanPlayer"
    assert game.opponent_username("uid-black") == "AlphaBot"
    assert game.opponent_username("uid-other") == ""


def test_parse_reaction_payload_unwraps_game() -> None:
    reaction = {
        "game_action": {"Turn": {"piece": "bQ"}},
        "game": _sample_game_dict(id="game-react", turn=4, game_type="MLP", tournament_queen_rule=True),
    }
    game = parse_game_payload(reaction)
    assert game.game_id == "game-react"
    assert game.turn == 4
    assert game.game_type == "MLP"
    assert game.tournament_queen_rule is True


def test_parse_flat_player_fields() -> None:
    raw = {
        "game_id": "flat-1",
        "turn": 0,
        "finished": False,
        "game_type": "Base",
        "tournament_queen_rule": False,
        "current_player_id": "u1",
        "white_uid": "u1",
        "black_uid": "u2",
        "white_username": "w_user",
        "black_username": "b_user",
        "history": [],
        "time_mode": "Untimed",
        "time_base": None,
        "time_increment": None,
        "white_time_left_s": None,
        "black_time_left_s": None,
        "rated": False,
    }
    game = parse_game_payload(raw)
    assert game.game_id == "flat-1"
    assert game.my_color("u1") == "White"
    assert game.opponent_username("u1") == "b_user"
    assert game.white_time_left_s is None


def test_build_game_config() -> None:
    base_game = parse_game_payload(_sample_game_dict(game_type="Base", tournament_queen_rule=False))
    base_cfg = build_game_config(base_game)
    assert base_cfg.include_mosquito is False
    assert base_cfg.include_ladybug is False
    assert base_cfg.include_pillbug is False
    assert base_cfg.tournament_rule_no_first_turn_queen is False

    mlp_game = parse_game_payload(_sample_game_dict(game_type="MLP", tournament_queen_rule=True))
    mlp_cfg = build_game_config(mlp_game)
    assert mlp_cfg.include_mosquito is True
    assert mlp_cfg.include_ladybug is True
    assert mlp_cfg.include_pillbug is True
    assert mlp_cfg.tournament_rule_no_first_turn_queen is True


def test_session_manager_duplicate_turn_suppression_and_lifecycle() -> None:
    mgr = GameSessionManager("uid-white", allowed_game_types=("Base", "MLP"))

    g = parse_game_payload(_sample_game_dict(turn=2, current_player_id="uid-white"))
    mgr.update_game(g)
    assert mgr.active_game_count() == 1
    assert mgr.should_play(g) is True

    # Mark in-flight -> duplicate notification at same turn must be suppressed
    mgr.mark_in_flight(g.game_id, g.turn)
    assert mgr.should_play(g) is False

    # Mark submitted -> clears in-flight, keeps turn suppressed
    mgr.mark_submitted(g.game_id, g.turn)
    assert g.game_id not in mgr.in_flight
    assert mgr.should_play(g) is False

    # Opponent's turn at turn=3 -> clears old submitted marker, not our turn
    g_opp = parse_game_payload(_sample_game_dict(turn=3, current_player_id="uid-black"))
    mgr.update_game(g_opp)
    assert g.game_id not in mgr.submitted
    assert mgr.should_play(g_opp) is False

    # Finished game removes all state
    g_done = parse_game_payload(_sample_game_dict(turn=4, finished=True))
    mgr.update_game(g_done)
    assert mgr.active_game_count() == 0
    assert mgr.should_play(g_done) is False


def test_session_manager_disallowed_game_type() -> None:
    mgr = GameSessionManager("uid-white", allowed_game_types=("Base",))
    mlp_game = parse_game_payload(_sample_game_dict(game_type="MLP", current_player_id="uid-white"))
    mgr.update_game(mlp_game)
    assert mgr.should_play(mlp_game) is False


def test_session_manager_shutout_turn_plus_two() -> None:
    """When our move shuts out the opponent, the server jumps turn by +2 and ends history with pass."""
    mgr = GameSessionManager("uid-white")
    g4 = parse_game_payload(_sample_game_dict(turn=4, current_player_id="uid-white"))
    mgr.update_game(g4)
    assert mgr.should_play(g4) is True

    mgr.mark_in_flight(g4.game_id, 4)
    mgr.mark_submitted(g4.game_id, 4)
    assert mgr.should_play(g4) is False

    # Server sends Reaction with turn=6 (turn + 2), history ending with ["pass", ""], still our turn
    g6 = parse_game_payload(
        _sample_game_dict(
            turn=6,
            current_player_id="uid-white",
            history=[["wA1", ""], ["bQ", "wA1-"], ["wQ", "-wA1"], ["bA1", "bQ-"], ["wA1", "bA1-"], ["pass", ""]],
        )
    )
    mgr.update_game(g6)
    assert mgr.should_play(g6) is True


def test_session_manager_err_game_recovery() -> None:
    mgr = GameSessionManager("uid-white")
    g = parse_game_payload(_sample_game_dict(turn=2, current_player_id="uid-white"))
    mgr.update_game(g)
    mgr.mark_in_flight(g.game_id, 2)
    mgr.mark_submitted(g.game_id, 2)
    assert mgr.should_play(g) is False

    # Err.Game clears both in_flight and submitted so we can recover/retry
    mgr.handle_game_error(g.game_id, "Invalid action: stale turn")
    assert mgr.should_play(g) is True

    # Also clears active in_flight if error arrived mid-search
    mgr.mark_in_flight(g.game_id, 2)
    mgr.handle_game_error(g.game_id, "Unable to complete request")
    assert mgr.should_play(g) is True
