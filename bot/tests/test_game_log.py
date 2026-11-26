"""Tests for JSONL finished-game recording and MCTS blindspot metadata."""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path
from typing import Any

from alphahive.core.types import Action, PieceType
from alphahive_bot.config import BotConfig
from alphahive_bot.game_log import GameLogRecorder
from alphahive_bot.game_session import build_game_config, parse_game_payload
from alphahive_bot.model_engine import MoveStats
from alphahive_bot.runner import BotRunner
from alphahive_bot.uhp import replay_history


def test_game_log_has_no_forbidden_imports() -> None:
    path = Path(__file__).resolve().parents[1] / "src" / "alphahive_bot" / "game_log.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    forbidden = ("alphahive.training", "alphahive.engine", "alphahive.web")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden), f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(forbidden), f"Forbidden import: {node.module}"


def _sample_finished_game(
    *,
    game_id: str = "g-42",
    game_status: Any = None,
    conclusion: str = "QueenSurrounded",
    history: list[list[str]] | None = None,
) -> dict[str, Any]:
    if game_status is None:
        game_status = {"Finished": {"Winner": "Black"}}
    if history is None:
        history = [["wA1", ""], ["bQ", "wA1-"], ["wQ", "-wA1"], ["bA1", "bQ-"]]
    return {
        "game_id": game_id,
        "turn": len(history),
        "finished": True,
        "game_type": "Base",
        "tournament_queen_rule": True,
        "current_player_id": "u-bot",
        "white_player": {"uid": "u-bot", "username": "AlphaHive"},
        "black_player": {"uid": "u-opp", "username": "StrongHuman"},
        "white_rating": 1520.0,
        "black_rating": 1810.0,
        "rated": False,
        "time_mode": "RealTime",
        "time_base": 300,
        "time_increment": 3,
        "game_status": game_status,
        "conclusion": conclusion,
        "history": history,
    }


def test_bot_result_parsing() -> None:
    loss_game = parse_game_payload(_sample_finished_game(game_status={"Finished": {"Winner": "Black"}}))
    assert loss_game.bot_result("u-bot") == "loss"
    assert loss_game.bot_result("u-opp") == "win"

    draw_game = parse_game_payload(_sample_finished_game(game_status={"Finished": "Draw"}))
    assert draw_game.bot_result("u-bot") == "draw"

    win_game = parse_game_payload(_sample_finished_game(game_status={"Finished": {"Winner": "White"}}))
    assert win_game.bot_result("u-bot") == "win"


def test_recorder_writes_replayable_jsonl_and_deduplicates(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "online_games.jsonl"
    rec = GameLogRecorder(log_file)

    rec.record_bot_move(
        "g-42",
        turn=0,
        move="wA1",
        stats=MoveStats(
            action=Action.place(PieceType.ANT, (0, 0)),
            simulations=100,
            elapsed_s=0.45,
            q_value=0.62,
            top_moves=[("PLACE(A -> (0, 0))", 0.72, 72, 0.62)],
        ),
    )
    rec.record_bot_move(
        "g-42",
        turn=2,
        move="wQ -wA1",
        stats=MoveStats(
            action=Action.place(PieceType.QUEEN, (-1, 0)),
            simulations=120,
            elapsed_s=0.52,
            q_value=-0.41,
            top_moves=[("PLACE(Q -> (-1, 0))", 0.55, 66, -0.41)],
        ),
    )

    game = parse_game_payload(_sample_finished_game())
    first = rec.record_finished_game(
        game,
        my_uid="u-bot",
        my_username="AlphaHive",
        model_path=Path("checkpoints_v2/best_model.pt"),
    )
    second = rec.record_finished_game(
        game,
        my_uid="u-bot",
        my_username="AlphaHive",
        model_path=Path("checkpoints_v2/best_model.pt"),
    )

    assert first is not None
    assert second is None  # Deduplicated

    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])

    assert row["game_id"] == "g-42"
    assert row["bot_color"] == "White"
    assert row["bot_result"] == "loss"
    assert row["conclusion"] == "QueenSurrounded"
    assert row["max_bot_q"] == 0.62
    assert row["min_bot_q"] == -0.41
    assert row["final_bot_q"] == -0.41
    assert row["white_rating"] == 1520.0
    assert row["black_rating"] == 1810.0
    assert len(row["bot_moves"]) == 2

    # Verify the logged history replays cleanly back into AlphaHive GameState
    tracker = replay_history(row["history"], config=build_game_config(game))
    assert tracker.state.ply == row["turn"] == 4


def test_runner_logs_finished_game_to_jsonl(tmp_path: Path) -> None:
    log_file = tmp_path / "online_games.jsonl"

    class FakeBot:
        def __init__(self, incoming: list[dict[str, Any]]) -> None:
            self._incoming = list(incoming)
            self.played: list[tuple[str, str, int | None]] = []

        async def connect(self) -> dict[str, Any]:
            return {"uid": "u-bot", "username": "AlphaHive"}

        async def close(self) -> None:
            pass

        async def get_ongoing_games(self) -> None:
            pass

        async def get_pending_games(self) -> None:
            pass

        async def resync(self) -> None:
            pass

        async def play(self, game_id: str, notation: str, turn: int | None = None) -> None:
            self.played.append((game_id, notation, turn))

        async def messages(self):
            for item in self._incoming:
                yield item
                await asyncio.sleep(0.02)

    class StubEngine:
        def choose_move(self, state, **kwargs):
            action = state.legal_actions()[0]
            return action, MoveStats(
                action=action,
                simulations=40,
                elapsed_s=0.1,
                q_value=0.58,
                top_moves=[(str(action), 1.0, 40, 0.58)],
            )

    turn0_game = _sample_finished_game(game_id="g-live", history=[])
    turn0_game["finished"] = False
    turn0_game["turn"] = 0
    turn0_game["game_status"] = "InProgress"

    finished_game = _sample_finished_game(
        game_id="g-live",
        game_status={"Finished": {"Winner": "Black"}},
        conclusion="QueenSurrounded",
        history=[["wA1", ""], ["bQ", "wA1-"]],
    )

    fake_bot = FakeBot(
        [
            {"Game": {"Reaction": {"game_id": "g-live", "game": turn0_game}}},
            {"Game": {"Reaction": {"game_id": "g-live", "game": finished_game}}},
        ]
    )

    cfg = BotConfig(
        model_path=Path("checkpoints_v2/best_model.pt"),
        email="bot@example.com",
        password="pw",
        game_log_path=log_file,
    )
    runner = BotRunner(
        cfg,
        StubEngine(),
        bot_factory=lambda *_: fake_bot,
        token_fetcher=lambda *_: "tok",
    )

    asyncio.run(runner.run_once())

    assert len(fake_bot.played) == 1
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["game_id"] == "g-live"
    assert row["bot_result"] == "loss"
    assert row["max_bot_q"] == 0.58
    assert len(row["bot_moves"]) == 1
