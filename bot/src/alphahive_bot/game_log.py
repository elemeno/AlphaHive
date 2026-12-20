"""Append-only JSONL recorder for finished online games and per-turn MCTS evaluations."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from alphahive_bot.game_session import ParsedGame
from alphahive_bot.model_engine import MoveStats

logger = logging.getLogger(__name__)


class GameLogRecorder:
    """Records per-turn bot evaluations and writes one JSONL record per finished game.

    Each JSONL line contains enough information to:
    1. Replay the exact game with ``UHPBoardTracker`` (``game_type``,
       ``tournament_queen_rule``, ``history``).
    2. Identify blindspots where the model thought it was winning but lost
       (``bot_result``, ``conclusion``, ``max_bot_q``, ``min_bot_q``,
       ``final_bot_q``, and per-turn ``bot_moves``).
    """

    def __init__(self, log_path: Path | None) -> None:
        self.log_path: Path | None = Path(log_path) if log_path is not None else None
        self._moves_by_game: dict[str, list[dict[str, Any]]] = {}
        self._logged_game_ids: set[str] = set()

    def record_bot_move(
        self,
        game_id: str,
        *,
        turn: int,
        move: str,
        stats: MoveStats,
        my_time_left_s: float | None = None,
        opp_time_left_s: float | None = None,
    ) -> None:
        """Buffer one bot move and its MCTS evaluation for ``game_id``."""
        if self.log_path is None:
            return
        entry: dict[str, Any] = {
            "turn": int(turn),
            "move": move,
            "q_value": round(float(stats.q_value), 6),
            "simulations": int(stats.simulations),
            "elapsed_s": round(float(stats.elapsed_s), 4),
            "top_moves": [
                {
                    "move": label,
                    "prob": round(float(prob), 4),
                    "visits": int(visits),
                    "q": round(float(q), 6),
                }
                for label, prob, visits, q in stats.top_moves
            ],
        }
        if stats.shortcut is not None:
            entry["shortcut"] = stats.shortcut
        if stats.decision_trace is not None:
            entry["decision_trace"] = stats.decision_trace
        if my_time_left_s is not None:
            entry["my_time_left_s"] = round(float(my_time_left_s), 2)
        if opp_time_left_s is not None:
            entry["opp_time_left_s"] = round(float(opp_time_left_s), 2)
        moves = self._moves_by_game.setdefault(game_id, [])
        # Replace if the same turn was somehow re-evaluated (e.g. after Err.Game retry).
        if moves and moves[-1]["turn"] == turn:
            moves[-1] = entry
        else:
            moves.append(entry)

    def record_finished_game(
        self,
        game: ParsedGame,
        *,
        my_uid: str,
        my_username: str,
        model_path: Path,
        model_iteration: int | None = None,
        model_sha256: str | None = None,
    ) -> dict[str, Any] | None:
        """Append a finished game record to ``self.log_path`` (deduplicated by ``game_id``)."""
        if self.log_path is None or not game.finished:
            return None
        if game.game_id in self._logged_game_ids:
            return None
        if game.my_color(my_uid) is None:
            return None

        bot_moves = self._moves_by_game.pop(game.game_id, [])
        q_values = [m["q_value"] for m in bot_moves]
        bot_result = game.bot_result(my_uid)

        record: dict[str, Any] = {
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "game_id": game.game_id,
            "game_type": game.game_type,
            "tournament_queen_rule": game.tournament_queen_rule,
            "rated": game.rated,
            "time_mode": game.time_mode,
            "time_base": game.time_base,
            "time_increment": game.time_increment,
            "model_path": str(model_path),
            "model_iteration": model_iteration,
            "model_sha256": model_sha256,
            "bot_uid": my_uid,
            "bot_username": my_username,
            "bot_color": game.my_color(my_uid),
            "white_username": game.white_username,
            "black_username": game.black_username,
            "white_rating": game.white_rating,
            "black_rating": game.black_rating,
            "turn": game.turn,
            "game_status": game.game_status,
            "conclusion": game.conclusion,
            "bot_result": bot_result,
            "max_bot_q": max(q_values) if q_values else None,
            "min_bot_q": min(q_values) if q_values else None,
            "final_bot_q": q_values[-1] if q_values else None,
            "history": [[piece, pos] for piece, pos in game.history],
            "bot_moves": bot_moves,
        }

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, separators=(",", ":")) + "\n")
            fh.flush()

        self._logged_game_ids.add(game.game_id)
        logger.info(
            "Logged finished game %s (%s, conclusion=%s, turns=%d, max_Q=%s, final_Q=%s) -> %s",
            game.game_id,
            bot_result,
            game.conclusion,
            game.turn,
            f"{record['max_bot_q']:+.3f}" if record["max_bot_q"] is not None else "n/a",
            f"{record['final_bot_q']:+.3f}" if record["final_bot_q"] is not None else "n/a",
            self.log_path,
        )
        return record

    def discard_game(self, game_id: str) -> None:
        """Drop buffered moves for a game that ended/disappeared without a finished payload."""
        self._moves_by_game.pop(game_id, None)
