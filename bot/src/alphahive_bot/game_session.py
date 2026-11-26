"""Game payload parsing and per-game session tracking for hivegame.com."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from alphahive.core.types import GameConfig


def parse_rust_duration(value: Any) -> float | None:
    """Parse a Rust ``std::time::Duration`` serde JSON object or numeric seconds."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict) and "secs" in value:
        secs = value.get("secs", 0)
        nanos = value.get("nanos", 0)
        if isinstance(secs, bool) or isinstance(nanos, bool):
            return None
        return float(secs) + float(nanos) / 1_000_000_000.0
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


@dataclass(frozen=True)
class ParsedGame:
    """Normalized representation of a hivegame.com game payload."""

    game_id: str
    turn: int
    finished: bool
    game_type: str
    tournament_queen_rule: bool
    current_player_id: str
    white_uid: str
    black_uid: str
    white_username: str
    black_username: str
    history: tuple[tuple[str, str], ...]
    time_mode: str
    time_base: int | None
    time_increment: int | None
    white_time_left_s: float | None
    black_time_left_s: float | None
    rated: bool
    game_status: Any = None
    conclusion: str | None = None
    white_rating: float | None = None
    black_rating: float | None = None

    def my_color(self, my_uid: str) -> str | None:
        """Return ``"White"``, ``"Black"``, or ``None`` if ``my_uid`` is not a player."""
        if my_uid == self.white_uid:
            return "White"
        if my_uid == self.black_uid:
            return "Black"
        return None

    def my_time_left_s(self, my_uid: str) -> float | None:
        """Return remaining clock seconds for ``my_uid`` (or ``None`` if untimed/unknown)."""
        color = self.my_color(my_uid)
        if color == "White":
            return self.white_time_left_s
        if color == "Black":
            return self.black_time_left_s
        return None

    def opponent_username(self, my_uid: str) -> str:
        """Return the opponent's username for ``my_uid``."""
        color = self.my_color(my_uid)
        if color == "White":
            return self.black_username
        if color == "Black":
            return self.white_username
        return ""

    def bot_result(self, my_uid: str) -> str:
        """Return ``"win"``, ``"loss"``, ``"draw"``, or ``"unknown"`` for ``my_uid``."""
        if not self.finished:
            return "in_progress"
        my_color = self.my_color(my_uid)
        if my_color is None:
            return "unknown"

        status = self.game_status
        winner: str | None = None
        is_draw = False

        if isinstance(status, dict) and "Finished" in status:
            fin = status["Finished"]
            if fin == "Draw":
                is_draw = True
            elif isinstance(fin, dict) and "Winner" in fin:
                winner = str(fin["Winner"])
            elif isinstance(fin, str) and fin in ("White", "Black"):
                winner = fin
        elif isinstance(status, str):
            low = status.lower()
            if "draw" in low:
                is_draw = True
            elif "white" in low:
                winner = "White"
            elif "black" in low:
                winner = "Black"

        if is_draw:
            return "draw"
        if winner is not None:
            return "win" if winner.lower() == my_color.lower() else "loss"
        return "unknown"


def _extract_player(raw: dict[str, Any], side: str) -> tuple[str, str]:
    """Extract ``(uid, username)`` for ``"white"`` or ``"black"`` from a game dict."""
    for key in (f"{side}_player", side):
        obj = raw.get(key)
        if isinstance(obj, dict):
            uid = str(obj.get("uid") or obj.get("id") or "")
            username = str(obj.get("username") or "")
            return uid, username

    uid = str(raw.get(f"{side}_uid") or raw.get(f"{side}_id") or "")
    username = str(raw.get(f"{side}_username") or "")
    return uid, username


def _parse_history(raw_history: Any) -> tuple[tuple[str, str], ...]:
    if not raw_history:
        return ()
    entries: list[tuple[str, str]] = []
    for item in raw_history:
        if isinstance(item, (list, tuple)):
            if len(item) >= 2:
                entries.append((str(item[0]), str(item[1])))
            elif len(item) == 1:
                entries.append((str(item[0]), ""))
        elif isinstance(item, str):
            parts = item.strip().split(None, 1)
            if len(parts) == 2:
                entries.append((parts[0], parts[1]))
            elif len(parts) == 1:
                entries.append((parts[0], ""))
    return tuple(entries)


def normalize_game_type(raw_game_type: Any) -> str:
    """Normalize server game_type strings (e.g. ``"Base+MLP"`` -> ``"MLP"``)."""
    gt = str(raw_game_type or "Base").strip()
    if gt.upper() in ("MLP", "BASE+MLP"):
        return "MLP"
    if gt.lower() == "base":
        return "Base"
    return gt


def parse_game_payload(payload: dict[str, Any]) -> ParsedGame:
    """Parse either a raw ``GameResponse`` or a ``GameActionResponse`` (``Game.Reaction``)."""
    raw: dict[str, Any] = payload
    if isinstance(payload.get("game"), dict):
        raw = payload["game"]

    game_id = str(raw.get("id") or raw.get("game_id") or payload.get("game_id") or "")
    turn = int(raw.get("turn", 0))
    finished = bool(raw.get("finished", False))
    game_type = normalize_game_type(raw.get("game_type", "Base"))
    tournament_queen_rule = bool(raw.get("tournament_queen_rule", False))
    current_player_id = str(raw.get("current_player_id") or "")

    white_uid, white_username = _extract_player(raw, "white")
    black_uid, black_username = _extract_player(raw, "black")

    history = _parse_history(raw.get("history"))

    time_mode = str(raw.get("time_mode", "Untimed"))
    raw_base = raw.get("time_base")
    time_base = int(raw_base) if raw_base is not None and not isinstance(raw_base, bool) else None
    raw_inc = raw.get("time_increment")
    time_increment = int(raw_inc) if raw_inc is not None and not isinstance(raw_inc, bool) else None

    white_time_left_s = parse_rust_duration(
        raw["white_time_left"] if "white_time_left" in raw else raw.get("white_time_left_s")
    )
    black_time_left_s = parse_rust_duration(
        raw["black_time_left"] if "black_time_left" in raw else raw.get("black_time_left_s")
    )
    rated = bool(raw.get("rated", False))
    game_status = raw.get("game_status")
    raw_conclusion = raw.get("conclusion")
    conclusion = str(raw_conclusion) if raw_conclusion is not None else None
    raw_w_rating = raw.get("white_rating")
    white_rating = (
        float(raw_w_rating)
        if isinstance(raw_w_rating, (int, float)) and not isinstance(raw_w_rating, bool)
        else None
    )
    raw_b_rating = raw.get("black_rating")
    black_rating = (
        float(raw_b_rating)
        if isinstance(raw_b_rating, (int, float)) and not isinstance(raw_b_rating, bool)
        else None
    )

    return ParsedGame(
        game_id=game_id,
        turn=turn,
        finished=finished,
        game_type=game_type,
        tournament_queen_rule=tournament_queen_rule,
        current_player_id=current_player_id,
        white_uid=white_uid,
        black_uid=black_uid,
        white_username=white_username,
        black_username=black_username,
        history=history,
        time_mode=time_mode,
        time_base=time_base,
        time_increment=time_increment,
        white_time_left_s=white_time_left_s,
        black_time_left_s=black_time_left_s,
        rated=rated,
        game_status=game_status,
        conclusion=conclusion,
        white_rating=white_rating,
        black_rating=black_rating,
    )


def build_game_config(game: ParsedGame) -> GameConfig:
    """Build an AlphaHive ``GameConfig`` matching a hivegame.com ``ParsedGame``."""
    is_mlp = game.game_type == "MLP"
    return GameConfig(
        include_mosquito=is_mlp,
        include_ladybug=is_mlp,
        include_pillbug=is_mlp,
        tournament_rule_no_first_turn_queen=game.tournament_queen_rule,
    )


class GameSessionManager:
    """Tracks active games, in-flight searches, and submitted turns to prevent duplicate moves."""

    def __init__(
        self,
        my_uid: str,
        allowed_game_types: Iterable[str] = ("Base", "MLP"),
    ) -> None:
        self.my_uid: str = my_uid
        self.allowed_game_types: frozenset[str] = frozenset(allowed_game_types)
        self.active_games: dict[str, ParsedGame] = {}
        self.in_flight: dict[str, int] = {}
        self.submitted: dict[str, int] = {}

    def update_game(self, game: ParsedGame) -> None:
        """Record an updated game state, clearing stale submission markers as turns advance."""
        if game.finished:
            self.remove_game(game.game_id)
            return

        self.active_games[game.game_id] = game
        if game.turn > self.submitted.get(game.game_id, -1):
            self.submitted.pop(game.game_id, None)

    def remove_game(self, game_id: str) -> None:
        """Remove a finished or deleted game from all tracking tables."""
        self.active_games.pop(game_id, None)
        self.in_flight.pop(game_id, None)
        self.submitted.pop(game_id, None)

    def should_play(self, game: ParsedGame) -> bool:
        """Return True iff it is our turn, the game is supported, and we have not started/sent it."""
        if game.finished:
            return False
        if game.game_type not in self.allowed_game_types:
            return False
        if game.current_player_id != self.my_uid:
            return False
        if self.in_flight.get(game.game_id) == game.turn:
            return False
        if self.submitted.get(game.game_id) == game.turn:
            return False
        return True

    def mark_in_flight(self, game_id: str, turn: int) -> None:
        """Mark a search as currently running for ``(game_id, turn)``."""
        self.in_flight[game_id] = turn

    def clear_in_flight(self, game_id: str, turn: int) -> None:
        """Clear the in-flight marker if it still matches ``turn``."""
        if self.in_flight.get(game_id) == turn:
            del self.in_flight[game_id]

    def mark_submitted(self, game_id: str, turn: int) -> None:
        """Record that a move was sent for ``(game_id, turn)`` and clear in-flight."""
        self.submitted[game_id] = turn
        self.clear_in_flight(game_id, turn)

    def handle_game_error(self, game_id: str, reason: str) -> None:
        """Clear in-flight and submitted state for ``game_id`` after an ``Err.Game`` refusal."""
        del reason  # Reason is logged by the caller; state reset applies to any game refusal.
        self.in_flight.pop(game_id, None)
        self.submitted.pop(game_id, None)

    def active_game_count(self) -> int:
        """Return the number of currently tracked unfinished games."""
        return len(self.active_games)
