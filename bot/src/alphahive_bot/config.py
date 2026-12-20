"""Configuration and pure-stdlib ``.env`` loader for the standalone hivegame.com bot."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

_DOUBLE_QUOTE_ESCAPES: dict[str, str] = {
    "n": "\n",
    "r": "\r",
    "t": "\t",
    '"': '"',
    "\\": "\\",
}


def _unescape_double_quoted(raw: str) -> str:
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == "\\" and i + 1 < n:
            nxt = raw[i + 1]
            if nxt in _DOUBLE_QUOTE_ESCAPES:
                out.append(_DOUBLE_QUOTE_ESCAPES[nxt])
                i += 2
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _parse_value(raw: str) -> str:
    val = raw.strip()
    if not val:
        return ""

    if val[0] == "'":
        end = val.find("'", 1)
        if end != -1:
            return val[1:end]
        return val[1:]

    if val[0] == '"':
        # Find the first unescaped closing double quote.
        i = 1
        while i < len(val):
            if val[i] == "\\" and i + 1 < len(val):
                i += 2
                continue
            if val[i] == '"':
                return _unescape_double_quoted(val[1:i])
            i += 1
        return _unescape_double_quoted(val[1:])

    # Unquoted value: strip inline comment when '#' is preceded by whitespace.
    for idx, ch in enumerate(val):
        if ch == "#" and idx > 0 and val[idx - 1].isspace():
            val = val[:idx].rstrip()
            break
    return val


def load_dotenv(path: str | Path, *, override: bool = False) -> dict[str, str]:
    """Parse a ``.env`` file using only the Python standard library.

    Supports blank lines, ``#`` comments, optional ``export `` prefixes, and
    single- or double-quoted values. Updates ``os.environ`` (respecting
    ``override``) and returns the parsed key/value dictionary. Returns ``{}``
    cleanly if the file does not exist.
    """
    env_path = Path(path)
    if not env_path.is_file():
        return {}

    parsed: dict[str, str] = {}
    text = env_path.read_text(encoding="utf-8")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[6:].lstrip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = _parse_value(raw_val)
        parsed[key] = value
        if override or key not in os.environ:
            os.environ[key] = value

    return parsed


@dataclass(frozen=True)
class BotConfig:
    """Runtime configuration for the standalone hivegame.com AlphaHive bot."""

    model_path: Path
    email: str
    password: str
    host: str = "hivegame.com"
    secure: bool = True
    sims: int = 100
    min_sims: int = 25
    max_sims: int = 12000
    max_move_time_s: float = 35.0
    c_puct: float = 1.5
    device: str = "auto"
    eval_batch_size: int | None = None
    use_fp16: bool = True
    use_clock_management: bool = True
    opening_temperature: float = 0.45
    opening_temp_plies: int = 4
    use_ab_verify: bool = True
    game_types: tuple[str, ...] = ("Base", "MLP")
    accept_direct: bool = True
    accept_public: bool = False
    allow_users: tuple[str, ...] = ()
    accept_rated: bool = True
    accept_unrated: bool = True
    accept_realtime: bool = True
    accept_correspondence: bool = True
    accept_untimed: bool = True
    min_time_base: int = 60
    max_time_base: int = 3600
    max_time_increment: int | None = None
    min_opponent_rating: int | None = None
    max_opponent_rating: int | None = None
    missing_rating_policy: str = "allow"
    max_games_per_opponent: int | None = None
    max_concurrent_games: int = 2
    max_games: int | None = None
    post_challenge: bool = False
    challenge_game_type: str = "Base"
    challenge_rated: bool = False
    challenge_time_mode: str = "RealTime"
    challenge_time_base: int | None = 300
    challenge_time_increment: int | None = 3
    challenge_color_choice: str = "Random"
    not_started_timeout_s: float = 300.0
    game_log_path: Path | None = Path("online_games.jsonl")
    log_level: str = "INFO"
