"""Fetch Hive World Championship 2026 games via the official hivegame.com bot API.

Extracts game IDs from the public WC 2026 stage pages on pepeke.app
(knockout, round-robin, qualifier), then fetches full game records using
``HiveBot.get_game`` and writes them to an append-only JSONL file compatible
with ``alphahive.training.seed_games``.

Usage::

    PYTHONPATH=bot/src:src uv run python -m alphahive_bot.fetch_wc2026 \
        --output wc2026_games.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from alphahive_bot.client import DEFAULT_HOST, HiveBot, fetch_token
from alphahive_bot.config import load_dotenv

WC_STAGES: tuple[tuple[str, str], ...] = (
    ("knockout", "https://pepeke.app/wc/2026/knockout"),
    ("round-robin", "https://pepeke.app/wc/2026/round-robin"),
    ("qualifier", "https://pepeke.app/wc/2026/qualifier"),
)

_GAME_LINK_RE = re.compile(r"/game/([A-Za-z0-9_-]{10,16})")


def fetch_stage_game_ids(
    stages: tuple[tuple[str, str], ...] = WC_STAGES,
    timeout_s: float = 20.0,
) -> list[tuple[str, str]]:
    """Return deduplicated ``(stage, game_id)`` pairs across the WC 2026 pages."""
    seen: set[str] = set()
    ordered: list[tuple[str, str]] = []
    for stage, url in stages:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "AlphaHive-WC2026-Fetcher/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            html = resp.read().decode("utf-8", errors="replace")
        stage_ids: list[str] = []
        for match in _GAME_LINK_RE.finditer(html):
            gid = match.group(1)
            if gid not in seen:
                seen.add(gid)
                stage_ids.append(gid)
                ordered.append((stage, gid))
        print(f"Discovered {len(stage_ids):3d} game IDs from {stage} ({url})", file=sys.stderr)
    return ordered


def _load_existing_ids(output_path: Path) -> set[str]:
    if not output_path.is_file():
        return set()
    existing: set[str] = set()
    for raw_line in output_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        gid = rec.get("game_id")
        if isinstance(gid, str) and gid:
            existing.add(gid)
    return existing


def _extract_winner(game_status: Any) -> str | None:
    """Return 'White', 'Black', 'Draw', or None from HiveGame's game_status payload."""
    if isinstance(game_status, dict):
        finished = game_status.get("Finished")
        if isinstance(finished, dict) and "Winner" in finished:
            winner = finished["Winner"]
            return str(winner) if winner is not None else None
        if finished == "Draw":
            return "Draw"
        if isinstance(finished, dict) and "Draw" in finished:
            return "Draw"
    if isinstance(game_status, str) and game_status == "Draw":
        return "Draw"
    return None


def _normalize_record(fetched: dict[str, Any], stage: str) -> dict[str, Any]:
    white = fetched.get("white_player") or {}
    black = fetched.get("black_player") or {}
    tournament = fetched.get("tournament") or {}
    game_status = fetched.get("game_status")
    history_raw = fetched.get("history") or []
    history = [
        [str(item[0]), str(item[1]) if len(item) > 1 else ""]
        for item in history_raw
        if isinstance(item, (list, tuple)) and len(item) >= 1
    ]
    return {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "source": "wc2026",
        "stage": stage,
        "tournament_id": tournament.get("tournament_id"),
        "tournament_name": tournament.get("name"),
        "game_id": str(fetched.get("game_id", "")),
        "game_type": str(fetched.get("game_type", "")),
        "tournament_queen_rule": bool(fetched.get("tournament_queen_rule", False)),
        "rated": bool(fetched.get("rated", False)),
        "time_mode": fetched.get("time_mode"),
        "time_base": fetched.get("time_base"),
        "time_increment": fetched.get("time_increment"),
        "white_username": white.get("username"),
        "black_username": black.get("username"),
        "white_rating": fetched.get("white_rating"),
        "black_rating": fetched.get("black_rating"),
        "turn": int(fetched.get("turn", len(history))),
        "finished": bool(fetched.get("finished", False)),
        "game_status": game_status,
        "winner": _extract_winner(game_status),
        "conclusion": fetched.get("conclusion"),
        "finished_at": fetched.get("finished_at"),
        "history": history,
    }


async def _fetch_one(
    bot: HiveBot,
    game_id: str,
    timeout_s: float = 15.0,
) -> dict[str, Any] | None:
    await bot.get_game(game_id)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while True:
        remaining = deadline - loop.time()
        if remaining <= 0:
            raise TimeoutError(f"Timed out waiting for GetGame({game_id})")
        msg = await asyncio.wait_for(bot._next(), timeout=remaining)
        if "Err" in msg:
            print(f"  WARN: GetGame({game_id}) refused: {msg['Err']}", file=sys.stderr)
            return None
        game_msg = msg.get("Game")
        if isinstance(game_msg, dict) and "Fetched" in game_msg:
            fetched = game_msg["Fetched"]
            if isinstance(fetched, dict) and fetched.get("game_id") == game_id:
                return fetched


async def fetch_all_games(
    targets: list[tuple[str, str]],
    output_path: Path,
    *,
    email: str,
    password: str,
    host: str = DEFAULT_HOST,
    secure: bool = True,
    delay_s: float = 0.05,
) -> tuple[int, int]:
    """Fetch all ``targets`` sequentially via ``HiveBot.get_game`` and append to ``output_path``."""
    token = fetch_token(email, password, host=host, secure=secure)
    fetched_count = 0
    failed_count = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)

    async with HiveBot(token, host=host, secure=secure) as bot:
        with output_path.open("a", encoding="utf-8") as fh:
            for idx, (stage, gid) in enumerate(targets, start=1):
                try:
                    raw = await _fetch_one(bot, gid)
                except Exception as exc:
                    print(f"  ERROR fetching {gid} ({stage}): {exc}", file=sys.stderr)
                    failed_count += 1
                    continue

                if raw is None:
                    failed_count += 1
                    continue

                record = _normalize_record(raw, stage)
                fh.write(json.dumps(record, separators=(",", ":")) + "\n")
                fh.flush()
                fetched_count += 1

                if idx % 50 == 0 or idx == len(targets):
                    print(
                        f"Progress: {idx}/{len(targets)} (fetched={fetched_count}, failed={failed_count})",
                        file=sys.stderr,
                    )
                if delay_s > 0:
                    await asyncio.sleep(delay_s)

    return fetched_count, failed_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch WC 2026 Hive games via hivegame.com Bot API into JSONL"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("wc2026_games.jsonl"),
        help="Destination JSONL file (resumable; skips already-fetched game_ids)",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path("bot/.env"),
        help="Path to .env with HIVEGAME_EMAIL and HIVEGAME_PASSWORD",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.05,
        help="Delay in seconds between GetGame requests (default: 0.05)",
    )
    parser.add_argument(
        "--stages",
        type=str,
        default="knockout,round-robin,qualifier",
        help="Comma-separated WC 2026 stages to fetch",
    )
    args = parser.parse_args()

    load_dotenv(args.env_file)
    load_dotenv(".env")
    email = os.environ.get("HIVEGAME_EMAIL", "")
    password = os.environ.get("HIVEGAME_PASSWORD", "")
    host = os.environ.get("HIVEGAME_HOST", DEFAULT_HOST)
    secure = os.environ.get("HIVEGAME_SECURE", "true").lower() not in ("0", "false", "no")
    if not email or not password:
        raise SystemExit("HIVEGAME_EMAIL and HIVEGAME_PASSWORD must be set in bot/.env or environment")

    wanted = {s.strip() for s in args.stages.split(",") if s.strip()}
    selected_stages = tuple((name, url) for name, url in WC_STAGES if name in wanted)

    all_targets = fetch_stage_game_ids(selected_stages)
    existing = _load_existing_ids(args.output)
    pending = [(stage, gid) for stage, gid in all_targets if gid not in existing]
    print(
        f"Total discovered: {len(all_targets)} | Already in {args.output}: {len(existing)} | To fetch: {len(pending)}",
        file=sys.stderr,
    )
    if not pending:
        return

    fetched, failed = asyncio.run(
        fetch_all_games(
            pending,
            args.output,
            email=email,
            password=password,
            host=host,
            secure=secure,
            delay_s=args.delay,
        )
    )
    print(f"Done: fetched={fetched}, failed={failed} -> {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
