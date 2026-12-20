"""Seed self-play games from critical positions in logged online JSONL games.

Self-contained inside ``alphahive.training`` (zero imports from ``alphahive_bot``):
reads plain JSONL game records written by the bot and replays prefixes into
``GameState`` objects so self-play can drill sharp tactical positions.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from alphahive.core.state import GameState
from alphahive.core.types import ORIGIN, Action, Color, Coord, Direction, GameConfig, PieceType

_SYMBOL_TO_PIECE: dict[str, PieceType] = {
    "Q": PieceType.QUEEN,
    "S": PieceType.SPIDER,
    "B": PieceType.BEETLE,
    "G": PieceType.GRASSHOPPER,
    "A": PieceType.ANT,
    "M": PieceType.MOSQUITO,
    "L": PieceType.LADYBUG,
    "P": PieceType.PILLBUG,
}

_PREFIX_DIR: dict[str, Direction] = {
    "-": Direction.W,
    "\\": Direction.NW,
    "/": Direction.SW,
}

_SUFFIX_DIR: dict[str, Direction] = {
    "-": Direction.E,
    "/": Direction.NE,
    "\\": Direction.SE,
}


def _parse_piece_type(label: str) -> PieceType:
    if len(label) < 2 or label[0] not in ("w", "b") or label[1] not in _SYMBOL_TO_PIECE:
        raise ValueError(f"Invalid UHP piece label: {label!r}")
    return _SYMBOL_TO_PIECE[label[1]]


def _parse_ref(pos_token: str) -> tuple[str, Direction | None]:
    tok = pos_token.strip()
    if not tok:
        raise ValueError("Empty UHP reference token")
    if tok[0] in _PREFIX_DIR:
        return tok[1:], _PREFIX_DIR[tok[0]]
    if tok[-1] in _SUFFIX_DIR:
        return tok[:-1], _SUFFIX_DIR[tok[-1]]
    return tok, None


def replay_uhp_prefix(
    history: Sequence[Sequence[str]],
    config: GameConfig,
    *,
    num_plies: int | None = None,
) -> GameState:
    """Replay the first ``num_plies`` moves of a UHP ``history`` into a ``GameState``."""
    state = GameState(config)
    label_to_coord: dict[str, Coord] = {}

    limit = len(history) if num_plies is None else min(num_plies, len(history))
    for entry in history[:limit]:
        piece_tok = str(entry[0]).strip()
        pos_tok = str(entry[1]).strip() if len(entry) > 1 else ""
        if not pos_tok and " " in piece_tok:
            piece_tok, pos_tok = piece_tok.split(None, 1)

        if piece_tok.lower() == "pass":
            state.apply_action(Action.pass_turn(), validate=False)
            continue

        if piece_tok not in label_to_coord:
            pt = _parse_piece_type(piece_tok)
            if state.ply == 0 or not pos_tok:
                target = ORIGIN
            else:
                ref_label, direction = _parse_ref(pos_tok)
                ref_coord = label_to_coord[ref_label]
                target = ref_coord if direction is None else direction.step(ref_coord)
            state.apply_action(Action.place(pt, target), validate=False)
            label_to_coord[piece_tok] = target
        else:
            source = label_to_coord[piece_tok]
            ref_label, direction = _parse_ref(pos_tok)
            ref_coord = label_to_coord[ref_label]
            target = ref_coord if direction is None else direction.step(ref_coord)
            state.apply_action(Action.move(source, target), validate=False)
            label_to_coord[piece_tok] = target

    return state


@dataclass(frozen=True, slots=True)
class SeedCandidate:
    """A logged game prefix suitable for seeding a sharp self-play start."""

    game_id: str
    history: tuple[tuple[str, str], ...]
    candidate_plies: tuple[int, ...]
    tournament_queen_rule: bool


def _game_matches_expansions(game_type: str, config: GameConfig) -> bool:
    gt = game_type.strip().upper()
    is_mlp_game = gt in ("MLP", "BASE+MLP")
    is_mlp_cfg = config.include_mosquito and config.include_ladybug and config.include_pillbug
    if is_mlp_game:
        return is_mlp_cfg
    if gt == "BASE":
        return not (config.include_mosquito or config.include_ladybug or config.include_pillbug)
    return False


def _choose_candidate_plies(
    record: dict[str, Any],
    *,
    endgame_only: bool = False,
) -> tuple[int, ...]:
    """Pick critical non-terminal ply offsets before the end of the game (or Q-cliff)."""
    history = record.get("history") or []
    n = len(history)
    if n < 8:
        return ()

    plies: set[int] = set()

    if endgame_only:
        # Tactical conversion finishes (4..14 plies before checkmate/resignation)
        min_ply = min(16, max(4, n // 2))
        for back in (4, 6, 8, 10, 12, 14):
            p = n - back
            if min_ply <= p <= n - 2:
                plies.add(p)
        # Deep endgame transitions on long games (60+ plies)
        if n >= 60:
            for back in (18, 22, 26, 30):
                p = n - back
                if min_ply <= p <= n - 2:
                    plies.add(p)
        return tuple(sorted(plies))

    # 1. Plies right around the biggest Q-drop and first sustained turning point (Q <= -0.3)
    moves = [
        m
        for m in (record.get("bot_moves") or [])
        if int(m.get("simulations", 2)) > 1 and not m.get("shortcut")
    ]
    worst_drop = 0.0
    cliff_turn: int | None = None
    for prev, curr in zip(moves, moves[1:]):
        drop = float(curr.get("q_value", 0.0)) - float(prev.get("q_value", 0.0))
        if drop < worst_drop:
            worst_drop = drop
            cliff_turn = int(prev.get("turn", 0))

    if cliff_turn is not None and worst_drop <= -0.25:
        for offset in (0, -2, -4):
            p = cliff_turn + offset
            if 4 <= p <= n - 2:
                plies.add(p)

    # First sustained turning point (where Q stays <= -0.3 to the end of the game):
    # seed 2, 4, and 6 bot moves earlier so self-play drills the middlegame erosion window.
    tp_idx: int | None = None
    for idx in range(len(moves) - 1, -1, -1):
        if float(moves[idx].get("q_value", 0.0)) <= -0.30:
            tp_idx = idx
        else:
            break
    if tp_idx is not None:
        tp_turn = int(moves[tp_idx].get("turn", 0))
        for back_bot_moves in (2, 4, 6):
            p = tp_turn - 2 * back_bot_moves
            if 4 <= p <= n - 2:
                plies.add(p)

    # 2. Pre-defeat endgame & middlegame offsets (4, 6, 10, 16, 24, 32 plies before finish)
    for back in (4, 6, 10, 16, 24, 32):
        p = n - back
        if 4 <= p <= n - 2:
            plies.add(p)

    # 3. Mine Beetle-on-Queen moments & opponent Pillbug warp streaks
    bot_color = str(record.get("bot_color") or "")
    bot_ch = "w" if bot_color == "White" else ("b" if bot_color == "Black" else "")
    opp_q = "bQ" if bot_ch == "w" else ("wQ" if bot_ch == "b" else "")

    for idx, entry in enumerate(history):
        if not isinstance(entry, (list, tuple)) or len(entry) < 1:
            continue
        piece_tok = str(entry[0]).strip()
        pos_tok = str(entry[1]).strip() if len(entry) > 1 else ""
        if not piece_tok or piece_tok.lower() == "pass":
            continue
        mover_ch = "w" if idx % 2 == 0 else "b"

        # Opponent Pillbug warped one of our pieces -> seed 1 and 3 plies before the warp
        if bot_ch and mover_ch != bot_ch and piece_tok[0] == bot_ch:
            for offset in (-1, -3):
                p = idx + offset
                if 4 <= p <= n - 2:
                    plies.add(p)

        # Our Beetle/Mosquito just climbed onto opponent's Queen -> seed our next turn (staying on Queen!)
        if bot_ch and mover_ch == bot_ch and opp_q and pos_tok == opp_q:
            p = idx + 2
            if 4 <= p <= n - 2:
                plies.add(p)

    return tuple(sorted(plies))


def load_seed_candidates(
    jsonl_path: str | Path,
    config: GameConfig,
    *,
    losses_only: bool = True,
    min_rating: float = 0.0,
    exclude_stages: Sequence[str] = (),
    exclude_game_ids: set[str] | frozenset[str] | None = None,
    endgame_only: bool = False,
) -> list[SeedCandidate]:
    """Load qualifying seed game prefixes from a JSONL game log."""
    path = Path(jsonl_path)
    if not path.is_file():
        return []

    excluded = {s.strip().lower() for s in exclude_stages if s and s.strip()}
    excluded_ids = set(exclude_game_ids) if exclude_game_ids else set()
    seen_ids: set[str] = set()
    allowed_conclusions = ("Board", "QueenSurrounded", "Resignation", "Resigned", None)

    candidates: list[SeedCandidate] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue

        gid = str(rec.get("game_id", "") or "").strip()
        if gid and (gid in excluded_ids or gid in seen_ids):
            continue
        if gid:
            seen_ids.add(gid)

        if not _game_matches_expansions(str(rec.get("game_type", "Base")), config):
            continue
        if rec.get("conclusion") not in allowed_conclusions:
            continue
        if losses_only and rec.get("bot_result") != "loss":
            continue

        stage = str(rec.get("stage", "") or "").strip().lower()
        if excluded and stage in excluded:
            continue

        if min_rating > 0.0:
            wr = rec.get("white_rating")
            br = rec.get("black_rating")
            if wr is None or br is None or min(float(wr), float(br)) < min_rating:
                continue

        history_raw = rec.get("history") or []
        min_len = 20 if endgame_only else 8
        if len(history_raw) < min_len:
            continue
        plies = _choose_candidate_plies(rec, endgame_only=endgame_only)
        if not plies:
            continue

        history = tuple(
            (str(item[0]), str(item[1]) if len(item) > 1 else "")
            for item in history_raw
            if isinstance(item, (list, tuple)) and len(item) >= 1
        )
        candidates.append(
            SeedCandidate(
                game_id=str(rec.get("game_id", "")),
                history=history,
                candidate_plies=plies,
                tournament_queen_rule=bool(rec.get("tournament_queen_rule", False)),
            )
        )
    return candidates


# Per-process cache keyed by filter parameters + exclusion set + file mtime_ns
_CACHE: dict[
    tuple[
        str,
        tuple[bool, bool, bool],
        bool,
        float,
        tuple[str, ...],
        frozenset[str],
        bool,
    ],
    tuple[int, list[SeedCandidate]],
] = {}


def sample_seed_state(
    jsonl_path: str | Path,
    config: GameConfig,
    rng: random.Random,
    *,
    losses_only: bool = True,
    min_rating: float = 0.0,
    exclude_stages: Sequence[str] = (),
    exclude_game_ids: set[str] | frozenset[str] | None = None,
    endgame_only: bool = False,
    runway_plies: int = 80,
) -> GameState | None:
    """Sample a non-terminal ``GameState`` from ``jsonl_path`` (auto-reloads when file grows)."""
    path = Path(jsonl_path)
    if not path.is_file():
        return None

    mtime_ns = path.stat().st_mtime_ns
    excl_key = tuple(sorted(s.strip().lower() for s in exclude_stages if s and s.strip()))
    excl_ids_key = frozenset(exclude_game_ids) if exclude_game_ids else frozenset()
    key = (
        str(path.resolve()),
        (config.include_mosquito, config.include_ladybug, config.include_pillbug),
        losses_only,
        float(min_rating),
        excl_key,
        excl_ids_key,
        endgame_only,
    )
    cached = _CACHE.get(key)
    if cached is not None and cached[0] == mtime_ns:
        candidates = cached[1]
    else:
        candidates = load_seed_candidates(
            path,
            config,
            losses_only=losses_only,
            min_rating=min_rating,
            exclude_stages=excl_key,
            exclude_game_ids=excl_ids_key or None,
            endgame_only=endgame_only,
        )
        _CACHE[key] = (mtime_ns, candidates)

    if not candidates:
        return None

    # Try a few random draws in case a specific prefix is unexpectedly terminal/corrupt
    for _ in range(5):
        cand = rng.choice(candidates)
        ply = rng.choice(cand.candidate_plies)
        effective_max_plies = (
            max(config.max_plies, ply + runway_plies)
            if config.max_plies is not None
            else None
        )
        seed_cfg = GameConfig(
            include_mosquito=config.include_mosquito,
            include_ladybug=config.include_ladybug,
            include_pillbug=config.include_pillbug,
            tournament_rule_no_first_turn_queen=cand.tournament_queen_rule,
            max_plies=effective_max_plies,
        )
        try:
            state = replay_uhp_prefix(cand.history, seed_cfg, num_plies=ply)
        except Exception:
            continue
        if not state.is_terminal and state.ply > 0:
            return state
    return None
