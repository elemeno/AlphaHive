"""Translation-invariant 64-bit Zobrist hashing for Hive game states."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from alphahive.core.types import Color, PieceType

if TYPE_CHECKING:
    from alphahive.core.state import GameState

_MASK64 = (1 << 64) - 1
_SIDE_TO_MOVE_BLACK_KEY = 0x9E3779B97F4A7C15
_EMPTY_BOARD_KEY = 0x243F6A8885A308D3


def _splitmix64(x: int) -> int:
    """Deterministic 64-bit avalanche hash mixer (SplitMix64)."""
    z = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


@lru_cache(maxsize=65536)
def _piece_key(dq: int, dr: int, height: int, color: int, piece_type: int) -> int:
    """Return a deterministic 64-bit Zobrist key for a piece at relative coord and stack height."""
    # Pack signed (dq, dr) with +256 offset so small coordinates stay non-negative and distinct.
    packed = (
        ((dq + 256) & 0x3FF)
        | (((dr + 256) & 0x3FF) << 10)
        | ((height & 0xF) << 20)
        | ((color & 0x1) << 24)
        | ((piece_type & 0xF) << 25)
    )
    return _splitmix64(packed ^ 0xA0761D6478BD642F)


def compute_zobrist_hash(state: GameState) -> int:
    """Compute a translation-invariant 64-bit Zobrist hash of ``state``.

    Coordinates are anchored relative to the lexicographically smallest occupied
    coordinate so pure translations of the hive produce identical hashes.
    Piece numbers (e.g. ``wA1`` vs ``wA2``) are intentionally ignored because
    same-type tiles of the same color are strategically indistinguishable.
    """
    graph = state.graph
    if not graph.occupied_coords:
        h = _EMPTY_BOARD_KEY
    else:
        min_q, min_r = min(graph.occupied_coords)
        h = 0
        for coord in graph.occupied_coords:
            dq = coord[0] - min_q
            dr = coord[1] - min_r
            stack = graph.nodes[coord].stack
            for level, piece in enumerate(stack):
                h ^= _piece_key(dq, dr, level, int(piece.color), int(piece.piece_type))

        # When Pillbug is enabled, distinguish stunned vs unstunned positions
        if state.config.include_pillbug and state.last_moved_coord is not None:
            sdq = state.last_moved_coord[0] - min_q
            sdr = state.last_moved_coord[1] - min_r
            h ^= _splitmix64((((sdq + 256) & 0x3FF) | (((sdr + 256) & 0x3FF) << 10)) ^ 0x517CC1B727220A95)

    if state.current_player is Color.BLACK:
        h ^= _SIDE_TO_MOVE_BLACK_KEY

    # Distinguish Turn-4 forced-Queen states if Queen is not yet placed.
    if state.must_place_queen(state.current_player):
        h ^= 0xD1B54A32D192ED03

    return h & _MASK64
