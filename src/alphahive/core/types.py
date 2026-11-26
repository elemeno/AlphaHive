"""Core types, enums, and value objects for AlphaHive."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import TypeAlias

Coord: TypeAlias = tuple[int, int]
ORIGIN: Coord = (0, 0)


class Color(IntEnum):
    """Player color."""

    WHITE = 0
    BLACK = 1

    @property
    def opponent(self) -> Color:
        return Color.BLACK if self is Color.WHITE else Color.WHITE

    @property
    def short_name(self) -> str:
        return "w" if self is Color.WHITE else "b"


class Direction(IntEnum):
    """Six axial hex directions ordered counter-clockwise.

    Ordering counter-clockwise guarantees that for any direction ``d``:
    - ``(d + 3) % 6`` is the exact opposite direction.
    - ``(d - 1) % 6`` and ``(d + 1) % 6`` are the two flanking gate directions
      shared by a hex and its neighbor in direction ``d``.
    """

    E = 0
    NE = 1
    NW = 2
    W = 3
    SW = 4
    SE = 5

    @property
    def delta(self) -> Coord:
        return _DIRECTION_DELTAS[self]

    @property
    def opposite(self) -> Direction:
        return Direction((self + 3) % 6)

    @property
    def right_gate(self) -> Direction:
        """Clockwise flanking direction ``(d - 1) % 6``."""
        return Direction((self - 1) % 6)

    @property
    def left_gate(self) -> Direction:
        """Counter-clockwise flanking direction ``(d + 1) % 6``."""
        return Direction((self + 1) % 6)

    def step(self, coord: Coord) -> Coord:
        dq, dr = _DIRECTION_DELTAS[self]
        return (coord[0] + dq, coord[1] + dr)


_DIRECTION_DELTAS: tuple[Coord, ...] = (
    (1, 0),   # E
    (1, -1),  # NE
    (0, -1),  # NW
    (-1, 0),  # W
    (-1, 1),  # SW
    (0, 1),   # SE
)

ALL_DIRECTIONS: tuple[Direction, ...] = tuple(Direction)


class PieceType(IntEnum):
    """Hive piece types.

    Base game types are 0..4. Expansion slots (5..7) are reserved so
    future expansion support requires no enum renumbering.
    """

    QUEEN = 0
    SPIDER = 1
    BEETLE = 2
    GRASSHOPPER = 3
    ANT = 4
    # Expansion slots (disabled by default in GameConfig)
    MOSQUITO = 5
    LADYBUG = 6
    PILLBUG = 7

    @property
    def symbol(self) -> str:
        return _PIECE_SYMBOLS[self]


_PIECE_SYMBOLS: dict[PieceType, str] = {
    PieceType.QUEEN: "Q",
    PieceType.SPIDER: "S",
    PieceType.BEETLE: "B",
    PieceType.GRASSHOPPER: "G",
    PieceType.ANT: "A",
    PieceType.MOSQUITO: "M",
    PieceType.LADYBUG: "L",
    PieceType.PILLBUG: "P",
}

BASE_HAND_COUNTS: dict[PieceType, int] = {
    PieceType.QUEEN: 1,
    PieceType.SPIDER: 2,
    PieceType.BEETLE: 2,
    PieceType.GRASSHOPPER: 3,
    PieceType.ANT: 3,
}


@dataclass(frozen=True, slots=True)
class GameConfig:
    """Configuration controlling enabled expansions and rule variants."""

    include_mosquito: bool = False
    include_ladybug: bool = False
    include_pillbug: bool = False
    tournament_rule_no_first_turn_queen: bool = False
    max_plies: int | None = None

    @classmethod
    def from_expansions(
        cls,
        expansions: str = "",
        *,
        tournament_rule_no_first_turn_queen: bool = False,
        max_plies: int | None = None,
    ) -> GameConfig:
        """Build a ``GameConfig`` from a shorthand string like ``""``, ``"m"``, ``"ml"``, ``"mlp"``."""
        norm = expansions.strip().lower()
        if norm in ("", "none", "base"):
            norm = ""
        return cls(
            include_mosquito="m" in norm,
            include_ladybug="l" in norm,
            include_pillbug="p" in norm,
            tournament_rule_no_first_turn_queen=tournament_rule_no_first_turn_queen,
            max_plies=max_plies,
        )

    @property
    def expansion_code(self) -> str:
        code = ""
        if self.include_mosquito:
            code += "m"
        if self.include_ladybug:
            code += "l"
        if self.include_pillbug:
            code += "p"
        return code or "base"

    def initial_hand(self) -> dict[PieceType, int]:
        """Return a fresh piece-count dictionary for one player."""
        hand = dict(BASE_HAND_COUNTS)
        if self.include_mosquito:
            hand[PieceType.MOSQUITO] = 1
        if self.include_ladybug:
            hand[PieceType.LADYBUG] = 1
        if self.include_pillbug:
            hand[PieceType.PILLBUG] = 1
        return hand


@dataclass(frozen=True, slots=True)
class Piece:
    """An individual Hive tile."""

    color: Color
    piece_type: PieceType
    piece_number: int = 1

    @property
    def label(self) -> str:
        """Compact UHP-style label, e.g. ``wQ``, ``bA1``, ``wB2``."""
        if self.piece_type in (
            PieceType.QUEEN,
            PieceType.MOSQUITO,
            PieceType.LADYBUG,
            PieceType.PILLBUG,
        ):
            return f"{self.color.short_name}{self.piece_type.symbol}"
        return f"{self.color.short_name}{self.piece_type.symbol}{self.piece_number}"

    def __str__(self) -> str:
        return self.label


class ActionType(Enum):
    """Kind of action a player can take on their turn."""

    PLACE = "PLACE"
    MOVE = "MOVE"
    PASS = "PASS"


class GameResult(Enum):
    """Terminal outcome of a Hive game."""

    IN_PROGRESS = "IN_PROGRESS"
    WHITE_WINS = "WHITE_WINS"
    BLACK_WINS = "BLACK_WINS"
    DRAW = "DRAW"


@dataclass(frozen=True, slots=True)
class Action:
    """A player action (placement, movement, or forced pass)."""

    action_type: ActionType
    piece_type: PieceType | None = None
    source: Coord | None = None
    target: Coord | None = None

    @classmethod
    def place(cls, piece_type: PieceType, target: Coord) -> Action:
        return cls(
            action_type=ActionType.PLACE,
            piece_type=piece_type,
            source=None,
            target=target,
        )

    @classmethod
    def move(cls, source: Coord, target: Coord) -> Action:
        return cls(
            action_type=ActionType.MOVE,
            piece_type=None,
            source=source,
            target=target,
        )

    @classmethod
    def pass_turn(cls) -> Action:
        return cls(action_type=ActionType.PASS)

    def __str__(self) -> str:
        if self.action_type is ActionType.PLACE:
            assert self.piece_type is not None and self.target is not None
            return f"PLACE({self.piece_type.symbol} -> {self.target})"
        if self.action_type is ActionType.MOVE:
            return f"MOVE({self.source} -> {self.target})"
        return "PASS"
