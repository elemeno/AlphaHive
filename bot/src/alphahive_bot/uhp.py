"""Bidirectional Universal Hive Protocol (UHP) codec for AlphaHive.

Translates between hivegame.com UHP move notation (e.g. ``"wA1"``, ``"bQ wA1-"``,
``"wB1 bQ"``, ``["pass", ""]``) and AlphaHive's ``GameState`` / ``Action`` objects.
"""

from __future__ import annotations

from collections.abc import Sequence

from alphahive.core.state import GameState
from alphahive.core.types import (
    ALL_DIRECTIONS,
    ORIGIN,
    Action,
    ActionType,
    Color,
    Coord,
    Direction,
    GameConfig,
    PieceType,
)


class UHPCodecError(ValueError):
    """Raised when a UHP token, move, or AlphaHive action cannot be encoded or decoded."""


_COLOR_FROM_CHAR: dict[str, Color] = {
    "w": Color.WHITE,
    "b": Color.BLACK,
}

_PIECE_TYPE_FROM_SYMBOL: dict[str, PieceType] = {
    "Q": PieceType.QUEEN,
    "S": PieceType.SPIDER,
    "B": PieceType.BEETLE,
    "G": PieceType.GRASSHOPPER,
    "A": PieceType.ANT,
    "M": PieceType.MOSQUITO,
    "L": PieceType.LADYBUG,
    "P": PieceType.PILLBUG,
}

_SINGLETON_PIECE_TYPES: frozenset[PieceType] = frozenset(
    {
        PieceType.QUEEN,
        PieceType.MOSQUITO,
        PieceType.LADYBUG,
        PieceType.PILLBUG,
    }
)

_MAX_PIECE_NUMBERS: dict[PieceType, int] = {
    PieceType.QUEEN: 1,
    PieceType.SPIDER: 2,
    PieceType.BEETLE: 2,
    PieceType.GRASSHOPPER: 3,
    PieceType.ANT: 3,
    PieceType.MOSQUITO: 1,
    PieceType.LADYBUG: 1,
    PieceType.PILLBUG: 1,
}

_PREFIX_DIRECTIONS: dict[str, Direction] = {
    "\\": Direction.NW,
    "-": Direction.W,
    "/": Direction.SW,
}

_SUFFIX_DIRECTIONS: dict[str, Direction] = {
    "-": Direction.E,
    "/": Direction.NE,
    "\\": Direction.SE,
}


def parse_piece_label(label: str) -> tuple[Color, PieceType, int]:
    """Parse a UHP piece label into ``(Color, PieceType, piece_number)``.

    Supports all 8 piece types (``Q, S, B, G, A, M, L, P``):
    - ``Q, M, L, P`` have no trailing number and return ``piece_number=1``.
    - ``S, B`` have trailing numbers ``1..2``; ``G, A`` have ``1..3``.
    """
    token = label.strip()
    if len(token) < 2 or len(token) > 3:
        raise UHPCodecError(f"Invalid UHP piece label: {label!r}")

    color = _COLOR_FROM_CHAR.get(token[0])
    if color is None:
        raise UHPCodecError(f"Invalid color prefix in UHP piece label: {label!r}")

    piece_type = _PIECE_TYPE_FROM_SYMBOL.get(token[1])
    if piece_type is None:
        raise UHPCodecError(f"Invalid piece type in UHP piece label: {label!r}")

    suffix = token[2:]
    if piece_type in _SINGLETON_PIECE_TYPES:
        if suffix != "":
            raise UHPCodecError(
                f"Singleton piece type {piece_type.symbol} must not have a trailing number: {label!r}"
            )
        return (color, piece_type, 1)

    if len(suffix) != 1 or not suffix.isdigit():
        raise UHPCodecError(
            f"Multi-piece type {piece_type.symbol} requires a trailing number: {label!r}"
        )

    piece_number = int(suffix)
    max_num = _MAX_PIECE_NUMBERS[piece_type]
    if piece_number < 1 or piece_number > max_num:
        raise UHPCodecError(
            f"Piece number {piece_number} out of range 1..{max_num} for {piece_type.symbol}: {label!r}"
        )
    return (color, piece_type, piece_number)


def format_piece_label(color: Color, piece_type: PieceType, piece_number: int = 1) -> str:
    """Format ``(Color, PieceType, piece_number)`` into a UHP piece label."""
    if piece_type in _SINGLETON_PIECE_TYPES:
        if piece_number != 1:
            raise UHPCodecError(
                f"Singleton piece type {piece_type.symbol} must have piece_number=1, got {piece_number}"
            )
        return f"{color.short_name}{piece_type.symbol}"

    max_num = _MAX_PIECE_NUMBERS[piece_type]
    if piece_number < 1 or piece_number > max_num:
        raise UHPCodecError(
            f"Piece number {piece_number} out of range 1..{max_num} for {piece_type.symbol}"
        )
    return f"{color.short_name}{piece_type.symbol}{piece_number}"


def parse_reference_token(pos_token: str) -> tuple[str, Direction | None]:
    """Parse a UHP position reference token into ``(ref_label, direction)``.

    Direction mapping (flat-top hex geometry matching ``alphahive.core.types.Direction``):
    - ``X-``  -> ``(X, Direction.E)``
    - ``X/``  -> ``(X, Direction.NE)``
    - ``\\X``  -> ``(X, Direction.NW)``
    - ``-X``  -> ``(X, Direction.W)``
    - ``/X``  -> ``(X, Direction.SW)``
    - ``X\\``  -> ``(X, Direction.SE)``
    - ``X``   -> ``(X, None)`` (on top of ``X``)
    """
    token = pos_token.strip()
    if not token:
        raise UHPCodecError("Empty UHP reference token")

    prefix_dir = _PREFIX_DIRECTIONS.get(token[0])
    suffix_dir = _SUFFIX_DIRECTIONS.get(token[-1])

    if prefix_dir is not None and suffix_dir is not None:
        raise UHPCodecError(
            f"UHP reference token cannot have both prefix and suffix direction: {pos_token!r}"
        )

    if prefix_dir is not None:
        ref_label = token[1:]
        direction: Direction | None = prefix_dir
    elif suffix_dir is not None:
        ref_label = token[:-1]
        direction = suffix_dir
    else:
        ref_label = token
        direction = None

    # Validate that the embedded reference label is a well-formed UHP piece label.
    parse_piece_label(ref_label)
    return (ref_label, direction)


def format_reference_token(ref_label: str, direction: Direction | None) -> str:
    """Format ``(ref_label, direction)`` into a UHP position reference token."""
    label = ref_label.strip()
    parse_piece_label(label)

    if direction is None:
        return label
    if direction is Direction.E:
        return f"{label}-"
    if direction is Direction.NE:
        return f"{label}/"
    if direction is Direction.NW:
        return f"\\{label}"
    if direction is Direction.W:
        return f"-{label}"
    if direction is Direction.SW:
        return f"/{label}"
    if direction is Direction.SE:
        return f"{label}\\"

    raise UHPCodecError(f"Unsupported direction: {direction!r}")


class UHPBoardTracker:
    """Tracks an AlphaHive ``GameState`` alongside exact UHP piece labels and stacks."""

    def __init__(self, state: GameState | None = None) -> None:
        self.state: GameState = state if state is not None else GameState()
        self.label_to_coord: dict[str, Coord] = {}
        self.coord_stacks: dict[Coord, list[str]] = {}
        self.placed_numbers: dict[tuple[Color, PieceType], set[int]] = {}
        self.last_action: Action | None = None

    @classmethod
    def from_game_config(cls, config: GameConfig | None = None) -> UHPBoardTracker:
        """Create a fresh ``UHPBoardTracker`` for the given ``GameConfig``."""
        return cls(GameState(config))

    def _resolve_reference(self, pos_token: str) -> tuple[Coord, Direction | None]:
        ref_label, direction = parse_reference_token(pos_token)
        ref_coord = self.label_to_coord.get(ref_label)
        if ref_coord is None:
            raise UHPCodecError(f"Reference piece {ref_label!r} is not on the board")
        target = ref_coord if direction is None else direction.step(ref_coord)
        return target, direction

    def apply_uhp_move(self, piece_token: str, pos_token: str = "") -> Action:
        """Decode and apply a UHP move to ``self.state`` and return the ``Action``."""
        piece_tok = piece_token.strip()
        pos_tok = pos_token.strip()

        if pos_tok == "" and any(ch.isspace() for ch in piece_tok):
            parts = piece_tok.split()
            if len(parts) == 2:
                piece_tok, pos_tok = parts
            elif len(parts) == 1:
                piece_tok = parts[0]
            else:
                raise UHPCodecError(f"Invalid UHP move string: {piece_token!r}")

        if not piece_tok:
            raise UHPCodecError("Empty piece token in UHP move")

        if piece_tok.lower() == "pass":
            action = Action.pass_turn()
            self.state.apply_action(action, validate=False)
            return action

        color, piece_type, piece_number = parse_piece_label(piece_tok)

        if piece_tok not in self.label_to_coord:
            # PLACE
            if self.state.ply == 0:
                if pos_tok != "":
                    raise UHPCodecError(
                        f"First move on empty board must not have a reference position: {pos_tok!r}"
                    )
                target = ORIGIN
            else:
                if pos_tok == "":
                    raise UHPCodecError(
                        f"Missing reference position for placement {piece_tok!r} on ply {self.state.ply}"
                    )
                target, direction = self._resolve_reference(pos_tok)
                if direction is None:
                    raise UHPCodecError(
                        f"Cannot place {piece_tok!r} on top of another piece ({pos_tok!r})"
                    )

            action = Action.place(piece_type, target)
            self.state.apply_action(action, validate=False)
            self.label_to_coord[piece_tok] = target
            self.coord_stacks.setdefault(target, []).append(piece_tok)
            self.placed_numbers.setdefault((color, piece_type), set()).add(piece_number)
            return action

        # MOVE (including Pillbug throws of opponent pieces)
        if pos_tok == "":
            raise UHPCodecError(f"Missing target position for move of {piece_tok!r}")

        source = self.label_to_coord[piece_tok]
        src_stack = self.coord_stacks.get(source)
        if not src_stack or src_stack[-1] != piece_tok:
            raise UHPCodecError(
                f"Piece {piece_tok!r} is not on top of the stack at {source}"
            )

        target, _ = self._resolve_reference(pos_tok)
        if target == source:
            raise UHPCodecError(f"Move target equals source for {piece_tok!r} at {source}")

        action = Action.move(source, target)
        self.state.apply_action(action, validate=False)

        src_stack.pop()
        if not src_stack:
            del self.coord_stacks[source]
        self.coord_stacks.setdefault(target, []).append(piece_tok)
        self.label_to_coord[piece_tok] = target
        return action

    def apply_history(self, history: Sequence[Sequence[str] | str]) -> None:
        """Replay a sequence of UHP moves (``[piece, pos]`` pairs or combined strings)."""
        for entry in history:
            if isinstance(entry, str):
                self.last_action = self.apply_uhp_move(entry)
            elif len(entry) == 2:
                self.last_action = self.apply_uhp_move(entry[0], entry[1])
            elif len(entry) == 1:
                self.last_action = self.apply_uhp_move(entry[0])
            else:
                raise UHPCodecError(f"Invalid UHP history entry: {entry!r}")

    def format_action(self, action: Action) -> str:
        """Encode an AlphaHive ``Action`` into a UHP move string for the current state."""
        if action.action_type is ActionType.PASS:
            raise UHPCodecError(
                "Cannot format PASS action to UHP; server handles shutouts automatically"
            )

        if action.action_type is ActionType.PLACE:
            if action.piece_type is None or action.target is None:
                raise UHPCodecError(f"Incomplete PLACE action: {action}")

            color = self.state.current_player
            piece_type = action.piece_type
            max_count = self.state.config.initial_hand().get(piece_type, 0)
            if max_count <= 0:
                raise UHPCodecError(
                    f"Piece type {piece_type.name} is not enabled in current GameConfig"
                )

            used = self.placed_numbers.get((color, piece_type), set())
            piece_number: int | None = None
            for candidate in range(1, max_count + 1):
                if candidate not in used:
                    piece_number = candidate
                    break
            if piece_number is None:
                raise UHPCodecError(
                    f"No unused {color.name} {piece_type.name} piece numbers remaining"
                )

            label = format_piece_label(color, piece_type, piece_number)
            if self.state.ply == 0:
                return label

            for d in ALL_DIRECTIONS:
                nb_coord = d.step(action.target)
                nb_stack = self.coord_stacks.get(nb_coord)
                if nb_stack:
                    ref_token = format_reference_token(nb_stack[-1], d.opposite)
                    return f"{label} {ref_token}"

            raise UHPCodecError(
                f"Placement target {action.target} has no occupied neighbors"
            )

        if action.action_type is ActionType.MOVE:
            if action.source is None or action.target is None:
                raise UHPCodecError(f"Incomplete MOVE action: {action}")

            source = action.source
            target = action.target
            src_stack = self.coord_stacks.get(source)
            if not src_stack:
                raise UHPCodecError(f"No piece at source coordinate {source}")
            moving_label = src_stack[-1]

            target_stack = self.coord_stacks.get(target)
            if target_stack:
                return f"{moving_label} {target_stack[-1]}"

            for d in ALL_DIRECTIONS:
                nb_coord = d.step(target)
                nb_stack = self.coord_stacks.get(nb_coord)
                if not nb_stack:
                    continue
                if nb_coord == source:
                    if len(nb_stack) > 1:
                        ref_token = format_reference_token(nb_stack[-2], d.opposite)
                        return f"{moving_label} {ref_token}"
                    continue
                ref_token = format_reference_token(nb_stack[-1], d.opposite)
                return f"{moving_label} {ref_token}"

            raise UHPCodecError(
                f"Move target {target} from {source} has no remaining occupied neighbors"
            )

        raise UHPCodecError(f"Unsupported action type: {action.action_type!r}")

    def apply_action(self, action: Action) -> str:
        """Format ``action`` to UHP, apply it to this tracker, and return the UHP string."""
        uhp_str = self.format_action(action)
        self.apply_uhp_move(uhp_str)
        return uhp_str


def replay_history(
    history: Sequence[Sequence[str] | str],
    config: GameConfig | None = None,
) -> UHPBoardTracker:
    """Replay a UHP move history into a fresh ``UHPBoardTracker``."""
    tracker = UHPBoardTracker.from_game_config(config)
    tracker.apply_history(history)
    return tracker
