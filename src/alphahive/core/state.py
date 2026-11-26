"""Game state, rules, win/draw detection, and board validation for Hive."""

from __future__ import annotations

from alphahive.core.graph import HiveGraph
from alphahive.core.moves import generate_movement_actions
from alphahive.core.topology import is_hive_connected
from alphahive.core.types import (
    ORIGIN,
    Action,
    ActionType,
    Color,
    Coord,
    GameConfig,
    GameResult,
    Piece,
    PieceType,
)
from alphahive.core.zobrist import compute_zobrist_hash


class GameState:
    """Represents the complete state of a Hive match."""

    def __init__(self, config: GameConfig | None = None) -> None:
        self.config: GameConfig = config or GameConfig()
        self.graph: HiveGraph = HiveGraph()
        self.hands: dict[Color, dict[PieceType, int]] = {
            Color.WHITE: self.config.initial_hand(),
            Color.BLACK: self.config.initial_hand(),
        }
        self._placed_counts: dict[tuple[Color, PieceType], int] = {}
        self.ply: int = 0
        self.queens_placed: dict[Color, bool] = {
            Color.WHITE: False,
            Color.BLACK: False,
        }
        self.queen_coords: dict[Color, Coord | None] = {
            Color.WHITE: None,
            Color.BLACK: None,
        }
        self.last_moved_coord: Coord | None = None
        self.consecutive_passes: int = 0
        self._cached_hash: int | None = None
        initial_hash = self.zobrist_hash()
        self.position_counts: dict[int, int] = {initial_hash: 1}

    @property
    def current_player(self) -> Color:
        return Color.WHITE if self.ply % 2 == 0 else Color.BLACK

    def player_turn_index(self, color: Color) -> int:
        """Zero-based turn index for ``color`` (0 on their 1st turn, 3 on their 4th turn)."""
        if color is Color.WHITE:
            return self.ply // 2
        return (self.ply - 1) // 2 if self.ply > 0 else 0

    def must_place_queen(self, color: Color | None = None) -> bool:
        """Return True if ``color`` must place their Queen Bee on this turn (4th turn rule)."""
        player = self.current_player if color is None else color
        if self.queens_placed[player]:
            return False
        if self.hands[player].get(PieceType.QUEEN, 0) <= 0:
            return False
        # White's 4th turn is ply == 6; Black's 4th turn is ply == 7.
        turn_idx = self.ply // 2
        return turn_idx == 3

    def is_queen_surrounded(self, color: Color) -> bool:
        """Return True if ``color``'s Queen Bee is on the board and surrounded on all 6 sides."""
        q_coord = self.queen_coords[color]
        if q_coord is None:
            return False
        node = self.graph.nodes[q_coord]
        return all(nb is not None and nb.is_occupied for nb in node.neighbors)

    def zobrist_hash(self) -> int:
        """Return the translation-invariant 64-bit Zobrist hash of this state."""
        if self._cached_hash is None:
            self._cached_hash = compute_zobrist_hash(self)
        return self._cached_hash

    def _record_position(self) -> None:
        """Invalidate cached hash and record the new position for 3-fold repetition."""
        self._cached_hash = None
        h = self.zobrist_hash()
        self.position_counts[h] = self.position_counts.get(h, 0) + 1

    def result(self) -> GameResult:
        """Return the current outcome of the game."""
        white_lost = self.is_queen_surrounded(Color.WHITE)
        black_lost = self.is_queen_surrounded(Color.BLACK)
        if white_lost and black_lost:
            return GameResult.DRAW
        if black_lost:
            return GameResult.WHITE_WINS
        if white_lost:
            return GameResult.BLACK_WINS
        if self.consecutive_passes >= 2:
            return GameResult.DRAW
        if self.position_counts.get(self.zobrist_hash(), 0) >= 3:
            return GameResult.DRAW
        if self.config.max_plies is not None and self.ply >= self.config.max_plies:
            return GameResult.DRAW
        return GameResult.IN_PROGRESS

    @property
    def is_terminal(self) -> bool:
        return self.result() is not GameResult.IN_PROGRESS

    def legal_placement_coords(self, color: Color | None = None) -> list[Coord]:
        """Return all legal hex coordinates where ``color`` can place a new tile."""
        player = self.current_player if color is None else color

        if self.ply == 0:
            return [ORIGIN]

        if self.ply == 1:
            return sorted(self.graph.boundary_coords)

        opponent = player.opponent
        legal: list[Coord] = []
        for coord in sorted(self.graph.boundary_coords):
            node = self.graph.nodes[coord]
            touches_friendly = False
            touches_opponent = False
            for _, nb in node.occupied_neighbors():
                top_color = nb.top_color
                if top_color is opponent:
                    touches_opponent = True
                    break
                if top_color is player:
                    touches_friendly = True
            if touches_friendly and not touches_opponent:
                legal.append(coord)
        return legal

    def legal_placement_piece_types(self, color: Color | None = None) -> list[PieceType]:
        """Return piece types ``color`` is legally allowed to place on this turn."""
        player = self.current_player if color is None else color
        hand = self.hands[player]

        if self.must_place_queen(player):
            return [PieceType.QUEEN]

        eligible: list[PieceType] = []
        for piece_type, count in hand.items():
            if count <= 0:
                continue
            if (
                self.config.tournament_rule_no_first_turn_queen
                and self.ply < 2
                and piece_type is PieceType.QUEEN
            ):
                continue
            eligible.append(piece_type)
        return eligible

    def legal_placement_actions(self) -> list[Action]:
        """Return all legal ``PLACE`` actions for the current player."""
        piece_types = self.legal_placement_piece_types(self.current_player)
        if not piece_types:
            return []
        coords = self.legal_placement_coords(self.current_player)
        if not coords:
            return []
        return [
            Action.place(piece_type, coord)
            for piece_type in piece_types
            for coord in coords
        ]

    def legal_movement_actions(self) -> list[Action]:
        """Return all legal ``MOVE`` actions for the current player."""
        player = self.current_player
        if not self.queens_placed[player]:
            return []
        return generate_movement_actions(
            self.graph,
            player,
            last_moved_coord=self.last_moved_coord,
            pillbug_enabled=self.config.include_pillbug,
        )

    def legal_actions(self) -> list[Action]:
        """Return all legal actions for the current player, or ``[PASS]`` if forced."""
        if self.is_terminal:
            return []
        actions = self.legal_placement_actions()
        actions.extend(self.legal_movement_actions())
        if not actions:
            return [Action.pass_turn()]
        return actions

    def apply_action(self, action: Action, *, validate: bool = True) -> None:
        """Apply an action to this game state in place."""
        player = self.current_player

        if action.action_type is ActionType.PLACE:
            if action.piece_type is None or action.target is None:
                raise ValueError(f"Invalid PLACE action: {action}")
            if validate:
                if self.is_terminal:
                    raise ValueError("Cannot apply action to a terminal game state")
                if action.piece_type not in self.legal_placement_piece_types(player):
                    raise ValueError(
                        f"Piece {action.piece_type.name} cannot be placed by {player.name} on ply {self.ply}"
                    )
                if action.target not in self.legal_placement_coords(player):
                    raise ValueError(
                        f"Coord {action.target} is not a legal placement for {player.name} on ply {self.ply}"
                    )

            self.hands[player][action.piece_type] -= 1
            key = (player, action.piece_type)
            piece_num = self._placed_counts.get(key, 0) + 1
            self._placed_counts[key] = piece_num
            piece = Piece(color=player, piece_type=action.piece_type, piece_number=piece_num)

            self.graph.push_piece(action.target, piece)
            if action.piece_type is PieceType.QUEEN:
                self.queens_placed[player] = True
                self.queen_coords[player] = action.target
            self.last_moved_coord = action.target
            self.consecutive_passes = 0
            self.ply += 1
            self._record_position()
            return

        if action.action_type is ActionType.MOVE:
            if action.source is None or action.target is None:
                raise ValueError(f"Invalid MOVE action: {action}")
            if validate:
                if self.is_terminal:
                    raise ValueError("Cannot apply action to a terminal game state")
                if action not in self.legal_movement_actions():
                    raise ValueError(
                        f"Illegal MOVE action {action} for {player.name} on ply {self.ply}"
                    )

            piece = self.graph.pop_piece(action.source)
            self.graph.push_piece(action.target, piece)
            if piece.piece_type is PieceType.QUEEN:
                self.queen_coords[piece.color] = action.target
            self.last_moved_coord = action.target
            self.consecutive_passes = 0
            self.ply += 1
            self._record_position()
            return

        if action.action_type is ActionType.PASS:
            if validate:
                if self.is_terminal:
                    raise ValueError("Cannot apply action to a terminal game state")
                if self.legal_actions() != [Action.pass_turn()]:
                    raise ValueError(
                        f"PASS is only legal when no other moves exist (ply {self.ply})"
                    )
            self.last_moved_coord = None
            self.consecutive_passes += 1
            self.ply += 1
            self._record_position()
            return

        raise ValueError(f"Unsupported action type: {action.action_type}")

    def validate_state(self) -> None:
        """Assert that this GameState represents a completely valid Hive board."""
        self.graph.verify_invariants()
        assert is_hive_connected(self.graph), "One Hive Rule violated: hive is disconnected"

        # Verify piece conservation, unique labels, stack legality, and Queen coordinates.
        expected_hand = self.config.initial_hand()
        board_counts: dict[Color, dict[PieceType, int]] = {
            Color.WHITE: {pt: 0 for pt in expected_hand},
            Color.BLACK: {pt: 0 for pt in expected_hand},
        }
        seen_labels: set[str] = set()
        found_queens: dict[Color, Coord | None] = {Color.WHITE: None, Color.BLACK: None}

        for coord in self.graph.occupied_coords:
            node = self.graph.nodes[coord]
            for height_idx, piece in enumerate(node.stack):
                label = piece.label
                assert label not in seen_labels, f"Duplicate piece {label} on board"
                seen_labels.add(label)

                if height_idx > 0:
                    assert piece.piece_type in (PieceType.BEETLE, PieceType.MOSQUITO), (
                        f"Non-climbing piece {piece} at stack height {height_idx} on {coord}"
                    )

                board_counts[piece.color][piece.piece_type] += 1
                if piece.piece_type is PieceType.QUEEN:
                    assert found_queens[piece.color] is None, f"Duplicate Queen for {piece.color}"
                    found_queens[piece.color] = coord

        for color in (Color.WHITE, Color.BLACK):
            for pt, initial_cnt in expected_hand.items():
                in_hand = self.hands[color][pt]
                on_board = board_counts[color][pt]
                assert in_hand >= 0, f"Negative hand count for {color.name} {pt.name}"
                assert in_hand + on_board == initial_cnt, (
                    f"Piece conservation failed for {color.name} {pt.name}: "
                    f"hand={in_hand} + board={on_board} != {initial_cnt}"
                )
            assert self.queen_coords[color] == found_queens[color], (
                f"Queen coord mismatch for {color.name}: "
                f"tracked={self.queen_coords[color]} vs actual={found_queens[color]}"
            )
            assert self.queens_placed[color] == (found_queens[color] is not None), (
                f"queens_placed mismatch for {color.name}"
            )

    def clone(self) -> GameState:
        """Return an independent deep copy of this game state."""
        copy = GameState.__new__(GameState)
        copy.config = self.config
        copy.graph = self.graph.clone()
        copy.hands = {
            Color.WHITE: self.hands[Color.WHITE].copy(),
            Color.BLACK: self.hands[Color.BLACK].copy(),
        }
        copy._placed_counts = self._placed_counts.copy()
        copy.ply = self.ply
        copy.queens_placed = self.queens_placed.copy()
        copy.queen_coords = self.queen_coords.copy()
        copy.last_moved_coord = self.last_moved_coord
        copy.consecutive_passes = self.consecutive_passes
        copy._cached_hash = self._cached_hash
        copy.position_counts = self.position_counts.copy()
        return copy
