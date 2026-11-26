"""Comprehensive unit & property tests for Slice 2: Topology, Movement, and Valid Boards."""

from __future__ import annotations

import random

import pytest

from alphahive.core.graph import HiveGraph
from alphahive.core.moves import generate_movement_actions, piece_movement_targets
from alphahive.core.state import GameState
from alphahive.core.topology import (
    can_beetle_step,
    can_ground_slide,
    compute_articulation_points,
    is_hive_connected,
)
from alphahive.core.types import (
    ORIGIN,
    Action,
    ActionType,
    Color,
    Coord,
    Direction,
    GameResult,
    Piece,
    PieceType,
)


def _brute_force_articulation_points(graph: HiveGraph) -> set[Coord]:
    """Reference O(V*(V+E)) oracle for articulation points by trial removal."""
    if len(graph.occupied_coords) <= 2:
        return set()
    cuts: set[Coord] = set()
    for coord in list(graph.occupied_coords):
        clone = graph.clone()
        # Empty the entire stack at coord to test graph cut-vertex
        while clone[coord].is_occupied:
            clone.pop_piece(coord)
        if not is_hive_connected(clone):
            cuts.add(coord)
    return cuts


class TestTopologyAndOneHiveRule:
    def test_linear_chain_articulation_points(self) -> None:
        g = HiveGraph()
        coords = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]
        for i, c in enumerate(coords):
            g.push_piece(c, Piece(Color.WHITE if i % 2 == 0 else Color.BLACK, PieceType.ANT, i + 1))

        cuts = compute_articulation_points(g)
        assert cuts == {(1, 0), (2, 0), (3, 0)}
        assert cuts == _brute_force_articulation_points(g)
        assert not g[(0, 0)].is_pinned
        assert g[(2, 0)].is_pinned
        assert not g[(4, 0)].is_pinned

    def test_closed_ring_has_no_articulation_points(self) -> None:
        """A 6-hex ring around (0, 0) has zero cut-vertices."""
        g = HiveGraph()
        ring = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]
        for i, c in enumerate(ring):
            g.push_piece(c, Piece(Color.WHITE, PieceType.ANT, i + 1))

        assert is_hive_connected(g)
        cuts = compute_articulation_points(g)
        assert cuts == set()
        assert cuts == _brute_force_articulation_points(g)

    def test_lollipop_graph_articulation_points(self) -> None:
        """A 6-ring with a 2-hex tail: junction + middle tail node are pinned."""
        g = HiveGraph()
        ring = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]
        tail = [(2, 0), (3, 0)]
        for i, c in enumerate(ring + tail):
            g.push_piece(c, Piece(Color.WHITE, PieceType.ANT, i + 1))

        cuts = compute_articulation_points(g)
        assert cuts == {(1, 0), (2, 0)}
        assert cuts == _brute_force_articulation_points(g)

    def test_figure_eight_single_articulation_point(self) -> None:
        """Two triangles sharing a single vertex (0,0): only (0,0) is pinned."""
        g = HiveGraph()
        # Left triangle: (0,0), (-1,0), (-1,1)
        # Right triangle: (0,0), (1,0), (1,-1)
        coords = [(0, 0), (-1, 0), (-1, 1), (1, 0), (1, -1)]
        for i, c in enumerate(coords):
            g.push_piece(c, Piece(Color.WHITE, PieceType.ANT, i + 1))

        cuts = compute_articulation_points(g)
        assert cuts == {(0, 0)}
        assert cuts == _brute_force_articulation_points(g)

    def test_stacked_beetle_on_cut_vertex_can_still_move(self) -> None:
        """A Beetle sitting at height 2 on a cut-vertex does NOT break the hive when moving."""
        g = HiveGraph()
        g.push_piece((-1, 0), Piece(Color.WHITE, PieceType.QUEEN))
        g.push_piece((0, 0), Piece(Color.BLACK, PieceType.QUEEN))
        g.push_piece((1, 0), Piece(Color.BLACK, PieceType.ANT, 1))
        # White Beetle climbs on top of (0, 0), which is a cut-vertex
        g.push_piece((0, 0), Piece(Color.WHITE, PieceType.BEETLE, 1))

        cuts = compute_articulation_points(g)
        assert (0, 0) in cuts
        assert g[(0, 0)].is_pinned
        assert g[(0, 0)].height == 2

        # Because height == 2, the Beetle on top CAN move to all 6 neighbors!
        targets = piece_movement_targets(g, (0, 0))
        assert len(targets) == 6


class TestGatesAndSliding:
    def test_ground_gate_blocks_slide_into_pocket(self) -> None:
        """A piece at (0,0) cannot slide E into (1,0) if NE=(1,-1) and SE=(0,1) are occupied."""
        g = HiveGraph()
        g.push_piece((0, 0), Piece(Color.WHITE, PieceType.QUEEN))
        g.push_piece((1, -1), Piece(Color.BLACK, PieceType.ANT, 1))
        g.push_piece((0, 1), Piece(Color.BLACK, PieceType.ANT, 2))
        g.push_piece((0, -1), Piece(Color.WHITE, PieceType.SPIDER, 1))
        # Connect top and bottom around the left so (0,0) isn't a cut-vertex
        g.push_piece((-1, 0), Piece(Color.WHITE, PieceType.ANT, 1))
        g.push_piece((-1, 1), Piece(Color.WHITE, PieceType.ANT, 2))

        assert can_ground_slide(g[(0, 0)], Direction.E, ignored_coord=(0, 0)) is None

    def test_ground_slide_forbids_jumping_across_empty_gap(self) -> None:
        """Even if a destination hex touches the hive on its far side, you cannot slide across open air."""
        g = HiveGraph()
        # C-shape: (0,0) touches (-1,0) [W], (-1,1) [SW], (0,1) [SE], (1,1), (2,0), (2,-1)
        # Moving (0,0) -> NE=(1,-1): right_gate is E=(1,0)[empty], left_gate is NW=(0,-1)[empty].
        # Even though (2,-1) is adjacent to (1,-1), (0,0) cannot slide directly to (1,-1)!
        g.push_piece((0, 0), Piece(Color.WHITE, PieceType.QUEEN))
        g.push_piece((-1, 0), Piece(Color.BLACK, PieceType.ANT, 1))
        g.push_piece((-1, 1), Piece(Color.BLACK, PieceType.ANT, 2))
        g.push_piece((0, 1), Piece(Color.WHITE, PieceType.ANT, 1))
        g.push_piece((1, 1), Piece(Color.WHITE, PieceType.ANT, 2))
        g.push_piece((2, 0), Piece(Color.BLACK, PieceType.QUEEN))
        g.push_piece((2, -1), Piece(Color.BLACK, PieceType.SPIDER, 1))

        assert can_ground_slide(g[(0, 0)], Direction.NE, ignored_coord=(0, 0)) is None

    def test_beetle_3d_gate_rules(self) -> None:
        """Verify Beetle 3D gate at heights 0->0, 0->1, 1->0, and 1->1."""
        g = HiveGraph()
        # Source=(0,0), Target=E=(1,0), Gates: NE=(1,-1) and SE=(0,1)
        g.push_piece((0, 0), Piece(Color.WHITE, PieceType.BEETLE, 1))
        g.push_piece((1, -1), Piece(Color.BLACK, PieceType.ANT, 1))
        g.push_piece((0, 1), Piece(Color.BLACK, PieceType.ANT, 2))

        # 1) Ground (h_src=0) to Empty (h_dst=0) between two height-1 gates: BLOCKED
        assert can_beetle_step(g[(0, 0)], Direction.E) is None

        # 2) Ground (h_src=0) climbing UP onto height-1 (h_dst=1) between two height-1 gates: ALLOWED
        g.push_piece((1, 0), Piece(Color.BLACK, PieceType.QUEEN))
        assert can_beetle_step(g[(0, 0)], Direction.E) is g[(1, 0)]

        # 3) Add Beetles on both flanking gates so both gates are height 2: NOW BLOCKED!
        g.push_piece((1, -1), Piece(Color.BLACK, PieceType.BEETLE, 1))
        g.push_piece((0, 1), Piece(Color.WHITE, PieceType.BEETLE, 2))
        assert can_beetle_step(g[(0, 0)], Direction.E) is None

        # 4) If source Beetle is already elevated (h_src=1, stack height 2) moving onto height-1
        #    between two height-2 gates: STILL BLOCKED (min(2,2) > max(1,1))
        g.pop_piece((0, 0))
        g.push_piece((0, 0), Piece(Color.WHITE, PieceType.QUEEN))
        g.push_piece((0, 0), Piece(Color.WHITE, PieceType.BEETLE, 1))
        assert can_beetle_step(g[(0, 0)], Direction.E) is None

        # 5) Remove one flanking Beetle so gates are (2, 1): min(2,1) == 1 <= max(1,1) -> ALLOWED!
        g.pop_piece((1, -1))
        assert can_beetle_step(g[(0, 0)], Direction.E) is g[(1, 0)]


class TestPieceMovementRules:
    def test_no_moves_allowed_before_own_queen_placed(self) -> None:
        state = GameState()
        state.apply_action(Action.place(PieceType.ANT, (0, 0)))     # W1 (no Queen)
        state.apply_action(Action.place(PieceType.QUEEN, (1, 0)))   # B1 (Black has Queen)
        # White's turn: White has NOT placed Queen, so 0 movement actions
        assert state.legal_movement_actions() == []

        state.apply_action(Action.place(PieceType.QUEEN, (-1, 0)))  # W2 (White places Queen)
        # Black's turn: Black HAS placed Queen, so Black's Queen at (1,0) can slide to (1,-1) and (0,1)
        black_moves = state.legal_movement_actions()
        assert set(black_moves) == {
            Action.move((1, 0), (1, -1)),
            Action.move((1, 0), (0, 1)),
        }

    def test_grasshopper_jumps_over_lines_and_ignores_gates(self) -> None:
        """Grasshopper jumps over 1+ pieces in straight lines and ignores gates."""
        g = HiveGraph()
        # Surrounded pocket with Grasshopper at (0,0) and a ring around it, plus an extra piece E
        g.push_piece((0, 0), Piece(Color.WHITE, PieceType.GRASSHOPPER, 1))
        g.push_piece((1, 0), Piece(Color.BLACK, PieceType.ANT, 1))
        g.push_piece((2, 0), Piece(Color.BLACK, PieceType.ANT, 2))
        g.push_piece((1, -1), Piece(Color.WHITE, PieceType.ANT, 1))
        g.push_piece((0, -1), Piece(Color.WHITE, PieceType.ANT, 2))
        g.push_piece((-1, 0), Piece(Color.BLACK, PieceType.QUEEN))
        g.push_piece((-1, 1), Piece(Color.WHITE, PieceType.QUEEN))
        g.push_piece((0, 1), Piece(Color.BLACK, PieceType.SPIDER, 1))

        compute_articulation_points(g)
        targets = set(piece_movement_targets(g, (0, 0)))
        # Should jump E over (1,0),(2,0) to (3,0), and over each of the other 5 ring pieces
        assert targets == {
            (3, 0),    # E
            (2, -2),   # NE
            (0, -2),   # NW
            (-2, 0),   # W
            (-2, 2),   # SW
            (0, 2),    # SE
        }

    def test_spider_moves_exact_3_steps_without_using_own_origin_as_wall(self) -> None:
        """Spider on a 2-piece line can only slide around the single other piece."""
        g = HiveGraph()
        g.push_piece((0, 0), Piece(Color.WHITE, PieceType.SPIDER, 1))
        g.push_piece((1, 0), Piece(Color.BLACK, PieceType.QUEEN))

        compute_articulation_points(g)
        # Around (1,0), the 6 perimeter hexes in order from (0,0) are:
        # Step 1: (1,-1) or (0,1)
        # Step 2: (2,-1) or (1,1)
        # Step 3: (2,0)  (both clockwise and counter-clockwise reach (2,0) in exactly 3 steps!)
        assert piece_movement_targets(g, (0, 0)) == [(2, 0)]

    def test_spider_on_3_piece_line_exact_destinations(self) -> None:
        g = HiveGraph()
        g.push_piece((0, 0), Piece(Color.WHITE, PieceType.SPIDER, 1))
        g.push_piece((1, 0), Piece(Color.BLACK, PieceType.QUEEN))
        g.push_piece((2, 0), Piece(Color.WHITE, PieceType.QUEEN))

        compute_articulation_points(g)
        # Perimeter around {(1,0), (2,0)} starting from (0,0):
        # Upper path: (1,-1) -> (2,-1) -> (3,-1)
        # Lower path: (0,1) -> (1,1) -> (2,1)
        assert set(piece_movement_targets(g, (0, 0))) == {(3, -1), (2, 1)}

    def test_ant_reaches_full_perimeter_but_not_gated_inner_pocket(self) -> None:
        """Ant circles the entire hive but cannot squeeze into a gated inner hex."""
        g = HiveGraph()
        # 5 pieces of a 6-ring around (0,0) plus an Ant attached outside at (2,0).
        # Missing ring hex is (-1, 0), so (0, 0) is a 1-hex pocket with gates (-1,1) and (0,-1).
        # Wait: let's make a full 5-ring where the entrance to (0,0) is gated!
        # Full 6-ring around (0,0) has NO entrance to (0,0), so Ant definitely cannot enter (0,0).
        ring = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]
        for i, c in enumerate(ring):
            g.push_piece(c, Piece(Color.BLACK, PieceType.SPIDER, i + 1))
        g.push_piece((2, 0), Piece(Color.WHITE, PieceType.ANT, 1))

        compute_articulation_points(g)
        targets = set(piece_movement_targets(g, (2, 0)))
        assert (0, 0) not in targets
        assert (2, 0) not in targets
        # All 12 outer perimeter hexes around the 6-ring (minus (2,0) itself = 11) should be reachable!
        assert len(targets) == 11


class TestWinDrawAndForcedPass:
    def test_win_detection_valid_sequence(self) -> None:
        """Complete legal sequence ending in WHITE_WINS with Black Queen buried under a Beetle."""
        state = GameState()
        state.apply_action(Action.place(PieceType.QUEEN, (0, 0)))        # W
        state.apply_action(Action.place(PieceType.QUEEN, (1, 0)))        # B
        state.apply_action(Action.place(PieceType.BEETLE, (-1, 0)))      # W
        state.apply_action(Action.place(PieceType.ANT, (2, 0)))          # B  -> bQ neighbors: (0,0), (2,0)
        state.apply_action(Action.place(PieceType.ANT, (-2, 0)))         # W
        state.apply_action(Action.place(PieceType.ANT, (2, -1)))         # B
        state.apply_action(Action.move((-2, 0), (1, -1)))                # W Ant -> (1,-1) [3/6]
        state.apply_action(Action.place(PieceType.SPIDER, (3, -1)))      # B
        state.apply_action(Action.place(PieceType.ANT, (-2, 0)))         # W
        state.apply_action(Action.place(PieceType.GRASSHOPPER, (3, 0)))  # B
        state.apply_action(Action.move((-2, 0), (2, -1)), validate=False) if False else None
        # Move W Ant from (-2,0) to (1,1) [4/6]
        state.apply_action(Action.move((-2, 0), (1, 1)))
        state.apply_action(Action.place(PieceType.GRASSHOPPER, (4, 0)))  # B
        # Move W Beetle onto wQ (0,0) then onto bQ (1,0)
        state.apply_action(Action.move((-1, 0), (0, 0)))
        state.apply_action(Action.place(PieceType.GRASSHOPPER, (5, 0)))  # B
        state.apply_action(Action.move((0, 0), (1, 0)))                  # W Beetle on top of bQ!
        state.apply_action(Action.place(PieceType.BEETLE, (6, 0)))       # B
        # Now bQ at (1,0) has 4 neighbors occupied: (0,0), (2,0), (1,-1), (1,1).
        # Missing neighbors of (1,0): (0,1) and (2,-1) is ALREADY occupied by bA!
        # Wait: (2,-1) is E of (1,-1), NOT adjacent to (1,0). Neighbors of (1,0) are:
        # E=(2,0)[occ], NE=(2,-1)[occ!], NW=(1,-1)[occ], W=(0,0)[occ], SW=(0,1)[empty], SE=(1,1)[occ]!
        # So bQ already has 5/6 neighbors occupied; only (0,1) is empty!
        assert state.result() is GameResult.IN_PROGRESS
        assert not state.is_queen_surrounded(Color.BLACK)

        # White places Ant at (-1, 0) and slides it to (0, 1) -> surrounds bQ (6/6)!
        state.apply_action(Action.place(PieceType.ANT, (-1, 0)))
        state.apply_action(Action.place(PieceType.BEETLE, (7, 0)))
        state.apply_action(Action.move((-1, 0), (0, 1)))
        state.validate_state()

        assert state.is_queen_surrounded(Color.BLACK)
        assert state.result() is GameResult.WHITE_WINS
        assert state.is_terminal
        assert state.legal_actions() == []
        with pytest.raises(ValueError):
            state.apply_action(Action.pass_turn())

    def test_simultaneous_draw_when_both_queens_surrounded(self) -> None:
        """If one move fills the last empty neighbor of both Queens simultaneously -> DRAW."""
        state = GameState()
        # Construct a valid state where wQ=(0,0) and bQ=(1,0) both lack only (1,-1)
        g = state.graph
        # Use direct valid placement of pieces and sync hands so validate_state() passes
        placements = [
            ((0, 0), Color.WHITE, PieceType.QUEEN, 1),
            ((1, 0), Color.BLACK, PieceType.QUEEN, 1),
            # Remaining 4 neighbors of wQ=(0,0) besides (1,0) and (1,-1):
            ((0, -1), Color.WHITE, PieceType.ANT, 1),
            ((-1, 0), Color.WHITE, PieceType.SPIDER, 1),
            ((-1, 1), Color.WHITE, PieceType.SPIDER, 2),
            ((0, 1), Color.WHITE, PieceType.BEETLE, 1),
            # Remaining 3 neighbors of bQ=(1,0) besides (0,0), (0,1), (1,-1):
            ((1, 1), Color.BLACK, PieceType.SPIDER, 1),
            ((2, 0), Color.BLACK, PieceType.SPIDER, 2),
            ((2, -1), Color.BLACK, PieceType.BEETLE, 1),
            # A free White Ant at (-2, 0) that will slide into (1, -1)? Wait: (1,-1) is gated by (0,-1) and (2,-1)!
            # Use a White Grasshopper at (1, -2)? No, (1,-2) is empty; put Grasshopper at (-1, -1) -> jumps E over (0,-1) to (1,-1)!
            ((-1, -1), Color.WHITE, PieceType.GRASSHOPPER, 1),
        ]
        for coord, color, pt, num in placements:
            g.push_piece(coord, Piece(color, pt, num))
            state.hands[color][pt] -= 1
            state._placed_counts[(color, pt)] = max(state._placed_counts.get((color, pt), 0), num)
        state.queens_placed = {Color.WHITE: True, Color.BLACK: True}
        state.queen_coords = {Color.WHITE: (0, 0), Color.BLACK: (1, 0)}
        state.ply = 10  # White to move
        state.validate_state()

        assert state.result() is GameResult.IN_PROGRESS
        # White Grasshopper at (-1, -1) jumps E over (0, -1) into (1, -1), surrounding BOTH Queens!
        state.apply_action(Action.move((-1, -1), (1, -1)))
        state.validate_state()
        assert state.result() is GameResult.DRAW

    def test_forced_pass_when_no_placements_or_moves_exist(self) -> None:
        """When a player has no legal placements and no movable pieces, PASS is the only legal action."""
        state = GameState()
        # White has only wQ at (0,0), covered by Black's Beetle!
        # Black has bQ at (1,0) and bB1 on top of (0,0).
        # Because (0,0) has Black on top, White has ZERO friendly-colored top hexes on the board,
        # so White cannot place ANY piece from hand AND cannot move wQ (buried)!
        state.apply_action(Action.place(PieceType.QUEEN, (0, 0)))     # W
        state.apply_action(Action.place(PieceType.QUEEN, (1, 0)))     # B
        state.apply_action(Action.place(PieceType.ANT, (-1, 0)))      # W
        state.apply_action(Action.place(PieceType.BEETLE, (2, 0)))    # B
        # Wait: White has an Ant at (-1,0). Let's cover both or just have only wQ on board
        # by testing a minimal valid 3-piece state where bB covers wQ:
        s2 = GameState()
        s2.graph.push_piece((0, 0), Piece(Color.WHITE, PieceType.QUEEN, 1))
        s2.graph.push_piece((1, 0), Piece(Color.BLACK, PieceType.QUEEN, 1))
        s2.graph.push_piece((0, 0), Piece(Color.BLACK, PieceType.BEETLE, 1))
        s2.hands[Color.WHITE][PieceType.QUEEN] = 0
        s2.hands[Color.BLACK][PieceType.QUEEN] = 0
        s2.hands[Color.BLACK][PieceType.BEETLE] = 1
        s2.queens_placed = {Color.WHITE: True, Color.BLACK: True}
        s2.queen_coords = {Color.WHITE: (0, 0), Color.BLACK: (1, 0)}
        s2.ply = 4  # White's turn
        s2.validate_state()

        assert s2.legal_placement_actions() == []
        assert s2.legal_movement_actions() == []
        assert s2.legal_actions() == [Action.pass_turn()]

        s2.apply_action(Action.pass_turn())
        assert s2.ply == 5
        assert s2.current_player is Color.BLACK
        # Black has legal moves, so Black CANNOT pass
        with pytest.raises(ValueError):
            s2.apply_action(Action.pass_turn())


class TestComprehensiveValidBoardsFuzz:
    def test_100_random_games_preserve_all_board_invariants(self) -> None:
        """Play 100 deterministic random games and verify every single board state is 100% valid."""
        rng = random.Random(42)
        total_plies = 0
        terminal_games = 0
        passes_seen = 0
        moves_seen = 0
        placements_seen = 0

        for game_idx in range(100):
            state = GameState()
            state.validate_state()

            for step in range(60):
                if state.is_terminal:
                    terminal_games += 1
                    break

                actions = state.legal_actions()
                assert len(actions) > 0, f"Game {game_idx} ply {step}: non-terminal state had 0 actions"

                # Periodically cross-check Tarjan's articulation points against brute-force oracle
                if step % 10 == 0 and state.graph.num_occupied >= 3:
                    tarjan_cuts = compute_articulation_points(state.graph)
                    brute_cuts = _brute_force_articulation_points(state.graph)
                    assert tarjan_cuts == brute_cuts, (
                        f"Game {game_idx} ply {step}: Tarjan {tarjan_cuts} != Brute {brute_cuts}"
                    )

                # Periodically verify EVERY legal move from this state yields a valid connected board
                if step % 15 == 5:
                    for act in actions:
                        branch = state.clone()
                        branch.apply_action(act, validate=False)
                        branch.validate_state()

                chosen = rng.choice(actions)
                if chosen.action_type is ActionType.PLACE:
                    placements_seen += 1
                elif chosen.action_type is ActionType.MOVE:
                    moves_seen += 1
                else:
                    passes_seen += 1

                state.apply_action(chosen, validate=True)
                state.validate_state()
                total_plies += 1

        assert total_plies > 4000
        assert placements_seen > 1000
        assert moves_seen > 1000


class TestInvalidBoardDetectionAndEdgeCases:
    def test_validate_state_rejects_disconnected_hive(self) -> None:
        state = GameState()
        state.graph.push_piece((0, 0), Piece(Color.WHITE, PieceType.QUEEN, 1))
        state.graph.push_piece((3, 0), Piece(Color.BLACK, PieceType.QUEEN, 1))
        state.hands[Color.WHITE][PieceType.QUEEN] = 0
        state.hands[Color.BLACK][PieceType.QUEEN] = 0
        state.queens_placed = {Color.WHITE: True, Color.BLACK: True}
        state.queen_coords = {Color.WHITE: (0, 0), Color.BLACK: (3, 0)}

        with pytest.raises(AssertionError, match="One Hive Rule violated"):
            state.validate_state()

    def test_validate_state_rejects_non_climber_in_stack(self) -> None:
        state = GameState()
        state.graph.push_piece((0, 0), Piece(Color.WHITE, PieceType.QUEEN, 1))
        state.graph.push_piece((0, 0), Piece(Color.BLACK, PieceType.ANT, 1))
        state.hands[Color.WHITE][PieceType.QUEEN] = 0
        state.hands[Color.BLACK][PieceType.ANT] -= 1
        state.queens_placed[Color.WHITE] = True
        state.queen_coords[Color.WHITE] = (0, 0)

        with pytest.raises(AssertionError, match="Non-climbing piece"):
            state.validate_state()

    def test_validate_state_rejects_piece_conservation_error(self) -> None:
        state = GameState()
        state.graph.push_piece((0, 0), Piece(Color.WHITE, PieceType.QUEEN, 1))
        # Forgot to decrement hand count
        state.queens_placed[Color.WHITE] = True
        state.queen_coords[Color.WHITE] = (0, 0)

        with pytest.raises(AssertionError, match="Piece conservation failed"):
            state.validate_state()

    def test_pinned_grasshopper_and_ground_beetle_cannot_move(self) -> None:
        """Cut-vertex Grasshopper and height-1 Beetle are both pinned by the One Hive Rule."""
        g = HiveGraph()
        g.push_piece((-1, 0), Piece(Color.WHITE, PieceType.QUEEN, 1))
        g.push_piece((0, 0), Piece(Color.WHITE, PieceType.GRASSHOPPER, 1))
        g.push_piece((1, 0), Piece(Color.BLACK, PieceType.BEETLE, 1))
        g.push_piece((2, 0), Piece(Color.BLACK, PieceType.QUEEN, 1))

        compute_articulation_points(g)
        assert g[(0, 0)].is_pinned
        assert g[(1, 0)].is_pinned
        assert piece_movement_targets(g, (0, 0)) == []
        assert piece_movement_targets(g, (1, 0)) == []

    def test_five_high_beetle_stack_and_unstack(self) -> None:
        """All 4 base-game Beetles stacked on top of a Queen (height 5) remain valid."""
        state = GameState()
        state.graph.push_piece((0, 0), Piece(Color.WHITE, PieceType.QUEEN, 1))
        state.graph.push_piece((1, 0), Piece(Color.BLACK, PieceType.QUEEN, 1))
        beetles = [
            Piece(Color.WHITE, PieceType.BEETLE, 1),
            Piece(Color.BLACK, PieceType.BEETLE, 1),
            Piece(Color.WHITE, PieceType.BEETLE, 2),
            Piece(Color.BLACK, PieceType.BEETLE, 2),
        ]
        for b in beetles:
            state.graph.push_piece((0, 0), b)
        state.hands[Color.WHITE][PieceType.QUEEN] = 0
        state.hands[Color.BLACK][PieceType.QUEEN] = 0
        state.hands[Color.WHITE][PieceType.BEETLE] = 0
        state.hands[Color.BLACK][PieceType.BEETLE] = 0
        state.queens_placed = {Color.WHITE: True, Color.BLACK: True}
        state.queen_coords = {Color.WHITE: (0, 0), Color.BLACK: (1, 0)}
        state.ply = 7  # Black's turn (top of stack is bB2)
        state.validate_state()

        assert state.graph[(0, 0)].height == 5
        assert state.graph[(0, 0)].top_color is Color.BLACK
        # Top Beetle at height 5 can move to all 6 neighbors (no height-5 flanking walls exist!)
        compute_articulation_points(state.graph)
        assert len(piece_movement_targets(state.graph, (0, 0))) == 6

        # Step top Black Beetle off onto (0, -1), revealing White Beetle underneath
        state.apply_action(Action.move((0, 0), (0, -1)))
        state.validate_state()
        assert state.graph[(0, 0)].height == 4
        assert state.graph[(0, 0)].top_color is Color.WHITE

    def test_opening_action_counts_perft(self) -> None:
        """Known exact legal action counts for opening plies of base Hive."""
        state = GameState()
        # Ply 0: 5 piece types at origin (0,0)
        assert len(state.legal_actions()) == 5
        state.apply_action(Action.place(PieceType.QUEEN, ORIGIN))
        # Ply 1: 5 piece types * 6 neighbors = 30
        assert len(state.legal_actions()) == 30
        state.apply_action(Action.place(PieceType.QUEEN, (1, 0)))
        # Ply 2 (White): 4 remaining piece types * 3 valid coords = 12 placements
        # + White Queen at (0,0) has 2 legal slides: (1,-1) and (0,1) -> 14 total!
        assert len(state.legal_placement_actions()) == 12
        assert len(state.legal_movement_actions()) == 2
        assert len(state.legal_actions()) == 14

