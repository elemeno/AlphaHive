"""Unit tests for Slice 1: Hybrid Hex Graph & Placement Rules."""

from __future__ import annotations

import pytest

from alphahive.core.graph import HiveGraph
from alphahive.core.render import render_graph, render_state
from alphahive.core.state import GameState
from alphahive.core.types import (
    ALL_DIRECTIONS,
    ORIGIN,
    Action,
    Color,
    Direction,
    GameConfig,
    Piece,
    PieceType,
)


class TestDirections:
    def test_opposite_and_gates(self) -> None:
        for d in ALL_DIRECTIONS:
            assert d.opposite.opposite is d
            dq, dr = d.delta
            odq, odr = d.opposite.delta
            assert (dq + odq, dr + odr) == (0, 0)

            # Flanking gate deltas must sum to the direction delta
            rq, rr = d.right_gate.delta
            lq, lr = d.left_gate.delta
            assert (rq + lq, rr + lr) == (dq, dr)


class TestHiveGraph:
    def test_initial_graph(self) -> None:
        g = HiveGraph()
        g.verify_invariants()
        assert g.is_empty
        assert g.num_occupied == 0
        assert g.num_boundary == 1
        assert ORIGIN in g
        assert g[ORIGIN].is_empty

    def test_push_creates_six_linked_boundary_nodes_and_cycle_closure(self) -> None:
        g = HiveGraph()
        w_q = Piece(Color.WHITE, PieceType.QUEEN)
        origin_node = g.push_piece(ORIGIN, w_q)
        g.verify_invariants()

        assert g.num_occupied == 1
        assert g.num_boundary == 6
        assert origin_node.top_piece == w_q

        # Cycle closure check: E -> NW -> SW returns to the exact same origin HexNode
        e_node = origin_node.neighbor(Direction.E)
        assert e_node is not None and e_node.coord == (1, 0)
        ne_node = e_node.neighbor(Direction.NW)
        assert ne_node is not None and ne_node.coord == (1, -1)
        assert ne_node is origin_node.neighbor(Direction.NE)
        back_to_origin = ne_node.neighbor(Direction.SW)
        assert back_to_origin is origin_node

    def test_inner_pocket_shared_boundary_node(self) -> None:
        """Placing 3 pieces around a common empty hex yields a single shared boundary node."""
        g = HiveGraph()
        # Surround (1, -1) from (0, 0), (1, 0), and (0, -1)
        g.push_piece((0, 0), Piece(Color.WHITE, PieceType.ANT, 1))
        g.push_piece((1, 0), Piece(Color.BLACK, PieceType.ANT, 1))
        g.push_piece((0, -1), Piece(Color.WHITE, PieceType.SPIDER, 1))
        g.verify_invariants()

        pocket = g[(1, -1)]
        assert pocket.is_empty
        assert pocket is g[(0, 0)].neighbor(Direction.NE)
        assert pocket is g[(1, 0)].neighbor(Direction.NW)
        assert pocket is g[(0, -1)].neighbor(Direction.E)
        assert len(list(pocket.occupied_neighbors())) == 3

    def test_stack_push_and_pop_preserves_underneath_piece(self) -> None:
        g = HiveGraph()
        w_q = Piece(Color.WHITE, PieceType.QUEEN)
        b_b = Piece(Color.BLACK, PieceType.BEETLE, 1)

        g.push_piece(ORIGIN, w_q)
        g.push_piece(ORIGIN, b_b)
        g.verify_invariants()

        node = g[ORIGIN]
        assert node.height == 2
        assert node.top_piece == b_b
        assert node.top_color is Color.BLACK

        popped = g.pop_piece(ORIGIN)
        g.verify_invariants()
        assert popped == b_b
        assert node.height == 1
        assert node.top_piece == w_q
        assert node.top_color is Color.WHITE

    def test_pop_prunes_orphaned_boundary_nodes_and_resets_when_empty(self) -> None:
        g = HiveGraph()
        p1 = Piece(Color.WHITE, PieceType.ANT, 1)
        p2 = Piece(Color.BLACK, PieceType.ANT, 1)
        g.push_piece((0, 0), p1)
        g.push_piece((1, 0), p2)
        g.verify_invariants()
        assert g.num_occupied == 2
        assert g.num_boundary == 8  # 6 + 6 - 2 occupied - 2 shared

        g.pop_piece((1, 0))
        g.verify_invariants()
        assert g.num_occupied == 1
        assert g.num_boundary == 6
        assert (2, 0) not in g  # orphaned neighbor of (1, 0) pruned

        g.pop_piece((0, 0))
        g.verify_invariants()
        assert g.is_empty
        assert set(g.nodes.keys()) == {ORIGIN}

    def test_clone_independence(self) -> None:
        g = HiveGraph()
        g.push_piece((0, 0), Piece(Color.WHITE, PieceType.QUEEN))
        g.push_piece((1, 0), Piece(Color.BLACK, PieceType.QUEEN))

        cloned = g.clone()
        cloned.verify_invariants()
        cloned.push_piece((-1, 0), Piece(Color.WHITE, PieceType.ANT, 1))
        cloned.verify_invariants()

        assert g.num_occupied == 2
        assert cloned.num_occupied == 3
        assert g[(0, 0)] is not cloned[(0, 0)]
        assert g[(-1, 0)].is_empty
        assert cloned[(-1, 0)].is_occupied


class TestPlacementRules:
    def test_first_two_turns_placement(self) -> None:
        state = GameState()
        assert state.current_player is Color.WHITE
        assert state.legal_placement_coords() == [ORIGIN]

        state.apply_action(Action.place(PieceType.SPIDER, ORIGIN))
        state.graph.verify_invariants()

        assert state.current_player is Color.BLACK
        black_coords = set(state.legal_placement_coords())
        assert len(black_coords) == 6
        assert ORIGIN not in black_coords

        state.apply_action(Action.place(PieceType.GRASSHOPPER, (1, 0)))
        state.graph.verify_invariants()

        # Turn 2 (White's 2nd turn): must touch (0,0) White, cannot touch (1,0) Black.
        # (0,0) neighbors: E=(1,0)[occ], NE=(1,-1)[touches B], SE=(0,1)[touches B],
        # NW=(0,-1), W=(-1,0), SW=(-1,1) -> exactly 3 legal coords!
        assert state.current_player is Color.WHITE
        assert set(state.legal_placement_coords()) == {(0, -1), (-1, 0), (-1, 1)}

    def test_beetle_on_top_overrides_adjacency_color(self) -> None:
        """A Black Beetle sitting atop a White piece makes adjacent empty hexes count as Black."""
        state = GameState()
        state.apply_action(Action.place(PieceType.ANT, (0, 0)))      # White
        state.apply_action(Action.place(PieceType.QUEEN, (1, 0)))    # Black (must place Q to move)
        state.apply_action(Action.place(PieceType.QUEEN, (-1, 0)))   # White
        state.apply_action(Action.place(PieceType.BEETLE, (2, 0)))   # Black
        state.apply_action(Action.place(PieceType.SPIDER, (-2, 0)))  # White
        # Move Black's Beetle onto Black's Queen at (1, 0), then onto White's Ant at (0, 0)
        state.apply_action(Action.move((2, 0), (1, 0)))
        state.apply_action(Action.place(PieceType.GRASSHOPPER, (-3, 0)))  # White
        state.apply_action(Action.move((1, 0), (0, 0)))
        state.validate_state()

        assert state.graph[(0, 0)].height == 2
        assert state.graph[(0, 0)].top_color is Color.BLACK

        # Now it's White's turn: (-1, 0) is White, (0, 0) has Black on top.
        # Empty hexes adjacent to (0, 0) cannot be used by White!
        white_legal = set(state.legal_placement_coords(Color.WHITE))
        assert (0, -1) not in white_legal
        assert (-1, 1) not in white_legal
        assert (-1, -1) in white_legal

        # Meanwhile, Black can place on (1, -1) and (0, 1) which touch (0, 0)[B] and (1, 0)[B]!
        black_legal = set(state.legal_placement_coords(Color.BLACK))
        assert (1, -1) in black_legal
        assert (0, 1) in black_legal

    def test_fourth_turn_forced_queen_rule(self) -> None:
        state = GameState()
        # Ply 0 (W1), 1 (B1), 2 (W2), 3 (B2), 4 (W3), 5 (B3) — neither places Queen
        moves = [
            Action.place(PieceType.ANT, (0, 0)),       # W1
            Action.place(PieceType.ANT, (1, 0)),       # B1
            Action.place(PieceType.SPIDER, (-1, 0)),   # W2
            Action.place(PieceType.SPIDER, (2, 0)),    # B2
            Action.place(PieceType.BEETLE, (-2, 0)),   # W3
            Action.place(PieceType.BEETLE, (3, 0)),    # B3
        ]
        for action in moves:
            state.apply_action(action)

        # Ply 6 (W4): White MUST place Queen
        assert state.ply == 6
        assert state.must_place_queen(Color.WHITE)
        assert state.legal_placement_piece_types(Color.WHITE) == [PieceType.QUEEN]
        with pytest.raises(ValueError):
            state.apply_action(Action.place(PieceType.ANT, (-3, 0)))

        state.apply_action(Action.place(PieceType.QUEEN, (-3, 0)))
        assert state.queens_placed[Color.WHITE]

        # Ply 7 (B4): Black MUST place Queen
        assert state.ply == 7
        assert state.must_place_queen(Color.BLACK)
        assert state.legal_placement_piece_types(Color.BLACK) == [PieceType.QUEEN]
        state.apply_action(Action.place(PieceType.QUEEN, (4, 0)))
        assert state.queens_placed[Color.BLACK]

    def test_tournament_rule_disallows_first_turn_queen(self) -> None:
        state = GameState(GameConfig(tournament_rule_no_first_turn_queen=True))
        assert PieceType.QUEEN not in state.legal_placement_piece_types(Color.WHITE)
        state.apply_action(Action.place(PieceType.ANT, ORIGIN))
        assert PieceType.QUEEN not in state.legal_placement_piece_types(Color.BLACK)
        state.apply_action(Action.place(PieceType.ANT, (1, 0)))
        assert PieceType.QUEEN in state.legal_placement_piece_types(Color.WHITE)

    def test_expansion_config_adds_pieces(self) -> None:
        cfg = GameConfig(include_mosquito=True, include_ladybug=True, include_pillbug=True)
        state = GameState(cfg)
        assert state.hands[Color.WHITE][PieceType.MOSQUITO] == 1
        assert state.hands[Color.WHITE][PieceType.LADYBUG] == 1
        assert state.hands[Color.WHITE][PieceType.PILLBUG] == 1
        assert sum(state.hands[Color.WHITE].values()) == 14

    def test_render_output(self) -> None:
        state = GameState()
        state.apply_action(Action.place(PieceType.QUEEN, (0, 0)))
        state.apply_action(Action.place(PieceType.ANT, (1, 0)))
        text = render_state(state)
        assert "wQ" in text
        assert "bA1" in text
        assert "Ply: 2" in text
        assert "*" in text  # highlighted legal placement coords
        assert render_graph(state.graph, show_boundary=False)
