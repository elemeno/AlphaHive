"""Comprehensive unit, edge-case, and fuzz tests for Slice 11: Hive MLP (Mosquito, Ladybug, Pillbug)."""

from __future__ import annotations

import random

import torch

from alphahive.core.graph import HiveGraph
from alphahive.core.moves import generate_movement_actions, piece_movement_targets
from alphahive.core.state import GameState
from alphahive.core.topology import compute_articulation_points
from alphahive.core.types import (
    Action,
    Color,
    GameConfig,
    GameResult,
    Piece,
    PieceType,
)
from alphahive.nn.features import NODE_FEAT_DIM, collate_graph_batch, encode_actions, encode_state
from alphahive.nn.model import GNNConfig, HiveGNN
from alphahive.web.server import HiveVisualizerSession


class TestLadybugRules:
    def test_ladybug_three_step_up_across_down_exact_targets(self) -> None:
        """Ladybug on a 3-piece line climbs UP -> ACROSS -> DOWN to exact empty neighbors."""
        g = HiveGraph()
        g.push_piece((0, 0), Piece(Color.WHITE, PieceType.LADYBUG, 1))
        g.push_piece((1, 0), Piece(Color.BLACK, PieceType.QUEEN, 1))
        g.push_piece((2, 0), Piece(Color.WHITE, PieceType.QUEEN, 1))

        compute_articulation_points(g)
        # Step 1: (0,0) -> (1,0) [only occupied neighbor]
        # Step 2: (1,0) -> (2,0) [only occupied neighbor other than origin (0,0)]
        # Step 3: (2,0) -> any empty neighbor of (2,0): (3,0), (3,-1), (2,-1), (1,1), (2,1)
        expected = {(3, 0), (3, -1), (2, -1), (1, 1), (2, 1)}
        assert set(piece_movement_targets(g, (0, 0))) == expected

    def test_ladybug_cannot_move_on_two_piece_hive(self) -> None:
        """With only 1 other piece on the board, Ladybug has no 2nd occupied hex to step across to."""
        g = HiveGraph()
        g.push_piece((0, 0), Piece(Color.WHITE, PieceType.LADYBUG, 1))
        g.push_piece((1, 0), Piece(Color.BLACK, PieceType.QUEEN, 1))
        compute_articulation_points(g)
        assert piece_movement_targets(g, (0, 0)) == []

    def test_ladybug_respects_one_hive_rule(self) -> None:
        g = HiveGraph()
        g.push_piece((-1, 0), Piece(Color.WHITE, PieceType.QUEEN, 1))
        g.push_piece((0, 0), Piece(Color.WHITE, PieceType.LADYBUG, 1))
        g.push_piece((1, 0), Piece(Color.BLACK, PieceType.QUEEN, 1))
        compute_articulation_points(g)
        assert g[(0, 0)].is_pinned
        assert piece_movement_targets(g, (0, 0)) == []

    def test_ladybug_blocked_by_height_2_3d_gate_on_step_1(self) -> None:
        """Ladybug climbing UP onto height-1 (1,0) is blocked if both flanking gates have height 2."""
        g = HiveGraph()
        g.push_piece((0, 0), Piece(Color.WHITE, PieceType.LADYBUG, 1))
        g.push_piece((1, 0), Piece(Color.BLACK, PieceType.QUEEN, 1))
        g.push_piece((2, 0), Piece(Color.WHITE, PieceType.QUEEN, 1))
        # Flanking gates of (0,0) -> E=(1,0) are NE=(1,-1) and SE=(0,1)
        g.push_piece((1, -1), Piece(Color.BLACK, PieceType.ANT, 1))
        g.push_piece((1, -1), Piece(Color.BLACK, PieceType.BEETLE, 1))
        g.push_piece((0, 1), Piece(Color.WHITE, PieceType.ANT, 1))
        g.push_piece((0, 1), Piece(Color.WHITE, PieceType.BEETLE, 1))

        compute_articulation_points(g)
        # Ladybug CAN climb onto (1,-1)[h=2] or (0,1)[h=2], so let's test specifically that
        # step 1 onto (1,0) is blocked while step 1 onto (1,-1) still works.
        targets = set(piece_movement_targets(g, (0, 0)))
        assert (3, 0) not in targets  # Would require (0,0)->(1,0)->(2,0)->(3,0), blocked at step 1!


class TestPillbugRules:
    def test_pinned_pillbug_can_throw_unpinned_enemy_and_friendly_pieces(self) -> None:
        """A pinned Pillbug cannot move itself, but CAN throw unpinned adjacent friendly & enemy tiles."""
        g = HiveGraph()
        # Chain: wQ(-1,0) -- wP(0,0) -- bQ(1,0). wP is a cut-vertex!
        g.push_piece((-1, 0), Piece(Color.WHITE, PieceType.QUEEN, 1))
        g.push_piece((0, 0), Piece(Color.WHITE, PieceType.PILLBUG, 1))
        g.push_piece((1, 0), Piece(Color.BLACK, PieceType.QUEEN, 1))

        actions = set(generate_movement_actions(g, Color.WHITE, pillbug_enabled=True))
        # wP itself is pinned -> cannot move from (0,0)
        assert not any(a.source == (0, 0) for a in actions)
        # wP CAN throw BOTH wQ(-1,0) and opponent's bQ(1,0) onto any of wP's 4 empty neighbors!
        empty_around_pb = {(1, -1), (0, -1), (-1, 1), (0, 1)}
        for dst in empty_around_pb:
            assert Action.move((-1, 0), dst) in actions
            assert Action.move((1, 0), dst) in actions

    def test_pillbug_cannot_throw_pinned_piece_or_stacked_piece(self) -> None:
        g = HiveGraph()
        # Chain: wP(-1,0) -- bA(0,0)[pinned] -- bQ(1,0)
        # Also put a stack of height 2 at (-1, -1) adjacent to wP(-1,0)
        g.push_piece((-1, 0), Piece(Color.WHITE, PieceType.PILLBUG, 1))
        g.push_piece((0, 0), Piece(Color.BLACK, PieceType.ANT, 1))
        g.push_piece((1, 0), Piece(Color.BLACK, PieceType.QUEEN, 1))
        g.push_piece((-1, -1), Piece(Color.WHITE, PieceType.QUEEN, 1))
        g.push_piece((-1, -1), Piece(Color.WHITE, PieceType.BEETLE, 1))

        actions = set(generate_movement_actions(g, Color.WHITE, pillbug_enabled=True))
        # (0,0) is pinned -> cannot be thrown
        assert not any(a.source == (0, 0) for a in actions)
        # (-1,-1) has height 2 -> cannot be thrown by Pillbug (only Beetle on top can move itself 1 step!)
        # Specifically, Beetle at (-1,-1) can only reach neighbors of (-1,-1), NOT (-2, 1) which is only adjacent to wP!
        assert Action.move((-1, -1), (-2, 1)) not in actions

    def test_pillbug_stun_rule_blocks_thrown_piece_and_just_moved_pillbug(self) -> None:
        """A piece thrown by Pillbug is stunned on the immediately following ply."""
        cfg = GameConfig.from_expansions("mlp")
        state = GameState(cfg)
        state.apply_action(Action.place(PieceType.QUEEN, (0, 0)))     # W
        state.apply_action(Action.place(PieceType.QUEEN, (1, 0)))     # B
        state.apply_action(Action.place(PieceType.PILLBUG, (-1, 0)))  # W
        state.apply_action(Action.place(PieceType.PILLBUG, (2, 0)))   # B (just placed -> stunned for W's throw, wait: B's turn ended, now W's turn!)

        # On White's turn: Black's Pillbug at (2, 0) was just placed (last_moved_coord == (2,0)).
        # White's Pillbug at (-1, 0) was placed 2 plies ago -> NOT stunned!
        # White throws White's Queen from (0, 0) to (-1, 1)... wait: (0,0) is pinned between (-1,0) and (1,0)!
        # Let's place White Ant at (-2, 0) instead, then Black moves something, then White throws!
        state.apply_action(Action.place(PieceType.ANT, (-2, 0)))      # W
        state.apply_action(Action.place(PieceType.ANT, (3, 0)))       # B

        # Now White throws White Ant from (-2, 0) over wP(-1, 0) to (-1, -1)
        throw_act = Action.move((-2, 0), (-1, -1))
        assert throw_act in state.legal_movement_actions()
        state.apply_action(throw_act)
        assert state.last_moved_coord == (-1, -1)

        # Now test throwing opponent's Queen updates queen_coords and stuns opponent's Queen!
        # Put a clean 3-piece state where wP throws bQ onto (0, 1)
        s2 = GameState(cfg)
        s2.graph.push_piece((-1, 0), Piece(Color.WHITE, PieceType.QUEEN, 1))
        s2.graph.push_piece((0, 0), Piece(Color.WHITE, PieceType.PILLBUG, 1))
        s2.graph.push_piece((1, 0), Piece(Color.BLACK, PieceType.QUEEN, 1))
        s2.hands[Color.WHITE][PieceType.QUEEN] = 0
        s2.hands[Color.WHITE][PieceType.PILLBUG] = 0
        s2.hands[Color.BLACK][PieceType.QUEEN] = 0
        s2.queens_placed = {Color.WHITE: True, Color.BLACK: True}
        s2.queen_coords = {Color.WHITE: (-1, 0), Color.BLACK: (1, 0)}
        s2.ply = 4  # White to move
        s2.validate_state()

        s2.apply_action(Action.move((1, 0), (0, 1)))  # White Pillbug throws Black Queen to (0, 1)!
        s2.validate_state()
        assert s2.queen_coords[Color.BLACK] == (0, 1)
        assert s2.last_moved_coord == (0, 1)

        # On Black's immediately following turn, Black's Queen at (0, 1) is STUNNED -> cannot move!
        black_moves = s2.legal_movement_actions()
        assert not any(a.source == (0, 1) for a in black_moves)


class TestMosquitoRules:
    def test_mosquito_touching_only_mosquito_has_zero_moves(self) -> None:
        g = HiveGraph()
        g.push_piece((0, 0), Piece(Color.WHITE, PieceType.MOSQUITO, 1))
        g.push_piece((1, 0), Piece(Color.BLACK, PieceType.MOSQUITO, 1))
        compute_articulation_points(g)
        assert piece_movement_targets(g, (0, 0)) == []

    def test_elevated_mosquito_moves_strictly_as_beetle(self) -> None:
        """Once Mosquito climbs onto the hive (height >= 2), it ONLY moves as a Beetle."""
        g = HiveGraph()
        g.push_piece((0, 0), Piece(Color.BLACK, PieceType.ANT, 1))
        g.push_piece((0, 0), Piece(Color.WHITE, PieceType.MOSQUITO, 1))  # height 2!
        g.push_piece((1, 0), Piece(Color.BLACK, PieceType.GRASSHOPPER, 1))
        g.push_piece((2, 0), Piece(Color.WHITE, PieceType.QUEEN, 1))

        compute_articulation_points(g)
        targets = set(piece_movement_targets(g, (0, 0)))
        # Should ONLY reach its 6 immediate Beetle neighbors, NOT Grasshopper jump (3,0) or Ant perimeter!
        assert len(targets) == 6
        assert (3, 0) not in targets

    def test_pinned_ground_mosquito_touching_pillbug_can_still_throw(self) -> None:
        """Pinned ground Mosquito cannot move itself, but CAN use copied Pillbug ability."""
        g = HiveGraph()
        # Chain: wQ(-1,0) -- wM(0,0)[pinned] -- bP(1,0)
        g.push_piece((-1, 0), Piece(Color.WHITE, PieceType.QUEEN, 1))
        g.push_piece((0, 0), Piece(Color.WHITE, PieceType.MOSQUITO, 1))
        g.push_piece((1, 0), Piece(Color.BLACK, PieceType.PILLBUG, 1))

        actions = set(generate_movement_actions(g, Color.WHITE, pillbug_enabled=True))
        # wM itself is pinned -> cannot move from (0,0)
        assert not any(a.source == (0, 0) for a in actions)
        # wM copies bP's Pillbug special ability and throws wQ(-1,0) or bP(1,0) to (0, 1)!
        assert Action.move((-1, 0), (0, 1)) in actions
        assert Action.move((1, 0), (0, 1)) in actions


class TestMLPFuzzGNNAndWeb:
    def test_50_random_mlp_games_preserve_all_board_invariants(self) -> None:
        """Play 50 deterministic random Hive MLP games validating every single board state."""
        cfg = GameConfig.from_expansions("mlp", max_plies=50)
        rng = random.Random(2026)
        total_plies = 0

        for _ in range(50):
            state = GameState(cfg)
            state.validate_state()
            while not state.is_terminal:
                actions = state.legal_actions()
                assert len(actions) > 0
                if state.ply % 15 == 7:
                    # Verify every legal branch yields a valid board
                    for act in actions[:25]:
                        b = state.clone()
                        b.apply_action(act, validate=False)
                        b.validate_state()
                chosen = rng.choice(actions)
                state.apply_action(chosen, validate=True)
                state.validate_state()
                total_plies += 1

        assert total_plies > 1500

    def test_zobrist_and_gnn_stun_feature_and_legacy_compat(self) -> None:
        cfg = GameConfig.from_expansions("mlp")
        s1 = GameState(cfg)
        s1.apply_action(Action.place(PieceType.QUEEN, (0, 0)))
        s1.apply_action(Action.place(PieceType.PILLBUG, (1, 0)))
        assert s1.last_moved_coord == (1, 0)

        # Zobrist distinguishes stunned vs unstunned in Pillbug mode
        s2 = s1.clone()
        s2.last_moved_coord = None
        s2._cached_hash = None
        assert s1.zobrist_hash() != s2.zobrist_hash()

        # GNN encodes is_stunned at index 21
        enc_g = encode_state(s1)
        assert enc_g.node_features.shape[1] == NODE_FEAT_DIM == 22
        stun_idx = enc_g.coord_to_idx[(1, 0)]
        assert enc_g.node_features[stun_idx, 21] == 1.0

        # Both 22-dim MLP model and 21-dim legacy model run cleanly on 22-dim features
        enc_a = encode_actions(enc_g, s1.legal_actions())
        batch = collate_graph_batch([enc_g], [enc_a])

        mlp_model = HiveGNN(GNNConfig(hidden_dim=32, num_layers=2, use_global_attention=True, node_feat_dim=22))
        legacy_model = HiveGNN(GNNConfig(hidden_dim=32, num_layers=2, use_global_attention=False, node_feat_dim=21))
        with torch.inference_mode():
            l1, v1 = mlp_model(batch)
            l2, v2 = legacy_model(batch)
            assert l1[0].shape == (enc_a.num_actions,)
            assert l2[0].shape == (enc_a.num_actions,)
            assert -1.0 <= float(v1[0]) <= 1.0
            assert -1.0 <= float(v2[0]) <= 1.0

    def test_web_visualizer_mlp_reset_and_hands(self) -> None:
        session = HiveVisualizerSession()
        snap = session.reset(expansions="mlp")
        assert snap["expansions"] == "mlp"
        assert "MOSQUITO" in snap["hands"]["WHITE"]
        assert "LADYBUG" in snap["hands"]["WHITE"]
        assert "PILLBUG" in snap["hands"]["WHITE"]
        assert len(snap["legal_actions"]) == 8  # 8 distinct pieces placeable at origin!
