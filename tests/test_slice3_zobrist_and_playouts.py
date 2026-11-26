"""Unit tests for Slice 3: Zobrist Hashing, Repetition/Pass Draws, and Playouts."""

from __future__ import annotations

from alphahive.core.state import GameState
from alphahive.core.types import (
    Action,
    Color,
    GameConfig,
    GameResult,
    Piece,
    PieceType,
)
from alphahive.engine.agents import HeuristicAgent, RandomAgent, evaluate_heuristic
from alphahive.engine.playout import play_game, run_match


class TestZobristHashing:
    def test_translation_invariance(self) -> None:
        s1 = GameState()
        s1.graph.push_piece((0, 0), Piece(Color.WHITE, PieceType.QUEEN, 1))
        s1.graph.push_piece((1, 0), Piece(Color.BLACK, PieceType.QUEEN, 1))
        s1.graph.push_piece((0, 0), Piece(Color.BLACK, PieceType.BEETLE, 1))
        s1.ply = 4
        s1._cached_hash = None

        # Shift entire hive by (+7, -4)
        s2 = GameState()
        s2.graph.push_piece((7, -4), Piece(Color.WHITE, PieceType.QUEEN, 1))
        s2.graph.push_piece((8, -4), Piece(Color.BLACK, PieceType.QUEEN, 1))
        s2.graph.push_piece((7, -4), Piece(Color.BLACK, PieceType.BEETLE, 1))
        s2.ply = 4
        s2._cached_hash = None

        assert s1.zobrist_hash() == s2.zobrist_hash()

    def test_side_to_move_and_stack_order_distinguished(self) -> None:
        s1 = GameState()
        s1.graph.push_piece((0, 0), Piece(Color.WHITE, PieceType.QUEEN, 1))
        s1.graph.push_piece((0, 0), Piece(Color.BLACK, PieceType.BEETLE, 1))
        s1.ply = 2  # White to move
        s1._cached_hash = None

        s2 = s1.clone()
        s2.ply = 3  # Black to move
        s2._cached_hash = None
        assert s1.zobrist_hash() != s2.zobrist_hash()

        # Reversed stack order on same hex
        s3 = GameState()
        s3.graph.push_piece((0, 0), Piece(Color.BLACK, PieceType.BEETLE, 1))
        s3.graph.push_piece((0, 0), Piece(Color.WHITE, PieceType.QUEEN, 1))
        s3.ply = 2
        s3._cached_hash = None
        assert s1.zobrist_hash() != s3.zobrist_hash()

    def test_piece_number_indifference(self) -> None:
        s1 = GameState()
        s1.graph.push_piece((0, 0), Piece(Color.WHITE, PieceType.ANT, 1))
        s1.graph.push_piece((1, 0), Piece(Color.WHITE, PieceType.ANT, 2))
        s1._cached_hash = None

        s2 = GameState()
        s2.graph.push_piece((0, 0), Piece(Color.WHITE, PieceType.ANT, 2))
        s2.graph.push_piece((1, 0), Piece(Color.WHITE, PieceType.ANT, 1))
        s2._cached_hash = None

        assert s1.zobrist_hash() == s2.zobrist_hash()


class TestDrawConditions:
    def test_threefold_repetition_triggers_draw(self) -> None:
        """Moving pieces back and forth to repeat the same position 3 times ends in DRAW."""
        state = GameState()
        state.apply_action(Action.place(PieceType.QUEEN, (0, 0)))     # W
        state.apply_action(Action.place(PieceType.QUEEN, (1, 0)))     # B
        state.apply_action(Action.place(PieceType.ANT, (-1, 0)))      # W
        state.apply_action(Action.place(PieceType.ANT, (2, 0)))       # B

        # Position P0 is now recorded once (count=1)
        p0_hash = state.zobrist_hash()
        assert state.position_counts[p0_hash] == 1

        # Cycle 1: W Ant moves (-1,0)->(0,-1), B Ant moves (2,0)->(2,-1), then both return -> count=2
        for cycle in range(2):
            state.apply_action(Action.move((-1, 0), (0, -1)))
            state.apply_action(Action.move((2, 0), (2, -1)))
            state.apply_action(Action.move((0, -1), (-1, 0)))
            state.apply_action(Action.move((2, -1), (2, 0)))

            assert state.zobrist_hash() == p0_hash
            if cycle == 0:
                assert state.position_counts[p0_hash] == 2
                assert state.result() is GameResult.IN_PROGRESS
            else:
                assert state.position_counts[p0_hash] == 3
                assert state.result() is GameResult.DRAW
                assert state.is_terminal

    def test_consecutive_passes_trigger_draw(self) -> None:
        state = GameState()
        state.apply_action(Action.pass_turn(), validate=False)
        assert state.result() is GameResult.IN_PROGRESS
        state.apply_action(Action.pass_turn(), validate=False)
        assert state.result() is GameResult.DRAW

    def test_max_plies_draw(self) -> None:
        record = play_game(
            RandomAgent(seed=1),
            RandomAgent(seed=2),
            config=GameConfig(max_plies=8),
            validate_each_ply=True,
        )
        assert record.plies == 8
        assert record.result is GameResult.DRAW


class TestAgentsAndPlayouts:
    def test_heuristic_agent_beats_random_agent(self) -> None:
        stats = run_match(
            HeuristicAgent(seed=100, epsilon=0.05),
            RandomAgent(seed=200),
            num_games=12,
            max_plies=100,
        )
        assert stats.total_games == 12
        assert stats.agent_a_wins > stats.agent_b_wins
        # Heuristic should dominate Random (almost never loses)
        assert stats.agent_b_wins <= 1

    def test_evaluate_heuristic_bounds_and_symmetry(self) -> None:
        state = GameState()
        val_w = evaluate_heuristic(state, Color.WHITE)
        val_b = evaluate_heuristic(state, Color.BLACK)
        assert val_w == 0.0 and val_b == 0.0

        state.apply_action(Action.place(PieceType.QUEEN, (0, 0)))
        state.apply_action(Action.place(PieceType.QUEEN, (1, 0)))
        val_w = evaluate_heuristic(state, Color.WHITE)
        val_b = evaluate_heuristic(state, Color.BLACK)
        assert -1.0 <= val_w <= 1.0
        assert abs(val_w + val_b) < 1e-9
