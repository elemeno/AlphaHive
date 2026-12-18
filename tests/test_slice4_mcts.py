"""Unit tests for Slice 4: PUCT MCTS, Tactical Finding, and Evaluators."""

from __future__ import annotations

from alphahive.core.state import GameState
from alphahive.core.types import Action, Color, GameResult, Piece, PieceType
from alphahive.engine.agents import RandomAgent
from alphahive.engine.playout import run_match
from alphahive.mcts.evaluator import HeuristicEvaluator, UniformRolloutEvaluator
from alphahive.mcts.search import MCTS, MCTSAgent, MCTSConfig


def _make_mate_in_one_state() -> tuple[GameState, Action]:
    """Create a valid board where White has an immediate winning move surrounding Black's Queen."""
    state = GameState()
    # Black Queen at (1, 0) surrounded on 5/6 sides: (0,0), (2,0), (2,-1), (1,-1), (1,1).
    # Only (0, 1) is empty! White has an Ant at (-1, 0) that can slide into (0, 1) to win!
    placements = [
        ((0, 0), Color.WHITE, PieceType.QUEEN, 1),
        ((1, 0), Color.BLACK, PieceType.QUEEN, 1),
        ((2, 0), Color.BLACK, PieceType.SPIDER, 1),
        ((2, -1), Color.BLACK, PieceType.SPIDER, 2),
        ((1, -1), Color.WHITE, PieceType.BEETLE, 1),
        ((1, 1), Color.BLACK, PieceType.BEETLE, 1),
        ((-1, 0), Color.WHITE, PieceType.ANT, 1),
    ]
    for coord, color, pt, num in placements:
        state.graph.push_piece(coord, Piece(color, pt, num))
        state.hands[color][pt] -= 1
        state._placed_counts[(color, pt)] = max(state._placed_counts.get((color, pt), 0), num)
    state.queens_placed = {Color.WHITE: True, Color.BLACK: True}
    state.queen_coords = {Color.WHITE: (0, 0), Color.BLACK: (1, 0)}
    state.ply = 8  # White to move
    state._cached_hash = None
    state.position_counts = {state.zobrist_hash(): 1}
    state.validate_state()

    winning_move = Action.move((-1, 0), (0, 1))
    return state, winning_move


class TestMCTSCore:
    def test_mcts_finds_mate_in_one(self) -> None:
        state, winning_move = _make_mate_in_one_state()
        mcts = MCTS(
            evaluator=HeuristicEvaluator(),
            config=MCTSConfig(num_simulations=60, c_puct=1.5, temperature=0.0),
            seed=42,
        )
        chosen, pi, root = mcts.search(state)
        assert chosen == winning_move
        assert 1 <= root.visit_count <= 60
        assert root.proven_value == -1  # proven loss for root's parent == proven win for root.player
        assert root.children[winning_move].proven_value == 1
        assert abs(sum(pi.values()) - 1.0) < 1e-6
        assert root.children[winning_move].q_value > 0.9

        # Verify applying chosen action actually wins immediately
        after = state.clone()
        after.apply_action(chosen, validate=True)
        assert after.result() is GameResult.WHITE_WINS

    def test_mcts_uses_full_budget_on_unresolved_position(self) -> None:
        state = GameState()
        state.apply_action(Action.place(PieceType.QUEEN, (0, 0)))
        state.apply_action(Action.place(PieceType.QUEEN, (1, 0)))

        mcts = MCTS(
            evaluator=HeuristicEvaluator(),
            config=MCTSConfig(num_simulations=25, c_puct=1.5, temperature=0.0),
            seed=42,
        )
        chosen, pi, root = mcts.search(state)
        assert chosen in state.legal_actions()
        assert root.proven_value is None
        assert root.visit_count == 25
        assert abs(sum(pi.values()) - 1.0) < 1e-6

    def test_dirichlet_noise_and_temperature_sampling(self) -> None:
        state = GameState()
        state.apply_action(Action.place(PieceType.QUEEN, (0, 0)))
        state.apply_action(Action.place(PieceType.QUEEN, (1, 0)))

        mcts = MCTS(
            evaluator=HeuristicEvaluator(use_heuristic_priors=False),
            config=MCTSConfig(
                num_simulations=30,
                c_puct=1.5,
                dirichlet_alpha=0.3,
                dirichlet_epsilon=0.25,
                temperature=1.0,
            ),
            seed=123,
        )
        action, pi, root = mcts.search(state)
        assert action in state.legal_actions()
        assert abs(sum(pi.values()) - 1.0) < 1e-6
        assert root.visit_count == 30
        # Priors should have been perturbed away from exact uniform 1/N
        priors = [c.prior for c in root.children.values()]
        assert abs(sum(priors) - 1.0) < 1e-5
        assert max(priors) - min(priors) > 1e-3

    def test_rollout_evaluator_runs_cleanly(self) -> None:
        state = GameState()
        state.apply_action(Action.place(PieceType.QUEEN, (0, 0)))
        mcts = MCTS(
            evaluator=UniformRolloutEvaluator(max_rollout_plies=12, seed=7),
            config=MCTSConfig(num_simulations=15),
            seed=7,
        )
        action, pi, root = mcts.search(state)
        assert action in state.legal_actions()
        assert root.visit_count == 15
        assert abs(sum(pi.values()) - 1.0) < 1e-6

    def test_mcts_agent_beats_random_agent(self) -> None:
        mcts_agent = MCTSAgent(
            evaluator=HeuristicEvaluator(),
            config=MCTSConfig(num_simulations=25, c_puct=1.5, temperature=0.0),
            seed=42,
        )
        random_agent = RandomAgent(seed=99)
        stats = run_match(mcts_agent, random_agent, num_games=4, max_plies=80)
        assert stats.agent_a_wins > stats.agent_b_wins
        assert stats.agent_b_wins == 0
