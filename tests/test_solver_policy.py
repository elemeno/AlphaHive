"""Unit tests for solver-aware policy targets and positive-temperature sampling."""

from __future__ import annotations

from alphahive.core.state import GameState
from alphahive.core.types import Action, PieceType
from alphahive.mcts.evaluator import HeuristicEvaluator
from alphahive.mcts.search import MCTS, MCTSConfig, MCTSNode


def _make_root_with_children(state: GameState) -> tuple[MCTSNode, list[Action]]:
    legal = state.legal_actions()
    root = MCTSNode(player=state.current_player)
    p = 1.0 / len(legal)
    root.expand({a: p for a in legal})
    return root, legal


def test_solver_policy_restricts_to_late_discovered_win_even_with_temperature() -> None:
    state = GameState()
    state.apply_action(Action.place(PieceType.QUEEN, (0, 0)))
    root, legal = _make_root_with_children(state)
    assert len(legal) >= 3

    # Suppose move 0 got 20 visits before move 1 was proven a win with 1 visit
    root.visit_count = 21
    root.children[legal[0]].visit_count = 20
    root.children[legal[1]].visit_count = 1
    root.children[legal[1]].proven_value = 1

    mcts = MCTS(
        evaluator=HeuristicEvaluator(),
        config=MCTSConfig(num_simulations=21, dirichlet_epsilon=0.0, temperature=1.0),
        seed=42,
    )
    for _ in range(10):
        chosen, pi, _ = mcts.search(state, root=root, num_simulations=21, temperature=1.0)
        assert chosen == legal[1]
        assert pi[legal[1]] == 1.0
        assert pi[legal[0]] == 0.0
        assert abs(sum(pi.values()) - 1.0) < 1e-6


def test_solver_policy_excludes_proven_losses_and_handles_zero_visit_fallback() -> None:
    state = GameState()
    state.apply_action(Action.place(PieceType.QUEEN, (0, 0)))
    root, legal = _make_root_with_children(state)
    assert len(legal) >= 3

    # Move 0 has all visits, but is a proven loss; remaining moves are unresolved with 0 visits
    root.visit_count = 15
    root.children[legal[0]].visit_count = 15
    root.children[legal[0]].proven_value = -1

    mcts = MCTS(
        evaluator=HeuristicEvaluator(),
        config=MCTSConfig(num_simulations=15, dirichlet_epsilon=0.0, temperature=1.0),
        seed=7,
    )
    chosen, pi, _ = mcts.search(state, root=root, num_simulations=15, temperature=1.0)
    assert chosen != legal[0]
    assert pi[legal[0]] == 0.0
    expected = 1.0 / (len(legal) - 1)
    for a in legal[1:]:
        assert abs(pi[a] - expected) < 1e-6
    assert abs(sum(pi.values()) - 1.0) < 1e-6


def test_solver_policy_all_losing_root_preserves_legal_distribution() -> None:
    state = GameState()
    state.apply_action(Action.place(PieceType.QUEEN, (0, 0)))
    root, legal = _make_root_with_children(state)

    root.visit_count = 10
    for idx, a in enumerate(legal):
        root.children[a].proven_value = -1
        root.children[a].visit_count = 7 if idx == 0 else (3 if idx == 1 else 0)

    mcts = MCTS(
        evaluator=HeuristicEvaluator(),
        config=MCTSConfig(num_simulations=10, dirichlet_epsilon=0.0, temperature=0.5),
        seed=99,
    )
    chosen, pi, _ = mcts.search(state, root=root, num_simulations=10, temperature=0.5)
    assert chosen in legal
    assert abs(pi[legal[0]] - 0.7) < 1e-6
    assert abs(pi[legal[1]] - 0.3) < 1e-6
    assert abs(sum(pi.values()) - 1.0) < 1e-6
