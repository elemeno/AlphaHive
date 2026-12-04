"""Tests for sparring opponent self-play and evaluation opening diversity."""

from __future__ import annotations

from alphahive.core.state import GameState
from alphahive.core.types import Action
from alphahive.mcts.search import MCTSAgent, MCTSConfig
from alphahive.nn.model import GNNConfig, HiveGNN
from alphahive.training.parallel import AgentSpec
from alphahive.training.selfplay import SelfPlayConfig, run_self_play_game
from alphahive.training.trainer import save_checkpoint


class _CountingUniformEvaluator:
    def __init__(self) -> None:
        self.calls = 0

    def evaluate(
        self, state: GameState, legal_actions: list[Action]
    ) -> tuple[dict[Action, float], float]:
        del state
        self.calls += 1
        if not legal_actions:
            return {}, 0.0
        p = 1.0 / len(legal_actions)
        return {a: p for a in legal_actions}, 0.0

    def evaluate_batch(
        self, states: list[GameState], legal_actions_list: list[list[Action]]
    ) -> list[tuple[dict[Action, float], float]]:
        return [self.evaluate(s, acts) for s, acts in zip(states, legal_actions_list)]


def test_sparring_invokes_both_evaluators_when_enabled() -> None:
    main_ev = _CountingUniformEvaluator()
    sparring_ev = _CountingUniformEvaluator()
    cfg = SelfPlayConfig(
        num_simulations=4,
        fast_simulations=4,
        full_search_prob=1.0,
        max_plies=8,
        sparring_prob=1.0,
    )
    samples, _res, plies = run_self_play_game(
        model=None,
        config=cfg,
        seed=123,
        evaluator_override=main_ev,
        sparring_evaluator_override=sparring_ev,
    )
    assert plies == 8
    assert len(samples) == 8
    assert main_ev.calls > 0
    assert sparring_ev.calls > 0


def test_sparring_disabled_when_prob_zero() -> None:
    main_ev = _CountingUniformEvaluator()
    sparring_ev = _CountingUniformEvaluator()
    cfg = SelfPlayConfig(
        num_simulations=4,
        fast_simulations=4,
        full_search_prob=1.0,
        max_plies=6,
        sparring_prob=0.0,
    )
    samples, _res, plies = run_self_play_game(
        model=None,
        config=cfg,
        seed=123,
        evaluator_override=main_ev,
        sparring_evaluator_override=sparring_ev,
    )
    assert plies == 6
    assert len(samples) == 6
    assert main_ev.calls > 0
    assert sparring_ev.calls == 0


def test_sparring_loads_real_checkpoint_file(tmp_path) -> None:
    ckpt_path = tmp_path / "sparring.pt"
    small_model = HiveGNN(GNNConfig(hidden_dim=16, num_layers=1, use_global_attention=False))
    save_checkpoint(ckpt_path, small_model, iteration=1)

    main_ev = _CountingUniformEvaluator()
    cfg = SelfPlayConfig(
        num_simulations=4,
        fast_simulations=4,
        full_search_prob=1.0,
        max_plies=6,
        sparring_checkpoint=str(ckpt_path),
        sparring_prob=1.0,
    )
    samples, _res, plies = run_self_play_game(
        model=None,
        config=cfg,
        seed=42,
        evaluator_override=main_ev,
    )
    assert plies == 6
    assert len(samples) == 6
    assert main_ev.calls > 0


def test_mcts_agent_opening_temperature_diversifies_eval() -> None:
    small_model = HiveGNN(GNNConfig(hidden_dim=16, num_layers=1, use_global_attention=False))
    spec = AgentSpec.from_model(small_model, sims=8)
    assert spec.opening_temperature == 0.4
    assert spec.opening_temp_plies == 4

    ev = _CountingUniformEvaluator()
    agent = MCTSAgent(
        evaluator=ev,
        config=MCTSConfig(num_simulations=12, dirichlet_epsilon=0.0, temperature=0.0),
        seed=7,
        opening_temperature=0.5,
        opening_temp_plies=4,
    )
    st = GameState()
    picks = {agent.select_action(st) for _ in range(15)}
    assert len(picks) > 1
