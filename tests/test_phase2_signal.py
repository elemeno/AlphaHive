"""Tests for Phase 2 training-signal improvements and legacy compatibility."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from alphahive.core.state import GameState
from alphahive.core.types import Action, PieceType
from alphahive.nn.features import encode_actions, encode_state
from alphahive.nn.model import GNNConfig, HiveGNN
from alphahive.training.buffer import TrainingSample
from alphahive.training.selfplay import SelfPlayConfig, run_self_play_game
from alphahive.training.trainer import AlphaZeroTrainer, TrainConfig, train_step


def _make_sample(value_target: float, policy_weight: float = 1.0) -> TrainingSample:
    state = GameState()
    state.apply_action(Action.place(PieceType.QUEEN, (0, 0)))
    g = encode_state(state)
    acts = state.legal_actions()
    a = encode_actions(g, acts)
    pi = np.full(len(acts), 1.0 / len(acts), dtype=np.float32)
    return TrainingSample(g, a, pi, value_target, policy_weight=policy_weight)


def test_training_sample_legacy_unpickle_defaults_policy_weight() -> None:
    s = _make_sample(1.0, policy_weight=0.0)
    legacy_state = (
        None,
        {
            "encoded_graph": s.encoded_graph,
            "encoded_actions": s.encoded_actions,
            "policy_target": s.policy_target,
            "value_target": s.value_target,
        },
    )
    restored = TrainingSample.__new__(TrainingSample)
    restored.__setstate__(legacy_state)
    assert restored.policy_weight == 1.0
    assert restored.value_target == 1.0


def test_train_step_respects_policy_weight() -> None:
    torch.manual_seed(0)
    model = HiveGNN(GNNConfig(hidden_dim=16, num_layers=2))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # Value-only batch (all policy_weight=0.0) -> policy_loss == 0.0, value_loss > 0
    val_only = [_make_sample(1.0, policy_weight=0.0), _make_sample(-1.0, policy_weight=0.0)]
    stats = train_step(model, opt, val_only, "cpu")
    assert stats["policy_loss"] == 0.0
    assert stats["value_loss"] > 0.0
    assert abs(stats["loss"] - stats["value_loss"]) < 1e-6


def test_sparring_sets_zero_policy_weight_on_opponent_turns() -> None:
    class _UniformEval:
        def evaluate(self, state: GameState, legal_actions: list[Action]):
            p = 1.0 / len(legal_actions)
            return {a: p for a in legal_actions}, 0.0

    cfg = SelfPlayConfig(
        num_simulations=4,
        fast_simulations=2,
        full_search_prob=1.0,
        max_plies=8,
        sparring_prob=1.0,
        record_sparring_opponent_policy=False,
    )
    samples, _, plies = run_self_play_game(
        model=None,
        config=cfg,
        seed=42,
        evaluator_override=_UniformEval(),
        sparring_evaluator_override=_UniformEval(),
    )
    assert len(samples) == plies == 8
    learner_turns = sum(1 for s in samples if s.policy_weight == 1.0)
    opponent_turns = sum(1 for s in samples if s.policy_weight == 0.0)
    assert learner_turns == 4
    assert opponent_turns == 4


def test_ema_weights_and_adaptive_replay_ratio_and_resume(tmp_path: Path) -> None:
    torch.manual_seed(0)
    gnn_cfg = GNNConfig(hidden_dim=16, num_layers=2)
    sp_cfg = SelfPlayConfig(
        num_simulations=4,
        fast_simulations=2,
        full_search_prob=0.5,
        max_plies=8,
    )
    t_cfg = TrainConfig(
        num_iterations=1,
        games_per_iter=2,
        num_workers=1,
        batch_size=4,
        target_replay_ratio=4.0,
        min_train_steps=2,
        max_train_steps=20,
        ema_decay=0.9,
        arena_games=0,
        train_device="cpu",
        checkpoint_dir=str(tmp_path),
    )

    t1 = AlphaZeroTrainer(HiveGNN(gnn_cfg), t_cfg, sp_cfg)
    assert t1.ema_model is not None
    hist = t1.run()
    assert len(hist) == 1
    m = hist[0]
    expected_steps = max(2, min(20, int(round(m.samples_generated * 4.0 / 4))))
    assert m.train_steps == expected_steps

    # best_model should equal ema_model and differ from raw model weights
    any_diff = False
    for k, ema_v in t1.ema_model.state_dict().items():
        assert torch.equal(ema_v, t1.best_model.state_dict()[k])
        if not torch.allclose(ema_v, t1.model.state_dict()[k].cpu()):
            any_diff = True
    assert any_diff

    # Resume restores ema_model weights cleanly
    t2 = AlphaZeroTrainer(HiveGNN(gnn_cfg), t_cfg, sp_cfg)
    assert t2.resume_from_dir(tmp_path) is True
    assert t2.ema_model is not None
    for k, ema_v in t1.ema_model.state_dict().items():
        assert torch.equal(ema_v, t2.ema_model.state_dict()[k])


def test_fast_value_retention_does_not_alter_search_budgets_or_moves() -> None:
    from alphahive.mcts.evaluator import HeuristicEvaluator

    cfg_off = SelfPlayConfig(
        num_simulations=4,
        fast_simulations=1,
        full_search_prob=0.25,
        record_fast_search_value=False,
        max_plies=20,
    )
    cfg_on = SelfPlayConfig(
        num_simulations=4,
        fast_simulations=1,
        full_search_prob=0.25,
        record_fast_search_value=True,
        fast_value_sample_prob=0.35,
        max_plies=20,
    )
    ev = HeuristicEvaluator()
    s_off, r_off, p_off = run_self_play_game(model=None, config=cfg_off, seed=42, evaluator_override=ev)
    s_on, r_on, p_on = run_self_play_game(model=None, config=cfg_on, seed=42, evaluator_override=ev)

    assert p_off == p_on
    assert r_off == r_on
    pol_on = [s for s in s_on if s.policy_weight > 0.0]
    assert len(pol_on) == len(s_off)
    for a, b in zip(s_off, pol_on):
        assert np.allclose(a.policy_target, b.policy_target)
        assert a.value_target == b.value_target


def test_warmup_syncs_ema_even_when_champion_is_preserved(tmp_path: Path) -> None:
    import json

    history = [
        ["wG1", ""],
        ["bP", "wG1-"],
        ["wQ", "-wG1"],
        ["bQ", "bP-"],
        ["wA1", "/wQ"],
        ["bA1", "bQ\\"],
        ["wB1", "\\wQ"],
        ["bB1", "bQ/"],
        ["wM", "-wQ"],
        ["bM", "bQ-"],
    ]
    rec = {
        "game_id": "g-ema",
        "game_type": "MLP",
        "tournament_queen_rule": True,
        "white_rating": 2400.0,
        "black_rating": 2400.0,
        "game_status": {"Finished": {"Winner": "Black"}},
        "history": history,
    }
    jsonl = tmp_path / "distill.jsonl"
    jsonl.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    torch.manual_seed(0)
    trainer = AlphaZeroTrainer(
        model=HiveGNN(GNNConfig(hidden_dim=16, num_layers=1)),
        train_config=TrainConfig(
            arena_games=4,
            ema_decay=0.9,
            batch_size=4,
            distill_games_paths=(str(jsonl),),
            train_device="cpu",
        ),
        selfplay_config=SelfPlayConfig(expansions="mlp"),
    )
    champ_before = {k: v.clone() for k, v in trainer.best_model.state_dict().items()}
    trainer.warmup_from_distill(steps=2, batch_size=4, update_best=False)

    assert trainer.ema_model is not None
    # Champion stayed unchanged while EMA synced to the warmed-up challenger
    for k, v in champ_before.items():
        assert torch.equal(v, trainer.best_model.state_dict()[k])
    for k, v in trainer.model.state_dict().items():
        assert torch.equal(v, trainer.ema_model.state_dict()[k])


def test_selfplay_val_logs_raw_model_kl_and_replay_baseline(tmp_path: Path) -> None:
    torch.manual_seed(1)
    trainer = AlphaZeroTrainer(
        model=HiveGNN(GNNConfig(hidden_dim=16, num_layers=1)),
        train_config=TrainConfig(
            num_iterations=1,
            games_per_iter=2,
            num_workers=1,
            train_steps_per_iter=2,
            batch_size=4,
            selfplay_val_games=1,
            val_every=1,
            train_device="cpu",
            checkpoint_dir=str(tmp_path),
        ),
        selfplay_config=SelfPlayConfig(num_simulations=4, fast_simulations=2, full_search_prob=1.0, max_plies=8),
    )
    hist = trainer.run()
    m = hist[0]
    assert m.sp_val_policy_kl is not None and m.sp_val_policy_kl >= 0.0
    assert m.sp_val_value_loss is not None and m.sp_val_value_loss >= 0.0
    assert m.sp_samegen_value_loss is not None and m.sp_samegen_value_loss >= 0.0
    assert m.sp_train_eval_policy_kl is not None and m.sp_train_eval_policy_kl >= 0.0
    assert m.sp_train_eval_value_loss is not None and m.sp_train_eval_value_loss >= 0.0
    assert m.sp_val_samples_count > 0
    assert m.policy_samples_consumed > 0
    assert m.value_samples_consumed > 0

    # All-zero policy weights return None for policy KL instead of 0.0
    val_only = [_make_sample(1.0, policy_weight=0.0), _make_sample(-1.0, policy_weight=0.0)]
    kl_none, v_loss, active_pol = trainer._evaluate_samples_loss(trainer.model, val_only)
    assert kl_none is None
    assert v_loss >= 0.0
    assert active_pol == 0


def test_selfplay_validation_does_not_perturb_subsequent_training_weights(tmp_path: Path) -> None:
    gnn_cfg = GNNConfig(hidden_dim=16, num_layers=1)
    sp_cfg = SelfPlayConfig(num_simulations=4, fast_simulations=2, full_search_prob=1.0, max_plies=8)

    def _run_with_val(val_games: int, sub: str) -> dict[str, torch.Tensor]:
        torch.manual_seed(1)
        trainer = AlphaZeroTrainer(
            model=HiveGNN(gnn_cfg),
            train_config=TrainConfig(
                num_iterations=2,
                games_per_iter=2,
                num_workers=1,
                train_steps_per_iter=2,
                batch_size=4,
                seed=1,
                selfplay_val_games=val_games,
                val_every=1,
                train_device="cpu",
                checkpoint_dir=str(tmp_path / sub),
            ),
            selfplay_config=sp_cfg,
        )
        trainer.run()
        return {k: v.detach().cpu().clone() for k, v in trainer.model.state_dict().items()}

    w_off = _run_with_val(0, "val_off")
    w_on = _run_with_val(1, "val_on")
    for k, v in w_off.items():
        assert torch.allclose(v, w_on[k], atol=1e-7), f"Parameter {k} diverged with validation on"


def test_cli_rejects_legacy_ema_decay_flag() -> None:
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-m", "alphahive.training.run", "--ema-decay", "0.99"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "--ema-decay-per-iter" in proc.stderr


def test_expert_policy_supervision_preserved_when_replay_is_value_only() -> None:
    torch.manual_seed(0)
    trainer = AlphaZeroTrainer(
        model=HiveGNN(GNNConfig(hidden_dim=16, num_layers=1)),
        train_config=TrainConfig(batch_size=4, distill_ratio=0.5, train_device="cpu"),
    )
    # Entirely value-only replay buffer + policy-bearing expert samples
    for _ in range(4):
        trainer.buffer.add(_make_sample(1.0, policy_weight=0.0))
    trainer._distill_samples = [_make_sample(1.0, policy_weight=1.0) for _ in range(4)]

    batch, n_buf, n_distill = trainer._sample_mixed_batch_with_counts(4)
    assert n_buf == 2 and n_distill == 2
    assert all(s.policy_weight == 0.0 for s in batch[:n_buf])
    assert all(s.policy_weight == 1.0 for s in batch[n_buf:])

    stats = train_step(trainer.model, trainer.optimizer, batch, "cpu")
    assert stats["policy_loss"] > 0.0


def test_adjacent_iteration_game_seeds_do_not_overlap_at_256_games() -> None:
    seed = 42
    n_games = 256
    seeds_iter1 = {seed + 1 * 1_000_000 + i * 100 for i in range(n_games)}
    seeds_iter2 = {seed + 2 * 1_000_000 + i * 100 for i in range(n_games)}
    assert seeds_iter1.isdisjoint(seeds_iter2)
