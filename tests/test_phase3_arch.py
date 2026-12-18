"""Tests for Phase 3: WDL value head, plies-remaining feature, vectorized loss, and ring buffer."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from alphahive.core.state import GameState
from alphahive.core.types import Action, GameConfig, PieceType
from alphahive.nn.evaluator import NeuralEvaluator
from alphahive.nn.features import (
    GLOBAL_FEAT_DIM,
    EncodedGraph,
    collate_graph_batch,
    encode_actions,
    encode_state,
)
from alphahive.nn.model import GNNConfig, HiveGNN
from alphahive.training.buffer import ReplayBuffer, TrainingSample
from alphahive.training.trainer import load_checkpoint, save_checkpoint, train_step


def _make_state_at_ply(num_plies: int, max_plies: int = 200) -> GameState:
    state = GameState(GameConfig(max_plies=max_plies))
    rng = np.random.default_rng(42 + num_plies)
    for _ in range(num_plies):
        if state.is_terminal:
            break
        acts = state.legal_actions()
        state.apply_action(acts[int(rng.integers(0, len(acts)))], validate=False)
    return state


def test_plies_remaining_feature_and_legacy_model_compatibility() -> None:
    s0 = _make_state_at_ply(0, max_plies=200)
    g0 = encode_state(s0)
    assert g0.global_features.shape == (GLOBAL_FEAT_DIM,)
    assert abs(float(g0.global_features[22]) - 1.0) < 1e-6

    s10 = _make_state_at_ply(10, max_plies=200)
    g10 = encode_state(s10)
    assert abs(float(g10.global_features[22]) - (190.0 / 200.0)) < 1e-6

    # Mixed batch with a legacy 22-dim EncodedGraph and a new 23-dim EncodedGraph
    legacy_g0 = EncodedGraph(
        node_features=g0.node_features,
        edge_src=g0.edge_src,
        edge_dst=g0.edge_dst,
        edge_dir=g0.edge_dir,
        global_features=g0.global_features[:22].copy(),
        coord_to_idx=g0.coord_to_idx,
    )
    a0 = encode_actions(legacy_g0, s0.legal_actions())
    a10 = encode_actions(g10, s10.legal_actions())
    batch = collate_graph_batch([legacy_g0, g10], [a0, a10])
    assert batch.global_features.shape == (2, GLOBAL_FEAT_DIM)

    # Legacy 22-dim model slices 23-dim inputs cleanly
    legacy_model = HiveGNN(GNNConfig(hidden_dim=16, num_layers=1, global_feat_dim=22))
    logits_list, vals = legacy_model(batch)
    assert len(logits_list) == 2
    assert vals.shape == (2,)


def test_wdl_value_head_forward_train_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = HiveGNN(GNNConfig(hidden_dim=24, num_layers=2, use_wdl_value_head=True))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    states = [_make_state_at_ply(p) for p in (1, 2, 3, 4)]
    targets = [1.0, 0.0, -1.0, 0.75]
    samples: list[TrainingSample] = []
    for st, z in zip(states, targets):
        g = encode_state(st)
        acts = st.legal_actions()
        a = encode_actions(g, acts)
        pi = np.full(len(acts), 1.0 / len(acts), dtype=np.float32)
        samples.append(TrainingSample(g, a, pi, z))

    # Forward returns scalar P(win)-P(loss) in [-1, 1] and NeuralEvaluator works unchanged
    ev = NeuralEvaluator(model, device="cpu")
    priors, val = ev.evaluate(states[0], states[0].legal_actions())
    assert -1.0 <= val <= 1.0
    assert abs(sum(priors.values()) - 1.0) < 1e-5

    stats = train_step(model, opt, samples, "cpu")
    assert stats["value_loss"] > 0.0
    assert stats["policy_loss"] > 0.0

    # Save & reload preserves use_wdl_value_head=True
    ckpt = tmp_path / "wdl.pt"
    save_checkpoint(ckpt, model, iteration=1)
    loaded, _ = load_checkpoint(ckpt, device="cpu")
    assert loaded.config.use_wdl_value_head is True
    assert loaded.config.global_feat_dim == GLOBAL_FEAT_DIM


def test_vectorized_policy_loss_matches_loop_gradients_across_variable_action_counts() -> None:
    torch.manual_seed(7)
    base_model = HiveGNN(GNNConfig(hidden_dim=16, num_layers=2))
    m_vec = copy.deepcopy(base_model)
    m_ref = copy.deepcopy(base_model)

    # Variable legal action counts: ply 0 (4 acts), ply 1, ply 4, ply 8
    states = [_make_state_at_ply(p) for p in (0, 1, 4, 8)]
    samples: list[TrainingSample] = []
    rng = np.random.default_rng(123)
    for idx, st in enumerate(states):
        g = encode_state(st)
        acts = st.legal_actions()
        a = encode_actions(g, acts)
        raw = rng.random(len(acts)).astype(np.float32)
        pi = raw / raw.sum()
        samples.append(TrainingSample(g, a, pi, float(idx % 3 - 1), policy_weight=1.0 if idx != 2 else 0.0))

    # Vectorized step
    opt_vec = torch.optim.SGD(m_vec.parameters(), lr=0.01)
    stats_vec = train_step(m_vec, opt_vec, samples, "cpu", grad_clip_norm=0.0)

    # Reference per-sample loop
    batch = collate_graph_batch(
        [s.encoded_graph for s in samples],
        [s.encoded_actions for s in samples],
    )
    opt_ref = torch.optim.SGD(m_ref.parameters(), lr=0.01)
    opt_ref.zero_grad()
    logits_list, pred_vals = m_ref(batch)
    target_vals = torch.tensor([s.value_target for s in samples], dtype=torch.float32)
    val_loss = F.mse_loss(pred_vals, target_vals)
    pol_losses = [
        -(torch.from_numpy(s.policy_target) * F.log_softmax(logits, dim=-1)).sum()
        for s, logits in zip(samples, logits_list)
    ]
    pw = torch.tensor([s.policy_weight for s in samples], dtype=torch.float32)
    pol_loss = (torch.stack(pol_losses) * pw).sum() / pw.sum()
    (pol_loss + val_loss).backward()
    opt_ref.step()

    assert abs(stats_vec["policy_loss"] - float(pol_loss.item())) < 1e-5
    assert abs(stats_vec["value_loss"] - float(val_loss.item())) < 1e-5
    for k, v_vec in m_vec.state_dict().items():
        assert torch.allclose(v_vec, m_ref.state_dict()[k], atol=1e-5)


def test_ring_replay_buffer_fifo_eviction_and_save_load(tmp_path: Path) -> None:
    st = _make_state_at_ply(1)
    g = encode_state(st)
    acts = st.legal_actions()
    a = encode_actions(g, acts)
    pi = np.full(len(acts), 1.0 / len(acts), dtype=np.float32)

    buf = ReplayBuffer(capacity=3)
    for v in (1.0, 2.0, 3.0, 4.0, 5.0):
        buf.add(TrainingSample(g, a, pi, v))

    assert len(buf) == 3
    out = buf.save(tmp_path / "buf.pkl")
    loaded = ReplayBuffer.load(out)
    assert [s.value_target for s in loaded._ordered_items()] == [3.0, 4.0, 5.0]

    # Sampling with identical RNG seed produces exact same sequence after wraparound save/load
    import random

    r1 = random.Random(999)
    r2 = random.Random(999)
    for _ in range(5):
        b1 = [s.value_target for s in buf.sample(2, rng=r1)]
        b2 = [s.value_target for s in loaded.sample(2, rng=r2)]
        assert b1 == b2


def test_plies_remaining_is_consistent_between_training_and_uncapped_play() -> None:
    s_train = _make_state_at_ply(40, max_plies=200)
    s_play = GameState(GameConfig(max_plies=None))
    rng = np.random.default_rng(42 + 40)
    for _ in range(40):
        if s_play.is_terminal:
            break
        acts = s_play.legal_actions()
        s_play.apply_action(acts[int(rng.integers(0, len(acts)))], validate=False)
    g_train = encode_state(s_train)
    g_play = encode_state(s_play)
    assert abs(float(g_train.global_features[22]) - float(g_play.global_features[22])) < 1e-6


def test_wdl_uses_categorical_outcome_not_discounted_value() -> None:
    torch.manual_seed(0)
    m1 = HiveGNN(GNNConfig(hidden_dim=16, num_layers=1, use_wdl_value_head=True))
    m2 = copy.deepcopy(m1)
    st = _make_state_at_ply(2)
    g = encode_state(st)
    acts = st.legal_actions()
    a = encode_actions(g, acts)
    pi = np.full(len(acts), 1.0 / len(acts), dtype=np.float32)

    # Undiscounted win (z=1.0) vs discounted win (z=0.5), both with outcome_wdl=2
    s_undisc = [TrainingSample(g, a, pi, 1.0, outcome_wdl=2)]
    s_disc = [TrainingSample(g, a, pi, 0.5, outcome_wdl=2)]
    st1 = train_step(m1, torch.optim.SGD(m1.parameters(), lr=0.01), s_undisc, "cpu")
    st2 = train_step(m2, torch.optim.SGD(m2.parameters(), lr=0.01), s_disc, "cpu")
    assert abs(st1["value_loss"] - st2["value_loss"]) < 1e-6


def test_legacy_22_global_checkpoint_loads_in_trainer_and_endgame_eval(tmp_path: Path) -> None:
    from alphahive.training.endgame_eval import load_model_from_checkpoint

    torch.manual_seed(3)
    legacy = HiveGNN(GNNConfig(hidden_dim=16, num_layers=1, global_feat_dim=22))
    ckpt = tmp_path / "legacy22.pt"
    # Simulate an old checkpoint whose gnn_config dict lacked global_feat_dim and use_wdl_value_head
    torch.save(
        {
            "gnn_config": {
                "hidden_dim": 16,
                "num_layers": 1,
                "dropout": 0.0,
                "use_global_attention": False,
                "num_heads": 4,
                "node_feat_dim": 22,
            },
            "model_state_dict": legacy.state_dict(),
            "iteration": 10,
        },
        ckpt,
    )
    m_tr, _ = load_checkpoint(ckpt, device="cpu")
    m_eg, _ = load_model_from_checkpoint(ckpt)
    assert m_tr.config.global_feat_dim == 22
    assert m_eg.config.global_feat_dim == 22
    st = _make_state_at_ply(2)
    ev1 = NeuralEvaluator(m_tr, device="cpu")
    ev2 = NeuralEvaluator(m_eg, device="cpu")
    _, v1 = ev1.evaluate(st, st.legal_actions())
    _, v2 = ev2.evaluate(st, st.legal_actions())
    assert abs(v1 - v2) < 1e-6


def test_seed_cache_respects_changing_exclude_game_ids(tmp_path: Path) -> None:
    import json
    import random

    from alphahive.training.seed_games import sample_seed_state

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
        "game_id": "only-game-1",
        "game_type": "MLP",
        "tournament_queen_rule": True,
        "bot_result": "loss",
        "history": history,
    }
    jsonl = tmp_path / "seed.jsonl"
    jsonl.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    cfg = GameConfig.from_expansions("mlp", tournament_rule_no_first_turn_queen=True)

    # First call populates cache without exclusions
    st1 = sample_seed_state(jsonl, cfg, random.Random(1), losses_only=True)
    assert st1 is not None

    # Second call with exclude_game_ids must NOT return stale cached game
    st2 = sample_seed_state(
        jsonl, cfg, random.Random(1), losses_only=True, exclude_game_ids={"only-game-1"}
    )
    assert st2 is None


def test_ring_buffer_growing_capacity_evicts_oldest_not_newest(tmp_path: Path) -> None:
    st = _make_state_at_ply(1)
    g = encode_state(st)
    acts = st.legal_actions()
    a = encode_actions(g, acts)
    pi = np.full(len(acts), 1.0 / len(acts), dtype=np.float32)

    buf = ReplayBuffer(capacity=4)
    for v in range(6):  # writes 0..5 -> ring holds [4, 5, 2, 3] with pos=2
        buf.add(TrainingSample(g, a, pi, float(v)))
    out = buf.save(tmp_path / "grow.pkl")

    grown = ReplayBuffer.load(out, capacity_override=6)
    for v in (6, 7, 8):
        grown.add(TrainingSample(g, a, pi, float(v)))
    assert [int(s.value_target) for s in grown._ordered_items()] == [3, 4, 5, 6, 7, 8]


def test_small_policy_weight_sum_normalizes_without_underscaling() -> None:
    torch.manual_seed(5)
    m1 = HiveGNN(GNNConfig(hidden_dim=16, num_layers=1))
    m2 = copy.deepcopy(m1)
    st = _make_state_at_ply(2)
    g = encode_state(st)
    acts = st.legal_actions()
    a = encode_actions(g, acts)
    pi = np.full(len(acts), 1.0 / len(acts), dtype=np.float32)

    # Batch with total policy_weight = 0.25 should give the exact same policy loss as weight = 1.0
    s_small = [
        TrainingSample(g, a, pi, 1.0, policy_weight=0.25),
        TrainingSample(g, a, pi, -1.0, policy_weight=0.0),
    ]
    s_unit = [
        TrainingSample(g, a, pi, 1.0, policy_weight=1.0),
        TrainingSample(g, a, pi, -1.0, policy_weight=0.0),
    ]
    st1 = train_step(m1, torch.optim.SGD(m1.parameters(), lr=0.01), s_small, "cpu")
    st2 = train_step(m2, torch.optim.SGD(m2.parameters(), lr=0.01), s_unit, "cpu")
    assert abs(st1["policy_loss"] - st2["policy_loss"]) < 1e-5
