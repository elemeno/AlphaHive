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
