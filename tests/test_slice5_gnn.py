"""Unit & GPU (MPS) tests for Slice 5: Graph Features, HiveGNN, and NeuralEvaluator."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from alphahive.core.state import GameState
from alphahive.core.types import Action, Color, Piece, PieceType
from alphahive.mcts.search import MCTS, MCTSConfig
from alphahive.nn.evaluator import NeuralEvaluator, get_best_device
from alphahive.nn.features import (
    GLOBAL_FEAT_DIM,
    NODE_FEAT_DIM,
    collate_graph_batch,
    encode_actions,
    encode_state,
)
from alphahive.nn.model import GNNConfig, HiveGNN


def _sample_midgame_state() -> GameState:
    state = GameState()
    state.apply_action(Action.place(PieceType.QUEEN, (0, 0)))       # W
    state.apply_action(Action.place(PieceType.QUEEN, (1, 0)))       # B
    state.apply_action(Action.place(PieceType.BEETLE, (-1, 0)))     # W
    state.apply_action(Action.place(PieceType.ANT, (2, 0)))         # B
    state.apply_action(Action.move((-1, 0), (0, 0)))                # W Beetle climbs wQ!
    state.apply_action(Action.place(PieceType.GRASSHOPPER, (2, -1)))  # B
    return state


class TestFeatureEncoding:
    def test_empty_board_encoding(self) -> None:
        state = GameState()
        enc_g = encode_state(state)
        actions = state.legal_actions()
        enc_a = encode_actions(enc_g, actions)

        assert enc_g.node_features.shape == (1, NODE_FEAT_DIM)
        assert enc_g.global_features.shape == (GLOBAL_FEAT_DIM,)
        assert enc_g.num_edges == 0
        assert enc_a.num_actions == 5
        assert enc_g.node_features[0, 1] == 1.0  # is_boundary

    def test_midgame_stack_and_directional_edges(self) -> None:
        state = _sample_midgame_state()
        enc_g = encode_state(state)

        assert enc_g.num_nodes == len(state.graph.nodes)
        assert enc_g.num_edges > 0

        # Verify (0, 0) has White Beetle on top of White Queen (current_player is WHITE)
        origin_idx = enc_g.coord_to_idx[(0, 0)]
        assert enc_g.node_features[origin_idx, 0] == 1.0  # is_occupied
        assert enc_g.node_features[origin_idx, 4] == 1.0  # is_my_top (White)
        assert enc_g.node_features[origin_idx, 6 + int(PieceType.BEETLE)] == 1.0
        assert enc_g.node_features[origin_idx, 14] == 1.0  # contains_my_queen (buried!)
        assert enc_g.node_features[origin_idx, 16] > 0.0   # my_buried_count_norm > 0

        # Verify every edge u->v with dir d has an opposite edge v->u with dir (d+3)%6
        edge_map = {
            (int(u), int(v)): int(d)
            for u, v, d in zip(enc_g.edge_src, enc_g.edge_dst, enc_g.edge_dir)
        }
        for (u, v), d in edge_map.items():
            assert (v, u) in edge_map
            assert edge_map[(v, u)] == (d + 3) % 6


class TestHiveGNN:
    def test_batched_vs_single_graph_equivalence(self) -> None:
        """Batching variable-sized graphs must produce identical outputs to single-graph runs."""
        torch.manual_seed(0)
        model = HiveGNN(GNNConfig(hidden_dim=32, num_layers=3))
        model.eval()

        # Build 4 distinct states of different graph sizes (1 node -> 15+ nodes)
        s0 = GameState()
        s1 = s0.clone()
        s1.apply_action(Action.place(PieceType.QUEEN, (0, 0)))
        s2 = s1.clone()
        s2.apply_action(Action.place(PieceType.QUEEN, (1, 0)))
        s3 = _sample_midgame_state()

        states = [s0, s1, s2, s3]
        enc_graphs = [encode_state(s) for s in states]
        enc_actions = [encode_actions(g, s.legal_actions()) for g, s in zip(enc_graphs, states)]

        with torch.inference_mode():
            batch = collate_graph_batch(enc_graphs, enc_actions)
            batch_logits, batch_values = model(batch)

            assert len(batch_logits) == 4
            assert batch_values.shape == (4,)

            for i, (g, a) in enumerate(zip(enc_graphs, enc_actions)):
                single = collate_graph_batch([g], [a])
                s_logits, s_val = model(single)
                assert torch.allclose(batch_logits[i], s_logits[0], atol=1e-5)
                assert torch.allclose(batch_values[i], s_val[0], atol=1e-5)

    @pytest.mark.parametrize(
        "device_name",
        ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []),
    )
    def test_forward_backward_and_loss_reduction(self, device_name: str) -> None:
        """Verify forward, backward, and Adam optimization on both CPU and Apple Silicon MPS."""
        torch.manual_seed(42)
        device = torch.device(device_name)
        model = HiveGNN(GNNConfig(hidden_dim=48, num_layers=3)).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

        s1 = _sample_midgame_state()
        # Also include a forced-PASS state to test pass_head gradients
        s_pass = GameState()
        s_pass.graph.push_piece((0, 0), Piece(Color.WHITE, PieceType.QUEEN, 1))
        s_pass.graph.push_piece((1, 0), Piece(Color.BLACK, PieceType.QUEEN, 1))
        s_pass.graph.push_piece((0, 0), Piece(Color.BLACK, PieceType.BEETLE, 1))
        s_pass.hands[Color.WHITE][PieceType.QUEEN] = 0
        s_pass.hands[Color.BLACK][PieceType.QUEEN] = 0
        s_pass.hands[Color.BLACK][PieceType.BEETLE] = 1
        s_pass.queens_placed = {Color.WHITE: True, Color.BLACK: True}
        s_pass.queen_coords = {Color.WHITE: (0, 0), Color.BLACK: (1, 0)}
        s_pass.ply = 4

        states = [s1, s_pass]
        enc_g = [encode_state(s) for s in states]
        enc_a = [encode_actions(g, s.legal_actions()) for g, s in zip(enc_g, states)]
        batch = collate_graph_batch(enc_g, enc_a).to(device)

        # Synthetic targets: concentrate policy on action 0, value = [+1.0, -1.0]
        target_values = torch.tensor([1.0, -1.0], dtype=torch.float32, device=device)
        target_pis = [
            F.one_hot(torch.tensor(0, device=device), num_classes=a.num_actions).float()
            for a in enc_a
        ]

        losses: list[float] = []
        for _ in range(12):
            optimizer.zero_grad()
            logits_list, values = model(batch)
            value_loss = F.mse_loss(values, target_values)
            policy_loss = sum(
                -(pi * F.log_softmax(logits, dim=-1)).sum()
                for pi, logits in zip(target_pis, logits_list)
            ) / len(states)
            loss = value_loss + policy_loss
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

        assert all(not torch.isnan(torch.tensor(x)) for x in losses)
        assert losses[-1] < losses[0] * 0.5


class TestNeuralEvaluatorWithMCTS:
    def test_neural_evaluator_plugs_into_mcts(self) -> None:
        torch.manual_seed(7)
        model = HiveGNN(GNNConfig(hidden_dim=32, num_layers=2))
        evaluator = NeuralEvaluator(model, device=get_best_device(prefer_mps=False))
        mcts = MCTS(
            evaluator=evaluator,
            config=MCTSConfig(num_simulations=15, c_puct=1.5, dirichlet_epsilon=0.25),
            seed=7,
        )

        state = _sample_midgame_state()
        action, pi, root = mcts.search(state)
        assert action in state.legal_actions()
        assert root.visit_count == 15
        assert abs(sum(pi.values()) - 1.0) < 1e-6
