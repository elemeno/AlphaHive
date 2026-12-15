"""MCTS Evaluator backed by HiveGNN (PyTorch CPU / Apple Silicon MPS)."""

from __future__ import annotations

import torch

from alphahive.core.state import GameState
from alphahive.core.types import Action
from alphahive.nn.features import GraphBatch, collate_graph_batch, encode_actions, encode_state
from alphahive.nn.model import HiveGNN


def get_best_device(prefer_mps: bool = True) -> torch.device:
    """Return ``mps`` on Apple Silicon if available and preferred, else ``cpu``."""
    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class NeuralEvaluator:
    """Pluggable MCTS ``Evaluator`` powered by ``HiveGNN``."""

    def __init__(
        self,
        model: HiveGNN,
        device: torch.device | str | None = None,
        *,
        use_fp16: bool = False,
    ) -> None:
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.use_fp16 = bool(use_fp16) and self.device.type == "mps"
        if self.use_fp16:
            self.model = model.to(device=self.device, dtype=torch.float16)
        else:
            self.model = model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def evaluate(
        self, state: GameState, legal_actions: list[Action]
    ) -> tuple[dict[Action, float], float]:
        if not legal_actions:
            return {}, 0.0

        enc_graph = encode_state(state)
        enc_actions = encode_actions(enc_graph, legal_actions)

        # Fast single-graph batch construction (avoids numpy concat/stack overhead)
        dev = self.device
        nf = torch.from_numpy(enc_graph.node_features).to(dev)
        gf = torch.from_numpy(enc_graph.global_features).unsqueeze(0).to(dev)
        if self.use_fp16:
            nf = nf.to(torch.float16)
            gf = gf.to(torch.float16)

        batch = GraphBatch(
            node_features=nf,
            edge_src=torch.from_numpy(enc_graph.edge_src).to(dev),
            edge_dst=torch.from_numpy(enc_graph.edge_dst).to(dev),
            edge_dir=torch.from_numpy(enc_graph.edge_dir).to(dev),
            node_batch=torch.zeros(enc_graph.num_nodes, dtype=torch.int64, device=dev),
            global_features=gf,
            batch_size=1,
            action_kind=torch.from_numpy(enc_actions.action_kind).to(dev),
            action_piece_type=torch.from_numpy(enc_actions.piece_type).to(dev),
            action_src_node=torch.from_numpy(enc_actions.src_node).to(dev),
            action_dst_node=torch.from_numpy(enc_actions.dst_node).to(dev),
            action_batch=torch.zeros(enc_actions.num_actions, dtype=torch.int64, device=dev),
            action_counts=[enc_actions.num_actions],
        )

        logits_list, values = self.model(batch)
        probs = torch.softmax(logits_list[0].float(), dim=-1).cpu().tolist()
        value = float(values[0].float().item())

        priors = {a: float(p) for a, p in zip(legal_actions, probs)}
        return priors, value

    @torch.inference_mode()
    def evaluate_batch(
        self,
        states: list[GameState],
        legal_actions_list: list[list[Action]],
    ) -> list[tuple[dict[Action, float], float]]:
        """Evaluate multiple ``(state, legal_actions)`` leaves in a single batched forward pass."""
        if not states:
            return []
        if len(states) == 1:
            return [self.evaluate(states[0], legal_actions_list[0])]

        enc_graphs = [encode_state(s) for s in states]
        enc_actions = [encode_actions(g, acts) for g, acts in zip(enc_graphs, legal_actions_list)]
        batch = collate_graph_batch(enc_graphs, enc_actions).to(self.device)
        if self.use_fp16:
            batch.node_features = batch.node_features.to(torch.float16)
            batch.global_features = batch.global_features.to(torch.float16)

        logits_list, values = self.model(batch)
        flat_probs = torch.cat(
            [torch.softmax(logits.float(), dim=-1) for logits in logits_list], dim=0
        )
        vals_cpu = values.float().cpu().tolist()
        flat_cpu = flat_probs.cpu().tolist()

        results: list[tuple[dict[Action, float], float]] = []
        idx = 0
        for acts, count, val in zip(legal_actions_list, batch.action_counts, vals_cpu):
            probs = flat_cpu[idx : idx + count]
            idx += count
            results.append(({a: float(p) for a, p in zip(acts, probs)}, float(val)))
        return results
