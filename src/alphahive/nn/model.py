"""Directional Message-Passing + Global Attention Hex Graph Transformer for AlphaHive.

Implemented in pure PyTorch (using ``index_add_`` scatter aggregations and
``scaled_dot_product_attention``) so it runs natively on Apple Silicon MPS GPUs
and CPU without C++ extension dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from alphahive.nn.features import (
    ACTION_KIND_MOVE,
    ACTION_KIND_PASS,
    ACTION_KIND_PLACE,
    GLOBAL_FEAT_DIM,
    NODE_FEAT_DIM,
    NUM_DIRECTIONS,
    NUM_PIECE_TYPES,
    GraphBatch,
)


@dataclass(frozen=True, slots=True)
class GNNConfig:
    """Hyperparameters for ``HiveGNN``."""

    hidden_dim: int = 96
    num_layers: int = 4
    dropout: float = 0.0
    use_global_attention: bool = False
    num_heads: int = 4
    node_feat_dim: int = NODE_FEAT_DIM
    global_feat_dim: int = GLOBAL_FEAT_DIM
    use_wdl_value_head: bool = False
    use_queen_safety_head: bool = False


def gnn_config_from_dict(
    cfg_dict: Mapping[str, Any],
    state_dict: Mapping[str, torch.Tensor] | None = None,
) -> GNNConfig:
    """Reconstruct ``GNNConfig`` with backwards-compatible inference for legacy checkpoints."""
    d: dict[str, Any] = dict(cfg_dict)
    if "node_feat_dim" not in d:
        if state_dict is not None and "node_encoder.0.weight" in state_dict:
            d["node_feat_dim"] = int(state_dict["node_encoder.0.weight"].shape[1])
        else:
            d["node_feat_dim"] = 21
    if "global_feat_dim" not in d:
        if state_dict is not None and "global_encoder.0.weight" in state_dict:
            d["global_feat_dim"] = int(state_dict["global_encoder.0.weight"].shape[1])
        else:
            d["global_feat_dim"] = 22
    if "use_wdl_value_head" not in d:
        if state_dict is not None and "value_head.2.weight" in state_dict:
            d["use_wdl_value_head"] = int(state_dict["value_head.2.weight"].shape[0]) == 3
        else:
            d["use_wdl_value_head"] = False
    if "use_queen_safety_head" not in d:
        d["use_queen_safety_head"] = (
            state_dict is not None and "queen_safety_head.0.weight" in state_dict
        )
    return GNNConfig(**d)


class PerGraphMultiHeadAttention(nn.Module):
    """Multi-head self-attention restricted strictly within each graph of a ``GraphBatch``.

    Gives every hex tile instant full-board visibility across the entire hive
    (critical for Soldier Ant pins, Grasshopper rays, and Queen surround races).
    """

    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.dropout = dropout

        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        node_batch: torch.Tensor,
        batch_size: int,
        *,
        attn_prep: tuple[int, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        total_n, d = h.shape
        drop_p = self.dropout if self.training else 0.0

        # Fast path for single-graph inference (MCTS hot path): zero padding overhead
        if batch_size == 1:
            qkv = self.qkv(h).view(1, total_n, 3, self.num_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q = q.transpose(1, 2)  # (1, H, N, head_dim)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p)
            out = attn.transpose(1, 2).reshape(total_n, d)
            return self.out_proj(out)

        # Batched path: reuse precomputed (max_n, pos_in_graph, attn_mask) across all layers
        if attn_prep is not None:
            max_n, pos_in_graph, attn_mask = attn_prep
        else:
            counts = torch.bincount(node_batch, minlength=batch_size)
            max_n = int(counts.max().item())
            offsets = torch.cumsum(counts, dim=0) - counts
            pos_in_graph = torch.arange(total_n, device=h.device) - offsets[node_batch]
            valid_mask = torch.zeros((batch_size, max_n), dtype=torch.bool, device=h.device)
            valid_mask[node_batch, pos_in_graph] = True
            attn_mask = valid_mask[:, None, None, :]

        padded = torch.zeros((batch_size, max_n, d), dtype=h.dtype, device=h.device)
        padded[node_batch, pos_in_graph] = h

        qkv = self.qkv(padded).view(batch_size, max_n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, max_n, head_dim)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p)
        out_padded = attn.transpose(1, 2).reshape(batch_size, max_n, d)
        out = out_padded[node_batch, pos_in_graph]
        return self.out_proj(out)


class DirectionalMPNNLayer(nn.Module):
    """Directional 6-port gated message-passing layer with optional global self-attention."""

    def __init__(
        self,
        hidden_dim: int,
        dropout: float = 0.0,
        *,
        use_global_attention: bool = False,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.dir_emb = nn.Embedding(NUM_DIRECTIONS, hidden_dim)
        self.msg_net = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.gate_net = nn.Linear(hidden_dim * 3, hidden_dim)

        self.node_update = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.node_norm = nn.LayerNorm(hidden_dim)

        self.global_attn: PerGraphMultiHeadAttention | None = None
        self.attn_norm: nn.LayerNorm | None = None
        if use_global_attention:
            self.global_attn = PerGraphMultiHeadAttention(
                hidden_dim, num_heads=num_heads, dropout=dropout
            )
            self.attn_norm = nn.LayerNorm(hidden_dim)

        self.global_update = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.global_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        g: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_dir: torch.Tensor,
        node_batch: torch.Tensor,
        batch_size: int,
        *,
        inv_deg: torch.Tensor | None = None,
        inv_counts: torch.Tensor | None = None,
        attn_prep: tuple[int, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_nodes, hidden_dim = h.shape
        device = h.device

        # 1. Directional gated messages along existing 6-port hex edges
        if edge_src.numel() > 0:
            edge_cat = torch.cat([h[edge_src], h[edge_dst], self.dir_emb(edge_dir)], dim=-1)
            messages = self.msg_net(edge_cat) * torch.sigmoid(self.gate_net(edge_cat))

            agg = torch.zeros((num_nodes, hidden_dim), dtype=h.dtype, device=device)
            agg.index_add_(0, edge_dst, messages)
            if inv_deg is not None:
                agg = agg * inv_deg
            else:
                deg = torch.zeros((num_nodes, 1), dtype=h.dtype, device=device)
                deg.index_add_(
                    0,
                    edge_dst,
                    torch.ones((edge_dst.shape[0], 1), dtype=h.dtype, device=device),
                )
                agg = agg / deg.clamp(min=1.0)
        else:
            agg = torch.zeros((num_nodes, hidden_dim), dtype=h.dtype, device=device)

        # 2. Residual node update conditioned on global state embedding
        g_per_node = g.expand(num_nodes, -1) if batch_size == 1 else g[node_batch]
        h_next = self.node_norm(h + self.node_update(torch.cat([h, agg, g_per_node], dim=-1)))

        # 3. Optional full-board Multi-Head Self-Attention (Hex Graph Transformer)
        if self.global_attn is not None and self.attn_norm is not None:
            h_next = self.attn_norm(
                h_next + self.global_attn(h_next, node_batch, batch_size, attn_prep=attn_prep)
            )

        # 4. Residual global update via per-graph mean pooling
        if batch_size == 1:
            g_pool = h_next.mean(dim=0, keepdim=True)
        else:
            g_pool = torch.zeros((batch_size, hidden_dim), dtype=h.dtype, device=device)
            g_pool.index_add_(0, node_batch, h_next)
            if inv_counts is not None:
                g_pool = g_pool * inv_counts
            else:
                counts = torch.zeros((batch_size, 1), dtype=h.dtype, device=device)
                counts.index_add_(
                    0,
                    node_batch,
                    torch.ones((num_nodes, 1), dtype=h.dtype, device=device),
                )
                g_pool = g_pool / counts.clamp(min=1.0)
        g_next = self.global_norm(g + self.global_update(torch.cat([g, g_pool], dim=-1)))

        return h_next, g_next


class HiveGNN(nn.Module):
    """AlphaZero Policy & Value Graph Neural Network / Hex Graph Transformer for Hive."""

    def __init__(self, config: GNNConfig | None = None) -> None:
        super().__init__()
        self.config = config or GNNConfig()
        d = self.config.hidden_dim

        self.node_encoder = nn.Sequential(
            nn.Linear(self.config.node_feat_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        self.global_encoder = nn.Sequential(
            nn.Linear(self.config.global_feat_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )

        self.layers = nn.ModuleList(
            [
                DirectionalMPNNLayer(
                    d,
                    dropout=self.config.dropout,
                    use_global_attention=self.config.use_global_attention,
                    num_heads=self.config.num_heads,
                )
                for _ in range(self.config.num_layers)
            ]
        )

        # Value Head -> scalar in [-1, 1] or 3-way [Loss, Draw, Win] logits
        value_out_dim = 3 if self.config.use_wdl_value_head else 1
        self.value_head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.SiLU(),
            nn.Linear(d, value_out_dim),
        )

        # Optional Queen-safety auxiliary head -> 4 logits:
        # [my_mobility_frac, my_q_can_escape, my_q_has_rescue, opp_q_under_attack]
        self.queen_safety_head: nn.Sequential | None = (
            nn.Sequential(
                nn.Linear(d * 2, d // 2),
                nn.SiLU(),
                nn.Linear(d // 2, 4),
            )
            if self.config.use_queen_safety_head
            else None
        )
        self._last_queen_safety_logits: torch.Tensor | None = None

        # Graph-Native Policy Heads
        self.place_head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.SiLU(),
            nn.Linear(d, NUM_PIECE_TYPES),
        )
        self.move_head = nn.Sequential(
            nn.Linear(d * 4, d),
            nn.SiLU(),
            nn.Linear(d, 1),
        )
        self.pass_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 1),
        )

    def _forward_flat(
        self, batch: GraphBatch
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Core forward pass returning ``(flat_policy_logits, scalar_values, wdl_logits)``."""
        x = batch.node_features
        expected_dim = self.config.node_feat_dim
        if x.shape[-1] > expected_dim:
            x = x[:, :expected_dim]
        elif x.shape[-1] < expected_dim:
            x = F.pad(x, (0, expected_dim - x.shape[-1]))
        h = self.node_encoder(x)

        gf = batch.global_features
        expected_g_dim = self.config.global_feat_dim
        if gf.shape[-1] > expected_g_dim:
            gf = gf[:, :expected_g_dim]
        elif gf.shape[-1] < expected_g_dim:
            gf = F.pad(gf, (0, expected_g_dim - gf.shape[-1]))
        g = self.global_encoder(gf)

        num_nodes = h.shape[0]
        device = h.device
        dtype = h.dtype

        # Precompute topology-only normalization factors once for all layers
        inv_deg: torch.Tensor | None = None
        if batch.edge_dst.numel() > 0:
            deg = torch.zeros((num_nodes, 1), dtype=dtype, device=device)
            deg.index_add_(
                0,
                batch.edge_dst,
                torch.ones((batch.edge_dst.shape[0], 1), dtype=dtype, device=device),
            )
            inv_deg = 1.0 / deg.clamp(min=1.0)

        inv_counts: torch.Tensor | None = None
        attn_prep: tuple[int, torch.Tensor, torch.Tensor] | None = None
        if batch.batch_size > 1:
            counts_int = torch.bincount(batch.node_batch, minlength=batch.batch_size)
            inv_counts = (1.0 / counts_int.to(dtype=dtype).clamp(min=1.0)).unsqueeze(1)
            if self.config.use_global_attention:
                max_n = int(counts_int.max().item())
                offsets = torch.cumsum(counts_int, dim=0) - counts_int
                pos_in_graph = torch.arange(num_nodes, device=device) - offsets[batch.node_batch]
                valid_mask = torch.zeros((batch.batch_size, max_n), dtype=torch.bool, device=device)
                valid_mask[batch.node_batch, pos_in_graph] = True
                attn_prep = (max_n, pos_in_graph, valid_mask[:, None, None, :])

        for layer in self.layers:
            h, g = layer(
                h,
                g,
                batch.edge_src,
                batch.edge_dst,
                batch.edge_dir,
                batch.node_batch,
                batch.batch_size,
                inv_deg=inv_deg,
                inv_counts=inv_counts,
                attn_prep=attn_prep,
            )

        # Mean pool final node representations per graph
        if batch.batch_size == 1:
            g_pool = h.mean(dim=0, keepdim=True)
        else:
            assert inv_counts is not None
            g_pool = torch.zeros((batch.batch_size, h.shape[-1]), dtype=dtype, device=device)
            g_pool.index_add_(0, batch.node_batch, h)
            g_pool = g_pool * inv_counts

        # Value output in [-1, 1] (scalar head or P(win) - P(loss) from WDL logits)
        pooled_cat = torch.cat([g, g_pool], dim=-1)
        raw_val = self.value_head(pooled_cat)
        self._last_queen_safety_logits = (
            self.queen_safety_head(pooled_cat) if self.queen_safety_head is not None else None
        )
        wdl_logits: torch.Tensor | None = None
        if self.config.use_wdl_value_head:
            wdl_logits = raw_val
            wdl_probs = F.softmax(raw_val.float(), dim=-1).to(dtype)
            values = wdl_probs[:, 2] - wdl_probs[:, 0]
        else:
            values = torch.tanh(raw_val).squeeze(-1)

        # Policy logits over all batched legal actions
        total_actions = batch.action_kind.shape[0]
        flat_logits = torch.zeros(total_actions, dtype=h.dtype, device=h.device)

        place_mask = batch.action_kind == ACTION_KIND_PLACE
        if place_mask.any():
            dst_idx = batch.action_dst_node[place_mask]
            g_idx = batch.action_batch[place_mask]
            pt_idx = batch.action_piece_type[place_mask]
            all_pt_logits = self.place_head(torch.cat([h[dst_idx], g[g_idx]], dim=-1))
            flat_logits[place_mask] = all_pt_logits.gather(1, pt_idx.unsqueeze(1)).squeeze(1)

        move_mask = batch.action_kind == ACTION_KIND_MOVE
        if move_mask.any():
            src_idx = batch.action_src_node[move_mask]
            dst_idx = batch.action_dst_node[move_mask]
            g_idx = batch.action_batch[move_mask]
            h_src = h[src_idx]
            h_dst = h[dst_idx]
            move_feat = torch.cat([h_src, h_dst, h_dst - h_src, g[g_idx]], dim=-1)
            flat_logits[move_mask] = self.move_head(move_feat).squeeze(-1)

        pass_mask = batch.action_kind == ACTION_KIND_PASS
        if pass_mask.any():
            g_idx = batch.action_batch[pass_mask]
            flat_logits[pass_mask] = self.pass_head(g[g_idx]).squeeze(-1)

        return flat_logits, values, wdl_logits

    def forward_training(
        self, batch: GraphBatch
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Training forward pass returning ``(flat_policy_logits, scalar_values, wdl_logits)``."""
        return self._forward_flat(batch)

    def forward(self, batch: GraphBatch) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Forward pass on a ``GraphBatch``.

        Returns:
        - ``policy_logits``: list of length ``batch_size``, where element ``i`` is a
          1D tensor of shape ``(num_legal_actions_i,)``.
        - ``values``: tensor of shape ``(batch_size,)`` in ``[-1.0, 1.0]``.
        """
        flat_logits, values, _ = self._forward_flat(batch)
        policy_logits = list(torch.split(flat_logits, batch.action_counts))
        return policy_logits, values
