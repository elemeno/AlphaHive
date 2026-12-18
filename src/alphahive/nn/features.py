"""Graph tensor feature extraction and batching for HiveGNN."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from alphahive.core.state import GameState
from alphahive.core.topology import compute_articulation_points
from alphahive.core.types import ALL_DIRECTIONS, Action, ActionType, Coord, PieceType

NUM_PIECE_TYPES = len(PieceType)  # 8 (5 base + 3 expansion slots)
NUM_DIRECTIONS = 6
NODE_FEAT_DIM = 22  # 21 base features + 1 Pillbug is_stunned feature
GLOBAL_FEAT_DIM = 23  # 22 base features + 1 plies_remaining fraction toward nominal 200-ply horizon
NOMINAL_HORIZON_PLIES = 200

# Action kind codes for graph-native policy head
ACTION_KIND_PLACE = 0
ACTION_KIND_MOVE = 1
ACTION_KIND_PASS = 2


@dataclass(slots=True)
class EncodedGraph:
    """Single game state encoded as directional graph tensors (current-player perspective)."""

    node_features: np.ndarray  # (N, NODE_FEAT_DIM) float32
    edge_src: np.ndarray       # (E,) int64
    edge_dst: np.ndarray       # (E,) int64
    edge_dir: np.ndarray       # (E,) int64 in 0..5
    global_features: np.ndarray  # (GLOBAL_FEAT_DIM,) float32
    coord_to_idx: dict[Coord, int]

    @property
    def num_nodes(self) -> int:
        return int(self.node_features.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_src.shape[0])


@dataclass(slots=True)
class EncodedActions:
    """Legal actions indexed into an ``EncodedGraph``'s node list."""

    action_kind: np.ndarray    # (A,) int64: 0=PLACE, 1=MOVE, 2=PASS
    piece_type: np.ndarray     # (A,) int64: 0..7 for PLACE, 0 otherwise
    src_node: np.ndarray       # (A,) int64: node index for MOVE, 0 otherwise
    dst_node: np.ndarray       # (A,) int64: target node index for PLACE/MOVE, 0 otherwise

    @property
    def num_actions(self) -> int:
        return int(self.action_kind.shape[0])


@dataclass(slots=True)
class GraphBatch:
    """Batched disjoint union of ``B`` encoded graphs + their legal actions."""

    node_features: torch.Tensor    # (total_N, NODE_FEAT_DIM) float32
    edge_src: torch.Tensor         # (total_E,) int64
    edge_dst: torch.Tensor         # (total_E,) int64
    edge_dir: torch.Tensor         # (total_E,) int64
    node_batch: torch.Tensor       # (total_N,) int64 in 0..B-1
    global_features: torch.Tensor  # (B, GLOBAL_FEAT_DIM) float32
    batch_size: int

    # Batched action indices (node indices already offset into total_N)
    action_kind: torch.Tensor      # (total_A,) int64
    action_piece_type: torch.Tensor  # (total_A,) int64
    action_src_node: torch.Tensor  # (total_A,) int64
    action_dst_node: torch.Tensor  # (total_A,) int64
    action_batch: torch.Tensor     # (total_A,) int64 in 0..B-1
    action_counts: list[int]       # length B, number of legal actions per graph

    def to(self, device: torch.device | str) -> GraphBatch:
        return GraphBatch(
            node_features=self.node_features.to(device),
            edge_src=self.edge_src.to(device),
            edge_dst=self.edge_dst.to(device),
            edge_dir=self.edge_dir.to(device),
            node_batch=self.node_batch.to(device),
            global_features=self.global_features.to(device),
            batch_size=self.batch_size,
            action_kind=self.action_kind.to(device),
            action_piece_type=self.action_piece_type.to(device),
            action_src_node=self.action_src_node.to(device),
            action_dst_node=self.action_dst_node.to(device),
            action_batch=self.action_batch.to(device),
            action_counts=self.action_counts,
        )


def encode_state(state: GameState) -> EncodedGraph:
    """Convert a ``GameState`` into an ``EncodedGraph`` from ``state.current_player``'s view."""
    graph = state.graph
    compute_articulation_points(graph)

    me = state.current_player
    opp = me.opponent

    coords = sorted(graph.nodes.keys())
    coord_to_idx: dict[Coord, int] = {c: i for i, c in enumerate(coords)}
    num_nodes = len(coords)

    my_q_coord = state.queen_coords[me]
    opp_q_coord = state.queen_coords[opp]
    my_q_node = graph.nodes[my_q_coord] if my_q_coord is not None else None
    opp_q_node = graph.nodes[opp_q_coord] if opp_q_coord is not None else None

    my_q_neighbors = (
        {nb.coord for nb in my_q_node.neighbors if nb is not None}
        if my_q_node is not None
        else set()
    )
    opp_q_neighbors = (
        {nb.coord for nb in opp_q_node.neighbors if nb is not None}
        if opp_q_node is not None
        else set()
    )

    node_feats = np.zeros((num_nodes, NODE_FEAT_DIM), dtype=np.float32)
    edge_src_list: list[int] = []
    edge_dst_list: list[int] = []
    edge_dir_list: list[int] = []

    for idx, coord in enumerate(coords):
        node = graph.nodes[coord]
        if node.is_occupied:
            node_feats[idx, 0] = 1.0
            node_feats[idx, 2] = 1.0 if (node.height == 1 and node.is_pinned) else 0.0
            node_feats[idx, 3] = min(node.height, 5) / 5.0

            top = node.stack[-1]
            node_feats[idx, 4] = 1.0 if top.color is me else 0.0
            node_feats[idx, 5] = 1.0 if top.color is opp else 0.0
            node_feats[idx, 6 + int(top.piece_type)] = 1.0

            my_buried = 0
            opp_buried = 0
            for level, piece in enumerate(node.stack):
                if piece.piece_type is PieceType.QUEEN:
                    if piece.color is me:
                        node_feats[idx, 14] = 1.0
                    else:
                        node_feats[idx, 15] = 1.0
                if level < node.height - 1:
                    if piece.color is me:
                        my_buried += 1
                    else:
                        opp_buried += 1
            node_feats[idx, 16] = min(my_buried, 4) / 4.0
            node_feats[idx, 17] = min(opp_buried, 4) / 4.0
        else:
            node_feats[idx, 1] = 1.0

        occ_nb_count = 0
        for d in ALL_DIRECTIONS:
            nb = node.neighbors[d]
            if nb is not None:
                if nb.is_occupied:
                    occ_nb_count += 1
                edge_src_list.append(idx)
                edge_dst_list.append(coord_to_idx[nb.coord])
                edge_dir_list.append(int(d))

        node_feats[idx, 18] = occ_nb_count / 6.0
        node_feats[idx, 19] = 1.0 if coord in my_q_neighbors else 0.0
        node_feats[idx, 20] = 1.0 if coord in opp_q_neighbors else 0.0
        node_feats[idx, 21] = (
            1.0
            if (state.config.include_pillbug and state.last_moved_coord == coord)
            else 0.0
        )

    # Global features (current-player perspective)
    global_feats = np.zeros(GLOBAL_FEAT_DIM, dtype=np.float32)
    for pt, cnt in state.hands[me].items():
        global_feats[int(pt)] = cnt / 3.0
    for pt, cnt in state.hands[opp].items():
        global_feats[NUM_PIECE_TYPES + int(pt)] = cnt / 3.0

    global_feats[16] = 1.0 if state.queens_placed[me] else 0.0
    global_feats[17] = 1.0 if state.queens_placed[opp] else 0.0
    global_feats[18] = 1.0 if state.must_place_queen(me) else 0.0
    global_feats[19] = min(state.ply, 100) / 100.0
    global_feats[20] = (
        sum(1 for nb in my_q_node.neighbors if nb is not None and nb.is_occupied) / 6.0
        if my_q_node is not None
        else 0.0
    )
    global_feats[21] = (
        sum(1 for nb in opp_q_node.neighbors if nb is not None and nb.is_occupied) / 6.0
        if opp_q_node is not None
        else 0.0
    )
    # Shared 200-ply nominal horizon across training, distillation, and live play
    # (prevents train/serve skew when bot/CLI/web run with max_plies=None).
    global_feats[22] = max(0.0, 1.0 - float(state.ply) / float(NOMINAL_HORIZON_PLIES))

    return EncodedGraph(
        node_features=node_feats,
        edge_src=np.array(edge_src_list, dtype=np.int64),
        edge_dst=np.array(edge_dst_list, dtype=np.int64),
        edge_dir=np.array(edge_dir_list, dtype=np.int64),
        global_features=global_feats,
        coord_to_idx=coord_to_idx,
    )


def encode_actions(encoded_graph: EncodedGraph, actions: list[Action]) -> EncodedActions:
    """Encode a list of legal ``Action`` objects into node indices for ``encoded_graph``."""
    n = len(actions)
    kind = np.zeros(n, dtype=np.int64)
    pt = np.zeros(n, dtype=np.int64)
    src = np.zeros(n, dtype=np.int64)
    dst = np.zeros(n, dtype=np.int64)
    c2i = encoded_graph.coord_to_idx

    for i, act in enumerate(actions):
        if act.action_type is ActionType.PLACE:
            assert act.piece_type is not None and act.target is not None
            kind[i] = ACTION_KIND_PLACE
            pt[i] = int(act.piece_type)
            dst[i] = c2i[act.target]
        elif act.action_type is ActionType.MOVE:
            assert act.source is not None and act.target is not None
            kind[i] = ACTION_KIND_MOVE
            src[i] = c2i[act.source]
            dst[i] = c2i[act.target]
        else:
            kind[i] = ACTION_KIND_PASS

    return EncodedActions(action_kind=kind, piece_type=pt, src_node=src, dst_node=dst)


def collate_graph_batch(
    graphs: list[EncodedGraph],
    actions_list: list[EncodedActions],
) -> GraphBatch:
    """Pack a list of ``(EncodedGraph, EncodedActions)`` pairs into one batched ``GraphBatch``."""
    batch_size = len(graphs)
    assert batch_size == len(actions_list) and batch_size > 0

    node_feats_list: list[np.ndarray] = []
    edge_src_list: list[np.ndarray] = []
    edge_dst_list: list[np.ndarray] = []
    edge_dir_list: list[np.ndarray] = []
    node_batch_list: list[np.ndarray] = []
    global_feats_list: list[np.ndarray] = []

    act_kind_list: list[np.ndarray] = []
    act_pt_list: list[np.ndarray] = []
    act_src_list: list[np.ndarray] = []
    act_dst_list: list[np.ndarray] = []
    act_batch_list: list[np.ndarray] = []
    action_counts: list[int] = []

    node_offset = 0
    for b, (g, a) in enumerate(zip(graphs, actions_list)):
        n_nodes = g.num_nodes
        node_feats_list.append(g.node_features)
        edge_src_list.append(g.edge_src + node_offset)
        edge_dst_list.append(g.edge_dst + node_offset)
        edge_dir_list.append(g.edge_dir)
        node_batch_list.append(np.full(n_nodes, b, dtype=np.int64))
        global_feats_list.append(g.global_features)

        n_acts = a.num_actions
        action_counts.append(n_acts)
        act_kind_list.append(a.action_kind)
        act_pt_list.append(a.piece_type)
        act_src_list.append(a.src_node + node_offset)
        act_dst_list.append(a.dst_node + node_offset)
        act_batch_list.append(np.full(n_acts, b, dtype=np.int64))

        node_offset += n_nodes

    max_g_dim = max(gf.shape[-1] for gf in global_feats_list)
    if any(gf.shape[-1] != max_g_dim for gf in global_feats_list):
        global_feats_list = [
            np.pad(gf, (0, max_g_dim - gf.shape[-1])) if gf.shape[-1] < max_g_dim else gf
            for gf in global_feats_list
        ]

    return GraphBatch(
        node_features=torch.from_numpy(np.concatenate(node_feats_list, axis=0)),
        edge_src=torch.from_numpy(np.concatenate(edge_src_list, axis=0)),
        edge_dst=torch.from_numpy(np.concatenate(edge_dst_list, axis=0)),
        edge_dir=torch.from_numpy(np.concatenate(edge_dir_list, axis=0)),
        node_batch=torch.from_numpy(np.concatenate(node_batch_list, axis=0)),
        global_features=torch.from_numpy(np.stack(global_feats_list, axis=0)),
        batch_size=batch_size,
        action_kind=torch.from_numpy(np.concatenate(act_kind_list, axis=0)),
        action_piece_type=torch.from_numpy(np.concatenate(act_pt_list, axis=0)),
        action_src_node=torch.from_numpy(np.concatenate(act_src_list, axis=0)),
        action_dst_node=torch.from_numpy(np.concatenate(act_dst_list, axis=0)),
        action_batch=torch.from_numpy(np.concatenate(act_batch_list, axis=0)),
        action_counts=action_counts,
    )
