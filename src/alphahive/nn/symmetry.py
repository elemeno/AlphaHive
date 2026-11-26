"""12-fold Dihedral (D6) hex symmetry augmentation for directional Hive graphs.

Because all node features, global features, and graph-indexed actions are
rotation- and reflection-invariant, applying any element of D6 (6 rotations x
2 reflections) to an ``EncodedGraph`` reduces to a single O(E) lookup-table
permutation of ``edge_dir`` (values in 0..5).
"""

from __future__ import annotations

import random

import numpy as np

from alphahive.nn.features import EncodedGraph

NUM_SYMMETRIES = 12


def _build_d6_tables() -> tuple[np.ndarray, ...]:
    """Precompute all 12 D6 direction permutations over ``Direction (0..5)``."""
    tables: list[np.ndarray] = []
    # 6 rotations: d -> (d + k) % 6
    for k in range(6):
        tables.append(np.array([(d + k) % 6 for d in range(6)], dtype=np.int64))
    # 6 reflections: d -> (k - d) % 6
    for k in range(6):
        tables.append(np.array([(k - d) % 6 for d in range(6)], dtype=np.int64))
    return tuple(tables)


SYMMETRY_DIR_TABLES: tuple[np.ndarray, ...] = _build_d6_tables()


def apply_symmetry_to_graph(graph: EncodedGraph, sym_id: int) -> EncodedGraph:
    """Return a view/copy of ``graph`` transformed by D6 symmetry ``sym_id`` (0..11)."""
    if not (0 <= sym_id < NUM_SYMMETRIES):
        raise ValueError(f"sym_id must be in 0..{NUM_SYMMETRIES - 1}, got {sym_id}")
    if sym_id == 0:
        return graph

    table = SYMMETRY_DIR_TABLES[sym_id]
    new_edge_dir = table[graph.edge_dir] if graph.edge_dir.size > 0 else graph.edge_dir
    return EncodedGraph(
        node_features=graph.node_features,
        edge_src=graph.edge_src,
        edge_dst=graph.edge_dst,
        edge_dir=new_edge_dir,
        global_features=graph.global_features,
        coord_to_idx=graph.coord_to_idx,
    )


def random_symmetry_id(rng: random.Random | None = None) -> int:
    r = rng or random
    return r.randrange(NUM_SYMMETRIES)
