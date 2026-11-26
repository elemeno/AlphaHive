"""Topological analysis for Hive: One Hive Rule (Tarjan's algorithm) & Gate checks."""

from __future__ import annotations

from collections import deque

from alphahive.core.graph import HexNode, HiveGraph
from alphahive.core.types import ALL_DIRECTIONS, Coord, Direction


def is_hive_connected(graph: HiveGraph) -> bool:
    """Return True if all occupied hexes form a single connected component (or board is empty)."""
    if len(graph.occupied_coords) <= 1:
        return True

    start_coord = next(iter(graph.occupied_coords))
    visited: set[Coord] = {start_coord}
    queue: deque[HexNode] = deque([graph.nodes[start_coord]])

    while queue:
        node = queue.popleft()
        for _, nb in node.occupied_neighbors():
            if nb.coord not in visited:
                visited.add(nb.coord)
                queue.append(nb)

    return len(visited) == len(graph.occupied_coords)


def compute_articulation_points(graph: HiveGraph, *, force: bool = False) -> set[Coord]:
    """Compute cut-vertices of the occupied subgraph in O(V + E) using Tarjan's algorithm.

    Caches results on ``graph`` until the occupied topology changes (via ``push_piece``/``pop_piece``),
    eliminating redundant recomputation between move generation and GNN feature encoding.
    """
    if not force and not graph._articulation_dirty:
        return graph._articulation_points

    for node in graph.nodes.values():
        node.is_pinned = False

    if len(graph.occupied_coords) <= 2:
        # With <= 2 occupied hexes, removing either leaves <= 1 hex (always connected).
        graph._articulation_points = set()
        graph._articulation_dirty = False
        return graph._articulation_points

    disc: dict[Coord, int] = {}
    low: dict[Coord, int] = {}
    parent: dict[Coord, Coord | None] = {}
    cut_vertices: set[Coord] = set()
    timer = 0

    # Iterative Tarjan DFS to avoid Python recursion limits on large/long hives.
    for start in graph.occupied_coords:
        if start in disc:
            continue

        parent[start] = None
        disc[start] = low[start] = timer
        timer += 1
        root_children = 0

        # Stack frames: (node, iterator over occupied neighbor nodes)
        stack: list[tuple[HexNode, list[HexNode], int]] = [
            (graph.nodes[start], [nb for _, nb in graph.nodes[start].occupied_neighbors()], 0)
        ]

        while stack:
            u_node, neighbors, idx = stack[-1]
            u = u_node.coord

            if idx < len(neighbors):
                stack[-1] = (u_node, neighbors, idx + 1)
                v_node = neighbors[idx]
                v = v_node.coord

                if v not in disc:
                    parent[v] = u
                    if u == start:
                        root_children += 1
                    disc[v] = low[v] = timer
                    timer += 1
                    stack.append(
                        (v_node, [nb for _, nb in v_node.occupied_neighbors()], 0)
                    )
                elif v != parent.get(u):
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                stack.pop()
                p = parent.get(u)
                if p is not None:
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if p != start and low[u] >= disc[p]:
                        cut_vertices.add(p)

        if root_children > 1:
            cut_vertices.add(start)

    for coord in cut_vertices:
        graph.nodes[coord].is_pinned = True

    graph._articulation_points = cut_vertices
    graph._articulation_dirty = False
    return cut_vertices


def can_ground_slide(
    src: HexNode,
    direction: Direction,
    *,
    ignored_coord: Coord | None = None,
) -> HexNode | None:
    """Check if a ground-level piece can slide 1 step from ``src`` in ``direction``.

    ``ignored_coord`` is the origin coordinate of a moving height-1 piece (conceptually
    lifted off the board during multi-step slides like Ant or Spider).

    Returns the destination ``HexNode`` if the slide is legal, or ``None`` otherwise.
    A ground slide is legal iff:
    1. Destination exists and is empty (or is ``ignored_coord``, though callers typically
       exclude returning to ``ignored_coord``).
    2. Exactly one of the two flanking gate hexes is occupied (XOR):
       - Both occupied -> blocked by Freedom to Move (gate).
       - Neither occupied -> loses physical contact with the hive mid-slide.
    """
    dst = src.neighbors[direction]
    if dst is None:
        return None
    if dst.is_occupied and dst.coord != ignored_coord:
        return None

    right_nb, left_nb = src.gate_neighbors(direction)
    right_occ = (
        right_nb is not None
        and right_nb.is_occupied
        and right_nb.coord != ignored_coord
    )
    left_occ = (
        left_nb is not None
        and left_nb.is_occupied
        and left_nb.coord != ignored_coord
    )

    if right_occ == left_occ:
        return None
    return dst


def can_step_3d(
    src: HexNode,
    direction: Direction,
    h_src: int,
    h_dst: int,
    *,
    ignored_coord: Coord | None = None,
) -> HexNode | None:
    """Check if a 3D step (Beetle, Ladybug, or Pillbug throw) from ``src`` in ``direction`` is legal.

    Implements the universal Hive 3D Freedom-to-Move (gate) & hive-contact rules:
    - ``h_src``: stack height underneath the moving piece at ``src`` (0 if stepping off ground).
    - ``h_dst``: stack height at destination before landing (0 if empty ground).
    - ``ignored_coord``: optional height-1 origin hex conceptually vacated during a multi-step move.
    - Blocked by 3D gate iff ``min(h_right, h_left) > max(h_src, h_dst)``.
    - Loses hive contact on ground iff ``h_src == 0 and h_dst == 0 and h_right == 0 and h_left == 0``.
    """
    dst = src.neighbors[direction]
    if dst is None:
        return None

    right_nb, left_nb = src.gate_neighbors(direction)
    h_right = 0 if (right_nb is None or right_nb.coord == ignored_coord) else right_nb.height
    h_left = 0 if (left_nb is None or left_nb.coord == ignored_coord) else left_nb.height

    if h_src == 0 and h_dst == 0 and h_right == 0 and h_left == 0:
        return None

    if min(h_right, h_left) > max(h_src, h_dst):
        return None

    return dst


def can_beetle_step(src: HexNode, direction: Direction) -> HexNode | None:
    """Check if a Beetle on top of ``src`` can step 1 hex in ``direction``."""
    dst = src.neighbors[direction]
    if dst is None:
        return None
    return can_step_3d(src, direction, src.height - 1, dst.height)
