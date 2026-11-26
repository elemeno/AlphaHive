"""Hybrid directional hex graph representation for Hive.

Each active hex is represented by a ``HexNode`` carrying:
- its canonical axial coordinate ``(q, r)`` (guarantees O(1) cycle closure),
- a vertical ``stack`` of ``Piece`` objects (bottom-to-top), and
- a fixed 6-element ``neighbors`` list indexed by ``Direction (0..5)``.

Graph Invariant:
1. Every occupied node has all 6 of its adjacent hexes instantiated as
   ``HexNode`` objects in ``nodes`` and bi-directionally linked.
2. Every empty node in ``nodes`` is a 1-ring boundary node adjacent to at least
   one occupied node — except when the board is completely empty, in which case
   only ``ORIGIN = (0, 0)`` exists in ``nodes`` as a boundary node.
"""

from __future__ import annotations

from typing import Iterator

from alphahive.core.types import ALL_DIRECTIONS, ORIGIN, Color, Coord, Direction, Piece


class HexNode:
    """A single hex location in the active Hive graph."""

    __slots__ = ("coord", "stack", "neighbors", "is_pinned")

    def __init__(self, coord: Coord) -> None:
        self.coord: Coord = coord
        self.stack: list[Piece] = []
        self.neighbors: list[HexNode | None] = [None, None, None, None, None, None]
        self.is_pinned: bool = False

    @property
    def is_occupied(self) -> bool:
        return len(self.stack) > 0

    @property
    def is_empty(self) -> bool:
        return len(self.stack) == 0

    @property
    def height(self) -> int:
        return len(self.stack)

    @property
    def top_piece(self) -> Piece | None:
        return self.stack[-1] if self.stack else None

    @property
    def top_color(self) -> Color | None:
        return self.stack[-1].color if self.stack else None

    def neighbor(self, direction: Direction) -> HexNode | None:
        return self.neighbors[direction]

    def gate_neighbors(self, direction: Direction) -> tuple[HexNode | None, HexNode | None]:
        """Return the two flanking nodes ``(right_gate, left_gate)`` for moving in ``direction``."""
        return (
            self.neighbors[direction.right_gate],
            self.neighbors[direction.left_gate],
        )

    def iter_neighbors(self) -> Iterator[tuple[Direction, HexNode]]:
        """Yield ``(direction, node)`` for all currently instantiated neighbors."""
        for d in ALL_DIRECTIONS:
            nb = self.neighbors[d]
            if nb is not None:
                yield d, nb

    def occupied_neighbors(self) -> Iterator[tuple[Direction, HexNode]]:
        """Yield ``(direction, node)`` for all occupied adjacent hexes."""
        for d in ALL_DIRECTIONS:
            nb = self.neighbors[d]
            if nb is not None and nb.stack:
                yield d, nb

    def empty_neighbors(self) -> Iterator[tuple[Direction, HexNode]]:
        """Yield ``(direction, node)`` for all empty boundary adjacent hexes."""
        for d in ALL_DIRECTIONS:
            nb = self.neighbors[d]
            if nb is not None and not nb.stack:
                yield d, nb

    def has_occupied_neighbor(self) -> bool:
        for nb in self.neighbors:
            if nb is not None and nb.stack:
                return True
        return False

    def __repr__(self) -> str:
        stack_str = ",".join(str(p) for p in self.stack) if self.stack else "empty"
        return f"HexNode({self.coord}, [{stack_str}])"


class HiveGraph:
    """Sparse coordinate-backed, 6-directional planar graph of the Hive."""

    __slots__ = (
        "nodes",
        "occupied_coords",
        "boundary_coords",
        "_articulation_dirty",
        "_articulation_points",
    )

    def __init__(self, *, _empty_init: bool = False) -> None:
        self.nodes: dict[Coord, HexNode] = {}
        self.occupied_coords: set[Coord] = set()
        self.boundary_coords: set[Coord] = set()
        self._articulation_dirty: bool = True
        self._articulation_points: set[Coord] = set()
        if not _empty_init:
            self._create_and_link_node(ORIGIN)
            self.boundary_coords.add(ORIGIN)

    def __len__(self) -> int:
        return len(self.nodes)

    def __contains__(self, coord: Coord) -> bool:
        return coord in self.nodes

    def get(self, coord: Coord) -> HexNode | None:
        return self.nodes.get(coord)

    def __getitem__(self, coord: Coord) -> HexNode:
        return self.nodes[coord]

    @property
    def is_empty(self) -> bool:
        return len(self.occupied_coords) == 0

    @property
    def num_occupied(self) -> int:
        return len(self.occupied_coords)

    @property
    def num_boundary(self) -> int:
        return len(self.boundary_coords)

    def _create_and_link_node(self, coord: Coord) -> HexNode:
        """Create a new HexNode at ``coord`` and wire bi-directional links to existing neighbors."""
        node = HexNode(coord)
        self.nodes[coord] = node
        q, r = coord
        for d in ALL_DIRECTIONS:
            dq, dr = d.delta
            nb = self.nodes.get((q + dq, r + dr))
            if nb is not None:
                node.neighbors[d] = nb
                nb.neighbors[d.opposite] = node
        return node

    def _remove_and_unlink_node(self, node: HexNode) -> None:
        """Unlink ``node`` from all neighbors and delete it from the graph."""
        for d in ALL_DIRECTIONS:
            nb = node.neighbors[d]
            if nb is not None:
                nb.neighbors[d.opposite] = None
                node.neighbors[d] = None
        del self.nodes[node.coord]
        self.boundary_coords.discard(node.coord)
        self.occupied_coords.discard(node.coord)

    def push_piece(self, coord: Coord, piece: Piece) -> HexNode:
        """Push ``piece`` onto the stack at ``coord`` and maintain the 1-ring boundary."""
        node = self.nodes.get(coord)
        if node is None:
            node = self._create_and_link_node(coord)

        was_empty = node.is_empty
        node.stack.append(piece)

        if was_empty:
            self._articulation_dirty = True
            self.boundary_coords.discard(coord)
            self.occupied_coords.add(coord)
            # Ensure all 6 neighbors exist in the active graph
            q, r = coord
            for d in ALL_DIRECTIONS:
                if node.neighbors[d] is None:
                    nb_coord = (q + d.delta[0], r + d.delta[1])
                    self._create_and_link_node(nb_coord)
                    self.boundary_coords.add(nb_coord)

        return node

    def pop_piece(self, coord: Coord) -> Piece:
        """Pop and return the top piece from ``coord`` and prune orphaned boundary nodes."""
        node = self.nodes.get(coord)
        if node is None or node.is_empty:
            raise ValueError(f"Cannot pop piece from empty or missing hex {coord}")

        piece = node.stack.pop()

        if node.is_empty:
            self._articulation_dirty = True
            self.occupied_coords.discard(coord)

            if not self.occupied_coords:
                # Board is completely empty again: reset to origin boundary node only.
                self.nodes.clear()
                self.boundary_coords.clear()
                self._create_and_link_node(ORIGIN)
                self.boundary_coords.add(ORIGIN)
                return piece

            # Check node and its 6 neighbors: prune any empty node with no occupied neighbors.
            candidates: list[HexNode] = [node]
            for nb in node.neighbors:
                if nb is not None and nb.is_empty:
                    candidates.append(nb)

            for cand in candidates:
                if cand.has_occupied_neighbor():
                    self.boundary_coords.add(cand.coord)
                else:
                    self._remove_and_unlink_node(cand)

        return piece

    def clone(self) -> HiveGraph:
        """Return an independent deep copy of this graph."""
        copy = HiveGraph(_empty_init=True)
        new_nodes: dict[Coord, HexNode] = {}

        for coord, old_node in self.nodes.items():
            new_node = HexNode(coord)
            new_node.stack = old_node.stack.copy()
            new_node.is_pinned = old_node.is_pinned
            new_nodes[coord] = new_node

        for coord, old_node in self.nodes.items():
            new_node = new_nodes[coord]
            for d in ALL_DIRECTIONS:
                old_nb = old_node.neighbors[d]
                if old_nb is not None:
                    new_node.neighbors[d] = new_nodes[old_nb.coord]

        copy.nodes = new_nodes
        copy.occupied_coords = self.occupied_coords.copy()
        copy.boundary_coords = self.boundary_coords.copy()
        copy._articulation_dirty = self._articulation_dirty
        copy._articulation_points = self._articulation_points.copy()
        return copy

    def verify_invariants(self) -> None:
        """Assert all structural invariants of the hybrid hex graph."""
        all_coords = set(self.nodes.keys())
        assert self.occupied_coords.isdisjoint(self.boundary_coords), (
            "occupied_coords and boundary_coords overlap"
        )
        assert (self.occupied_coords | self.boundary_coords) == all_coords, (
            "nodes keys do not match occupied_coords | boundary_coords"
        )

        if not self.occupied_coords:
            assert all_coords == {ORIGIN}, f"Empty graph must contain only ORIGIN, got {all_coords}"
            assert self.nodes[ORIGIN].is_empty
            return

        for coord, node in self.nodes.items():
            assert node.coord == coord
            if coord in self.occupied_coords:
                assert node.is_occupied
                for d in ALL_DIRECTIONS:
                    nb = node.neighbors[d]
                    assert nb is not None, f"Occupied node {coord} missing neighbor {d}"
                    assert nb.coord == d.step(coord)
                    assert nb.neighbors[d.opposite] is node
            else:
                assert node.is_empty
                assert node.has_occupied_neighbor(), (
                    f"Orphaned boundary node {coord} has no occupied neighbors"
                )
                for d in ALL_DIRECTIONS:
                    nb = node.neighbors[d]
                    expected_coord = d.step(coord)
                    if expected_coord in self.nodes:
                        assert nb is self.nodes[expected_coord], (
                            f"Missing link between {coord} and {expected_coord}"
                        )
                        assert nb.neighbors[d.opposite] is node
                    else:
                        assert nb is None
