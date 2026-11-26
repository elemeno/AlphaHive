"""Movement & special ability generation for Hive Base + MLP expansion pieces."""

from __future__ import annotations

from collections import deque

from alphahive.core.graph import HexNode, HiveGraph
from alphahive.core.topology import (
    can_beetle_step,
    can_ground_slide,
    can_step_3d,
    compute_articulation_points,
)
from alphahive.core.types import ALL_DIRECTIONS, Action, Color, Coord, PieceType


def _queen_targets(node: HexNode) -> list[Coord]:
    """Queen (and Pillbug's normal move) slides exactly 1 ground-level step."""
    origin = node.coord
    targets: list[Coord] = []
    for d in ALL_DIRECTIONS:
        dst = can_ground_slide(node, d, ignored_coord=origin)
        if dst is not None:
            targets.append(dst.coord)
    return targets


def _beetle_targets(node: HexNode) -> list[Coord]:
    """Beetle (and elevated Mosquito) moves 1 hex on ground, up, across stacks, or down."""
    targets: list[Coord] = []
    for d in ALL_DIRECTIONS:
        dst = can_beetle_step(node, d)
        if dst is not None:
            targets.append(dst.coord)
    return targets


def _grasshopper_targets(node: HexNode) -> list[Coord]:
    """Grasshopper jumps in a straight line over 1+ occupied hexes to the first empty hex."""
    targets: list[Coord] = []
    for d in ALL_DIRECTIONS:
        curr = node.neighbors[d]
        if curr is None or curr.is_empty:
            continue
        while curr is not None and curr.is_occupied:
            curr = curr.neighbors[d]
        if curr is not None:
            targets.append(curr.coord)
    return targets


def _spider_targets(node: HexNode) -> list[Coord]:
    """Spider slides exactly 3 ground-level steps without backtracking."""
    origin = node.coord
    targets: set[Coord] = set()

    for d1 in ALL_DIRECTIONS:
        n1 = can_ground_slide(node, d1, ignored_coord=origin)
        if n1 is None or n1.coord == origin:
            continue
        for d2 in ALL_DIRECTIONS:
            n2 = can_ground_slide(n1, d2, ignored_coord=origin)
            if n2 is None or n2.coord == origin or n2.coord == n1.coord:
                continue
            for d3 in ALL_DIRECTIONS:
                n3 = can_ground_slide(n2, d3, ignored_coord=origin)
                if (
                    n3 is None
                    or n3.coord == origin
                    or n3.coord == n1.coord
                    or n3.coord == n2.coord
                ):
                    continue
                targets.add(n3.coord)

    return sorted(targets)


def _ant_targets(node: HexNode) -> list[Coord]:
    """Soldier Ant slides any number of ground-level steps around the hive perimeter."""
    origin = node.coord
    visited: set[Coord] = {origin}
    queue: deque[HexNode] = deque([node])
    targets: list[Coord] = []

    while queue:
        curr = queue.popleft()
        for d in ALL_DIRECTIONS:
            nxt = can_ground_slide(curr, d, ignored_coord=origin)
            if nxt is not None and nxt.coord not in visited:
                visited.add(nxt.coord)
                targets.append(nxt.coord)
                queue.append(nxt)

    return sorted(targets)


def _ladybug_targets(node: HexNode) -> list[Coord]:
    """Ladybug moves exactly 3 steps: UP onto hive -> ACROSS on hive -> DOWN to empty ground."""
    origin = node.coord
    targets: set[Coord] = set()

    # Step 1: climb UP from ground (h_src=0) onto an adjacent occupied hex
    for d1 in ALL_DIRECTIONS:
        n1 = node.neighbors[d1]
        if n1 is None or n1.is_empty:
            continue
        if can_step_3d(node, d1, 0, n1.height, ignored_coord=origin) is None:
            continue

        # Step 2: move ACROSS from n1 onto another adjacent occupied hex (not origin)
        for d2 in ALL_DIRECTIONS:
            n2 = n1.neighbors[d2]
            if n2 is None or n2.is_empty or n2.coord == origin:
                continue
            if can_step_3d(n1, d2, n1.height, n2.height, ignored_coord=origin) is None:
                continue

            # Step 3: climb DOWN from n2 onto an adjacent EMPTY hex (not origin)
            for d3 in ALL_DIRECTIONS:
                n3 = n2.neighbors[d3]
                if n3 is None or n3.is_occupied or n3.coord == origin:
                    continue
                if can_step_3d(n2, d3, n2.height, 0, ignored_coord=origin) is None:
                    continue
                targets.add(n3.coord)

    return sorted(targets)


def _mosquito_targets(node: HexNode) -> list[Coord]:
    """Mosquito copies adjacent top pieces on the ground, or moves strictly as Beetle when elevated."""
    if node.height >= 2:
        return _beetle_targets(node)

    # Ground-level Mosquito respects One Hive Rule for its own movement
    if node.is_pinned:
        return []

    adjacent_types: set[PieceType] = set()
    for _, nb in node.occupied_neighbors():
        assert nb.top_piece is not None
        pt = nb.top_piece.piece_type
        if pt is not PieceType.MOSQUITO:
            adjacent_types.add(pt)

    if not adjacent_types:
        return []

    targets: set[Coord] = set()
    for pt in adjacent_types:
        if pt is PieceType.QUEEN or pt is PieceType.PILLBUG:
            targets.update(_queen_targets(node))
        elif pt is PieceType.BEETLE:
            targets.update(_beetle_targets(node))
        elif pt is PieceType.GRASSHOPPER:
            targets.update(_grasshopper_targets(node))
        elif pt is PieceType.SPIDER:
            targets.update(_spider_targets(node))
        elif pt is PieceType.ANT:
            targets.update(_ant_targets(node))
        elif pt is PieceType.LADYBUG:
            targets.update(_ladybug_targets(node))

    return sorted(targets)


def _pillbug_special_moves(
    pb_node: HexNode,
    *,
    last_moved_coord: Coord | None = None,
) -> list[Action]:
    """Generate Pillbug (or ground Mosquito copying Pillbug) special throw actions ``MOVE(src -> dst)``.

    Preconditions:
    - ``pb_node`` is uncovered at ground level (height 1) and not stunned.
    - Target ``src`` is adjacent, height 1, not pinned (One Hive Rule), not stunned,
      and can pass the 3D gate UP onto ``pb_node``.
    - Destination ``dst`` is an adjacent empty hex reachable via 3D gate DOWN from ``pb_node``.
    """
    if pb_node.height != 1:
        return []
    if last_moved_coord is not None and pb_node.coord == last_moved_coord:
        return []

    eligible_srcs: list[Coord] = []
    eligible_dsts: list[Coord] = []

    for d in ALL_DIRECTIONS:
        nb = pb_node.neighbors[d]
        if nb is None:
            continue
        if nb.is_occupied:
            if nb.height != 1 or nb.is_pinned:
                continue
            if last_moved_coord is not None and nb.coord == last_moved_coord:
                continue
            # 3D gate UP: lifting nb (h_src=0) onto pb_node (h_dst=1)
            if can_step_3d(nb, d.opposite, 0, pb_node.height) is not None:
                eligible_srcs.append(nb.coord)
        else:
            # 3D gate DOWN: dropping from pb_node (h_src=1) onto empty nb (h_dst=0)
            if can_step_3d(pb_node, d, pb_node.height, 0) is not None:
                eligible_dsts.append(nb.coord)

    if not eligible_srcs or not eligible_dsts:
        return []

    return [
        Action.move(src, dst)
        for src in eligible_srcs
        for dst in eligible_dsts
    ]


def piece_movement_targets(graph: HiveGraph, coord: Coord) -> list[Coord]:
    """Return all legal destination coords for the top piece's own movement at ``coord``.

    Assumes ``compute_articulation_points(graph)`` has already been run.
    Does not include Pillbug special-ability throws of *other* pieces (see ``generate_movement_actions``).
    """
    node = graph.nodes[coord]
    top = node.top_piece
    if top is None:
        return []

    # One Hive Rule: a single-tile hex that is a cut-vertex cannot move.
    # A stacked piece (height >= 2) leaves the piece(s) below in place, so it is never pinned.
    if node.height == 1 and node.is_pinned:
        return []

    pt = top.piece_type
    if pt is PieceType.QUEEN or pt is PieceType.PILLBUG:
        return _queen_targets(node)
    if pt is PieceType.BEETLE:
        return _beetle_targets(node)
    if pt is PieceType.GRASSHOPPER:
        return _grasshopper_targets(node)
    if pt is PieceType.ANT:
        return _ant_targets(node)
    if pt is PieceType.SPIDER:
        return _spider_targets(node)
    if pt is PieceType.LADYBUG:
        return _ladybug_targets(node)
    if pt is PieceType.MOSQUITO:
        return _mosquito_targets(node)

    raise NotImplementedError(f"Unsupported piece type: {pt.name}")


def generate_movement_actions(
    graph: HiveGraph,
    player: Color,
    *,
    last_moved_coord: Coord | None = None,
    pillbug_enabled: bool = False,
) -> list[Action]:
    """Generate all legal ``MOVE`` actions (including Pillbug/Mosquito throws) for ``player``."""
    compute_articulation_points(graph)
    actions: list[Action] = []
    seen: set[Action] = set()

    def _add(act: Action) -> None:
        if act not in seen:
            seen.add(act)
            actions.append(act)

    for coord in sorted(graph.occupied_coords):
        node = graph.nodes[coord]
        if node.top_color is not player:
            continue

        # Pillbug stun rule: piece moved/placed on immediately preceding ply cannot move or throw
        if pillbug_enabled and last_moved_coord is not None and coord == last_moved_coord:
            continue

        for target in piece_movement_targets(graph, coord):
            _add(Action.move(coord, target))

        if pillbug_enabled:
            assert node.top_piece is not None
            pt = node.top_piece.piece_type
            if pt is PieceType.PILLBUG:
                for act in _pillbug_special_moves(node, last_moved_coord=last_moved_coord):
                    _add(act)
            elif pt is PieceType.MOSQUITO and node.height == 1:
                touches_pillbug = any(
                    nb.top_piece is not None and nb.top_piece.piece_type is PieceType.PILLBUG
                    for _, nb in node.occupied_neighbors()
                )
                if touches_pillbug:
                    for act in _pillbug_special_moves(node, last_moved_coord=last_moved_coord):
                        _add(act)

    return actions
