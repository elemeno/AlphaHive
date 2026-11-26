"""ASCII terminal visualizer for HiveGraph and GameState."""

from __future__ import annotations

from typing import Collection

from alphahive.core.graph import HiveGraph
from alphahive.core.state import GameState
from alphahive.core.types import Color, Coord


def render_graph(
    graph: HiveGraph,
    *,
    highlight_coords: Collection[Coord] = (),
    show_boundary: bool = True,
) -> str:
    """Render a ``HiveGraph`` as an offset pointy-top axial ASCII grid.

    - Occupied hexes display their top piece label (e.g. ``wQ`` or ``bB1^2`` for stacked hexes).
    - Highlighted empty hexes (e.g. legal placement targets) display ``[ * ]``.
    - Other empty 1-ring boundary hexes display ``  .  `` when ``show_boundary=True``.
    """
    highlight_set = set(highlight_coords)
    visible_coords = (
        set(graph.nodes.keys()) if show_boundary else set(graph.occupied_coords) | highlight_set
    )
    if not visible_coords:
        return "(empty)"

    min_r = min(r for _, r in visible_coords)
    max_r = max(r for _, r in visible_coords)

    # Convert axial (q, r) to visual column x = 2 * q + r so pointy-top rows stagger cleanly.
    min_x = min(2 * q + r for q, r in visible_coords)
    max_x = max(2 * q + r for q, r in visible_coords)

    cell_width = 6
    lines: list[str] = []

    for r in range(min_r, max_r + 1):
        row_cells: dict[int, str] = {}
        for q, rr in visible_coords:
            if rr != r:
                continue
            x = 2 * q + r
            node = graph.get((q, r))
            if node is not None and node.is_occupied:
                label = str(node.top_piece)
                if node.height > 1:
                    label = f"{label}^{node.height}"
                row_cells[x] = f"[{label:^4}]"
            elif (q, r) in highlight_set:
                row_cells[x] = "  *   "
            else:
                row_cells[x] = "  .   "

        # Render from min_x to max_x in steps of 1 (each step = half a hex width = 3 chars)
        buf = [" "] * ((max_x - min_x) * (cell_width // 2) + cell_width)
        for x, text in row_cells.items():
            start = (x - min_x) * (cell_width // 2)
            for i, ch in enumerate(text):
                if start + i < len(buf):
                    buf[start + i] = ch
        lines.append(f"r={r:>2} | " + "".join(buf).rstrip())

    return "\n".join(lines)


def render_state(state: GameState, *, show_legal_placements: bool = True) -> str:
    """Render full ``GameState`` including turn info, hands, and board."""
    player = state.current_player
    legal_coords = state.legal_placement_coords(player) if show_legal_placements else []

    def fmt_hand(color: Color) -> str:
        parts = [
            f"{pt.symbol}:{cnt}"
            for pt, cnt in state.hands[color].items()
            if cnt > 0
        ]
        return " ".join(parts) if parts else "(empty)"

    header = [
        f"Ply: {state.ply} | Turn: {player.name}"
        + (" [MUST PLACE QUEEN]" if state.must_place_queen(player) else ""),
        f"White hand: {fmt_hand(Color.WHITE)}",
        f"Black hand: {fmt_hand(Color.BLACK)}",
        "",
    ]
    board = render_graph(state.graph, highlight_coords=legal_coords)
    return "\n".join(header) + board
