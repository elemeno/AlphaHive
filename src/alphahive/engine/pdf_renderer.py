"""Zero-dependency pure-Python vector PDF renderer for AlphaHive tactical puzzles.

Produces publication-grade PDF 1.4 vector diagrams (one puzzle per page, with a
dedicated Answer Key at the end) using standard Type 1 fonts and exact hex geometry
matching the AlphaHive web visualizer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

from alphahive.core.types import Color, PieceType

if TYPE_CHECKING:
    from alphahive.engine.puzzles import TacticalPuzzle

# US Letter in PDF points (72 pt = 1 inch)
PAGE_W = 612.0
PAGE_H = 792.0
SQRT3 = math.sqrt(3.0)

# RGB tuples in [0.0, 1.0] matching src/alphahive/web/index.html PIECE_COLORS
PIECE_RGB: dict[PieceType, tuple[float, float, float]] = {
    PieceType.QUEEN: (0.851, 0.467, 0.024),        # #d97706 amber
    PieceType.ANT: (0.008, 0.518, 0.780),          # #0284c7 sky blue
    PieceType.GRASSHOPPER: (0.086, 0.639, 0.290),  # #16a34a green
    PieceType.SPIDER: (0.604, 0.204, 0.071),       # #9a3412 rust
    PieceType.BEETLE: (0.486, 0.227, 0.929),       # #7c3aed purple
    PieceType.MOSQUITO: (0.392, 0.455, 0.545),     # #64748b slate
    PieceType.LADYBUG: (0.863, 0.149, 0.149),      # #dc2626 red
    PieceType.PILLBUG: (0.051, 0.580, 0.533),      # #0d9488 teal
}

PIECE_FULL_NAMES: dict[PieceType, str] = {
    PieceType.QUEEN: "Queen",
    PieceType.ANT: "Ant",
    PieceType.GRASSHOPPER: "Hopper",
    PieceType.SPIDER: "Spider",
    PieceType.BEETLE: "Beetle",
    PieceType.MOSQUITO: "Mosquito",
    PieceType.LADYBUG: "Ladybug",
    PieceType.PILLBUG: "Pillbug",
}

DIFFICULTY_RGB: dict[int, tuple[float, float, float]] = {
    1: (0.086, 0.639, 0.290),  # Easy - green
    2: (0.008, 0.518, 0.780),  # Medium - blue
    3: (0.851, 0.467, 0.024),  # Hard - amber
    4: (0.863, 0.220, 0.149),  # Expert - vermilion
    5: (0.486, 0.227, 0.929),  # Master - purple
}

# Standard PDF Type 1 font aliases
FONT_REGULAR = "F1"      # Helvetica
FONT_BOLD = "F2"         # Helvetica-Bold
FONT_OBLIQUE = "F3"      # Helvetica-Oblique
FONT_MONO = "F4"         # Courier
FONT_MONO_BOLD = "F5"    # Courier-Bold


def _pdf_escape(text: str) -> str:
    """Escape a string for PDF literal string syntax ``(...)`` using Latin-1/ASCII."""
    safe = text.encode("latin-1", errors="replace").decode("latin-1")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _approx_text_width(text: str, font: str, size: float) -> float:
    """Estimate rendered text width in PDF points for Helvetica/Courier."""
    if font in (FONT_MONO, FONT_MONO_BOLD):
        return len(text) * size * 0.60
    width = 0.0
    bold_scale = 1.04 if font == FONT_BOLD else 1.0
    for ch in text:
        if ch in "ilI1.,:;|!'` ":
            width += 0.28
        elif ch in "fjrt()-[]/":
            width += 0.34
        elif ch in "mwMW@%":
            width += 0.84
        elif ch.isupper():
            width += 0.68
        elif ch.isdigit():
            width += 0.56
        else:
            width += 0.52
    return width * size * bold_scale


class _PageStream:
    """Minimal vector graphics & text builder for one PDF page."""

    def __init__(self) -> None:
        self.ops: list[str] = []

    def set_fill(self, r: float, g: float, b: float) -> None:
        self.ops.append(f"{r:.3f} {g:.3f} {b:.3f} rg")

    def set_stroke(self, r: float, g: float, b: float) -> None:
        self.ops.append(f"{r:.3f} {g:.3f} {b:.3f} RG")

    def set_line_width(self, w: float) -> None:
        self.ops.append(f"{w:.2f} w")

    def set_dash(self, pattern: Sequence[float] | None = None) -> None:
        if not pattern:
            self.ops.append("[] 0 d")
        else:
            joined = " ".join(f"{v:.2f}" for v in pattern)
            self.ops.append(f"[{joined}] 0 d")

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        stroke: tuple[float, float, float],
        width: float = 1.0,
        dash: Sequence[float] | None = None,
    ) -> None:
        self.ops.append("q")
        self.set_stroke(*stroke)
        self.set_line_width(width)
        if dash:
            self.set_dash(dash)
        self.ops.append(f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")
        self.ops.append("Q")

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: tuple[float, float, float] | None = None,
        stroke: tuple[float, float, float] | None = None,
        width: float = 1.0,
    ) -> None:
        self.ops.append("q")
        if fill is not None:
            self.set_fill(*fill)
        if stroke is not None:
            self.set_stroke(*stroke)
            self.set_line_width(width)
        op = "B" if (fill is not None and stroke is not None) else ("f" if fill is not None else "S")
        self.ops.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re {op}")
        self.ops.append("Q")

    def rounded_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        r: float,
        *,
        fill: tuple[float, float, float] | None = None,
        stroke: tuple[float, float, float] | None = None,
        width: float = 1.0,
    ) -> None:
        r = min(r, w * 0.5, h * 0.5)
        k = 0.55228475 * r  # cubic Bezier circle approximation
        self.ops.append("q")
        if fill is not None:
            self.set_fill(*fill)
        if stroke is not None:
            self.set_stroke(*stroke)
            self.set_line_width(width)
        cmds = [
            f"{x + r:.2f} {y:.2f} m",
            f"{x + w - r:.2f} {y:.2f} l",
            f"{x + w - r + k:.2f} {y:.2f} {x + w:.2f} {y + r - k:.2f} {x + w:.2f} {y + r:.2f} c",
            f"{x + w:.2f} {y + h - r:.2f} l",
            f"{x + w:.2f} {y + h - r + k:.2f} {x + w - r + k:.2f} {y + h:.2f} {x + w - r:.2f} {y + h:.2f} c",
            f"{x + r:.2f} {y + h:.2f} l",
            f"{x + r - k:.2f} {y + h:.2f} {x:.2f} {y + h - r + k:.2f} {x:.2f} {y + h - r:.2f} c",
            f"{x:.2f} {y + r:.2f} l",
            f"{x:.2f} {y + r - k:.2f} {x + r - k:.2f} {y:.2f} {x + r:.2f} {y:.2f} c",
            "h",
        ]
        op = "B" if (fill is not None and stroke is not None) else ("f" if fill is not None else "S")
        self.ops.append(" ".join(cmds) + f" {op}")
        self.ops.append("Q")

    def polygon(
        self,
        pts: Sequence[tuple[float, float]],
        *,
        fill: tuple[float, float, float] | None = None,
        stroke: tuple[float, float, float] | None = None,
        width: float = 1.0,
        dash: Sequence[float] | None = None,
    ) -> None:
        if len(pts) < 3:
            return
        self.ops.append("q")
        if fill is not None:
            self.set_fill(*fill)
        if stroke is not None:
            self.set_stroke(*stroke)
            self.set_line_width(width)
            if dash:
                self.set_dash(dash)
        cmds = [f"{pts[0][0]:.2f} {pts[0][1]:.2f} m"]
        for px, py in pts[1:]:
            cmds.append(f"{px:.2f} {py:.2f} l")
        cmds.append("h")
        op = "B" if (fill is not None and stroke is not None) else ("f" if fill is not None else "S")
        self.ops.append(" ".join(cmds) + f" {op}")
        self.ops.append("Q")

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        *,
        fill: tuple[float, float, float] | None = None,
        stroke: tuple[float, float, float] | None = None,
        width: float = 1.0,
    ) -> None:
        k = 0.55228475 * r
        self.ops.append("q")
        if fill is not None:
            self.set_fill(*fill)
        if stroke is not None:
            self.set_stroke(*stroke)
            self.set_line_width(width)
        cmds = [
            f"{cx + r:.2f} {cy:.2f} m",
            f"{cx + r:.2f} {cy + k:.2f} {cx + k:.2f} {cy + r:.2f} {cx:.2f} {cy + r:.2f} c",
            f"{cx - k:.2f} {cy + r:.2f} {cx - r:.2f} {cy + k:.2f} {cx - r:.2f} {cy:.2f} c",
            f"{cx - r:.2f} {cy - k:.2f} {cx - k:.2f} {cy - r:.2f} {cx:.2f} {cy - r:.2f} c",
            f"{cx + k:.2f} {cy - r:.2f} {cx + r:.2f} {cy - k:.2f} {cx + r:.2f} {cy:.2f} c",
            "h",
        ]
        op = "B" if (fill is not None and stroke is not None) else ("f" if fill is not None else "S")
        self.ops.append(" ".join(cmds) + f" {op}")
        self.ops.append("Q")

    def star(
        self,
        cx: float,
        cy: float,
        outer_r: float,
        *,
        fill: tuple[float, float, float] | None = None,
        stroke: tuple[float, float, float] | None = None,
        width: float = 0.7,
    ) -> None:
        """Draw a crisp 5-point vector star."""
        inner_r = outer_r * 0.42
        pts: list[tuple[float, float]] = []
        for i in range(10):
            angle = math.radians(90.0 + i * 36.0)
            rad = outer_r if i % 2 == 0 else inner_r
            pts.append((cx + rad * math.cos(angle), cy + rad * math.sin(angle)))
        self.polygon(pts, fill=fill, stroke=stroke, width=width)

    def text(
        self,
        x: float,
        y: float,
        content: str,
        *,
        font: str = FONT_REGULAR,
        size: float = 10.0,
        color: tuple[float, float, float] = (0.10, 0.12, 0.16),
        align: str = "left",
    ) -> None:
        w = _approx_text_width(content, font, size)
        if align == "center":
            x -= w * 0.5
        elif align == "right":
            x -= w
        escaped = _pdf_escape(content)
        self.ops.append(
            f"q {color[0]:.3f} {color[1]:.3f} {color[2]:.3f} rg "
            f"BT /{font} {size:.2f} Tf {x:.2f} {y:.2f} Td ({escaped}) Tj ET Q"
        )

    def encode(self) -> bytes:
        return ("\n".join(self.ops) + "\n").encode("latin-1")


class _PDFDocument:
    """Minimal PDF 1.4 writer supporting multiple vector pages and Type 1 fonts."""

    def __init__(self, width: float = PAGE_W, height: float = PAGE_H) -> None:
        self.width = width
        self.height = height
        self.pages: list[_PageStream] = []

    def add_page(self) -> _PageStream:
        page = _PageStream()
        self.pages.append(page)
        return page

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        objects: list[bytes] = []

        def add_obj(body: bytes) -> int:
            objects.append(body)
            return len(objects)

        # 1: Catalog (placeholder), 2: Pages (placeholder)
        catalog_id = add_obj(b"")
        pages_id = add_obj(b"")

        # 3..7: Standard Type 1 fonts
        font_names = [
            (FONT_REGULAR, "Helvetica"),
            (FONT_BOLD, "Helvetica-Bold"),
            (FONT_OBLIQUE, "Helvetica-Oblique"),
            (FONT_MONO, "Courier"),
            (FONT_MONO_BOLD, "Courier-Bold"),
        ]
        font_refs: list[str] = []
        for alias, base in font_names:
            fid = add_obj(
                f"<< /Type /Font /Subtype /Type1 /BaseFont /{base} /Encoding /WinAnsiEncoding >>".encode("ascii")
            )
            font_refs.append(f"/{alias} {fid} 0 R")
        font_dict = "<< " + " ".join(font_refs) + " >>"

        page_ids: list[int] = []
        for page in self.pages:
            stream_bytes = page.encode()
            content_id = add_obj(
                f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
                + stream_bytes
                + b"endstream"
            )
            pid = add_obj(
                (
                    f"<< /Type /Page /Parent {pages_id} 0 R "
                    f"/MediaBox [0 0 {self.width:.2f} {self.height:.2f}] "
                    f"/Resources << /Font {font_dict} >> "
                    f"/Contents {content_id} 0 R >>"
                ).encode("ascii")
            )
            page_ids.append(pid)

        kids = " ".join(f"{pid} 0 R" for pid in page_ids)
        objects[pages_id - 1] = (
            f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
        )
        objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")

        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets: list[int] = [0]
        for idx, body in enumerate(objects, start=1):
            offsets.append(len(out))
            out.extend(f"{idx} 0 obj\n".encode("ascii"))
            out.extend(body)
            out.extend(b"\nendobj\n")

        xref_offset = len(out)
        out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
        out.extend(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("ascii"))

        out.extend(
            (
                f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
                f"startxref\n{xref_offset}\n%%EOF\n"
            ).encode("ascii")
        )
        path.write_bytes(out)


def _hex_vertices(cx: float, cy: float, radius: float) -> list[tuple[float, float]]:
    """Return the 6 vertices of a pointy-top hexagon centered at ``(cx, cy)``."""
    return [
        (
            cx + radius * math.cos(math.radians(60.0 * i - 30.0)),
            cy + radius * math.sin(math.radians(60.0 * i - 30.0)),
        )
        for i in range(6)
    ]


def _axial_to_unit(q: int, r: int) -> tuple[float, float]:
    """Convert axial hex coordinates to unit-radius coordinates (PDF Y-up)."""
    x = SQRT3 * (q + r * 0.5)
    y = -1.5 * r
    return (x, y)


def _draw_star_row(
    page: _PageStream,
    x_start: float,
    cy: float,
    stars: int,
    color: tuple[float, float, float],
    *,
    radius: float = 5.5,
    gap: float = 13.0,
) -> None:
    for i in range(5):
        cx = x_start + i * gap
        if i < stars:
            page.star(cx, cy, radius, fill=color, stroke=color, width=0.5)
        else:
            page.star(cx, cy, radius, fill=(0.94, 0.95, 0.97), stroke=(0.74, 0.77, 0.82), width=0.6)


def _queen_surround_count(state, color: Color) -> str:
    qc = state.queen_coords[color]
    if qc is None:
        return "in hand"
    node = state.graph.nodes[qc]
    cnt = sum(1 for nb in node.neighbors if nb is not None and nb.is_occupied)
    return f"{cnt}/6"


def _draw_board(
    page: _PageStream,
    puzzle: TacticalPuzzle,
    box_x: float,
    box_y: float,
    box_w: float,
    box_h: float,
) -> None:
    """Render the full Hive board (occupied hexes + dashed 1-ring boundary) in vector PDF."""
    state = puzzle.state
    graph = state.graph

    # Board panel background
    page.rounded_rect(
        box_x,
        box_y,
        box_w,
        box_h,
        10.0,
        fill=(0.980, 0.984, 0.990),
        stroke=(0.85, 0.88, 0.92),
        width=0.9,
    )

    all_nodes = list(graph.nodes.values())
    if not all_nodes:
        return

    unit_coords = {n.coord: _axial_to_unit(n.coord[0], n.coord[1]) for n in all_nodes}
    xs = [u[0] for u in unit_coords.values()]
    ys = [u[1] for u in unit_coords.values()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    # Span in unit-radius space including hex radii + breathing margin
    span_x = (max_x - min_x) + 2.4
    span_y = (max_y - min_y) + 2.6

    pad = 20.0
    usable_w = box_w - 2 * pad
    usable_h = box_h - 2 * pad
    hex_r = min(usable_w / max(span_x, 1.0), usable_h / max(span_y, 1.0))
    hex_r = max(14.0, min(hex_r, 38.0))

    mid_ux = 0.5 * (min_x + max_x)
    mid_uy = 0.5 * (min_y + max_y)
    center_x = box_x + box_w * 0.5
    center_y = box_y + box_h * 0.5

    def to_pdf(coord: tuple[int, int]) -> tuple[float, float]:
        ux, uy = unit_coords[coord]
        return (center_x + (ux - mid_ux) * hex_r, center_y + (uy - mid_uy) * hex_r)

    # 1. Draw empty 1-ring boundary hexes first (dashed outlines + subtle coordinates)
    boundary_nodes = [n for n in all_nodes if not n.is_occupied]
    for node in boundary_nodes:
        cx, cy = to_pdf(node.coord)
        pts = _hex_vertices(cx, cy, hex_r * 0.95)
        page.polygon(
            pts,
            fill=(0.955, 0.962, 0.972),
            stroke=(0.78, 0.81, 0.86),
            width=0.55,
            dash=(2.5, 2.5),
        )
        coord_size = max(5.2, min(7.0, hex_r * 0.22))
        page.text(
            cx,
            cy - coord_size * 0.35,
            f"({node.coord[0]},{node.coord[1]})",
            font=FONT_REGULAR,
            size=coord_size,
            color=(0.56, 0.60, 0.66),
            align="center",
        )

    # 2. Draw occupied hexes (sorted top-to-bottom visually so stacked offsets overlap cleanly)
    occupied_nodes = [n for n in all_nodes if n.is_occupied]
    occupied_nodes.sort(key=lambda n: (-to_pdf(n.coord)[1], to_pdf(n.coord)[0]))

    for node in occupied_nodes:
        cx, cy = to_pdf(node.coord)
        stack = node.stack
        height = len(stack)

        # Draw lower layers slightly offset downward for stacked pieces (Beetles)
        if height > 1:
            for layer_idx in range(height - 1):
                p_low = stack[layer_idx]
                offset = (height - 1 - layer_idx) * max(2.2, hex_r * 0.09)
                low_fill = (0.94, 0.90, 0.80) if p_low.color is Color.WHITE else (0.20, 0.24, 0.31)
                low_stroke = (0.55, 0.50, 0.42) if p_low.color is Color.WHITE else (0.08, 0.10, 0.14)
                page.polygon(
                    _hex_vertices(cx, cy - offset, hex_r * 0.94),
                    fill=low_fill,
                    stroke=low_stroke,
                    width=0.9,
                )

        top_piece = stack[-1]
        is_white = top_piece.color is Color.WHITE
        tile_fill = (0.965, 0.945, 0.890) if is_white else (0.145, 0.173, 0.224)
        tile_stroke = (0.26, 0.29, 0.35) if is_white else (0.45, 0.50, 0.59)
        coord_color = (0.42, 0.40, 0.36) if is_white else (0.68, 0.72, 0.78)

        page.polygon(
            _hex_vertices(cx, cy, hex_r * 0.95),
            fill=tile_fill,
            stroke=tile_stroke,
            width=1.35,
        )

        # Piece badge circle in center (shifted slightly up to make room for coord)
        badge_r = hex_r * 0.41
        badge_cy = cy + hex_r * 0.08
        piece_rgb = PIECE_RGB.get(top_piece.piece_type, (0.4, 0.4, 0.4))
        page.circle(
            cx,
            badge_cy,
            badge_r,
            fill=piece_rgb,
            stroke=(1.0, 1.0, 1.0) if not is_white else (0.98, 0.97, 0.94),
            width=0.8,
        )

        # Piece letter inside badge
        sym_size = max(7.5, hex_r * 0.48)
        page.text(
            cx,
            badge_cy - sym_size * 0.34,
            top_piece.piece_type.symbol,
            font=FONT_BOLD,
            size=sym_size,
            color=(1.0, 1.0, 1.0),
            align="center",
        )

        # Axial coordinate near bottom of hex
        c_size = max(5.2, min(7.2, hex_r * 0.22))
        page.text(
            cx,
            cy - hex_r * 0.62,
            f"({node.coord[0]},{node.coord[1]})",
            font=FONT_REGULAR,
            size=c_size,
            color=coord_color,
            align="center",
        )

        # If stacked (height > 1), draw a crisp pill at the top showing bottom->top stack
        if height > 1:
            stack_str = "/".join(f"{p.color.short_name}{p.piece_type.symbol}" for p in stack)
            pill_font = max(5.2, min(6.8, hex_r * 0.20))
            pill_w = _approx_text_width(stack_str, FONT_BOLD, pill_font) + 6.0
            pill_h = pill_font + 3.5
            pill_x = cx - pill_w * 0.5
            pill_y = cy + hex_r * 0.56
            page.rounded_rect(
                pill_x,
                pill_y,
                pill_w,
                pill_h,
                3.0,
                fill=(0.12, 0.14, 0.19),
                stroke=(0.95, 0.96, 0.98),
                width=0.6,
            )
            page.text(
                cx,
                pill_y + 2.0,
                stack_str,
                font=FONT_BOLD,
                size=pill_font,
                color=(1.0, 1.0, 1.0),
                align="center",
            )


def _draw_hands_panel(
    page: _PageStream,
    puzzle: TacticalPuzzle,
    x: float,
    y: float,
    w: float,
    h: float,
) -> None:
    """Render White & Black remaining pieces in hand below the board."""
    state = puzzle.state
    page.rounded_rect(
        x,
        y,
        w,
        h,
        8.0,
        fill=(0.985, 0.987, 0.992),
        stroke=(0.85, 0.88, 0.92),
        width=0.8,
    )

    mid_x = x + w * 0.5
    page.line(mid_x, y + 10.0, mid_x, y + h - 10.0, stroke=(0.86, 0.88, 0.92), width=0.7)

    base_pieces = (
        PieceType.QUEEN,
        PieceType.ANT,
        PieceType.GRASSHOPPER,
        PieceType.BEETLE,
        PieceType.SPIDER,
    )

    for col_idx, color in enumerate((Color.WHITE, Color.BLACK)):
        col_x = x + 14.0 + col_idx * (w * 0.5)
        is_turn = state.current_player is color
        label = f"{'WHITE' if color is Color.WHITE else 'BLACK'} IN HAND"
        if is_turn:
            label += "  (TO MOVE)"
        page.text(
            col_x,
            y + h - 18.0,
            label,
            font=FONT_BOLD,
            size=8.5,
            color=(0.12, 0.15, 0.22) if is_turn else (0.42, 0.46, 0.54),
        )

        # Piece chips in a horizontal row
        chip_y = y + 18.0
        step_x = (w * 0.5 - 28.0) / len(base_pieces)
        for i, pt in enumerate(base_pieces):
            cnt = state.hands[color].get(pt, 0)
            cx = col_x + i * step_x + 12.0
            rgb = PIECE_RGB[pt]
            if cnt == 0:
                rgb = (0.82, 0.84, 0.87)
            page.circle(cx, chip_y + 8.0, 9.0, fill=rgb)
            page.text(
                cx,
                chip_y + 4.8,
                pt.symbol,
                font=FONT_BOLD,
                size=8.5,
                color=(1.0, 1.0, 1.0),
                align="center",
            )
            page.text(
                cx + 12.5,
                chip_y + 4.8,
                f"x{cnt}",
                font=FONT_BOLD if cnt > 0 else FONT_REGULAR,
                size=8.5,
                color=(0.15, 0.18, 0.24) if cnt > 0 else (0.62, 0.65, 0.70),
            )


def _render_puzzle_page(
    doc: _PDFDocument,
    puzzle: TacticalPuzzle,
    total_puzzles: int,
    answer_start_page: int,
) -> None:
    page = doc.add_page()
    margin = 40.0
    content_w = PAGE_W - 2 * margin
    state = puzzle.state
    is_white = state.current_player is Color.WHITE
    diff_rgb = DIFFICULTY_RGB.get(puzzle.difficulty_stars, (0.3, 0.3, 0.3))

    # --- Top Header Card ---
    header_h = 74.0
    header_y = PAGE_H - margin - header_h
    page.rounded_rect(
        margin,
        header_y,
        content_w,
        header_h,
        10.0,
        fill=(0.965, 0.972, 0.984),
        stroke=(0.84, 0.87, 0.92),
        width=0.9,
    )

    # Left: Puzzle number + Turn pill
    page.text(
        margin + 16.0,
        header_y + header_h - 27.0,
        f"PUZZLE #{puzzle.index:02d}",
        font=FONT_BOLD,
        size=18.0,
        color=(0.10, 0.13, 0.20),
    )

    pill_text = "WHITE TO MOVE" if is_white else "BLACK TO MOVE"
    pill_w = 104.0
    pill_h = 20.0
    pill_x = margin + 132.0
    pill_y = header_y + header_h - 30.0
    page.rounded_rect(
        pill_x,
        pill_y,
        pill_w,
        pill_h,
        10.0,
        fill=(0.97, 0.95, 0.89) if is_white else (0.14, 0.17, 0.23),
        stroke=(0.35, 0.38, 0.45),
        width=0.9,
    )
    page.text(
        pill_x + pill_w * 0.5,
        pill_y + 6.5,
        pill_text,
        font=FONT_BOLD,
        size=8.8,
        color=(0.12, 0.14, 0.18) if is_white else (0.98, 0.98, 0.99),
        align="center",
    )

    # Sub-header line: Ply, Queen status, legal moves
    w_q = _queen_surround_count(state, Color.WHITE)
    b_q = _queen_surround_count(state, Color.BLACK)
    meta = (
        f"Ply {state.ply}   |   White Queen: {w_q}   |   "
        f"Black Queen: {b_q}   |   Legal moves: {puzzle.num_legal_actions}"
    )
    if state.must_place_queen(state.current_player):
        meta += "   |   MUST PLACE QUEEN"
    page.text(
        margin + 16.0,
        header_y + 15.0,
        meta,
        font=FONT_REGULAR,
        size=9.0,
        color=(0.38, 0.42, 0.50),
    )

    # Right: Difficulty Stars + Label
    stars_x = PAGE_W - margin - 82.0
    _draw_star_row(page, stars_x, header_y + header_h - 21.0, puzzle.difficulty_stars, diff_rgb)
    page.text(
        PAGE_W - margin - 16.0,
        header_y + 15.0,
        f"{puzzle.difficulty_label}  ({puzzle.difficulty_score}/100)",
        font=FONT_BOLD,
        size=9.5,
        color=diff_rgb,
        align="right",
    )

    # --- Prompt Line ---
    prompt_y = header_y - 22.0
    side_word = "White" if is_white else "Black"
    if puzzle.puzzle_mode == "turning-point":
        if puzzle.stakes_tag == "Winning Strike":
            prompt_str = f"Turning Point: {side_word} to move and seize the win! (One move decisively beats every alternative.)"
        elif puzzle.stakes_tag == "Only Defense":
            prompt_str = f"Turning Point: {side_word} to move and save the game! (Every other move loses on the spot.)"
        else:
            prompt_str = f"Turning Point: Find the one game-changing move for {side_word}! (Every alternative drops sharply.)"
    else:
        prompt_str = f"Find the strongest move for {side_word}. (Intuition vs. calculation tactic - avoid the tempting trap!)"
    page.text(
        margin + 4.0,
        prompt_y,
        prompt_str,
        font=FONT_OBLIQUE,
        size=9.5,
        color=(0.30, 0.34, 0.42),
    )

    # --- Board Area ---
    hands_h = 62.0
    hands_y = margin + 32.0
    board_y = hands_y + hands_h + 12.0
    board_h = prompt_y - 10.0 - board_y
    _draw_board(page, puzzle, margin, board_y, content_w, board_h)

    # --- Hands Panel ---
    _draw_hands_panel(page, puzzle, margin, hands_y, content_w, hands_h)

    # --- Footer ---
    footer_y = margin + 10.0
    page.text(
        margin + 2.0,
        footer_y,
        "Pieces: Q=Queen  A=Ant  G=Grasshopper  B=Beetle  S=Spider   |   Stacks shown bottom/top",
        font=FONT_REGULAR,
        size=7.6,
        color=(0.48, 0.52, 0.58),
    )
    page.text(
        PAGE_W - margin - 2.0,
        footer_y,
        f"Page {puzzle.index} of {total_puzzles}  |  Answer Key on p. {answer_start_page}",
        font=FONT_REGULAR,
        size=7.6,
        color=(0.48, 0.52, 0.58),
        align="right",
    )


def _render_answer_key_pages(
    doc: _PDFDocument,
    puzzles: Sequence[TacticalPuzzle],
    checkpoint_label: str,
) -> None:
    """Render concise, high-signal Answer Key pages at the end of the PDF."""
    margin = 36.0
    content_w = PAGE_W - 2 * margin
    per_page = 20

    total_key_pages = max(1, math.ceil(len(puzzles) / per_page))
    for page_idx in range(total_key_pages):
        chunk = puzzles[page_idx * per_page : (page_idx + 1) * per_page]
        page = doc.add_page()

        # Header
        is_tp = bool(puzzles) and puzzles[0].puzzle_mode == "turning-point"
        top_y = PAGE_H - margin
        page.text(
            margin,
            top_y - 18.0,
            "ANSWER KEY - ALPHAHIVE TURNING POINT TACTICS"
            if is_tp
            else "ANSWER KEY - ALPHAHIVE NON-INTUITIVE TACTICS",
            font=FONT_BOLD,
            size=14.0,
            color=(0.10, 0.13, 0.20),
        )
        sub = f"Model: {checkpoint_label}   |   Sorted Easy -> Master   |   Q = MCTS value in [-1, +1] for side to move"
        page.text(
            margin,
            top_y - 33.0,
            sub,
            font=FONT_REGULAR,
            size=8.2,
            color=(0.42, 0.46, 0.54),
        )
        page.line(margin, top_y - 40.0, PAGE_W - margin, top_y - 40.0, stroke=(0.78, 0.82, 0.88), width=0.9)

        # Rows
        row_top = top_y - 48.0
        avail_h = row_top - (margin + 22.0)
        row_h = min(33.0, avail_h / max(1, len(chunk)))

        for i, p in enumerate(chunk):
            ry = row_top - (i + 1) * row_h
            if i % 2 == 0:
                page.rect(margin, ry + 1.5, content_w, row_h - 2.0, fill=(0.970, 0.975, 0.985))

            diff_rgb = DIFFICULTY_RGB.get(p.difficulty_stars, (0.3, 0.3, 0.3))
            side = "White" if p.state.current_player is Color.WHITE else "Black"

            # Line 1: # | Stars | Side & Best Move | MCTS Q & gap/prior
            line1_y = ry + row_h - 12.0
            page.text(
                margin + 5.0,
                line1_y,
                f"#{p.index:02d}",
                font=FONT_BOLD,
                size=9.0,
                color=(0.10, 0.13, 0.20),
            )
            _draw_star_row(
                page,
                margin + 30.0,
                line1_y + 3.0,
                p.difficulty_stars,
                diff_rgb,
                radius=3.5,
                gap=8.0,
            )
            page.text(
                margin + 74.0,
                line1_y,
                f"{side}: {p.best_action_desc}",
                font=FONT_BOLD,
                size=8.8,
                color=(0.06, 0.25, 0.14),
            )
            if p.puzzle_mode == "turning-point":
                stats = (
                    f"Q={p.best_q:+.2f} vs 2nd {p.second_best_q:+.2f} "
                    f"(gap {p.q_gap:+.2f})  |  {p.stakes_tag}"
                )
            else:
                stats = (
                    f"Q={p.best_q:+.2f}  (2nd: {p.second_best_q:+.2f})  |  "
                    f"Prior: {p.best_raw_prior * 100:.1f}% (#{p.best_prior_rank}/{p.num_legal_actions})"
                )
            page.text(
                PAGE_W - margin - 5.0,
                line1_y,
                stats,
                font=FONT_MONO,
                size=7.4,
                color=(0.24, 0.28, 0.36),
                align="right",
            )

            # Line 2: 2nd-best / Trap + Follow-up PV continuation
            line2_y = ry + 5.5
            follow_up = "  ->  ".join(p.pv[1:3]) if len(p.pv) > 1 else "(terminal)"
            if p.puzzle_mode == "turning-point":
                detail_text = (
                    f"2nd best: {p.second_best_action_desc} (Q={p.second_best_q:+.2f})   |   "
                    f"Follow-up: {follow_up}"
                )
            else:
                detail_text = (
                    f"Trap: {p.trap_action_desc} "
                    f"(prior {p.trap_raw_prior * 100:.0f}%, Q={p.trap_q:+.2f})   |   "
                    f"Follow-up: {follow_up}"
                )
            if len(detail_text) > 112:
                detail_text = detail_text[:109] + "..."
            page.text(
                margin + 74.0,
                line2_y,
                detail_text,
                font=FONT_REGULAR,
                size=7.5,
                color=(0.42, 0.45, 0.52),
            )

        # Footer
        page.text(
            margin,
            margin + 6.0,
            "AlphaHive Turning-Point (Only-Move) Tactics Workbook"
            if is_tp
            else "AlphaHive Policy-vs-Search Disagreement Tactics Workbook",
            font=FONT_REGULAR,
            size=7.6,
            color=(0.48, 0.52, 0.58),
        )
        page.text(
            PAGE_W - margin,
            margin + 6.0,
            f"Answer Key ({page_idx + 1}/{total_key_pages})",
            font=FONT_REGULAR,
            size=7.6,
            color=(0.48, 0.52, 0.58),
            align="right",
        )


def render_puzzles_pdf(
    puzzles: Sequence[TacticalPuzzle],
    output_path: str | Path,
    *,
    checkpoint_label: str = "AlphaHive",
) -> Path:
    """Render ``puzzles`` into a vector PDF with one puzzle per page and an Answer Key at the end."""
    out = Path(output_path)
    doc = _PDFDocument(PAGE_W, PAGE_H)
    answer_start_page = len(puzzles) + 1

    for puzzle in puzzles:
        _render_puzzle_page(doc, puzzle, total_puzzles=len(puzzles), answer_start_page=answer_start_page)

    _render_answer_key_pages(doc, puzzles, checkpoint_label=checkpoint_label)
    doc.write(out)
    return out
