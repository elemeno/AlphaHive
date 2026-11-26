"""JSON serialization helpers for GameState and Action."""

from __future__ import annotations

from typing import Any

from alphahive.core.state import GameState
from alphahive.core.topology import compute_articulation_points
from alphahive.core.types import Action, ActionType, Color, PieceType
from alphahive.engine.agents import evaluate_heuristic


def action_to_dict(action: Action) -> dict[str, Any]:
    return {
        "action_type": action.action_type.value,
        "piece_type": action.piece_type.name if action.piece_type is not None else None,
        "piece_symbol": action.piece_type.symbol if action.piece_type is not None else None,
        "source": list(action.source) if action.source is not None else None,
        "target": list(action.target) if action.target is not None else None,
        "label": str(action),
    }


def action_from_dict(data: dict[str, Any]) -> Action:
    kind = ActionType(data["action_type"])
    if kind is ActionType.PLACE:
        pt = PieceType[data["piece_type"]]
        target = (int(data["target"][0]), int(data["target"][1]))
        return Action.place(pt, target)
    if kind is ActionType.MOVE:
        src = (int(data["source"][0]), int(data["source"][1]))
        dst = (int(data["target"][0]), int(data["target"][1]))
        return Action.move(src, dst)
    if kind is ActionType.PASS:
        return Action.pass_turn()
    raise ValueError(f"Unknown action type: {kind}")


def serialize_state(state: GameState) -> dict[str, Any]:
    """Serialize a ``GameState`` (including graph nodes, stacks, pinning, and legal actions)."""
    compute_articulation_points(state.graph)
    legal = state.legal_actions()

    nodes_payload: list[dict[str, Any]] = []
    for coord in sorted(state.graph.nodes.keys()):
        node = state.graph.nodes[coord]
        nodes_payload.append(
            {
                "coord": [coord[0], coord[1]],
                "is_occupied": node.is_occupied,
                "is_pinned": node.is_pinned and node.height == 1,
                "is_stunned": (
                    state.config.include_pillbug and state.last_moved_coord == coord
                ),
                "height": node.height,
                "stack": [
                    {
                        "color": p.color.name,
                        "piece_type": p.piece_type.name,
                        "symbol": p.piece_type.symbol,
                        "label": p.label,
                    }
                    for p in node.stack
                ],
                "neighbors": [
                    [nb.coord[0], nb.coord[1]] if nb is not None else None
                    for nb in node.neighbors
                ],
            }
        )

    hands_payload = {
        color.name: {
            pt.name: {
                "count": count,
                "symbol": pt.symbol,
            }
            for pt, count in state.hands[color].items()
        }
        for color in (Color.WHITE, Color.BLACK)
    }

    return {
        "ply": state.ply,
        "expansions": state.config.expansion_code,
        "current_player": state.current_player.name,
        "result": state.result().value,
        "is_terminal": state.is_terminal,
        "must_place_queen": state.must_place_queen(state.current_player),
        "queens_placed": {
            "WHITE": state.queens_placed[Color.WHITE],
            "BLACK": state.queens_placed[Color.BLACK],
        },
        "queen_coords": {
            "WHITE": list(state.queen_coords[Color.WHITE])
            if state.queen_coords[Color.WHITE] is not None
            else None,
            "BLACK": list(state.queen_coords[Color.BLACK])
            if state.queen_coords[Color.BLACK] is not None
            else None,
        },
        "zobrist_hash": f"{state.zobrist_hash():016x}",
        "heuristic_white": round(evaluate_heuristic(state, Color.WHITE), 4),
        "hands": hands_payload,
        "nodes": nodes_payload,
        "legal_actions": [action_to_dict(a) for a in legal],
    }
