"""Core game representation and rules for AlphaHive."""

from alphahive.core.graph import HexNode, HiveGraph
from alphahive.core.moves import generate_movement_actions, piece_movement_targets
from alphahive.core.render import render_graph, render_state
from alphahive.core.state import GameState
from alphahive.core.topology import (
    can_beetle_step,
    can_ground_slide,
    compute_articulation_points,
    is_hive_connected,
)
from alphahive.core.types import (
    Action,
    ActionType,
    Color,
    Coord,
    Direction,
    GameConfig,
    GameResult,
    Piece,
    PieceType,
)

__all__ = [
    "Action",
    "ActionType",
    "Color",
    "Coord",
    "Direction",
    "GameConfig",
    "GameResult",
    "GameState",
    "HexNode",
    "HiveGraph",
    "Piece",
    "PieceType",
    "can_beetle_step",
    "can_ground_slide",
    "compute_articulation_points",
    "generate_movement_actions",
    "is_hive_connected",
    "piece_movement_targets",
    "render_graph",
    "render_state",
]
