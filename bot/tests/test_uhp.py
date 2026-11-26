"""Comprehensive tests for the bidirectional UHP codec in alphahive_bot.uhp."""

from __future__ import annotations

import ast
from pathlib import Path
import random

import pytest

from alphahive.core.state import GameState
from alphahive.core.types import (
    ALL_DIRECTIONS,
    ORIGIN,
    Action,
    ActionType,
    Color,
    Direction,
    GameConfig,
    PieceType,
)
from alphahive_bot.uhp import (
    UHPBoardTracker,
    UHPCodecError,
    format_piece_label,
    format_reference_token,
    parse_piece_label,
    parse_reference_token,
    replay_history,
)


# ---------------------------------------------------------------------------
# Import boundary check
# ---------------------------------------------------------------------------


def test_uhp_has_no_forbidden_imports() -> None:
    uhp_path = Path(__file__).resolve().parents[1] / "src" / "alphahive_bot" / "uhp.py"
    tree = ast.parse(uhp_path.read_text(encoding="utf-8"))
    forbidden_prefixes = ("alphahive.training", "alphahive.engine", "alphahive.web")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden_prefixes), (
                    f"Forbidden import: {alias.name}"
                )
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(forbidden_prefixes), (
                f"Forbidden import from: {node.module}"
            )


# ---------------------------------------------------------------------------
# Piece label parsing & formatting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("wQ", (Color.WHITE, PieceType.QUEEN, 1)),
        ("bQ", (Color.BLACK, PieceType.QUEEN, 1)),
        ("wS1", (Color.WHITE, PieceType.SPIDER, 1)),
        ("bS2", (Color.BLACK, PieceType.SPIDER, 2)),
        ("wB1", (Color.WHITE, PieceType.BEETLE, 1)),
        ("bB2", (Color.BLACK, PieceType.BEETLE, 2)),
        ("wG1", (Color.WHITE, PieceType.GRASSHOPPER, 1)),
        ("wG2", (Color.WHITE, PieceType.GRASSHOPPER, 2)),
        ("bG3", (Color.BLACK, PieceType.GRASSHOPPER, 3)),
        ("wA1", (Color.WHITE, PieceType.ANT, 1)),
        ("bA2", (Color.BLACK, PieceType.ANT, 2)),
        ("wA3", (Color.WHITE, PieceType.ANT, 3)),
        ("wM", (Color.WHITE, PieceType.MOSQUITO, 1)),
        ("bM", (Color.BLACK, PieceType.MOSQUITO, 1)),
        ("wL", (Color.WHITE, PieceType.LADYBUG, 1)),
        ("bL", (Color.BLACK, PieceType.LADYBUG, 1)),
        ("wP", (Color.WHITE, PieceType.PILLBUG, 1)),
        ("bP", (Color.BLACK, PieceType.PILLBUG, 1)),
    ],
)
def test_parse_and_format_all_piece_types(
    label: str,
    expected: tuple[Color, PieceType, int],
) -> None:
    parsed = parse_piece_label(label)
    assert parsed == expected
    assert format_piece_label(*parsed) == label


@pytest.mark.parametrize(
    "bad_label",
    [
        "",
        "w",
        "xQ",
        "WQ",
        "wq",
        "wQ1",
        "bM1",
        "wL2",
        "bP1",
        "wA",
        "bS",
        "wB0",
        "wB3",
        "bS3",
        "wA0",
        "wA4",
        "wG4",
        "wZ1",
        "wA12",
    ],
)
def test_parse_piece_label_invalid(bad_label: str) -> None:
    with pytest.raises(UHPCodecError):
        parse_piece_label(bad_label)


# ---------------------------------------------------------------------------
# Reference token parsing & formatting (all 6 directions + None)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("token", "expected_ref", "expected_dir"),
    [
        ("wQ-", "wQ", Direction.E),
        ("wQ/", "wQ", Direction.NE),
        ("\\wQ", "wQ", Direction.NW),
        ("-wQ", "wQ", Direction.W),
        ("/wQ", "wQ", Direction.SW),
        ("wQ\\", "wQ", Direction.SE),
        ("wQ", "wQ", None),
        ("bA2-", "bA2", Direction.E),
        ("\\bA2", "bA2", Direction.NW),
        ("wP\\", "wP", Direction.SE),
        ("bL", "bL", None),
    ],
)
def test_reference_token_round_trip(
    token: str,
    expected_ref: str,
    expected_dir: Direction | None,
) -> None:
    ref, direction = parse_reference_token(token)
    assert ref == expected_ref
    assert direction is expected_dir
    assert format_reference_token(ref, direction) == token


def test_all_six_directions_round_trip_and_opposites() -> None:
    for d in ALL_DIRECTIONS:
        tok = format_reference_token("wA1", d)
        ref, parsed_d = parse_reference_token(tok)
        assert ref == "wA1"
        assert parsed_d is d
        # Stepping from ORIGIN in d and back in d.opposite returns to ORIGIN
        assert d.opposite.step(d.step(ORIGIN)) == ORIGIN


@pytest.mark.parametrize("bad_token", ["", "   ", "-wQ-", "/wQ\\", "\\wQ/", "wZ1-", "-"])
def test_parse_reference_token_invalid(bad_token: str) -> None:
    with pytest.raises(UHPCodecError):
        parse_reference_token(bad_token)


# ---------------------------------------------------------------------------
# Placement progression (ply 0, ply 1, subsequent placements)
# ---------------------------------------------------------------------------


def test_ply0_ply1_and_subsequent_placements() -> None:
    tracker = UHPBoardTracker.from_game_config()

    # Ply 0: place at ORIGIN, no position token
    a0 = tracker.apply_uhp_move("wA1", "")
    assert a0 == Action.place(PieceType.ANT, ORIGIN)
    assert tracker.label_to_coord["wA1"] == ORIGIN
    assert tracker.coord_stacks[ORIGIN] == ["wA1"]
    assert tracker.state.ply == 1

    # Ply 1: Black places East of wA1
    a1 = tracker.apply_uhp_move("bQ", "wA1-")
    assert a1 == Action.place(PieceType.QUEEN, Direction.E.step(ORIGIN))
    assert tracker.label_to_coord["bQ"] == (1, 0)
    assert tracker.state.ply == 2

    # Ply 2: White places West of wA1 via combined string format
    a2 = tracker.apply_uhp_move("wQ -wA1")
    assert a2 == Action.place(PieceType.QUEEN, Direction.W.step(ORIGIN))
    assert tracker.label_to_coord["wQ"] == (-1, 0)
    assert tracker.state.ply == 3

    # Ply 3: Black places via format_action / apply_action
    b_target = Direction.SE.step((1, 0))
    uhp_str = tracker.apply_action(Action.place(PieceType.ANT, b_target))
    assert uhp_str.startswith("bA1 ")
    assert tracker.label_to_coord["bA1"] == b_target
    assert tracker.state.ply == 4
    tracker.state.validate_state()


def test_ply0_format_action_returns_bare_label() -> None:
    tracker = UHPBoardTracker.from_game_config()
    uhp = tracker.format_action(Action.place(PieceType.SPIDER, ORIGIN))
    assert uhp == "wS1"


# ---------------------------------------------------------------------------
# Out-of-order piece numbering
# ---------------------------------------------------------------------------


def test_out_of_order_piece_numbering_and_subsequent_moves() -> None:
    tracker = UHPBoardTracker.from_game_config()
    tracker.apply_history(
        [
            ["wQ", ""],
            ["bA2", "wQ-"],       # Black places bA2 before bA1!
            ["wA3", "-wQ"],       # White places wA3 before wA1/wA2!
            ["bQ", "bA2-"],       # Reference bA2 explicitly
            ["wB1", "-wA3"],      # Reference wA3 explicitly
        ]
    )

    assert tracker.label_to_coord["bA2"] == (1, 0)
    assert tracker.label_to_coord["wA3"] == (-1, 0)
    assert tracker.placed_numbers[(Color.BLACK, PieceType.ANT)] == {2}
    assert tracker.placed_numbers[(Color.WHITE, PieceType.ANT)] == {3}

    # Black moves bA2 (already on board) around to NE of bQ
    bQ_coord = tracker.label_to_coord["bQ"]
    move_act = tracker.apply_uhp_move("bA2", "bQ/")
    assert move_act == Action.move((1, 0), Direction.NE.step(bQ_coord))
    assert tracker.label_to_coord["bA2"] == Direction.NE.step(bQ_coord)

    # Next White Ant placement should pick lowest unused number: wA1
    wA_place_target = Direction.W.step(tracker.label_to_coord["wB1"])
    wA_uhp = tracker.apply_action(Action.place(PieceType.ANT, wA_place_target))
    assert wA_uhp.startswith("wA1 ")
    assert tracker.placed_numbers[(Color.WHITE, PieceType.ANT)] == {1, 3}

    # Next Black Ant placement should pick lowest unused number: bA1 (since bA2 is used)
    bA_place_target = Direction.E.step(bQ_coord)
    bA_uhp = tracker.apply_action(Action.place(PieceType.ANT, bA_place_target))
    assert bA_uhp.startswith("bA1 ")
    assert tracker.placed_numbers[(Color.BLACK, PieceType.ANT)] == {1, 2}

    # Next White Ant placement should pick wA2 (since 1 and 3 are used)
    wA2_target = Direction.NW.step(wA_place_target)
    wA2_uhp = tracker.apply_action(Action.place(PieceType.ANT, wA2_target))
    assert wA2_uhp.startswith("wA2 ")
    assert tracker.placed_numbers[(Color.WHITE, PieceType.ANT)] == {1, 2, 3}


# ---------------------------------------------------------------------------
# Beetle climbing onto stack, across stacks, and climbing down
# ---------------------------------------------------------------------------


def test_beetle_climbing_up_across_and_down_isolated_stack() -> None:
    """Test beetle climbing onto a stack, moving across to another stack,
    and climbing down onto an empty hex whose ONLY adjacent occupied hex
    is the stack it just climbed down from (must reference coord_stacks[src][-2]).
    """
    tracker = UHPBoardTracker.from_game_config()
    # Linear chain along W-E axis:
    # (-1, 0): wB1, (0, 0): wQ, (1, 0): bQ, (2, 0): bB1
    tracker.apply_history(
        [
            ["wQ", ""],
            ["bQ", "wQ-"],
            ["wB1", "-wQ"],
            ["bB1", "bQ-"],
        ]
    )

    # 1. White Beetle climbs UP onto wQ at (0, 0)
    up_uhp = tracker.apply_action(Action.move((-1, 0), (0, 0)))
    assert up_uhp == "wB1 wQ"
    assert tracker.coord_stacks[(0, 0)] == ["wQ", "wB1"]
    assert (-1, 0) not in tracker.coord_stacks

    # Black Beetle climbs UP onto bQ at (1, 0)
    b_up_uhp = tracker.apply_action(Action.move((2, 0), (1, 0)))
    assert b_up_uhp == "bB1 bQ"
    assert tracker.coord_stacks[(1, 0)] == ["bQ", "bB1"]

    # 2. White Beetle climbs ACROSS onto the stack at (1, 0) (height 2 -> 3)
    across_uhp = tracker.apply_action(Action.move((0, 0), (1, 0)))
    assert across_uhp == "wB1 bB1"
    assert tracker.coord_stacks[(1, 0)] == ["bQ", "bB1", "wB1"]

    # Black places bA1 East of bQ -> (2, 0), then let's instead test climbing DOWN
    # onto a hex whose ONLY occupied neighbor is the stack itself!
    # Right now occupied hexes are ONLY (0, 0) [wQ] and (1, 0) [bQ, bB1, wB1].
    # First Black passes or places somewhere on the West? Wait: Black can't place next to wQ.
    # Let's place bA1 at (2, 0) -> no, then (2, 0) would be occupied.
    # Wait: (1, 0) has neighbors (0, 0), (2, 0), (2, -1), (1, -1), (0, 1), (1, 1).
    # Of those, (2, 0) has ONLY (1, 0) as an occupied neighbor!
    # Wait: it's Black's turn. Let's have Black pass (via UHP) so it's White's turn,
    # OR let's set up a clean 2-hex board right after White climbs onto wQ!
    tracker2 = UHPBoardTracker.from_game_config()
    tracker2.apply_history(
        [
            ["wQ", ""],
            ["bQ", "wQ-"],
            ["wB1", "-wQ"],
            ["bB1", "bQ-"],
        ]
    )
    # White climbs onto wQ at (0, 0)
    assert tracker2.apply_action(Action.move((-1, 0), (0, 0))) == "wB1 wQ"
    # Black climbs onto bQ at (1, 0)
    assert tracker2.apply_action(Action.move((2, 0), (1, 0))) == "bB1 bQ"

    # Now ONLY (0, 0) [wQ, wB1] and (1, 0) [bQ, bB1] are occupied.
    # Target (-1, 0) is West of (0, 0). Its neighbors are:
    #   E: (0, 0) [the stack wB1 is climbing down from!]
    #   NE: (0, -1) empty, NW: (-1, -1) empty, W: (-2, 0) empty, SW: (-2, 1) empty, SE: (-1, 1) empty.
    # So (0, 0) is the ONLY occupied neighbor of (-1, 0)!
    down_uhp = tracker2.apply_action(Action.move((0, 0), (-1, 0)))
    assert down_uhp == "wB1 -wQ"
    assert tracker2.coord_stacks[(0, 0)] == ["wQ"]
    assert tracker2.coord_stacks[(-1, 0)] == ["wB1"]

    # Replay the whole sequence into a fresh tracker and compare states
    replayed = replay_history(
        [
            ["wQ", ""],
            ["bQ", "wQ-"],
            ["wB1", "-wQ"],
            ["bB1", "bQ-"],
            "wB1 wQ",
            "bB1 bQ",
            down_uhp,
        ]
    )
    assert replayed.state.zobrist_hash() == tracker2.state.zobrist_hash()
    assert replayed.coord_stacks == tracker2.coord_stacks


# ---------------------------------------------------------------------------
# Shutout / PASS handling
# ---------------------------------------------------------------------------


def test_pass_replay_and_format_error() -> None:
    tracker = UHPBoardTracker.from_game_config()
    tracker.apply_history(
        [
            ["wQ", ""],
            ["bQ", "wQ-"],
            ["pass", ""],
            "pass",
        ]
    )
    assert tracker.state.ply == 4
    assert tracker.state.consecutive_passes == 2

    with pytest.raises(UHPCodecError):
        tracker.format_action(Action.pass_turn())


# ---------------------------------------------------------------------------
# Pillbug throw of opponent piece
# ---------------------------------------------------------------------------


def test_pillbug_throw_of_opponent_piece() -> None:
    cfg = GameConfig.from_expansions("p")
    tracker = UHPBoardTracker.from_game_config(cfg)
    # Place wP at (0, 0), bQ at (1, 0), wQ at (-1, 0), bA1 at (2, 0)
    tracker.apply_history(
        [
            ["wP", ""],
            ["bQ", "wP-"],
            ["wQ", "-wP"],
            ["bA1", "bQ-"],
        ]
    )
    # White's Pillbug at (0, 0) throws opponent's bQ from (1, 0) to (0, -1) (NW of wP)
    # Note: bQ is not pinned? Wait: (1,0) connects (0,0) and (2,0), so throw bA1 isn't adjacent.
    # Move bQ in tracker with validate=False (or test legal throw of an unpinned opponent piece).
    # Let's make bQ unpinned: put bA1 at (1, -1) instead of (2, 0), or just test throw of bQ when
    # bA1 is at (0, 1) -> no, Black can't place touching White.
    # Let's verify format_action + apply_uhp_move on a legal Pillbug throw!
    tracker2 = UHPBoardTracker.from_game_config(cfg)
    tracker2.apply_history(
        [
            ["wP", ""],
            ["bQ", "wP-"],
            ["wQ", "-wP"],
            ["bS1", "bQ-"],
            ["wA1", "-wQ"],
            ["bS1", "wP\\"],  # bS1 slides to SE of wP: (0, 1), adjacent to wP and bQ
        ]
    )
    # Now bQ at (1, 0) is NOT pinned (bS1 at (0, 1) touches wP at (0, 0)),
    # and bQ was not moved last ply (bS1 was).
    throw_action = Action.move((1, 0), (0, -1))
    assert throw_action in tracker2.state.legal_actions()

    uhp_str = tracker2.apply_action(throw_action)
    assert uhp_str.startswith("bQ ")
    assert tracker2.label_to_coord["bQ"] == (0, -1)

    # Verify fresh replay matches
    replayed = replay_history(
        [
            ["wP", ""],
            ["bQ", "wP-"],
            ["wQ", "-wP"],
            ["bS1", "bQ-"],
            ["wA1", "-wQ"],
            ["bS1", "wP\\"],
            uhp_str,
        ],
        config=cfg,
    )
    assert replayed.state.zobrist_hash() == tracker2.state.zobrist_hash()
    assert replayed.state.queen_coords[Color.BLACK] == (0, -1)


# ---------------------------------------------------------------------------
# Randomized full-game round-trip fuzz tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("num_games", "config"),
    [
        (40, GameConfig(max_plies=80)),
        (15, GameConfig.from_expansions("mlp", max_plies=80)),
    ],
)
def test_random_full_game_round_trip_fuzz(num_games: int, config: GameConfig) -> None:
    rng = random.Random(20261124)

    for game_idx in range(num_games):
        live = UHPBoardTracker.from_game_config(config)
        history: list[list[str]] = []

        while not live.state.is_terminal:
            legal = live.state.legal_actions()
            assert legal, f"Game {game_idx}: non-terminal state has no legal actions"
            action = rng.choice(legal)

            if action.action_type is ActionType.PASS:
                with pytest.raises(UHPCodecError):
                    live.format_action(action)
                live.apply_uhp_move("pass", "")
                history.append(["pass", ""])
            else:
                uhp_str = live.apply_action(action)
                parts = uhp_str.split()
                if len(parts) == 1:
                    history.append([parts[0], ""])
                else:
                    assert len(parts) == 2
                    history.append([parts[0], parts[1]])

        # Replay recorded history into a completely fresh tracker
        replayed = replay_history(history, config=config)

        assert replayed.state.zobrist_hash() == live.state.zobrist_hash(), (
            f"Game {game_idx}: Zobrist hash mismatch after {len(history)} plies"
        )
        assert replayed.state.ply == live.state.ply
        assert replayed.state.graph.occupied_coords == live.state.graph.occupied_coords
        assert replayed.state.hands == live.state.hands
        assert replayed.coord_stacks == live.coord_stacks
        assert replayed.label_to_coord == live.label_to_coord
        replayed.state.validate_state()
