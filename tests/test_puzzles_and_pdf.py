"""Tests for Policy-vs-Search tactical puzzle mining and vector PDF rendering."""

from __future__ import annotations

from pathlib import Path

from alphahive.core.state import GameState
from alphahive.core.types import Action, Color, PieceType
from alphahive.engine.pdf_renderer import render_puzzles_pdf
from alphahive.engine.puzzles import (
    TacticalPuzzle,
    compute_difficulty,
    describe_action,
    generate_puzzles,
)
from alphahive.nn.model import GNNConfig, HiveGNN


def test_compute_difficulty_ranges_and_monotonicity() -> None:
    easy_score, easy_stars, easy_label = compute_difficulty(
        best_raw_prior=0.35,
        kl_div=0.25,
        num_legal_actions=8,
        best_q=0.95,
        raw_value=0.80,
        immediate_win=True,
    )
    hard_score, hard_stars, hard_label = compute_difficulty(
        best_raw_prior=0.015,
        kl_div=1.9,
        num_legal_actions=36,
        best_q=0.65,
        raw_value=-0.25,
        immediate_win=False,
    )
    assert 1 <= easy_score < hard_score <= 100
    assert 1 <= easy_stars < hard_stars <= 5
    assert easy_label in {"Easy", "Medium"}
    assert hard_label in {"Expert", "Master"}


def test_describe_action_includes_piece_on_move() -> None:
    st = GameState()
    st.apply_action(Action.place(PieceType.QUEEN, (0, 0)))
    st.apply_action(Action.place(PieceType.QUEEN, (1, 0)))
    st.apply_action(Action.place(PieceType.BEETLE, (-1, 0)))
    st.apply_action(Action.place(PieceType.ANT, (2, 0)))

    desc_place = describe_action(st, Action.place(PieceType.GRASSHOPPER, (-1, 1)))
    assert desc_place == "PLACE wG (-1,1)"

    desc_move = describe_action(st, Action.move((-1, 0), (0, 0)))
    assert desc_move == "MOVE wB (-1,0) -> (0,0)"
    assert describe_action(st, Action.pass_turn()) == "PASS"


def test_render_puzzles_pdf_structure_and_stacks(tmp_path: Path) -> None:
    # Build a state with a Beetle climbed on top of the opponent's Queen to test stack rendering
    st = GameState()
    st.apply_action(Action.place(PieceType.QUEEN, (0, 0)))
    st.apply_action(Action.place(PieceType.QUEEN, (1, 0)))
    st.apply_action(Action.place(PieceType.BEETLE, (-1, 0)))
    st.apply_action(Action.place(PieceType.ANT, (2, 0)))
    st.apply_action(Action.move((-1, 0), (0, 0)))  # White Beetle climbs on White Queen

    legal = st.legal_actions()
    p = TacticalPuzzle(
        index=1,
        state=st,
        best_action=legal[0],
        best_action_desc=describe_action(st, legal[0]),
        best_q=0.62,
        best_mcts_prob=0.71,
        best_raw_prior=0.04,
        best_prior_rank=5,
        trap_action=legal[-1],
        trap_action_desc=describe_action(st, legal[-1]),
        trap_raw_prior=0.44,
        trap_q=-0.18,
        second_best_action_desc=describe_action(st, legal[-1]),
        second_best_q=0.21,
        q_gap=0.41,
        trap_q_drop=0.80,
        kl_divergence=1.45,
        raw_value=-0.05,
        num_legal_actions=len(legal),
        pv=[describe_action(st, legal[0]), "PLACE wA (-1,1)"],
        difficulty_score=74,
        difficulty_stars=4,
        difficulty_label="Expert",
        source_game=1,
        ply=st.ply,
    )

    out_pdf = tmp_path / "sample_puzzles.pdf"
    render_puzzles_pdf([p], out_pdf, checkpoint_label="test_ckpt.pt (iter 1)")
    raw = out_pdf.read_bytes()

    assert raw.startswith(b"%PDF-1.4\n")
    assert raw.endswith(b"%%EOF\n")
    # 1 puzzle page + 1 answer key page = 2 pages
    assert b"/Count 2" in raw
    assert b"PUZZLE #01" in raw
    assert b"ANSWER KEY" in raw
    # Stack pill bottom/top readout should be present
    assert b"wQ/wB" in raw


def test_generate_puzzles_smoke() -> None:
    tiny_model = HiveGNN(GNNConfig(hidden_dim=16, num_layers=1))
    for mode in ("disagreement", "turning-point"):
        puzzles = generate_puzzles(
            tiny_model,
            mode=mode,
            count=2,
            num_games=3,
            screen_sims=10,
            verify_sims=16,
            min_q_gap=0.0,
            min_trap_drop=0.0,
            seed=7,
            verbose=False,
        )
        assert isinstance(puzzles, list)
        for idx, p in enumerate(puzzles, start=1):
            assert p.index == idx
            assert p.puzzle_mode == mode
            assert 1 <= p.difficulty_stars <= 5
