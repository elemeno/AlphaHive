"""Unit tests for config.py and model_engine.py."""

from __future__ import annotations

import ast
import os
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from alphahive.core.state import GameState
from alphahive.core.types import GameConfig
from alphahive.nn.model import GNNConfig, HiveGNN
from alphahive_bot.config import BotConfig, load_dotenv
from alphahive_bot.model_engine import (
    AlphaHiveEngine,
    MoveStats,
    load_model_checkpoint,
    resolve_device,
)

FORBIDDEN_IMPORT_PREFIXES = (
    "alphahive.training",
    "alphahive.engine",
    "alphahive.web",
)


def _find_imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.append(node.module)
    return found


def test_isolation_no_forbidden_imports() -> None:
    bot_pkg = Path(__file__).resolve().parents[1] / "src" / "alphahive_bot"
    for filename in ("config.py", "model_engine.py", "game_session.py"):
        imports = _find_imports(bot_pkg / filename)
        for mod in imports:
            for prefix in FORBIDDEN_IMPORT_PREFIXES:
                assert not (mod == prefix or mod.startswith(prefix + ".")), (
                    f"{filename} has forbidden import {mod!r}"
                )


def test_load_dotenv_missing_file(tmp_path: Path) -> None:
    assert load_dotenv(tmp_path / "does_not_exist.env") == {}


def test_load_dotenv_parsing_and_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# Full-line comment",
                "   ",
                "HIVEGAME_EMAIL=bot@example.com  # inline comment",
                "export HIVEGAME_PASSWORD='s#ecret!value'",
                'HIVEGAME_HOST="custom.hivegame.com"',
                'ESCAPED_VAL="line1\\nline2\\t\\"quoted\\""',
                "EMPTY_VAL=",
                "MALFORMED_LINE_WITHOUT_EQUALS",
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("HIVEGAME_EMAIL", "existing@example.com")
    monkeypatch.delenv("HIVEGAME_PASSWORD", raising=False)
    monkeypatch.delenv("HIVEGAME_HOST", raising=False)
    monkeypatch.delenv("ESCAPED_VAL", raising=False)
    monkeypatch.delenv("EMPTY_VAL", raising=False)

    parsed = load_dotenv(env_file, override=False)
    assert parsed == {
        "HIVEGAME_EMAIL": "bot@example.com",
        "HIVEGAME_PASSWORD": "s#ecret!value",
        "HIVEGAME_HOST": "custom.hivegame.com",
        "ESCAPED_VAL": 'line1\nline2\t"quoted"',
        "EMPTY_VAL": "",
    }
    assert os.environ["HIVEGAME_EMAIL"] == "existing@example.com"
    assert os.environ["HIVEGAME_PASSWORD"] == "s#ecret!value"
    assert os.environ["HIVEGAME_HOST"] == "custom.hivegame.com"
    assert os.environ["ESCAPED_VAL"] == 'line1\nline2\t"quoted"'
    assert os.environ["EMPTY_VAL"] == ""

    load_dotenv(env_file, override=True)
    assert os.environ["HIVEGAME_EMAIL"] == "bot@example.com"


def test_bot_config_defaults(tmp_path: Path) -> None:
    cfg = BotConfig(
        model_path=tmp_path / "model.pt",
        email="bot@example.com",
        password="secret",
    )
    assert cfg.host == "hivegame.com"
    assert cfg.secure is True
    assert cfg.sims == 100
    assert cfg.min_sims == 25
    assert cfg.max_sims == 12000
    assert cfg.max_move_time_s == 35.0
    assert cfg.game_types == ("Base", "MLP")
    assert cfg.accept_direct is True
    assert cfg.accept_public is False
    assert cfg.opening_temperature == pytest.approx(0.45)
    assert cfg.opening_temp_plies == 4


def test_resolve_device() -> None:
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device(torch.device("cpu")) == torch.device("cpu")
    auto_dev = resolve_device("auto")
    assert auto_dev.type in ("cpu", "mps")
    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_device("tpu")


def _save_synthetic_checkpoint(
    path: Path,
    *,
    gnn_config: GNNConfig | None = None,
    omit_node_feat_dim: bool = False,
) -> HiveGNN:
    cfg = gnn_config or GNNConfig(hidden_dim=16, num_layers=1, use_global_attention=False)
    model = HiveGNN(cfg)
    model.eval()
    cfg_dict = asdict(cfg)
    if omit_node_feat_dim:
        cfg_dict.pop("node_feat_dim", None)
    payload = {
        "gnn_config": cfg_dict,
        "model_state_dict": model.state_dict(),
        "iteration": 7,
        "metadata": {"tag": "synthetic-test"},
    }
    torch.save(payload, path)
    return model


def test_load_model_checkpoint_roundtrip(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "synthetic.pt"
    orig_model = _save_synthetic_checkpoint(ckpt_path)

    loaded_model, meta, dev = load_model_checkpoint(ckpt_path, device="cpu")
    assert dev == torch.device("cpu")
    assert not loaded_model.training
    assert meta["iteration"] == 7
    assert meta["metadata"] == {"tag": "synthetic-test"}
    assert "model_state_dict" not in meta

    for key, orig_tensor in orig_model.state_dict().items():
        assert torch.equal(orig_tensor, loaded_model.state_dict()[key])


def test_load_model_checkpoint_legacy_21_features(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "legacy.pt"
    legacy_cfg = GNNConfig(hidden_dim=16, num_layers=1, node_feat_dim=21)
    _save_synthetic_checkpoint(ckpt_path, gnn_config=legacy_cfg, omit_node_feat_dim=True)

    loaded_model, _, _ = load_model_checkpoint(ckpt_path, device="cpu")
    assert loaded_model.config.node_feat_dim == 21


def test_load_model_checkpoint_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_model_checkpoint(tmp_path / "missing.pt", device="cpu")

    bad_path = tmp_path / "bad.pt"
    torch.save({"unexpected": 123}, bad_path)
    with pytest.raises(ValueError, match="Invalid checkpoint format"):
        load_model_checkpoint(bad_path, device="cpu")


def test_engine_from_checkpoint_and_choose_move(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "model.pt"
    _save_synthetic_checkpoint(ckpt_path)

    engine = AlphaHiveEngine.from_checkpoint(
        ckpt_path,
        device="cpu",
        sims=8,
        min_sims=4,
        max_sims=16,
        use_clock_management=False,
    )
    assert engine.checkpoint_metadata["iteration"] == 7

    # Ply 0 (several placement actions, all at ORIGIN)
    state = GameState(GameConfig())
    legal = state.legal_actions()
    action, stats = engine.choose_move(state)
    assert isinstance(stats, MoveStats)
    assert action in legal
    assert stats.action == action
    assert stats.simulations >= 1
    assert stats.elapsed_s >= 0.0
    assert -1.0 <= stats.q_value <= 1.0
    assert len(stats.top_moves) >= 1

    # Advance one ply and verify second move & EMA update
    state.apply_action(action)
    initial_ema = engine._sec_per_sim
    action2, stats2 = engine.choose_move(state, time_left_s=120.0, increment_s=3.0)
    assert action2 in state.legal_actions()
    assert stats2.simulations == 8
    assert engine._sec_per_sim != initial_ema


def test_clock_management_sim_budget() -> None:
    cfg = GNNConfig(hidden_dim=16, num_layers=1)
    model = HiveGNN(cfg)
    engine = AlphaHiveEngine(
        model=model,
        device="cpu",
        sims=100,
        min_sims=25,
        max_sims=400,
        use_clock_management=True,
    )
    engine._sec_per_sim = 0.025  # 40 sims/sec

    # Non-RealTime or missing clock uses default self.sims
    assert engine.compute_sim_budget(time_left_s=None, increment_s=0, time_mode="RealTime") == 100
    assert engine.compute_sim_budget(time_left_s=10.0, increment_s=0, time_mode="Correspondence") == 100
    assert engine.compute_sim_budget(time_left_s=10.0, increment_s=0, time_mode="Untimed") == 100

    # Very low clock -> clamped to min_sims
    assert engine.compute_sim_budget(time_left_s=5.0, increment_s=0, time_mode="RealTime", ply=10) == 25

    # Opening (ply < 4) spends less time than midgame (ply >= 4)
    opening_s = engine.compute_time_budget_s(time_left_s=300.0, increment_s=4.0, time_mode="RealTime", ply=0)
    midgame_s = engine.compute_time_budget_s(time_left_s=300.0, increment_s=4.0, time_mode="RealTime", ply=12)
    assert opening_s is not None and midgame_s is not None
    assert opening_s < midgame_s
    assert 10.0 <= midgame_s <= 20.0

    # Mid clock (ply=12): scaled smoothly between min_sims and max_sims
    mid_budget = engine.compute_sim_budget(time_left_s=60.0, increment_s=2.0, time_mode="RealTime", ply=12)
    assert 25 < mid_budget < 400

    # Huge clock -> clamped to max_sims
    assert engine.compute_sim_budget(time_left_s=1800.0, increment_s=15.0, time_mode="RealTime", ply=12) == 400

    # Disabled clock management always returns self.sims
    engine_no_clock = AlphaHiveEngine(
        model=model,
        device="cpu",
        sims=77,
        min_sims=25,
        max_sims=400,
        use_clock_management=False,
    )
    assert engine_no_clock.compute_sim_budget(time_left_s=5.0, increment_s=0, time_mode="RealTime") == 77

    # Endgame clock boost when either Queen has >=4 or >=5 neighbors
    normal_s = engine.compute_time_budget_s(time_left_s=180.0, increment_s=3.0, time_mode="RealTime", ply=20, max_queen_surround=2)
    q4_s = engine.compute_time_budget_s(time_left_s=180.0, increment_s=3.0, time_mode="RealTime", ply=20, max_queen_surround=4)
    q5_s = engine.compute_time_budget_s(time_left_s=180.0, increment_s=3.0, time_mode="RealTime", ply=20, max_queen_surround=5)
    assert normal_s is not None and q4_s is not None and q5_s is not None
    assert normal_s < q4_s < q5_s


def test_subtree_reuse_and_mate_in_1_shortcut() -> None:
    from alphahive.core.types import Color, Direction, GameConfig, Piece, PieceType

    cfg = GNNConfig(hidden_dim=16, num_layers=1)
    model = HiveGNN(cfg)
    engine = AlphaHiveEngine(
        model=model,
        device="cpu",
        sims=20,
        use_clock_management=False,
    )

    # 1) Subtree reuse across two turns of the same game_id
    st = GameState(GameConfig())
    a0, stats0 = engine.choose_move(st, game_id="g-reuse")
    assert "g-reuse" in engine._cached_trees
    st.apply_action(a0, validate=False)
    opp_act = st.legal_actions()[0]
    st.apply_action(opp_act, validate=False)
    a2, stats2 = engine.choose_move(st, game_id="g-reuse", last_opponent_action=opp_act)
    assert a2 in st.legal_actions()
    assert stats2.simulations >= 20

    # 2) Immediate Mate-in-1 shortcut when opponent's Queen has 5/6 neighbors
    m1_state = GameState(GameConfig())
    # Place Black Queen at (0, 0) surrounded on 5 of 6 sides, leaving Direction.SE (0, 1) open.
    m1_state.graph.push_piece((0, 0), Piece(Color.BLACK, PieceType.QUEEN, 1))
    m1_state.queen_coords[Color.BLACK] = (0, 0)
    m1_state.queens_placed[Color.BLACK] = True
    m1_state.hands[Color.BLACK][PieceType.QUEEN] = 0

    m1_state.graph.push_piece((1, 0), Piece(Color.WHITE, PieceType.QUEEN, 1))
    m1_state.queen_coords[Color.WHITE] = (1, 0)
    m1_state.queens_placed[Color.WHITE] = True
    m1_state.hands[Color.WHITE][PieceType.QUEEN] = 0

    for idx, d in enumerate((Direction.NE, Direction.NW, Direction.W, Direction.SW), start=1):
        pt = PieceType.ANT if idx <= 3 else PieceType.SPIDER
        num = idx if idx <= 3 else 1
        m1_state.graph.push_piece(d.step((0, 0)), Piece(Color.WHITE, pt, num))
        m1_state.hands[Color.WHITE][pt] -= 1

    # White to move (ply=6): placing any piece at (0, 1) (adjacent to White Queen at (1, 0) and
    # White Spider at (-1, 1), wait—also adjacent to Black Queen at (0, 0) so placement isn't legal,
    # so put a White Ant at (2, 0) that can slide right into (0, 1) to deliver Mate-in-1!).
    m1_state.graph.push_piece((2, 0), Piece(Color.WHITE, PieceType.GRASSHOPPER, 1))
    m1_state.hands[Color.WHITE][PieceType.GRASSHOPPER] -= 1
    # Grasshopper at (1, -1) -> wait: put Grasshopper at (0, -2) to jump over (0, -1) and (0, 0) into (0, 1)!
    m1_state.graph.push_piece((0, -2), Piece(Color.WHITE, PieceType.GRASSHOPPER, 2))
    m1_state.hands[Color.WHITE][PieceType.GRASSHOPPER] -= 1
    m1_state.ply = 8  # White to move

    win_act, win_stats = engine.choose_move(m1_state, game_id="g-mate1")
    assert win_act.target == (0, 1)
    assert win_stats.simulations == 1
    assert win_stats.q_value == 1.0


def test_avoid_mate_in_1_and_mate_in_2_helpers() -> None:
    from alphahive.core.types import Color, Direction, GameConfig, Piece, PieceType
    from alphahive_bot.model_engine import _allows_opponent_mate_in_1, _find_forced_mate_in_2

    # Position where White Queen at (0, 0) has 5/6 neighbors (only SE=(0,1) open)
    # and Black has a Grasshopper at (0, -2) ready to jump straight into (0, 1) on the next ply!
    st = GameState(GameConfig())
    st.graph.push_piece((0, 0), Piece(Color.WHITE, PieceType.QUEEN, 1))
    st.queen_coords[Color.WHITE] = (0, 0)
    st.queens_placed[Color.WHITE] = True
    st.hands[Color.WHITE][PieceType.QUEEN] = 0

    st.graph.push_piece((1, 0), Piece(Color.BLACK, PieceType.QUEEN, 1))
    st.queen_coords[Color.BLACK] = (1, 0)
    st.queens_placed[Color.BLACK] = True
    st.hands[Color.BLACK][PieceType.QUEEN] = 0

    for idx, d in enumerate((Direction.NE, Direction.NW, Direction.W, Direction.SW), start=1):
        pt = PieceType.ANT if idx <= 3 else PieceType.SPIDER
        num = idx if idx <= 3 else 1
        st.graph.push_piece(d.step((0, 0)), Piece(Color.BLACK, pt, num))
        st.hands[Color.BLACK][pt] -= 1

    # Black Grasshopper at (0, -2) threatens Mate-in-1 at (0, 1) via jump over (0,-1),(0,0)
    st.graph.push_piece((0, -2), Piece(Color.BLACK, PieceType.GRASSHOPPER, 1))
    st.hands[Color.BLACK][PieceType.GRASSHOPPER] -= 1
    # White Ant at (-2, 0) can either pin/block or move uselessly -> moving uselessly allows Mate-in-1!
    st.graph.push_piece((-2, 0), Piece(Color.WHITE, PieceType.ANT, 1))
    st.hands[Color.WHITE][PieceType.ANT] -= 1
    st.ply = 8  # White to move

    legal = st.legal_actions()
    assert any(_allows_opponent_mate_in_1(st, a, Color.WHITE) for a in legal)
    # Sanity check _find_forced_mate_in_2 returns None cleanly when opponent Queen isn't at >=4/6
    assert _find_forced_mate_in_2(st, legal, time_cap_s=0.1) is None


def test_causes_repetition_draw_detection() -> None:
    from alphahive.core.types import GameConfig
    from alphahive_bot.model_engine import _causes_repetition_draw

    st = GameState(GameConfig())
    a0 = st.legal_actions()[0]
    assert _causes_repetition_draw(st, a0) is False

    # Simulate the exact position after a0 having already occurred twice
    nxt = st.clone()
    nxt.apply_action(a0, validate=False)
    st.position_counts[nxt.zobrist_hash()] = 2
    assert _causes_repetition_draw(st, a0) is True


def test_opening_temperature_sampling_and_guards() -> None:
    from alphahive.core.types import Action, Color, PieceType
    from alphahive.mcts.search import MCTSNode

    cfg = GNNConfig(hidden_dim=16, num_layers=1)
    model = HiveGNN(cfg)
    engine = AlphaHiveEngine(
        model=model,
        device="cpu",
        sims=10,
        opening_temperature=0.5,
        opening_temp_plies=4,
        rng_seed=42,
    )

    a_best = Action.place(PieceType.ANT, (0, 0))
    a_close = Action.place(PieceType.MOSQUITO, (0, 0))
    a_bad_q = Action.place(PieceType.SPIDER, (0, 0))
    a_low_v = Action.place(PieceType.BEETLE, (0, 0))

    root = MCTSNode(player=Color.WHITE)
    for act, visits, q_val in (
        (a_best, 100, 0.25),
        (a_close, 80, 0.22),
        (a_bad_q, 70, 0.05),   # Q gap = 0.20 > 0.10 -> excluded
        (a_low_v, 10, 0.24),   # visits < 15% of 100 -> excluded
    ):
        child = MCTSNode(player=Color.BLACK, parent=root, action=act)
        child.visit_count = visits
        child.value_sum = q_val * visits
        root.children[act] = child

    # On ply < 4: samples between a_best and a_close, never picking a_bad_q or a_low_v
    picks_opening = {engine._select_final_action(root, a_best, None, ply=0) for _ in range(40)}
    assert picks_opening == {a_best, a_close}

    # On ply >= 4: strictly greedy argmax (a_best)
    picks_midgame = {engine._select_final_action(root, a_best, None, ply=4) for _ in range(20)}
    assert picks_midgame == {a_best}

    # With opening_temperature=0.0: strictly greedy even on ply 0
    det_engine = AlphaHiveEngine(
        model=model,
        device="cpu",
        sims=10,
        opening_temperature=0.0,
        opening_temp_plies=4,
        rng_seed=42,
    )
    picks_det = {det_engine._select_final_action(root, a_best, None, ply=0) for _ in range(20)}
    assert picks_det == {a_best}


def test_mcts_solver_proven_bounds_and_propagation() -> None:
    from alphahive.core.types import Action, Color, PieceType
    from alphahive.mcts.search import MCTS, MCTSNode

    cfg = GNNConfig(hidden_dim=16, num_layers=1)
    model = HiveGNN(cfg)
    engine = AlphaHiveEngine(model=model, device="cpu", sims=10, opening_temperature=0.0)

    a_high_visits = Action.place(PieceType.ANT, (0, 0))
    a_proven_win = Action.place(PieceType.BEETLE, (0, 0))
    a_proven_loss = Action.place(PieceType.SPIDER, (0, 0))

    root = MCTSNode(player=Color.WHITE)
    for act, visits, q_val, pv in (
        (a_high_visits, 200, 0.40, None),
        (a_proven_win, 5, 0.80, 1),
        (a_proven_loss, 500, 0.10, -1),
    ):
        c = MCTSNode(player=Color.BLACK, parent=root, action=act)
        c.visit_count = visits
        c.value_sum = q_val * visits
        c.proven_value = pv
        root.children[act] = c

    # Proven win beats higher-visit moves immediately
    assert engine._select_final_action(root, a_high_visits, None, ply=10) == a_proven_win

    # Without proven win, proven loss is excluded even with 500 visits
    root.children[a_proven_win].proven_value = None
    root.children[a_proven_win].visit_count = 1
    assert engine._select_final_action(root, a_proven_loss, None, ply=10) == a_high_visits

    # Propagation: if all children of a node are proven -1, parent becomes proven +1 for grandparent
    grand = MCTSNode(player=Color.WHITE)
    parent = MCTSNode(player=Color.BLACK, parent=grand, action=a_high_visits)
    parent.is_expanded = True
    c1 = MCTSNode(player=Color.WHITE, parent=parent, action=a_proven_win)
    c2 = MCTSNode(player=Color.WHITE, parent=parent, action=a_proven_loss)
    c1.proven_value = -1
    c2.proven_value = -1
    parent.children = {a_proven_win: c1, a_proven_loss: c2}
    grand.children = {a_high_visits: parent}
    MCTS._propagate_proven(c2)
    assert parent.proven_value == 1
    assert grand.proven_value == -1


def test_ab_verify_switches_away_from_refuted_mcts_move() -> None:
    from alphahive.core.types import Color
    from alphahive.mcts.search import MCTSNode

    cfg = GNNConfig(hidden_dim=16, num_layers=1)
    model = HiveGNN(cfg)
    engine = AlphaHiveEngine(
        model=model,
        device="cpu",
        sims=10,
        use_ab_verify=True,
        ab_top_k=3,
        ab_reply_k=2,
        ab_time_cap_s=2.0,
    )

    st = GameState(GameConfig())
    legal = st.legal_actions()
    bad_act, good_act = legal[0], legal[1]

    # Build a synthetic root where bad_act has more MCTS visits and higher mean Q
    root = MCTSNode(player=Color.WHITE)
    c_bad = MCTSNode(player=Color.BLACK, parent=root, action=bad_act)
    c_bad.visit_count = 100
    c_bad.value_sum = 50.0  # mean Q = +0.50
    c_good = MCTSNode(player=Color.BLACK, parent=root, action=good_act)
    c_good.visit_count = 60
    c_good.value_sum = 18.0  # mean Q = +0.30
    root.children = {bad_act: c_bad, good_act: c_good}

    # Stub evaluator: positions reached via bad_act get refuted (-0.75); via good_act stay +0.25.
    bad_hash_after = st.clone()
    bad_hash_after.apply_action(bad_act, validate=False)
    bad_child_hashes = set()
    for r in bad_hash_after.legal_actions()[:5]:
        s2 = bad_hash_after.clone()
        s2.apply_action(r, validate=False)
        bad_child_hashes.add(s2.zobrist_hash())

    class _StubEval:
        def evaluate(self, s, acts):
            priors = {a: 1.0 / len(acts) for a in acts}
            val = -0.75 if s.zobrist_hash() in bad_child_hashes else 0.25
            return priors, val

    engine.evaluator = _StubEval()  # type: ignore[assignment]
    picked = engine._ab_verify_candidates(st, root, bad_act, None, time_cap_s=2.0, game_id="test-ab")
    assert picked == good_act

    # Non-refuted MCTS pick (ab=-0.05 vs mctsQ=+0.05) must NOT be overridden by a shallow 2-ply mirage (+0.85)
    c_bad.value_sum = 5.0    # mctsQ = +0.05
    c_good.value_sum = -12.0  # mctsQ = -0.20 (deeper MCTS knows it's worse)

    class _MirageEval:
        def evaluate(self, s, acts):
            priors = {a: 1.0 / len(acts) for a in acts}
            val = -0.05 if s.zobrist_hash() in bad_child_hashes else 0.85
            return priors, val

    engine.evaluator = _MirageEval()  # type: ignore[assignment]
    picked2 = engine._ab_verify_candidates(st, root, bad_act, None, time_cap_s=2.0, game_id="test-ab-mirage")
    assert picked2 == bad_act


def test_eval_batch_size_defaults_and_batched_evaluator_parity() -> None:
    cfg = GNNConfig(hidden_dim=16, num_layers=1)
    model = HiveGNN(cfg)

    eng_default = AlphaHiveEngine(model=model, device="cpu", sims=8)
    assert eng_default.eval_batch_size == 1
    assert eng_default.use_fp16 is False
    assert eng_default.mcts.config.eval_batch_size == 1

    eng_batched = AlphaHiveEngine(model=model, device="cpu", sims=8, eval_batch_size=4)
    assert eng_batched.eval_batch_size == 4
    assert eng_batched.mcts.config.eval_batch_size == 4

    s1 = GameState(GameConfig())
    s2 = s1.clone()
    s2.apply_action(s1.legal_actions()[0], validate=False)
    l1, l2 = s1.legal_actions(), s2.legal_actions()

    single1 = eng_batched.evaluator.evaluate(s1, l1)
    single2 = eng_batched.evaluator.evaluate(s2, l2)
    batched = eng_batched.evaluator.evaluate_batch([s1, s2], [l1, l2])
    assert abs(batched[0][1] - single1[1]) < 1e-5
    assert abs(batched[1][1] - single2[1]) < 1e-5


def test_ab_verify_sharp_extension_evaluates_ply3_defense() -> None:
    import time
    from alphahive.core.types import Action, Color, PieceType

    cfg = GNNConfig(hidden_dim=16, num_layers=1)
    model = HiveGNN(cfg)
    engine = AlphaHiveEngine(model=model, device="cpu", sims=8, ab_extend_sharp=True)

    # Build a small board where White's Queen is placed and opponent has a legal move
    st = GameState(GameConfig())
    st.apply_action(Action.place(PieceType.QUEEN, (0, 0)), validate=False)
    st.apply_action(Action.place(PieceType.QUEEN, (1, 0)), validate=False)
    legal = st.legal_actions()

    # Stub evaluator: returns a high value (+0.60 for us, i.e. -0.60 for opp at ply 3)
    class _RescueEval:
        def evaluate(self, s, acts):
            priors = {a: 1.0 / len(acts) for a in acts}
            return priors, -0.60  # opponent's perspective at s3 -> +0.60 for us

    engine.evaluator = _RescueEval()  # type: ignore[assignment]
    val = engine._extend_sharp_node(
        st,
        legal,
        {a: 1.0 / len(legal) for a in legal},
        Color.WHITE,
        deadline=time.perf_counter() + 2.0,
    )
    assert abs(val - 0.60) < 1e-5
