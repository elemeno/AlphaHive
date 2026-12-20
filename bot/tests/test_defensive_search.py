"""Regression tests for tactical defensive verification (Dec 19 + Dec 20 verified cases)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from alphahive.core.state import GameState
from alphahive.core.types import Action, Color, GameConfig, GameResult
from alphahive_bot.model_engine import (
    INCOMPLETE,
    PROVEN_LOSS,
    TIMEOUT,
    VERIFIED_SAFE,
    AlphaHiveEngine,
    Mate2CheckResult,
    _check_opponent_mate_in_2,
    _forcing_attack_actions,
    _is_win_for,
    _tactical_defensive_actions,
)
from alphahive_bot.uhp import replay_history

_FIXTURE_DEC19 = Path(__file__).parent / "fixtures" / "defences_dec19.json"
_FIXTURE_DEC20 = Path(__file__).parent / "fixtures" / "defences_dec20.json"


def _reference_opp_has_mate_in_1(state: GameState, opp: Color) -> bool:
    """Slow, pruning-free reference check: does ``opp`` (to move) have any legal immediate win?"""
    if state.is_terminal:
        return _is_win_for(state.result(), opp)
    for act in state.legal_actions():
        nxt = state.clone()
        nxt.apply_action(act, validate=False)
        if _is_win_for(nxt.result(), opp):
            return True
    return False


def _reference_survives_two_opponent_turns(state: GameState, action: Action, me: Color) -> bool:
    """Slow, pruning-free reference verifier independent of all production heuristics.

    Returns True iff after ``action``, for EVERY legal opponent reply ``opp_1``, either ``s2`` is
    a non-loss terminal state or ``me`` has at least one legal defense that wins, draws, or leaves
    ``opp`` with no immediate winning reply.
    """
    opp = me.opponent
    s1 = state.clone()
    s1.apply_action(action, validate=False)
    if s1.is_terminal:
        return not _is_win_for(s1.result(), opp)

    for opp_1 in s1.legal_actions():
        s2 = s1.clone()
        s2.apply_action(opp_1, validate=False)
        if s2.is_terminal:
            if _is_win_for(s2.result(), opp):
                return False
            continue
        s2_legal = s2.legal_actions()
        if not s2_legal:
            continue
        found_defense = False
        for my_reply in s2_legal:
            s3 = s2.clone()
            s3.apply_action(my_reply, validate=False)
            if s3.is_terminal:
                if not _is_win_for(s3.result(), opp):
                    found_defense = True
                    break
                continue
            if not _reference_opp_has_mate_in_1(s3, opp):
                found_defense = True
                break
        if not found_defense:
            return False
    return True


def _load_all_cases() -> list[dict]:
    cases: list[dict] = []
    for path in (_FIXTURE_DEC19, _FIXTURE_DEC20):
        cases.extend(json.loads(path.read_text(encoding="utf-8")))
    return cases


def _replay_case(case: dict):
    cfg = GameConfig.from_expansions(
        "mlp" if case["game_type"].upper() in ("MLP", "BASE+MLP") else "",
        tournament_rule_no_first_turn_queen=bool(case["tournament_queen_rule"]),
    )
    return replay_history(case["history_before_decision"], config=cfg)


def _find_action_by_uhp_or_str(tracker, legal: list[Action], uhp: str | None, act_str: str | None) -> Action | None:
    if act_str is not None:
        for act in legal:
            if str(act) == act_str:
                return act
    if uhp is not None:
        try:
            parsed = tracker.parse_move(uhp)
            if parsed in legal:
                return parsed
        except Exception:
            pass
        for act in legal:
            if tracker.format_action(act) == uhp:
                return act
    return None


class _BiasedBlunderEvaluator:
    """Evaluator that puts ``blunder_action`` at #1 prior so MCTS picks it unless defense saves."""

    def __init__(self, blunder_action: Action | None = None) -> None:
        self._blunder = blunder_action

    def evaluate(
        self, state: GameState, legal_actions: list[Action]
    ) -> tuple[dict[Action, float], float]:
        if not legal_actions:
            return {}, 0.0
        if self._blunder is not None and self._blunder in legal_actions and len(legal_actions) > 1:
            rest_p = 0.05 / (len(legal_actions) - 1)
            return {a: (0.95 if a == self._blunder else rest_p) for a in legal_actions}, 0.1
        p = 1.0 / len(legal_actions)
        return {a: p for a in legal_actions}, 0.0

    def evaluate_batch(
        self, states: list[GameState], legal_actions_list: list[list[Action]]
    ) -> list[tuple[dict[Action, float], float]]:
        return [self.evaluate(s, acts) for s, acts in zip(states, legal_actions_list)]


@pytest.mark.parametrize("case", _load_all_cases(), ids=lambda c: c["game_id"])
def test_defensive_search_survives_all_six_verified_cases(case: dict) -> None:
    tracker = _replay_case(case)
    state = tracker.state
    me = state.current_player
    legal = state.legal_actions()

    # Locate the played losing move and recorded surviving alternative.
    played_tok = case["played_line"][0]
    played_uhp = f"{played_tok[0]} {played_tok[1]}".strip() if isinstance(played_tok, list) else str(played_tok)
    cfg = GameConfig.from_expansions(
        "mlp" if case["game_type"].upper() in ("MLP", "BASE+MLP") else "",
        tournament_rule_no_first_turn_queen=bool(case["tournament_queen_rule"]),
    )
    blunder_act = replay_history(case["history_before_decision"] + [played_tok], config=cfg).last_action
    alt_act = _find_action_by_uhp_or_str(
        tracker, legal, case.get("alternative_uhp"), case.get("alternative_action")
    )
    assert blunder_act is not None and blunder_act in legal, f"{case['game_id']}: could not locate played move {played_uhp}"
    assert alt_act is not None, f"{case['game_id']}: could not locate alternative {case.get('alternative_action')}"

    # Production verifier must reject the played move and verify the recorded alternative.
    blunder_res = _check_opponent_mate_in_2(state, blunder_act, me, deadline=time.perf_counter() + 10.0)
    assert isinstance(blunder_res, Mate2CheckResult)
    assert blunder_res.status == PROVEN_LOSS, f"{case['game_id']}: false safe on played move: {blunder_res}"

    alt_res = _check_opponent_mate_in_2(state, alt_act, me, deadline=time.perf_counter() + 10.0)
    assert alt_res.status == VERIFIED_SAFE, f"{case['game_id']}: alternative not verified safe: {alt_res}"
    assert alt_res.checked_replies == alt_res.total_replies or alt_res.checked_replies == 0

    # Independent slow reference verifier must agree on both played move and alternative.
    assert _reference_survives_two_opponent_turns(state, blunder_act, me) is False
    assert _reference_survives_two_opponent_turns(state, alt_act, me) is True

    from alphahive.nn.model import GNNConfig, HiveGNN

    ev = _BiasedBlunderEvaluator(blunder_act)
    engine = AlphaHiveEngine(
        model=HiveGNN(GNNConfig(hidden_dim=16, num_layers=1)),
        sims=12,
        min_sims=12,
        max_sims=12,
        use_clock_management=False,
        opening_temperature=0.0,
        opening_temp_plies=0,
        use_ab_verify=False,
        device="cpu",
    )
    engine.evaluator = ev
    engine.mcts.evaluator = ev

    chosen, stats = engine.choose_move(state, game_id=case["game_id"])
    assert chosen in legal
    assert stats.decision_trace is not None
    assert stats.decision_trace["final_move"] == str(chosen)

    # Chosen move must pass BOTH production verifier and pruning-free reference verifier.
    chosen_res = _check_opponent_mate_in_2(state, chosen, me, deadline=time.perf_counter() + 10.0)
    assert chosen_res.status == VERIFIED_SAFE, f"{case['game_id']}: chose {chosen}, res={chosen_res}"
    assert _reference_survives_two_opponent_turns(state, chosen, me) is True


def test_empty_preferred_list_and_incomplete_and_timeout_statuses() -> None:
    """Regression for 24RRpZ5Nsmn2 ply 47 where _forcing_attack_actions is empty (0/70 replies)."""
    dec20 = json.loads(_FIXTURE_DEC20.read_text(encoding="utf-8"))
    case = next(c for c in dec20 if c["game_id"] == "24RRpZ5Nsmn2")
    tracker = _replay_case(case)
    state = tracker.state
    me = state.current_player
    legal = state.legal_actions()

    blunder_act = _find_action_by_uhp_or_str(tracker, legal, "bL wP-", None)
    assert blunder_act is not None

    # Confirm the preferred forcing-action list is indeed empty after bL wP-.
    s1 = state.clone()
    s1.apply_action(blunder_act, validate=False)
    assert _forcing_attack_actions(s1, s1.legal_actions(), me) == []

    # Selective mode (complete=False) MUST return INCOMPLETE, never VERIFIED_SAFE!
    sel_res = _check_opponent_mate_in_2(
        state, blunder_act, me, deadline=time.perf_counter() + 5.0, complete=False
    )
    assert sel_res.status == INCOMPLETE
    assert sel_res.checked_replies == 0
    assert sel_res.total_replies > 0

    # Complete mode (default) checks remaining legal replies and proves the non-local Queen-move refutation.
    full_res = _check_opponent_mate_in_2(
        state, blunder_act, me, deadline=time.perf_counter() + 5.0, complete=True
    )
    assert full_res.status == PROVEN_LOSS
    assert full_res.refutation is not None

    # Expired deadline returns TIMEOUT immediately.
    to_res = _check_opponent_mate_in_2(
        state, blunder_act, me, deadline=time.perf_counter() - 0.001, complete=True
    )
    assert to_res.status == TIMEOUT


def test_repetition_draw_retained_when_alternative_is_unverified(monkeypatch: pytest.MonkeyPatch) -> None:
    """Repetition avoidance must NOT abandon a guaranteed draw for a TIMEOUT/INCOMPLETE alternative."""
    from alphahive.nn.model import GNNConfig, HiveGNN
    import alphahive_bot.model_engine as me_mod

    dec20 = json.loads(_FIXTURE_DEC20.read_text(encoding="utf-8"))
    case = next(c for c in dec20 if c["game_id"] == "24RRpZ5Nsmn2")
    tracker = _replay_case(case)
    state = tracker.state
    legal = state.legal_actions()
    alt_act = _find_action_by_uhp_or_str(
        tracker, legal, case["alternative_uhp"], case["alternative_action"]
    )
    assert alt_act is not None

    # Force MCTS to pick alt_act with high Q (+0.5) and pretend alt_act triggers a repetition draw.
    class _HighQEval:
        def evaluate(self, s, acts):
            if not acts:
                return {}, 0.0
            if alt_act in acts and len(acts) > 1:
                rest = 0.05 / (len(acts) - 1)
                return {a: (0.95 if a == alt_act else rest) for a in acts}, 0.5
            return {a: 1.0 / len(acts) for a in acts}, 0.5

        def evaluate_batch(self, states, acts_list):
            return [self.evaluate(s, acts) for s, acts in zip(states, acts_list)]

    engine = AlphaHiveEngine(
        model=HiveGNN(GNNConfig(hidden_dim=16, num_layers=1)),
        sims=10,
        min_sims=10,
        max_sims=10,
        use_clock_management=False,
        opening_temperature=0.0,
        opening_temp_plies=0,
        use_ab_verify=False,
        device="cpu",
    )
    ev = _HighQEval()
    engine.evaluator = ev
    engine.mcts.evaluator = ev

    monkeypatch.setattr(me_mod, "_causes_repetition_draw", lambda _s, a: a == alt_act)
    orig_check = me_mod._check_opponent_mate_in_2

    def _timeout_on_non_alt(s, a, color, *, deadline, killer_reply=None, complete=True):
        if a == alt_act:
            return orig_check(s, a, color, deadline=deadline, killer_reply=killer_reply, complete=complete)
        return Mate2CheckResult(status=TIMEOUT, total_replies=50, checked_replies=1)

    monkeypatch.setattr(me_mod, "_check_opponent_mate_in_2", _timeout_on_non_alt)
    chosen, stats = engine.choose_move(state, game_id="rep_test")
    # Must retain the guaranteed repetition draw (alt_act) rather than switching to an unverified move.
    assert chosen == alt_act
    assert stats.decision_trace is not None
    assert stats.decision_trace["selected_source"] != "repetition_avoid"


def test_checkpoint_provenance_and_game_log_metadata(tmp_path: Path) -> None:
    import torch

    from alphahive.nn.model import GNNConfig, HiveGNN
    from alphahive_bot.game_log import GameLogRecorder
    from alphahive_bot.game_session import parse_game_payload
    from alphahive_bot.model_engine import MoveStats, load_model_checkpoint

    ckpt = tmp_path / "m.pt"
    model = HiveGNN(GNNConfig(hidden_dim=16, num_layers=1))
    torch.save(
        {
            "gnn_config": {
                "hidden_dim": 16,
                "num_layers": 1,
                "dropout": 0.0,
                "use_global_attention": False,
                "num_heads": 4,
            },
            "model_state_dict": model.state_dict(),
            "iteration": 42,
        },
        ckpt,
    )
    _m, meta, _dev = load_model_checkpoint(ckpt, device="cpu")
    assert meta["iteration"] == 42
    assert isinstance(meta["model_sha256"], str) and len(meta["model_sha256"]) == 12

    log_path = tmp_path / "games.jsonl"
    rec = GameLogRecorder(log_path)
    stats = MoveStats(
        action=Action.pass_turn(),
        simulations=1,
        elapsed_s=0.01,
        q_value=-0.42,
        top_moves=[("pass", 1.0, 1, -0.42)],
        shortcut="only_safe_mate1",
    )
    rec.record_bot_move("g1", turn=10, move="pass", stats=stats, my_time_left_s=123.4, opp_time_left_s=98.7)
    parsed = parse_game_payload(
        {
            "id": "g1",
            "game_id": "g1",
            "game_type": "MLP",
            "rated": True,
            "time_mode": "RealTime",
            "time_base": 300,
            "time_increment": 3,
            "white_player": {"uid": "u1", "username": "AlphaHive"},
            "black_player": {"uid": "u2", "username": "Opp"},
            "game_status": {"Finished": {"Winner": "White"}},
            "finished": True,
            "conclusion": "Board",
            "history": [],
        }
    )
    saved = rec.record_finished_game(
        parsed,
        my_uid="u1",
        my_username="AlphaHive",
        model_path=ckpt,
        model_iteration=meta["iteration"],
        model_sha256=meta["model_sha256"],
    )
    assert saved is not None
    assert saved["model_iteration"] == 42
    assert saved["model_sha256"] == meta["model_sha256"]
    assert saved["bot_moves"][0]["shortcut"] == "only_safe_mate1"
    assert saved["bot_moves"][0]["my_time_left_s"] == 123.4
    assert saved["bot_moves"][0]["opp_time_left_s"] == 98.7


def test_opponent_rating_band_filtering_and_open_challenge_payload(tmp_path: Path) -> None:
    from alphahive_bot.config import BotConfig
    from alphahive_bot.runner import ChallengePolicy

    cfg = BotConfig(
        model_path=tmp_path / "m.pt",
        email="b@example.com",
        password="pw",
        game_types=("MLP",),
        accept_public=True,
        post_challenge=True,
        challenge_game_type="MLP",
        challenge_rated=True,
        min_opponent_rating=1900,
        max_opponent_rating=2250,
    )
    payload = ChallengePolicy.build_open_challenge_payload(cfg)
    assert payload["band_lower"] == 1900
    assert payload["band_upper"] == 2250

    def _ch(rating: float | None) -> dict:
        return {
            "visibility": "Public",
            "game_type": "MLP",
            "rated": True,
            "time_mode": "RealTime",
            "time_base": 300,
            "time_increment": 3,
            "challenger": {"uid": "other", "username": "Peer", "rating": rating},
        }

    assert ChallengePolicy.should_accept(_ch(2050), my_uid="me", active_games=0, realtime_paused=False, config=cfg) is True
    assert ChallengePolicy.should_accept(_ch(1750), my_uid="me", active_games=0, realtime_paused=False, config=cfg) is False
    assert ChallengePolicy.should_accept(_ch(2500), my_uid="me", active_games=0, realtime_paused=False, config=cfg) is False
    # Default missing_rating_policy="allow" accepts when challenger.rating is absent.
    assert ChallengePolicy.should_accept(_ch(None), my_uid="me", active_games=0, realtime_paused=False, config=cfg) is True

    # Explicit missing_rating_policy="reject" rejects missing ratings, and max_games_per_opponent caps repeats.
    strict_cfg = BotConfig(
        model_path=tmp_path / "m.pt",
        email="b@example.com",
        password="pw",
        game_types=("MLP",),
        accept_public=True,
        min_opponent_rating=1900,
        max_opponent_rating=2250,
        missing_rating_policy="reject",
        max_games_per_opponent=2,
    )
    assert ChallengePolicy.should_accept(_ch(None), my_uid="me", active_games=0, realtime_paused=False, config=strict_cfg) is False
    assert ChallengePolicy.should_accept(
        _ch(2050), my_uid="me", active_games=0, realtime_paused=False, config=strict_cfg, opponent_game_counts={"peer": 1}
    ) is True
    assert ChallengePolicy.should_accept(
        _ch(2050), my_uid="me", active_games=0, realtime_paused=False, config=strict_cfg, opponent_game_counts={"peer": 2}
    ) is False


def test_concurrent_time_cap_prevents_lock_starvation(tmp_path: Path) -> None:
    import asyncio
    from alphahive.nn.model import GNNConfig, HiveGNN
    from alphahive_bot.config import BotConfig
    from alphahive_bot.game_session import GameSessionManager, ParsedGame, parse_game_payload
    from alphahive_bot.model_engine import AlphaHiveEngine, MoveStats
    from alphahive_bot.runner import BotRunner

    model = HiveGNN(GNNConfig(hidden_dim=16, num_layers=1, use_global_attention=False))
    engine = AlphaHiveEngine(model=model, device="cpu", max_move_time_s=35.0)

    # Without override, 5/6 Queen surround in rapid gets a large budget (>20s).
    uncapped = engine.compute_time_budget_s(
        time_left_s=1000.0, increment_s=20.0, time_mode="RealTime", ply=40, max_queen_surround=5
    )
    assert uncapped is not None and uncapped > 20.0

    # With max_time_override_s, budget is strictly clamped even in 5/6 Queen races.
    capped = engine.compute_time_budget_s(
        time_left_s=1000.0,
        increment_s=20.0,
        time_mode="RealTime",
        ply=40,
        max_queen_surround=5,
        max_time_override_s=7.0,
    )
    assert capped == pytest.approx(7.0)

    cfg = BotConfig(
        model_path=tmp_path / "m.pt",
        email="b@example.com",
        password="pw",
        game_types=("MLP",),
    )

    class _StubEngine:
        def __init__(self) -> None:
            self.seen_time_left: list[float | None] = []

        def choose_move(self, state, *, time_left_s=None, increment_s=None, time_mode="RealTime"):
            self.seen_time_left.append(time_left_s)
            act = state.legal_actions()[0]
            return act, MoveStats(action=act, simulations=1, elapsed_s=0.01, q_value=0.0, top_moves=[])

    stub = _StubEngine()
    runner = BotRunner(cfg, stub)
    runner._my_uid = "me"
    runner._session_mgr = GameSessionManager("me", allowed_game_types=("MLP",))

    def _make_game(gid: str, tl: float, base: int, finished: bool = False) -> ParsedGame:
        return parse_game_payload(
            {
                "game_id": gid,
                "game_type": "MLP",
                "tournament_queen_rule": True,
                "rated": True,
                "time_mode": "RealTime",
                "time_base": base,
                "time_increment": 2,
                "white_player": {"uid": "me", "username": "AlphaHive"},
                "black_player": {"uid": "opp", "username": "Antsy"},
                "white_rating": 1950.0,
                "black_rating": 2400.0,
                "turn": 0,
                "current_player_id": "me",
                "history": [],
                "game_status": {"Finished": {"Winner": "Black"}} if finished else "InProgress",
                "finished": finished,
                "conclusion": "Timeout" if finished else None,
                "white_time_left": tl,
                "black_time_left": float(base),
            }
        )

    rapid = _make_game("rapid1", tl=1000.0, base=1200)
    runner._session_mgr.update_game(rapid)
    # Single active game -> no concurrent cap.
    assert runner._compute_concurrent_time_cap_s(rapid) is None

    blitz = _make_game("blitz1", tl=28.0, base=60)
    runner._session_mgr.update_game(blitz)
    # Concurrent 60+2 blitz game with 28s left caps rapid search to 28 * 0.25 = 7.0s.
    assert runner._compute_concurrent_time_cap_s(rapid) == pytest.approx(7.0)

    blitz_low = _make_game("blitz1", tl=10.0, base=60)
    runner._session_mgr.update_game(blitz_low)
    assert runner._compute_concurrent_time_cap_s(rapid) == pytest.approx(2.5)

    # _play_turn skips thinking/sending if the game finished while waiting on _search_lock.
    class _FakeBot:
        def __init__(self) -> None:
            self.played: list[tuple[str, str, int]] = []

        async def play(self, game_id: str, move: str, *, turn: int) -> None:
            self.played.append((game_id, move, turn))

    async def _run_skip_finished() -> None:
        fake_bot = _FakeBot()
        finished_blitz = _make_game("blitz1", tl=0.0, base=60, finished=True)
        runner._session_mgr.update_game(finished_blitz)
        await runner._play_turn(fake_bot, blitz_low)
        assert fake_bot.played == []
        assert stub.seen_time_left == []

    asyncio.run(_run_skip_finished())
