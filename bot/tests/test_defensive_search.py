"""Regression tests for tactical defensive candidate expansion (Dec 19 verified cases)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from alphahive.core.state import GameState
from alphahive.core.types import Action, GameConfig
from alphahive_bot.model_engine import (
    AlphaHiveEngine,
    _check_opponent_mate_in_2,
    _tactical_defensive_actions,
)
from alphahive_bot.uhp import replay_history

_FIXTURE_PATH = Path(__file__).parent / "fixtures" / "defences_dec19.json"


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


def _load_cases() -> list[dict]:
    return json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", _load_cases(), ids=lambda c: c["game_id"])
def test_defensive_search_survives_verified_dec19_cases(case: dict) -> None:
    cfg = GameConfig.from_expansions(
        "mlp" if case["game_type"].upper() in ("MLP", "BASE+MLP") else "",
        tournament_rule_no_first_turn_queen=bool(case["tournament_queen_rule"]),
    )
    tracker = replay_history(case["history_before_decision"], config=cfg)
    state = tracker.state
    me = state.current_player
    legal = state.legal_actions()

    # Confirm tactical defensive generator includes the verified alternative
    escapes, other = _tactical_defensive_actions(state, legal, me)
    tactical_strs = {str(a) for a in escapes + other}
    assert case["alternative_action"] in tactical_strs

    # Find the played losing move (from played_line[0]) to bias MCTS toward the blunder
    played_tok = case["played_line"][0]
    played_str = f"{played_tok[0]} {played_tok[1]}".strip() if isinstance(played_tok, list) else str(played_tok)
    blunder_act: Action | None = None
    for act in legal:
        if tracker.format_action(act) == played_str:
            blunder_act = act
            break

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

    chosen, _stats = engine.choose_move(state, game_id=case["game_id"])
    assert chosen in legal

    # Chosen move must survive all forcing opponent replies for 2 turns
    status, refutation = _check_opponent_mate_in_2(
        state, chosen, me, deadline=time.perf_counter() + 5.0
    )
    assert status == "verified_safe", f"{case['game_id']}: chose {chosen}, status={status}, ref={refutation}"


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
    assert ChallengePolicy.should_accept(_ch(None), my_uid="me", active_games=0, realtime_paused=False, config=cfg) is False
