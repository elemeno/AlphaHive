"""Async unit and integration tests for `alphahive_bot.runner` and `alphahive_bot.cli`."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, AsyncIterator

import pytest

from alphahive.core.types import ActionType
from alphahive_bot.cli import _build_config, build_parser
from alphahive_bot.client import HiveError
from alphahive_bot.config import BotConfig
from alphahive_bot.model_engine import MoveStats
from alphahive_bot.runner import BotRunner, ChallengePolicy


def _make_config(**overrides: Any) -> BotConfig:
    defaults: dict[str, Any] = {
        "model_path": Path("model.pt"),
        "email": "bot@example.com",
        "password": "secret",
        "host": "hivegame.com",
        "secure": True,
        "game_types": ("Base", "MLP"),
        "accept_direct": True,
        "accept_public": False,
        "allow_users": (),
        "accept_rated": True,
        "accept_unrated": True,
        "accept_realtime": True,
        "accept_correspondence": True,
        "accept_untimed": True,
        "min_time_base": 60,
        "max_time_base": 3600,
        "max_concurrent_games": 2,
        "post_challenge": False,
        "challenge_game_type": "Base",
        "challenge_rated": False,
        "challenge_time_mode": "RealTime",
        "challenge_time_base": 300,
        "challenge_time_increment": 3,
        "challenge_color_choice": "Random",
    }
    defaults.update(overrides)
    return BotConfig(**defaults)


def _make_game(
    *,
    game_id: str = "g1",
    turn: int = 0,
    finished: bool = False,
    game_type: str = "Base",
    current_player_id: str = "bot-uid",
    white_uid: str = "bot-uid",
    black_uid: str = "opp-uid",
    history: list[list[str]] | None = None,
    time_mode: str = "RealTime",
    time_base: int | None = 300,
    time_increment: int | None = 3,
    rated: bool = False,
) -> dict[str, Any]:
    return {
        "id": game_id,
        "turn": turn,
        "finished": finished,
        "game_type": game_type,
        "tournament_queen_rule": False,
        "current_player_id": current_player_id,
        "white_player": {"uid": white_uid, "username": "alphahive"},
        "black_player": {"uid": black_uid, "username": "opponent"},
        "history": history if history is not None else [],
        "time_mode": time_mode,
        "time_base": time_base,
        "time_increment": time_increment,
        "white_time_left": {"secs": 295, "nanos": 0},
        "black_time_left": {"secs": 300, "nanos": 0},
        "rated": rated,
    }


def _make_challenge(
    *,
    cid: str = "ch-1",
    challenger_uid: str = "opp-uid",
    challenger_username: str = "Alice",
    opponent_uid: str | None = "bot-uid",
    visibility: str = "Direct",
    game_type: str = "Base",
    rated: bool = False,
    time_mode: str = "RealTime",
    time_base: int | None = 300,
    time_increment: int | None = 3,
) -> dict[str, Any]:
    return {
        "id": cid,
        "challenger": {"uid": challenger_uid, "username": challenger_username},
        "opponent": {"uid": opponent_uid, "username": "alphahive"} if opponent_uid else None,
        "visibility": visibility,
        "game_type": game_type,
        "rated": rated,
        "time_mode": time_mode,
        "time_base": time_base,
        "time_increment": time_increment,
    }


class FakeEngine:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def choose_move(
        self,
        state: Any,
        *,
        time_left_s: float | None = None,
        increment_s: float | None = None,
        time_mode: str = "RealTime",
    ) -> tuple[Any, MoveStats]:
        actions = [a for a in state.legal_actions() if a.action_type != ActionType.PASS]
        action = actions[0]
        self.calls.append(
            {
                "ply": state.ply,
                "time_left_s": time_left_s,
                "increment_s": increment_s,
                "time_mode": time_mode,
            }
        )
        return action, MoveStats(
            action=action,
            simulations=16,
            elapsed_s=0.01,
            q_value=0.05,
            top_moves=[],
        )


class FakeBot:
    def __init__(
        self,
        token: str,
        host: str = "hivegame.com",
        secure: bool = True,
        *,
        account: dict[str, Any] | None = None,
        incoming: list[dict[str, Any] | Exception] | None = None,
    ) -> None:
        self.token = token
        self.host = host
        self.secure = secure
        self.account = account or {"uid": "bot-uid", "username": "alphahive"}
        self.queue: asyncio.Queue[dict[str, Any] | Exception] = asyncio.Queue()
        for item in incoming or []:
            self.queue.put_nowait(item)

        self.connected = False
        self.closed = False
        self.plays: list[tuple[str, str, int | None]] = []
        self.controls: list[tuple[str, str, str]] = []
        self.accepted_challenges: list[str] = []
        self.created_challenges: list[dict[str, Any]] = []
        self.deleted_challenges: list[list[str]] = []
        self.requested_ongoing = 0
        self.requested_pending = 0
        self.requested_resync = 0
        self.play_event = asyncio.Event()
        self.control_event = asyncio.Event()
        self.accept_event = asyncio.Event()
        self.create_event = asyncio.Event()

    async def connect(self) -> dict[str, Any]:
        self.connected = True
        return self.account

    async def close(self) -> None:
        self.closed = True

    async def get_ongoing_games(self) -> None:
        self.requested_ongoing += 1

    async def get_pending_games(self) -> None:
        self.requested_pending += 1

    async def resync(self) -> None:
        self.requested_resync += 1

    async def play(self, game_id: str, notation: str, turn: int | None = None) -> None:
        self.plays.append((game_id, notation, turn))
        self.play_event.set()

    async def control(self, game_id: str, control: str, color: str) -> None:
        self.controls.append((game_id, control, color))
        self.control_event.set()

    async def accept_challenge(self, challenge_id: str) -> None:
        self.accepted_challenges.append(challenge_id)
        self.accept_event.set()

    async def create_challenge(self, **details: Any) -> None:
        self.created_challenges.append(details)
        self.create_event.set()

    async def delete_challenges(self, challenge_ids: Any) -> None:
        self.deleted_challenges.append(list(challenge_ids))

    async def messages(self) -> AsyncIterator[dict[str, Any]]:
        while True:
            item = await self.queue.get()
            if isinstance(item, Exception):
                raise item
            yield item


# ---------------------------------------------------------------------------
# ChallengePolicy tests
# ---------------------------------------------------------------------------


def test_challenge_policy_direct_and_public_filtering() -> None:
    cfg = _make_config(
        game_types=("MLP",),
        accept_direct=True,
        accept_public=True,
        accept_rated=True,
        accept_unrated=False,
        min_time_base=180,
        max_time_base=600,
        allow_users=("Alice",),
        max_concurrent_games=2,
    )

    # Matching direct challenge
    ch = _make_challenge(
        visibility="Direct",
        opponent_uid="bot-uid",
        challenger_username="alice",
        game_type="MLP",
        rated=True,
        time_base=300,
    )
    assert ChallengePolicy.should_accept(
        ch, my_uid="bot-uid", active_games=1, realtime_paused=False, config=cfg
    )

    # Own challenge is always rejected
    own = _make_challenge(
        challenger_uid="bot-uid",
        visibility="Public",
        opponent_uid=None,
        game_type="MLP",
        rated=True,
        time_base=300,
    )
    assert not ChallengePolicy.should_accept(
        own, my_uid="bot-uid", active_games=0, realtime_paused=False, config=cfg
    )

    # At max_concurrent_games
    assert not ChallengePolicy.should_accept(
        ch, my_uid="bot-uid", active_games=2, realtime_paused=False, config=cfg
    )

    # Realtime paused
    assert not ChallengePolicy.should_accept(
        ch, my_uid="bot-uid", active_games=0, realtime_paused=True, config=cfg
    )

    # Wrong game_type
    assert not ChallengePolicy.should_accept(
        _make_challenge(game_type="Base", rated=True, challenger_username="alice"),
        my_uid="bot-uid",
        active_games=0,
        realtime_paused=False,
        config=cfg,
    )

    # Unrated when accept_unrated=False
    assert not ChallengePolicy.should_accept(
        _make_challenge(game_type="MLP", rated=False, challenger_username="alice"),
        my_uid="bot-uid",
        active_games=0,
        realtime_paused=False,
        config=cfg,
    )

    # Out-of-range time_base
    assert not ChallengePolicy.should_accept(
        _make_challenge(game_type="MLP", rated=True, time_base=60, challenger_username="alice"),
        my_uid="bot-uid",
        active_games=0,
        realtime_paused=False,
        config=cfg,
    )

    # Disallowed user
    assert not ChallengePolicy.should_accept(
        _make_challenge(game_type="MLP", rated=True, challenger_username="bob"),
        my_uid="bot-uid",
        active_games=0,
        realtime_paused=False,
        config=cfg,
    )

    # Direct challenge addressed to someone else
    assert not ChallengePolicy.should_accept(
        _make_challenge(
            visibility="Direct",
            opponent_uid="other-uid",
            game_type="MLP",
            rated=True,
            challenger_username="alice",
        ),
        my_uid="bot-uid",
        active_games=0,
        realtime_paused=False,
        config=cfg,
    )

    # Private challenge is always rejected
    assert not ChallengePolicy.should_accept(
        _make_challenge(
            visibility="Private",
            opponent_uid=None,
            game_type="MLP",
            rated=True,
            challenger_username="alice",
        ),
        my_uid="bot-uid",
        active_games=0,
        realtime_paused=False,
        config=cfg,
    )


def test_build_open_challenge_payload_enforces_server_rules() -> None:
    mlp_rated = ChallengePolicy.build_open_challenge_payload(
        _make_config(
            challenge_game_type="MLP",
            challenge_rated=True,
            challenge_time_mode="RealTime",
            challenge_time_base=300,
            challenge_time_increment=3,
            challenge_color_choice="Random",
        )
    )
    assert mlp_rated == {
        "rated": True,
        "game_type": "MLP",
        "visibility": "Public",
        "opponent": None,
        "color_choice": "Random",
        "time_mode": "RealTime",
        "time_base": 300,
        "time_increment": 3,
        "band_upper": None,
        "band_lower": None,
    }

    untimed = ChallengePolicy.build_open_challenge_payload(
        _make_config(
            challenge_game_type="Base",
            challenge_rated=False,
            challenge_time_mode="Untimed",
            challenge_time_base=300,
            challenge_time_increment=3,
        )
    )
    assert untimed["time_base"] is None
    assert untimed["time_increment"] is None

    with pytest.raises(ValueError, match="MLP"):
        ChallengePolicy.build_open_challenge_payload(
            _make_config(challenge_game_type="Base", challenge_rated=True)
        )

    with pytest.raises(ValueError, match="Untimed"):
        ChallengePolicy.build_open_challenge_payload(
            _make_config(
                challenge_game_type="MLP",
                challenge_rated=True,
                challenge_time_mode="Untimed",
            )
        )


# ---------------------------------------------------------------------------
# BotRunner tests
# ---------------------------------------------------------------------------


def test_runner_captures_uid_and_plays_reaction_and_urgent() -> None:
    async def scenario() -> None:
        bot = FakeBot("tok-1")
        engine = FakeEngine()
        runner = BotRunner(
            _make_config(),
            engine,
            bot_factory=lambda token, host, secure: bot,
            token_fetcher=lambda e, p, h, s: "tok-1",
        )
        stop = asyncio.Event()
        task = asyncio.create_task(runner.run_once(stop_event=stop))

        # Game.Urgent at turn 0 (empty board, White to move -> bot-uid)
        bot.queue.put_nowait({"Game": {"Urgent": [_make_game(game_id="g1", turn=0)]}})
        await asyncio.wait_for(bot.play_event.wait(), timeout=2.0)

        assert runner.my_uid == "bot-uid"
        assert runner.my_username == "alphahive"
        assert bot.requested_ongoing == 1
        assert bot.requested_pending == 1
        assert bot.requested_resync == 1
        assert len(bot.plays) == 1
        game_id, move0, turn0 = bot.plays[0]
        assert game_id == "g1"
        assert turn0 == 0
        assert " " not in move0  # ply 0 is just the piece label

        # Opponent replies at turn 1 -> Game.Reaction arrives at turn 2, bot's turn again
        bot.play_event.clear()
        bot.queue.put_nowait(
            {
                "Game": {
                    "Reaction": {
                        "game": _make_game(
                            game_id="g1",
                            turn=2,
                            history=[[move0, ""], ["bA1", f"{move0}-"]],
                        )
                    }
                }
            }
        )
        await asyncio.wait_for(bot.play_event.wait(), timeout=2.0)

        assert len(bot.plays) == 2
        assert bot.plays[1][0] == "g1"
        assert bot.plays[1][2] == 2

        stop.set()
        await asyncio.wait_for(task, timeout=2.0)
        assert bot.closed

    asyncio.run(scenario())


def test_runner_shutout_turn_plus_two_and_err_game_recovery() -> None:
    async def scenario() -> None:
        bot = FakeBot("tok-1")
        engine = FakeEngine()
        runner = BotRunner(
            _make_config(),
            engine,
            bot_factory=lambda token, host, secure: bot,
            token_fetcher=lambda e, p, h, s: "tok-1",
        )
        stop = asyncio.Event()
        task = asyncio.create_task(runner.run_once(stop_event=stop))

        # First play at turn 0
        bot.queue.put_nowait({"Game": {"Urgent": [_make_game(game_id="g-shut", turn=0)]}})
        await asyncio.wait_for(bot.play_event.wait(), timeout=2.0)
        move0 = bot.plays[0][1]

        # Server returns Err.Game on turn 0 -> clears submitted/in_flight so turn 0 can be retried
        bot.play_event.clear()
        bot.queue.put_nowait(
            {"Err": {"Game": {"game_id": "g-shut", "reason": "Unable to complete request"}}}
        )
        bot.queue.put_nowait({"Game": {"Fetched": _make_game(game_id="g-shut", turn=0)}})
        await asyncio.wait_for(bot.play_event.wait(), timeout=2.0)
        assert len(bot.plays) == 2
        assert bot.plays[1][2] == 0

        # Shutout reaction: turn jumped by +2 (0 -> 2), history ends with ["pass", ""],
        # current_player_id is still bot-uid -> runner immediately plays turn 2!
        bot.play_event.clear()
        bot.queue.put_nowait(
            {
                "Game": {
                    "Reaction": {
                        "game": _make_game(
                            game_id="g-shut",
                            turn=2,
                            current_player_id="bot-uid",
                            history=[[move0, ""], ["pass", ""]],
                        )
                    }
                }
            }
        )
        await asyncio.wait_for(bot.play_event.wait(), timeout=2.0)
        assert len(bot.plays) == 3
        assert bot.plays[2][2] == 2

        stop.set()
        await asyncio.wait_for(task, timeout=2.0)

    asyncio.run(scenario())
def test_runner_accepts_direct_and_filters_public_challenges() -> None:
    async def scenario() -> None:
        bot = FakeBot("tok-1")
        engine = FakeEngine()
        cfg = _make_config(
            accept_direct=True,
            accept_public=True,
            game_types=("MLP",),
            allow_users=("Alice",),
            max_concurrent_games=2,
        )
        runner = BotRunner(
            cfg,
            engine,
            bot_factory=lambda token, host, secure: bot,
            token_fetcher=lambda e, p, h, s: "tok-1",
        )
        stop = asyncio.Event()
        task = asyncio.create_task(runner.run_once(stop_event=stop))

        # Direct challenge from Alice (MLP) -> should accept
        bot.queue.put_nowait(
            {
                "Challenge": {
                    "Direct": _make_challenge(
                        cid="ch-direct",
                        visibility="Direct",
                        opponent_uid="bot-uid",
                        challenger_username="alice",
                        game_type="MLP",
                    )
                }
            }
        )
        # Public challenge from Bob -> filtered out by allow_users
        bot.queue.put_nowait(
            {
                "Challenge": {
                    "Created": _make_challenge(
                        cid="ch-bob",
                        visibility="Public",
                        opponent_uid=None,
                        challenger_username="bob",
                        game_type="MLP",
                    )
                }
            }
        )
        # Public challenge from Alice (Base) -> filtered out by game_types
        bot.queue.put_nowait(
            {
                "Challenge": {
                    "Created": _make_challenge(
                        cid="ch-base",
                        visibility="Public",
                        opponent_uid=None,
                        challenger_username="alice",
                        game_type="Base",
                    )
                }
            }
        )

        await asyncio.wait_for(bot.accept_event.wait(), timeout=2.0)
        await asyncio.sleep(0.02)
        assert bot.accepted_challenges == ["ch-direct"]

        stop.set()
        await asyncio.wait_for(task, timeout=2.0)

    asyncio.run(scenario())
def test_runner_posts_open_challenge_and_cleans_up_on_shutdown() -> None:
    async def scenario() -> None:
        bot = FakeBot("tok-1")
        engine = FakeEngine()
        cfg = _make_config(
            post_challenge=True,
            challenge_game_type="Base",
            challenge_rated=False,
            challenge_time_mode="RealTime",
            challenge_time_base=300,
            challenge_time_increment=3,
        )
        runner = BotRunner(
            cfg,
            engine,
            bot_factory=lambda token, host, secure: bot,
            token_fetcher=lambda e, p, h, s: "tok-1",
        )
        stop = asyncio.Event()
        task = asyncio.create_task(runner.run_once(stop_event=stop))

        # LobbySnapshot with no challenges triggers posting our open challenge
        bot.queue.put_nowait({"LobbySnapshot": {"urgent_games": [], "challenges": []}})
        await asyncio.wait_for(bot.create_event.wait(), timeout=2.0)
        assert len(bot.created_challenges) == 1
        assert bot.created_challenges[0]["game_type"] == "Base"
        assert bot.created_challenges[0]["visibility"] == "Public"

        # Server broadcasts our created challenge
        bot.queue.put_nowait(
            {
                "Challenge": {
                    "Created": _make_challenge(
                        cid="my-ch-1",
                        challenger_uid="bot-uid",
                        challenger_username="alphahive",
                        opponent_uid=None,
                        visibility="Public",
                        game_type="Base",
                    )
                }
            }
        )
        await asyncio.sleep(0.02)

        # Graceful shutdown deletes our open challenge
        stop.set()
        await asyncio.wait_for(task, timeout=2.0)
        assert bot.deleted_challenges == [["my-ch-1"]]

    asyncio.run(scenario())


def test_runner_reconnects_with_fresh_token_after_drop() -> None:
    async def scenario() -> None:
        tokens_fetched: list[str] = []
        bots: list[FakeBot] = []
        stop = asyncio.Event()

        def fake_fetch_token(email: str, password: str, host: str, secure: bool) -> str:
            tok = f"tok-{len(tokens_fetched) + 1}"
            tokens_fetched.append(tok)
            return tok

        def fake_bot_factory(token: str, host: str, secure: bool) -> FakeBot:
            if len(bots) == 0:
                # First connection drops immediately with ConnectionError
                b = FakeBot(token, host, secure, incoming=[ConnectionError("socket dropped")])
            else:
                # Second connection succeeds and receives a game, then we stop
                b = FakeBot(
                    token,
                    host,
                    secure,
                    incoming=[{"Game": {"Urgent": [_make_game(game_id="g-reconn", turn=0)]}}],
                )
            bots.append(b)
            return b

        runner = BotRunner(
            _make_config(),
            FakeEngine(),
            bot_factory=fake_bot_factory,
            token_fetcher=fake_fetch_token,
            initial_backoff_s=0.01,
            max_backoff_s=0.05,
        )

        task = asyncio.create_task(runner.run_forever(stop_event=stop))
        while len(bots) < 2:
            await asyncio.sleep(0.01)
        await asyncio.wait_for(bots[1].play_event.wait(), timeout=2.0)
        stop.set()
        await asyncio.wait_for(task, timeout=2.0)

        assert tokens_fetched == ["tok-1", "tok-2"]
        assert bots[0].closed
        assert bots[1].closed
        assert len(bots[1].plays) == 1
        assert bots[1].plays[0][0] == "g-reconn"

    asyncio.run(scenario())


def test_runner_does_not_tight_loop_on_fatal_hive_error() -> None:
    async def scenario() -> None:
        fetch_count = 0

        def bad_token_fetcher(email: str, password: str, host: str, secure: bool) -> str:
            nonlocal fetch_count
            fetch_count += 1
            raise HiveError("Wrong password")

        runner = BotRunner(
            _make_config(),
            FakeEngine(),
            token_fetcher=bad_token_fetcher,
            initial_backoff_s=0.01,
        )
        with pytest.raises(HiveError, match="Wrong password"):
            await runner.run_forever()
        assert fetch_count == 1

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------


def test_cli_parser_and_config_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HIVEGAME_EMAIL", raising=False)
    monkeypatch.delenv("HIVEGAME_PASSWORD", raising=False)
    monkeypatch.delenv("HIVEGAME_HOST", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "HIVEGAME_EMAIL=envbot@example.com\n"
        "HIVEGAME_PASSWORD=envpass\n"
        "HIVEGAME_HOST=staging.hivegame.com\n",
        encoding="utf-8",
    )

    parser = build_parser()
    args = parser.parse_args(
        [
            "--env-file",
            str(env_file),
            "--model",
            str(tmp_path / "ckpt.pt"),
            "--sims",
            "120",
            "--game-types",
            "MLP",
            "--rated-only",
            "--no-accept-direct",
            "--accept-public",
            "--allow-users",
            "Alice,Bob",
            "--post-challenge",
            "--challenge-game-type",
            "MLP",
            "--challenge-rated",
        ]
    )
    cfg = _build_config(args)
    assert cfg.email == "envbot@example.com"
    assert cfg.password == "envpass"
    assert cfg.host == "staging.hivegame.com"
    assert cfg.sims == 120
    assert cfg.game_types == ("MLP",)
    assert cfg.accept_rated is True
    assert cfg.accept_unrated is False
    assert cfg.accept_direct is False
    assert cfg.accept_public is True
    assert cfg.allow_users == ("Alice", "Bob")
    assert cfg.post_challenge is True
    assert cfg.challenge_rated is True
    assert cfg.not_started_timeout_s == 300.0


def test_runner_auto_aborts_stale_not_started_game() -> None:
    async def scenario() -> None:
        bot = FakeBot("tok-1")
        engine = FakeEngine()
        runner = BotRunner(
            _make_config(not_started_timeout_s=0.05),
            engine,
            bot_factory=lambda token, host, secure: bot,
            token_fetcher=lambda e, p, h, s: "tok-1",
        )
        stop = asyncio.Event()
        task = asyncio.create_task(runner.run_once(stop_event=stop))

        # 1) Correspondence game stuck at turn 0 waiting on opponent -> NOT aborted
        bot.queue.put_nowait(
            {
                "Game": {
                    "Ongoing": [
                        _make_game(
                            game_id="g-corr",
                            turn=0,
                            white_uid="opp-uid",
                            black_uid="bot-uid",
                            current_player_id="opp-uid",
                            time_mode="Correspondence",
                        )
                    ]
                }
            }
        )
        # 2) RealTime game stuck at turn 0 waiting on opponent -> auto-aborted as Black
        bot.queue.put_nowait(
            {
                "Game": {
                    "Reaction": {
                        "game_id": "g-stale",
                        "game": _make_game(
                            game_id="g-stale",
                            turn=0,
                            white_uid="opp-uid",
                            black_uid="bot-uid",
                            current_player_id="opp-uid",
                            time_mode="RealTime",
                        ),
                    }
                }
            }
        )
        await asyncio.wait_for(bot.control_event.wait(), timeout=2.0)
        assert bot.controls == [("g-stale", "Abort", "Black")]

        # 3) RealTime game where opponent moves before timeout -> timer cancelled, no abort
        bot.control_event.clear()
        bot.queue.put_nowait(
            {
                "Game": {
                    "Reaction": {
                        "game_id": "g-ok",
                        "game": _make_game(
                            game_id="g-ok",
                            turn=0,
                            white_uid="opp-uid",
                            black_uid="bot-uid",
                            current_player_id="opp-uid",
                            time_mode="RealTime",
                        ),
                    }
                }
            }
        )
        await asyncio.sleep(0.01)
        bot.queue.put_nowait(
            {
                "Game": {
                    "Reaction": {
                        "game_id": "g-ok",
                        "game": _make_game(
                            game_id="g-ok",
                            turn=2,
                            white_uid="opp-uid",
                            black_uid="bot-uid",
                            current_player_id="opp-uid",
                            history=[["wA1", ""], ["bQ", "wA1-"]],
                            time_mode="RealTime",
                        ),
                    }
                }
            }
        )
        await asyncio.sleep(0.1)
        assert bot.controls == [("g-stale", "Abort", "Black")]

        stop.set()
        await asyncio.wait_for(task, timeout=2.0)

    asyncio.run(scenario())


def test_realtime_only_and_max_time_increment_filter_slow_games(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HIVEGAME_EMAIL", "bot@example.com")
    monkeypatch.setenv("HIVEGAME_PASSWORD", "pw")
    parser = build_parser()
    args = parser.parse_args(
        [
            "--model",
            str(tmp_path / "ckpt.pt"),
            "--accept-public",
            "--realtime-only",
            "--min-time-base",
            "180",
            "--max-time-base",
            "600",
            "--max-time-increment",
            "10",
        ]
    )
    cfg = _build_config(args)
    assert cfg.accept_correspondence is False
    assert cfg.accept_untimed is False
    assert cfg.max_time_increment == 10

    # 3+3, 5+4, 10+10 are accepted
    for base, inc in ((180, 3), (300, 4), (600, 10)):
        assert ChallengePolicy.should_accept(
            _make_challenge(visibility="Public", opponent_uid=None, time_base=base, time_increment=inc),
            my_uid="bot-uid",
            active_games=0,
            realtime_paused=False,
            config=cfg,
        )

    # Slow 20+20, 10+30, Correspondence, and Untimed are rejected
    for kwargs in (
        {"time_base": 1200, "time_increment": 20},
        {"time_base": 600, "time_increment": 30},
        {"time_mode": "Correspondence", "time_base": None, "time_increment": 86400},
        {"time_mode": "Untimed", "time_base": None, "time_increment": None},
    ):
        assert not ChallengePolicy.should_accept(
            _make_challenge(visibility="Public", opponent_uid=None, **kwargs),
            my_uid="bot-uid",
            active_games=0,
            realtime_paused=False,
            config=cfg,
        )
