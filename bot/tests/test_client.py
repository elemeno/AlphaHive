"""Unit tests for the hivegame.com WebSocket client (`alphahive_bot.client`)."""

from __future__ import annotations

import asyncio
import io
import json
import urllib.error
from typing import Any

import pytest

from alphahive_bot import client as client_mod
from alphahive_bot.client import HiveBot, HiveError


class FakeSocket:
    def __init__(self, incoming: list[str] | tuple[str, ...] = ()) -> None:
        self.sent: list[str] = []
        self.closed = False
        self.options: dict[str, Any] = {}
        self._incoming = list(incoming)

    async def send(self, text: str) -> None:
        self.sent.append(text)

    async def recv(self) -> str:
        if not self._incoming:
            await asyncio.Event().wait()
        return self._incoming.pop(0)

    async def close(self) -> None:
        self.closed = True


def _ok(message: dict[str, Any]) -> str:
    return json.dumps({"Ok": message})


AUTHENTICATED = _ok({"Authenticated": {"username": "bot", "uid": "u-1"}})
ONLINE = _ok({"UserStatus": {"status": "Online", "username": "bot", "user": None}})
SNAPSHOT = _ok({"LobbySnapshot": {"urgent_games": []}})


def _bot_with(incoming: list[str] | tuple[str, ...] = ()) -> HiveBot:
    bot = HiveBot("tok")
    bot._socket = FakeSocket(incoming)
    return bot


def _frames(bot: HiveBot) -> list[Any]:
    return [json.loads(text) for text in bot._socket.sent]


def _connection_through(
    monkeypatch: pytest.MonkeyPatch,
    socket: FakeSocket,
) -> tuple[HiveBot, FakeSocket]:
    async def stub_connect(_url: str, **options: Any) -> FakeSocket:
        socket.options = options
        return socket

    monkeypatch.setattr(
        client_mod,
        "websockets",
        type("StubWebsockets", (), {"connect": staticmethod(stub_connect)}),
    )
    return HiveBot("tok"), socket


def _bot_connecting_through(
    monkeypatch: pytest.MonkeyPatch,
    incoming: list[str],
) -> HiveBot:
    bot, _ = _connection_through(monkeypatch, FakeSocket(incoming))
    return bot


async def _connected(
    monkeypatch: pytest.MonkeyPatch,
    incoming: list[str] | tuple[str, ...] = (),
) -> HiveBot:
    bot = _bot_connecting_through(monkeypatch, [AUTHENTICATED, *incoming])
    await bot.connect()
    return bot


def test_requests_wire_format() -> None:
    async def scenario() -> None:
        bot = _bot_with()
        await bot.play("abc", "wA1 -bQ")
        await bot.play("abc", "wA1 -bQ", turn=12)
        await bot.control("abc", "Resign", "White")
        await bot.join("abc")
        await bot.get_game("abc")
        await bot.get_pending_games()
        await bot.get_ongoing_games()
        await bot.get_username("someone")
        await bot.accept_challenge("xyz")
        await bot.create_challenge(
            rated=True,
            game_type="MLP",
            visibility="Public",
            opponent=None,
            color_choice="Random",
            time_mode="RealTime",
            time_base=300,
            time_increment=3,
            band_upper=None,
            band_lower=None,
        )

        assert _frames(bot) == [
            {"Game": {"game_id": "abc", "action": {"Play": "wA1 -bQ"}}},
            {
                "Game": {
                    "game_id": "abc",
                    "action": {"PlayAt": {"turn": 12, "notation": "wA1 -bQ"}},
                }
            },
            {"Game": {"game_id": "abc", "action": {"Control": {"Resign": "White"}}}},
            {"Game": {"game_id": "abc", "action": "Join"}},
            {"GetGame": "abc"},
            "GetPendingGames",
            "GetOngoingGames",
            {"GetUsername": "someone"},
            {"Challenge": {"Accept": "xyz"}},
            {
                "Challenge": {
                    "Create": {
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
                }
            },
        ]

    asyncio.run(scenario())


def test_auth_frame_and_envelope_unwrapping() -> None:
    async def scenario() -> None:
        bot = _bot_with([json.dumps({"Ok": {"LobbySnapshot": {"urgent_games": []}}})])
        await bot.send({"Auth": bot._token})
        assert _frames(bot) == [{"Auth": "tok"}]
        assert await bot._receive(bot._socket) == {"LobbySnapshot": {"urgent_games": []}}

    asyncio.run(scenario())


def test_refusal_is_yielded_not_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        refused = {
            "Game": {"game_id": "abc", "reason": "Invalid action: It is not this player's turn"}
        }
        bot = await _connected(
            monkeypatch,
            [json.dumps({"Err": refused}), _ok({"Game": {"Reaction": {}}})],
        )
        try:
            stream = bot.messages()
            assert await stream.__anext__() == {"Err": refused}
            assert await stream.__anext__() == {"Game": {"Reaction": {}}}
        finally:
            await bot.close()

    asyncio.run(scenario())


def test_auth_survives_traffic_arriving_before_ack(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        bot = _bot_connecting_through(
            monkeypatch,
            [ONLINE, _ok({"Ping": {"nonce": 7, "value": 1.0}}), AUTHENTICATED],
        )
        try:
            assert await bot.connect() == {"username": "bot", "uid": "u-1"}
            assert _frames(bot) == [{"Auth": "tok"}]
            first = await bot.messages().__anext__()
            assert first == {"UserStatus": {"status": "Online", "username": "bot", "user": None}}
        finally:
            await bot.close()

    asyncio.run(scenario())


def test_anonymous_snapshot_is_not_authentication(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        bot = _bot_connecting_through(monkeypatch, [SNAPSHOT, AUTHENTICATED])
        try:
            assert await bot.connect() == {"username": "bot", "uid": "u-1"}
            first = await bot.messages().__anext__()
            assert first == {"LobbySnapshot": {"urgent_games": []}}
        finally:
            await bot.close()

    asyncio.run(scenario())


def test_refused_token_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        bot = _bot_connecting_through(monkeypatch, [_ok({"Error": "Auth failed"})])
        with pytest.raises(HiveError):
            await bot.connect()

    asyncio.run(scenario())


def test_pings_are_skipped_and_not_answered(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        incoming = [
            json.dumps({"Ok": {"Ping": {"nonce": 7, "value": 1.0}}}),
            json.dumps({"Ok": {"Game": {"Reaction": {"kind": "move"}}}}),
        ]
        bot = await _connected(monkeypatch, incoming)
        try:
            first = await bot.messages().__anext__()
            assert first == {"Game": {"Reaction": {"kind": "move"}}}
            assert _frames(bot) == [{"Auth": "tok"}]
        finally:
            await bot.close()

    asyncio.run(scenario())


def test_socket_is_read_while_bot_is_busy(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        bot = await _connected(
            monkeypatch,
            [
                _ok({"Game": {"Reaction": {"kind": "move"}}}),
                _ok({"Ping": {"nonce": 0, "value": 0}}),
                _ok({"Ping": {"nonce": 0, "value": 0}}),
            ],
        )
        try:
            await bot.messages().__anext__()
            await asyncio.sleep(0.01)
            assert bot._socket._incoming == []
        finally:
            await bot.close()

    asyncio.run(scenario())


def test_dropped_connection_ends_message_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        class DroppingSocket(FakeSocket):
            async def recv(self) -> str:
                if self._incoming:
                    return self._incoming.pop(0)
                raise ConnectionError("gone")

        bot, _ = _connection_through(
            monkeypatch,
            DroppingSocket([AUTHENTICATED, _ok({"Game": {"Reaction": {}}})]),
        )
        await bot.connect()
        try:
            messages = bot.messages()
            assert await messages.__anext__() == {"Game": {"Reaction": {}}}
            for _ in range(2):
                with pytest.raises(ConnectionError):
                    await bot._next()
        finally:
            await bot.close()

    asyncio.run(scenario())


def test_refused_token_closes_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        bot, socket = _connection_through(monkeypatch, FakeSocket([_ok({"Error": "Auth failed"})]))
        with pytest.raises(HiveError):
            await bot.connect()
        assert socket.closed
        assert bot._socket is None
        assert bot._reader is None

    asyncio.run(scenario())


def test_failed_context_manager_closes_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        bot, socket = _connection_through(monkeypatch, FakeSocket([_ok({"Error": "Auth failed"})]))
        with pytest.raises(HiveError):
            async with bot:
                raise AssertionError("body must not run when authentication failed")
        assert socket.closed

    asyncio.run(scenario())


def test_cancelled_connect_closes_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        bot, socket = _connection_through(monkeypatch, FakeSocket())
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(bot.connect(), timeout=0.01)
        assert socket.closed
        assert bot._reader is None

    asyncio.run(scenario())


def test_large_frames_are_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        bot, socket = _connection_through(monkeypatch, FakeSocket([AUTHENTICATED]))
        try:
            await bot.connect()
            assert socket.options.get("max_size", 1 << 20) is None
        finally:
            await bot.close()

    asyncio.run(scenario())


def test_successful_connect_keeps_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        bot, socket = _connection_through(monkeypatch, FakeSocket([AUTHENTICATED]))
        try:
            await bot.connect()
            assert not socket.closed
        finally:
            await bot.close()

    asyncio.run(scenario())


def test_refused_login_keeps_servers_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    body = json.dumps({"success": False, "data": {"message": "Wrong password"}}).encode()

    def refuse(_request: Any) -> Any:
        raise urllib.error.HTTPError("url", 400, "Bad Request", {}, io.BytesIO(body))

    monkeypatch.setattr(client_mod.urllib.request, "urlopen", refuse)
    with pytest.raises(HiveError, match="Wrong password"):
        client_mod.fetch_token("bot@example.com", "nope")
