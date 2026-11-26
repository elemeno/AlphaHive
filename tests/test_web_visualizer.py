"""Unit & integration tests for the AlphaHive web visualizer."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest

from alphahive.core.state import GameState
from alphahive.core.types import Action, PieceType
from alphahive.web.serializer import action_from_dict, action_to_dict, serialize_state
from alphahive.web.server import HiveVisualizerSession, create_server


class TestSerializer:
    def test_action_round_trip(self) -> None:
        actions = [
            Action.place(PieceType.QUEEN, (0, 0)),
            Action.move((0, 0), (1, -1)),
            Action.pass_turn(),
        ]
        for act in actions:
            assert action_from_dict(action_to_dict(act)) == act

    def test_serialize_state_includes_graph_and_legal_actions(self) -> None:
        state = GameState()
        payload = serialize_state(state)
        assert payload["ply"] == 0
        assert payload["current_player"] == "WHITE"
        assert len(payload["nodes"]) == 1
        assert len(payload["legal_actions"]) == 5


class TestVisualizerServer:
    def test_http_endpoints_end_to_end(self) -> None:
        session = HiveVisualizerSession()
        server = create_server(host="127.0.0.1", port=0, session=session)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        base = f"http://127.0.0.1:{port}"
        try:
            # 1) HTML page
            with urllib.request.urlopen(f"{base}/") as resp:
                html = resp.read().decode("utf-8")
                assert resp.status == 200
                assert "AlphaHive" in html
                assert 'name="color-scheme"' in html

            # 2) Initial state
            with urllib.request.urlopen(f"{base}/api/state") as resp:
                data = json.loads(resp.read().decode("utf-8"))
                assert data["ply"] == 0
                assert not data["can_undo"]
                assert len(data["eval_history"]) == 1

            # 3) Apply PLACE action
            req = urllib.request.Request(
                f"{base}/api/action",
                data=json.dumps(action_to_dict(Action.place(PieceType.QUEEN, (0, 0)))).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                assert data["ply"] == 1
                assert data["current_player"] == "BLACK"
                assert data["can_undo"]
                assert len(data["eval_history"]) == 2

            # 4) AI Move (MCTS)
            req = urllib.request.Request(
                f"{base}/api/ai-move",
                data=json.dumps({"agent": "mcts", "sims": 15}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                assert data["ply"] == 2
                assert data["ai_info"]["agent"] == "mcts"
                assert len(data["ai_info"]["top_moves"]) >= 1

            # 5) Undo
            req = urllib.request.Request(f"{base}/api/undo", data=b"{}", method="POST")
            with urllib.request.urlopen(req) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                assert data["ply"] == 1

            # 6) Invalid action returns HTTP 400
            bad_req = urllib.request.Request(
                f"{base}/api/action",
                data=json.dumps(action_to_dict(Action.place(PieceType.QUEEN, (5, 5)))).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(bad_req)
            assert exc_info.value.code == 400

            # 7) Reset
            req = urllib.request.Request(f"{base}/api/reset", data=b"{}", method="POST")
            with urllib.request.urlopen(req) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                assert data["ply"] == 0
        finally:
            server.shutdown()
            server.server_close()
