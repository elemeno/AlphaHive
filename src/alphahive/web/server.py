"""Lightweight local web server for the AlphaHive interactive visualizer."""

from __future__ import annotations

import argparse
import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from alphahive.core.state import GameState
from alphahive.core.types import Action, Color, GameConfig
from alphahive.engine.agents import HeuristicAgent, RandomAgent, evaluate_heuristic
from alphahive.mcts.evaluator import HeuristicEvaluator
from alphahive.mcts.search import MCTS, MCTSConfig
from alphahive.nn.evaluator import NeuralEvaluator
from alphahive.nn.model import HiveGNN
from alphahive.training.trainer import load_checkpoint
from alphahive.web.serializer import action_from_dict, action_to_dict, serialize_state

_INDEX_HTML_PATH = Path(__file__).with_name("index.html")


class HiveVisualizerSession:
    """Thread-safe game session backing the web visualizer."""

    def __init__(
        self,
        config: GameConfig | None = None,
        *,
        neural_model: HiveGNN | None = None,
        checkpoint_label: str | None = None,
        checkpoint_path: str | Path | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._config: GameConfig = config or GameConfig()
        self._history: list[GameState] = [GameState(self._config)]
        self._last_action: Action | None = None
        self._last_ai_info: dict[str, Any] | None = None
        self._neural_evaluator: NeuralEvaluator | None = (
            NeuralEvaluator(neural_model, device="cpu") if neural_model is not None else None
        )
        self._checkpoint_label: str | None = checkpoint_label
        self._checkpoint_path: Path | None = Path(checkpoint_path) if checkpoint_path else None
        self._eval_history: list[dict[str, Any]] = [self._compute_eval_point(self._history[0])]

    def _compute_eval_point(self, state: GameState) -> dict[str, Any]:
        heur_w = round(evaluate_heuristic(state, Color.WHITE), 4)
        gnn_w: float | None = None
        if self._neural_evaluator is not None:
            if state.is_terminal:
                gnn_w = heur_w
            else:
                _, val_cur = self._neural_evaluator.evaluate(state, state.legal_actions())
                gnn_w = round(val_cur if state.current_player is Color.WHITE else -val_cur, 4)
        return {"ply": state.ply, "heuristic": heur_w, "neural": gnn_w}

    def reload_checkpoint(self) -> dict[str, Any]:
        """Hot-reload weights from ``self._checkpoint_path`` (e.g. while training runs)."""
        with self._lock:
            if self._checkpoint_path is None or not self._checkpoint_path.exists():
                raise ValueError("No checkpoint file available to reload")
            model, payload = load_checkpoint(self._checkpoint_path, device="cpu")
            self._neural_evaluator = NeuralEvaluator(model, device="cpu")
            self._checkpoint_label = (
                f"{self._checkpoint_path.name} (iter {payload.get('iteration', '?')})"
            )
            self._eval_history = [self._compute_eval_point(s) for s in self._history]
            return self._snapshot_unlocked()

    @property
    def state(self) -> GameState:
        return self._history[-1]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_unlocked()

    def reset(
        self,
        *,
        tournament_rule: bool = False,
        expansions: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            exp = self._config.expansion_code if expansions is None else expansions
            self._config = GameConfig.from_expansions(
                exp,
                tournament_rule_no_first_turn_queen=tournament_rule,
            )
            self._history = [GameState(self._config)]
            self._last_action = None
            self._last_ai_info = None
            self._eval_history = [self._compute_eval_point(self._history[0])]
            return self._snapshot_unlocked()

    def undo(self) -> dict[str, Any]:
        with self._lock:
            if len(self._history) > 1:
                self._history.pop()
                self._eval_history.pop()
                self._last_action = None
                self._last_ai_info = None
            return self._snapshot_unlocked()

    def apply_action(self, action_data: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            action = action_from_dict(action_data)
            nxt = self.state.clone()
            nxt.apply_action(action, validate=True)
            self._history.append(nxt)
            self._eval_history.append(self._compute_eval_point(nxt))
            self._last_action = action
            self._last_ai_info = None
            return self._snapshot_unlocked()

    def ai_move(self, *, agent_kind: str = "mcts", sims: int = 50) -> dict[str, Any]:
        with self._lock:
            if self.state.is_terminal:
                return self._snapshot_unlocked()

            ai_info: dict[str, Any] = {"agent": agent_kind, "sims": sims}
            if agent_kind == "random":
                action = RandomAgent().select_action(self.state)
            elif agent_kind == "heuristic":
                action = HeuristicAgent(epsilon=0.0).select_action(self.state)
            elif agent_kind == "alphazero":
                if self._neural_evaluator is None:
                    raise ValueError("No AlphaZero checkpoint loaded (launch server with --checkpoint)")
                clamped_sims = max(5, min(500, int(sims)))
                mcts = MCTS(
                    evaluator=self._neural_evaluator,
                    config=MCTSConfig(num_simulations=clamped_sims, c_puct=1.5, temperature=0.0),
                )
                action, pi, root = mcts.search(self.state)
                top = sorted(pi.items(), key=lambda kv: kv[1], reverse=True)[:5]
                ai_info["top_moves"] = [
                    {
                        "label": str(act),
                        "prob": round(prob, 3),
                        "visits": root.children[act].visit_count,
                        "q": round(root.children[act].q_value, 3),
                    }
                    for act, prob in top
                ]
            else:
                clamped_sims = max(5, min(500, int(sims)))
                mcts = MCTS(
                    evaluator=HeuristicEvaluator(),
                    config=MCTSConfig(num_simulations=clamped_sims, c_puct=1.5, temperature=0.0),
                )
                action, pi, root = mcts.search(self.state)
                top = sorted(pi.items(), key=lambda kv: kv[1], reverse=True)[:5]
                ai_info["top_moves"] = [
                    {
                        "label": str(act),
                        "prob": round(prob, 3),
                        "visits": root.children[act].visit_count,
                        "q": round(root.children[act].q_value, 3),
                    }
                    for act, prob in top
                ]

            nxt = self.state.clone()
            nxt.apply_action(action, validate=True)
            self._history.append(nxt)
            self._eval_history.append(self._compute_eval_point(nxt))
            self._last_action = action
            self._last_ai_info = ai_info
            return self._snapshot_unlocked()

    def _snapshot_unlocked(self) -> dict[str, Any]:
        payload = serialize_state(self.state)
        payload["can_undo"] = len(self._history) > 1
        payload["last_action"] = (
            action_to_dict(self._last_action) if self._last_action is not None else None
        )
        payload["ai_info"] = self._last_ai_info
        payload["has_alphazero"] = self._neural_evaluator is not None
        payload["checkpoint_label"] = self._checkpoint_label
        payload["can_reload_checkpoint"] = (
            self._checkpoint_path is not None and self._checkpoint_path.exists()
        )
        payload["eval_history"] = self._eval_history
        return payload


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    session: HiveVisualizerSession | None = None,
) -> ThreadingHTTPServer:
    """Create a configured ``ThreadingHTTPServer`` serving the AlphaHive visualizer."""
    active_session = session or HiveVisualizerSession()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/?"):
                html = _INDEX_HTML_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if self.path == "/api/state":
                self._send_json(HTTPStatus.OK, active_session.snapshot())
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            try:
                body = self._read_json()
                if self.path == "/api/action":
                    self._send_json(HTTPStatus.OK, active_session.apply_action(body))
                elif self.path == "/api/ai-move":
                    self._send_json(
                        HTTPStatus.OK,
                        active_session.ai_move(
                            agent_kind=str(body.get("agent", "mcts")),
                            sims=int(body.get("sims", 50)),
                        ),
                    )
                elif self.path == "/api/reset":
                    self._send_json(
                        HTTPStatus.OK,
                        active_session.reset(
                            tournament_rule=bool(body.get("tournament_rule", False)),
                            expansions=body.get("expansions"),
                        ),
                    )
                elif self.path == "/api/undo":
                    self._send_json(HTTPStatus.OK, active_session.undo())
                elif self.path == "/api/reload-model":
                    self._send_json(HTTPStatus.OK, active_session.reload_checkpoint())
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except (KeyError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the AlphaHive web visualizer")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional path to a trained HiveGNN checkpoint (.pt) for AlphaZero play",
    )
    parser.add_argument(
        "--expansions",
        type=str,
        default="",
        help="Enabled Hive expansions shorthand: '', 'm', 'ml', 'mlp'",
    )
    args = parser.parse_args()

    neural_model = None
    ckpt_label = None
    if args.checkpoint is not None:
        neural_model, payload = load_checkpoint(args.checkpoint, device="cpu")
        ckpt_label = f"{Path(args.checkpoint).name} (iter {payload.get('iteration', '?')})"

    session = HiveVisualizerSession(
        config=GameConfig.from_expansions(args.expansions),
        neural_model=neural_model,
        checkpoint_label=ckpt_label,
        checkpoint_path=args.checkpoint,
    )
    server = create_server(host=args.host, port=args.port, session=session)
    print(f"AlphaHive Visualizer running at http://{args.host}:{args.port}", flush=True)
    if ckpt_label:
        print(f"Loaded AlphaZero checkpoint: {ckpt_label}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
