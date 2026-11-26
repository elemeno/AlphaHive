# Web Visualizer & HTTP API (`alphahive.web`)

AlphaHive includes a zero-dependency local web server (`ThreadingHTTPServer`) and a single-file interactive SVG hex board UI (`src/alphahive/web/index.html`) for playing against any agent, inspecting graph topology, and hot-reloading live training checkpoints.

---

## 1. Architecture (`web/server.py` & `web/serializer.py`)

- **`HiveVisualizerSession`**: Thread-safe (`threading.Lock`) session wrapper around a history stack of `GameState` objects (`_history: list[GameState]`), enabling unlimited `Undo`, `Reset`, human actions, AI moves, and live checkpoint hot-reloading.
- **`create_server(host, port, session)`**: Binds a `ThreadingHTTPServer` serving `index.html` at `/` and JSON endpoints under `/api/*`.
- **`serialize_state(state)`**: Runs `compute_articulation_points(state.graph)` and produces a complete JSON snapshot of the board, hands, legal actions, Zobrist hash, and heuristic evaluation.

---

## 2. HTTP REST API

| Method | Endpoint | Request Body (JSON) | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | — | Serves the single-file interactive HTML/CSS/SVG/JS visualizer (`index.html`). |
| `GET` | `/api/state` | — | Returns the current game session snapshot. |
| `POST` | `/api/action` | `{"action_type": "PLACE"\|"MOVE"\|"PASS", ...}` | Validates and applies a human action, pushes the new state onto history, and returns the updated snapshot. |
| `POST` | `/api/ai-move` | `{"agent": "alphazero"\|"mcts"\|"heuristic"\|"random", "sims": 60}` | Runs the selected AI agent (`sims` clamped to `[5, 500]`), applies its chosen move, and returns the snapshot including `ai_info.top_moves`. |
| `POST` | `/api/reset` | `{"tournament_rule": false}` | Resets the game to ply 0 with the requested rule configuration. |
| `POST` | `/api/undo` | `{}` | Pops the latest state from history (if `len(history) > 1`). |
| `POST` | `/api/reload-model` | `{}` | Hot-reloads weights from the `--checkpoint` file on disk into `NeuralEvaluator` without restarting the server. |

Invalid actions or missing checkpoints return HTTP `400 Bad Request` with `{"error": "..."}`.

---

## 3. State Snapshot Schema (`web/serializer.py`)

Every API response returns a JSON object with the following fields:

- **Game metadata**:
  - `ply`: integer turn counter
  - `current_player`: `"WHITE"` or `"BLACK"`
  - `result`: `"IN_PROGRESS"`, `"WHITE_WINS"`, `"BLACK_WINS"`, or `"DRAW"`
  - `is_terminal`: boolean
  - `must_place_queen`: boolean (Turn-4 Queen rule indicator)
  - `queens_placed`: `{"WHITE": bool, "BLACK": bool}`
  - `queen_coords`: `{"WHITE": [q, r] | null, "BLACK": [q, r] | null}`
  - `zobrist_hash`: 16-character hex string
  - `heuristic_white`: float in `[-1.0, 1.0]` from White's perspective
- **Hands**: `hands.WHITE.<PIECE_TYPE>` and `hands.BLACK.<PIECE_TYPE>` with `count` and `symbol`.
- **Graph nodes (`nodes`)**: Array of all active nodes (occupied + 1-ring boundary), each containing:
  - `coord`: `[q, r]`
  - `is_occupied`: boolean
  - `is_pinned`: boolean (`node.is_pinned and node.height == 1`)
  - `height`: integer stack height
  - `stack`: bottom-to-top list of `{color, piece_type, symbol, label}`
  - `neighbors`: 6-element list of `[q, r] | null` indexed by `Direction (0..5)`
- **Legal actions (`legal_actions`)**: List of serialized `Action` dicts (`action_type`, `piece_type`, `piece_symbol`, `source`, `target`, `label`).
- **Session metadata**:
  - `can_undo`: boolean
  - `last_action`: serialized action or `null`
  - `ai_info`: `{"agent", "sims", "top_moves": [{"label", "prob", "visits", "q"}, ...]}` for MCTS / AlphaZero moves
  - `has_alphazero`: boolean
  - `checkpoint_label`: string (e.g., `"best_model.pt (iter 287)"`) or `null`
  - `can_reload_checkpoint`: boolean

---

## 4. Interactive UI Features (`web/index.html`)

- **Click-to-Play**: Click any available tile in the active player's hand to highlight legal placement hexes, or click a friendly tile on the board to highlight its legal movement destinations.
- **Graph & Topology Overlays**:
  - **1-Ring Boundary Nodes**: Toggle visibility of empty boundary hexes.
  - **6-Directional Graph Edges**: Visualize the underlying `HiveGraph` neighbor links.
  - **Highlight Pinned (One Hive)**: Outline cut-vertex tiles that cannot move without breaking the hive.
  - **Axial Coords `(q, r)`**: Display raw hex coordinates on every node.
- **AI Controls**:
  - Choose between **AlphaZero (GNN)** (available when launched with `--checkpoint`), **MCTS (Heuristic)**, **Heuristic (1-ply)**, and **Random**.
  - Configure MCTS simulations (`10`–`500`), trigger a single **AI Move**, or toggle **Auto-Play** to watch AI vs. AI games.
  - Inspect the top 5 MCTS candidate moves with their visit counts, probabilities, and Q-values, plus the live evaluation bar.
- **Live Checkpoint Hot-Reload**: When running training in another terminal, click **Reload Model** to pull the latest `best_model.pt` weights straight into the running browser session.
- **Adaptive Theme**: Supports both light and dark system color schemes via CSS `light-dark()` / `prefers-color-scheme`.
