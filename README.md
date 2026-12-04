# AlphaHive

An AlphaZero-style, pure *tabula rasa* self-learning AI for the tabletop strategy game **Hive** (Base and **MLP** — Mosquito, Ladybug, Pillbug — expansions), built on a Directional Message-Passing Graph Neural Network / Hex Graph Transformer (`HiveGNN`), PUCT Monte Carlo Tree Search with MCTS-Solver, and 12-fold Dihedral ($D_6$) symmetry augmentation.

---

## Prerequisites & Setup

- **Python**: `>= 3.11`
- **Package manager**: [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`
- **Dependencies**: `torch >= 2.5.0`, `numpy >= 2.0.0` (automatically uses Apple Silicon **MPS** for training when available, otherwise CPU)

Install dependencies and set up the virtual environment:

```bash
uv sync
```

*(If using `pip` directly: `pip install -e .` and `pip install pytest` for tests.)*

All commands below use `uv run ...` so they execute inside the project's managed environment.

---

## Running the System

### 1. Train the AI (Self-Play + GNN Optimization)

Start a fresh training run (runs indefinitely until `Ctrl-C`, saving checkpoints and telemetry to `checkpoints/`):

```bash
uv run python -m alphahive.training.run
```

Resume an interrupted or previous run from `checkpoints/latest_state.pt` and `checkpoints/replay_buffer.pkl`:

```bash
uv run python -m alphahive.training.run --resume
```

Run a bounded training session with custom hyperparameters (e.g., 50 iterations, 8 workers, stopping early if score vs. Heuristic reaches 80%):

```bash
uv run python -m alphahive.training.run \
  --iterations 50 \
  --games-per-iter 24 \
  --workers 8 \
  --sims 80 \
  --fast-sims 16 \
  --full-search-prob 0.25 \
  --train-steps 40 \
  --benchmark-every 5 \
  --target-vs-heuristic 0.80 \
  --checkpoint-dir checkpoints
```

Train a **Hex Graph Transformer** (enabling full-board multi-head self-attention in every layer), bootstrapped from an existing replay buffer and benchmarked against both MCTS-Heuristic and a frozen milestone checkpoint:

```bash
uv run python -m alphahive.training.run \
  --global-attention \
  --hidden-dim 128 \
  --layers 6 \
  --num-heads 4 \
  --init-from-buffer checkpoints/replay_buffer.pkl \
  --init-steps 300 \
  --benchmark-every 5 \
  --benchmark-mcts-games 6 \
  --milestone-checkpoint checkpoints/best_model.pt \
  --milestone-games 6 \
  --checkpoint-dir checkpoints_v2
```

> **Graceful Stop**: Press `Ctrl-C` (`SIGINT`) or send `SIGTERM` at any time. The trainer finishes the active iteration, atomically saves `latest_state.pt`, `best_model.pt`, and `replay_buffer.pkl`, and exits cleanly.

Key CLI flags for `alphahive.training.run`:
- `--iterations N`: Number of iterations (`0` = unlimited).
- `--games-per-iter N`: Self-play games generated per iteration (default `24`).
- `--workers N`: Parallel CPU self-play workers (default `min(12, cpu_count - 2)`).
- `--expansions STR`: Enabled Hive expansions shorthand: `""` (Base), `"m"`, `"ml"`, or `"mlp"` (Mosquito, Ladybug, Pillbug).
- `--sims N` / `--fast-sims M` / `--full-search-prob P`: KataGo playout cap randomization settings (`80` / `16` / `0.25`; set `--full-search-prob 1.0` to disable). Optional `--sharp-full-search-prob` / `--sharp-sims` boost search on sharp tactical turns.
- `--gpu-inference` / `--mcts-batch-size B` / `--gpu-max-batch-size M`: Serve batched virtual-loss MCTS leaf inference centrally on MPS/GPU across all workers.
- `--hidden-dim D` / `--layers L`: `HiveGNN` width and depth (default `96` / `4`).
- `--global-attention` / `--num-heads H`: Enable Hex Graph Transformer multi-head self-attention in every layer (default `4` heads).
- `--init-from-buffer PATH` / `--init-steps N`: Bootstrap a fresh model from an existing `replay_buffer.pkl` before starting self-play (default `300` steps; skipped when `--resume` restores `latest_state.pt`).
- `--sparring-checkpoint PATH` / `--sparring-prob P` / `--sparring-stop-threshold T`: Play a fraction of self-play games against a frozen opponent checkpoint, auto-disabling after 2 consecutive `vsMilestone >= T` hits (default `0.70`).
- `--seed-from-games PATH` / `--seed-prob P` (and `--endgame-seed-games PATH`): Seed a fraction of self-play starts from logged online or tournament JSONL games.
- `--arena-games N` / `--arena-sims S`: Enable head-to-head checkpoint gating against `best_model` (`0` = disabled, always promote latest; default `35` sims).
- `--benchmark-every N` / `--benchmark-games K` / `--benchmark-sims S`: Periodically benchmark against Random & 1-ply Heuristic baselines (default `50` sims).
- `--benchmark-mcts-games K` / `--benchmark-mcts-sims S`: Include MCTS-Heuristic opponent in periodic benchmarks (default `0` games / `40` sims).
- `--milestone-checkpoint PATH` / `--milestone-games K`: Benchmark periodically against a frozen milestone `.pt` checkpoint (default `6` games).
- `--value-discount D`: Optional per-ply tempo discount on value targets (e.g., `0.995`; `1.0` disables).
- `--no-symmetry`: Disable 12-fold $D_6$ symmetry augmentation.

---

### 2. Monitor Training Progress

Inspect iteration counts, throughput (games/min), replay buffer size, decisive game rate, losses, and baseline benchmark history from `metrics.jsonl`:

```bash
uv run python -m alphahive.training.status checkpoints
```

---

### 3. Launch the Interactive Web Visualizer

Play against the AI in your browser, visualize the hex graph (1-ring boundary, 6-directional edges, One-Hive pinned tiles, axial coordinates), and watch AI vs. AI auto-play.

**With a trained AlphaZero checkpoint** (supports live **Reload Model** while training runs in another terminal):

```bash
uv run python -m alphahive.web.server --checkpoint checkpoints/best_model.pt --port 8765
```

**Without a checkpoint** (Heuristic MCTS, 1-ply Heuristic, and Random agents):

```bash
uv run python -m alphahive.web.server --port 8765
```

Then open [http://127.0.0.1:8765](http://127.0.0.1:8765) in your browser.

---

### 4. Play in the Terminal CLI

Play Hive against Heuristic MCTS directly in your terminal:

```bash
uv run python -m alphahive.engine.cli --sims 100 --human-color white
```

---

### 5. Analyze Opening Theory of a Trained Checkpoint

Interrogate a trained checkpoint to see its preferred first move, principal variation (first 4 full moves), and optimal Queen placement timing:

```bash
uv run python -m alphahive.engine.analyze \
  --checkpoint checkpoints/best_model.pt \
  --sims 300 \
  --pv-plies 8 \
  --sample-games 20
```

---

### 6. Run the Engine Speed Benchmark

Benchmark core playout throughput (1,000 Random vs. Random games) and Heuristic vs. Random win rate:

```bash
uv run python -m alphahive.engine.benchmark
```

---

### 7. Run the Test Suite

```bash
uv run pytest
```

---

## Documentation

Detailed technical documentation is available in [`docs/`](docs/):

- **[Architecture Overview](docs/architecture.md)** — High-level data flow, package layout, and design principles.
- **[Game Engine & Rules](docs/game-engine.md)** — Hybrid directional hex graph, Tarjan's One-Hive cut-vertex detection, 2D/3D gates, Base + MLP piece movement, and translation-invariant Zobrist hashing.
- **[Monte Carlo Tree Search](docs/mcts.md)** — PUCT with First Play Urgency, MCTS-Solver exact win/loss proofs, virtual-loss batching, Dirichlet noise, subtree reuse, and pluggable leaf evaluators.
- **[Neural Network & Features](docs/neural-network.md)** — 22 node & 22 global features, `HiveGNN` directional message passing, Hex Graph Transformer global self-attention, graph-native policy/value heads, and $D_6$ symmetry augmentation.
- **[Training Pipeline](docs/training-pipeline.md)** — Self-play, KataGo playout cap randomization, GPU batched inference, sparring & game seeding, parallel workers, replay buffer bootstrapping, optimization, arena gating, MCTS-Heuristic & milestone benchmarks, and resumable checkpointing.
- **[Web Visualizer & API](docs/web-visualizer.md)** — HTTP REST API reference, JSON state schema, and interactive SVG UI features.
- **[hivegame.com Live Bot](bot/README.md)** — Standalone WebSocket bot with UHP bridge, hybrid MCTS-Solver + top-K Alpha-Beta verification, clock management, and Q-guarded opening variety.
