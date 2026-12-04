# AlphaHive System Architecture

AlphaHive is an AlphaZero-style, pure *tabula rasa* self-learning AI for the tabletop strategy game **Hive**. Because Hive is played on an unbounded, dynamically morphing hexagonal plane rather than a fixed grid, AlphaHive replaces the standard AlphaZero Convolutional Neural Network (CNN) with a **Directional Message-Passing Graph Neural Network / Hex Graph Transformer (`HiveGNN`)** paired with **PUCT Monte Carlo Tree Search (MCTS)** and **12-fold Dihedral ($D_6$) symmetry augmentation**.

The entire stack is written in Python 3.11+ using pure PyTorch (`index_add_` scatter aggregations and `scaled_dot_product_attention`) and NumPy, allowing it to run natively on both **Apple Silicon MPS GPUs** and **multi-core CPUs** without external C++ graph-library dependencies.

---

## High-Level Data Flow

```mermaid
flowchart TD
    subgraph Core["Core Game Engine (alphahive.core)"]
        G[HiveGraph & HexNode<br/>Sparse 6-dir planar graph]
        T[Topology<br/>Tarjan cut-vertices & 2D/3D gates]
        M[Move Generator<br/>Q, B, G, S, A + M, L, P]
        S[GameState & Zobrist<br/>Rules, hands, 3-fold repetition]
        G --> T --> M --> S
    end

    subgraph Search["Search & Evaluation (alphahive.mcts + alphahive.nn)"]
        ENC[Graph Feature Encoder<br/>22 node / 22 global features]
        SYM[D6 Symmetry<br/>12-fold edge_dir permutation]
        GNN[HiveGNN / Hex Graph Transformer<br/>Directional MPNN + Optional Global Attention]
        MCTS[PUCT MCTS + Solver<br/>FPU, Dirichlet noise, tree reuse, proven bounds]
        S --> ENC --> GNN --> MCTS
        MCTS --> S
    end

    subgraph Train["Training Loop (alphahive.training)"]
        POOL[SelfPlayPool<br/>Multi-process CPU workers +<br/>Optional MPS GPU Inference Server]
        BUF[ReplayBuffer<br/>FIFO queue + atomic pickle]
        OPT[AlphaZeroTrainer<br/>AdamW + CosineAnnealingLR on MPS/CPU]
        ARENA[Arena & Benchmarks<br/>Gating + vs Random / Heuristic /<br/>MCTS-Heuristic / Milestone]
        CKPT[(Checkpoints & Telemetry<br/>latest_state.pt, best_model.pt,<br/>metrics.jsonl)]
        POOL -->|TrainingSamples| BUF --> SYM --> OPT
        OPT --> ARENA --> CKPT
        CKPT -->|Weights| POOL
    end

    subgraph UI["Interfaces (alphahive.web, alphahive.engine, alphahive_bot)"]
        WEB[Web Visualizer<br/>HTTP API + SVG Hex Board]
        CLI[Terminal CLI & Opening Analyzer]
        BOT[hivegame.com Bot<br/>WebSocket + UHP + Hybrid MCTS/AB]
        CKPT -.->|Hot-reload / Load| WEB
        CKPT -.-> CLI
        CKPT -.-> BOT
        S --> WEB
        MCTS --> WEB
    end
```

---

## Package Structure

All application code lives under `src/alphahive/`:

| Package | Responsibility | Key Modules |
| :--- | :--- | :--- |
| `alphahive.core` | Rules engine, sparse hex graph, topology, move generation, hashing, ASCII rendering | `types.py`, `graph.py`, `topology.py`, `moves.py`, `state.py`, `zobrist.py`, `render.py` |
| `alphahive.mcts` | AlphaZero-style PUCT Monte Carlo Tree Search and pluggable leaf evaluators | `search.py`, `evaluator.py` |
| `alphahive.nn` | Graph tensor encoding, pure-PyTorch directional MPNN / Hex Graph Transformer, neural evaluator, $D_6$ symmetries | `features.py`, `model.py`, `evaluator.py`, `symmetry.py` |
| `alphahive.training` | Self-play generation, parallel worker pool, GPU inference server, sparring & game seeding, replay buffer, training loop, arena gating, benchmarks, CLI harness | `selfplay.py`, `parallel.py`, `gpu_inference.py`, `seed_games.py`, `buffer.py`, `trainer.py`, `arena.py`, `benchmark_eval.py`, `run.py`, `status.py` |
| `alphahive.engine` | Baseline agents (`RandomAgent`, `HeuristicAgent`), match runner, terminal CLI, opening theory analyzer, tactical puzzles, speed benchmark | `agents.py`, `playout.py`, `cli.py`, `analyze.py`, `puzzles.py`, `pdf_renderer.py`, `benchmark.py` |
| `alphahive.web` | Local threaded HTTP server, JSON state serializer, and single-file interactive SVG web UI | `server.py`, `serializer.py`, `index.html` |
| `alphahive_bot` (`bot/`) | Isolated standalone hivegame.com WebSocket bot with UHP bridge, hybrid MCTS-Solver + top-K Alpha-Beta verification, clock management, and JSONL game logging | `cli.py`, `runner.py`, `client.py`, `game_session.py`, `model_engine.py`, `uhp.py`, `game_log.py` |

---

## Core Design Principles

1. **Hybrid Coordinate + Pointer Graph**: Every active hex in `HiveGraph` stores both its axial coordinate `(q, r)` (for $O(1)$ cycle closure and hashing) and a 6-element `neighbors` pointer array (for fast local traversals and gate checks). A strict **1-ring boundary invariant** keeps all empty hexes adjacent to the hive materialized as nodes, making placement and movement targets directly addressable as graph nodes.
2. **Graph-Native Policy Parameterization**: Rather than mapping moves onto a fixed-size spatial tensor (which breaks on an unbounded board), `HiveGNN` scores legal actions directly using the final node embeddings of the active graph:
   - `PLACE(piece_type, target)` is scored from `[h_dst, g]`.
   - `MOVE(source, target)` is scored from `[h_src, h_dst, h_dst - h_src, g]`.
   - `PASS` is scored from `[g]`.
3. **Pure Tabula Rasa Learning**: Self-play relies exclusively on the neural network's own policy/value predictions and MCTS search (`NeuralEvaluator`), without injecting hand-crafted heuristics into self-play targets. Hand-crafted heuristics (`HeuristicAgent`) are used only as an external benchmark to measure playing strength over time.
4. **Hardware-Aware Execution Split**:
   - **Self-play** runs across multiple CPU worker processes (`multiprocessing` with `spawn` context and `torch.set_num_threads(1)` per worker) because MCTS evaluates one small graph at a time, where CPU latency beats GPU dispatch overhead.
   - **Gradient optimization** batches graphs into disjoint unions (`GraphBatch`) and trains on Apple Silicon **MPS** (when available) or CPU.
5. **Crash-Safe, Resumable Persistence**: All checkpoint files (`latest_state.pt`, `best_model.pt`, `ckpt_iter_XXXX.pt`) and the replay buffer (`replay_buffer.pkl`) are written atomically via temporary files and `os.replace`. `SIGINT`/`SIGTERM` handlers allow interrupting long runs cleanly after the current iteration finishes.

---

## Documentation Index

- **[Game Engine & Rules](game-engine.md)** — Hex graph representation, Tarjan's One-Hive algorithm, 2D/3D gate rules, piece movement, and Zobrist hashing.
- **[Monte Carlo Tree Search](mcts.md)** — PUCT selection, First Play Urgency, Dirichlet noise, subtree reuse, and evaluators.
- **[Neural Network & Features](neural-network.md)** — Node/global feature definitions, `HiveGNN` message-passing layers, policy/value heads, and $D_6$ symmetry.
- **[Training Pipeline](training-pipeline.md)** — Self-play, KataGo playout cap randomization, parallel workers, replay buffer, optimization, arena gating, and telemetry.
- **[Web Visualizer & API](web-visualizer.md)** — Local HTTP server, JSON API endpoints, state schema, and interactive SVG UI.
