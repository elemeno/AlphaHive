# Training Pipeline (`alphahive.training`)

AlphaHive learns Hive from scratch (*pure tabula rasa*) by iterating between **parallel MCTS self-play**, **batched GNN gradient updates with $D_6$ symmetry augmentation**, **optional arena gating**, and **periodic baseline benchmarking**.

---

## 1. Iterative AlphaZero Loop (`training/trainer.py`)

Each call to `AlphaZeroTrainer.run_iteration()` executes five stages:

```mermaid
flowchart TD
    A[1. Parallel Self-Play<br/>SelfPlayPool on CPU workers] --> B[2. Append to ReplayBuffer<br/>FIFO queue, default 50k samples]
    B --> C[3. Gradient Updates<br/>train_steps_per_iter × AdamW on MPS/CPU<br/>with D6 symmetry + CosineAnnealingLR]
    C --> D{4. Arena Gating?<br/>arena_games > 0}
    D -->|Yes| E[Challenger vs Champion<br/>Promote if score >= threshold]
    D -->|No| F[Always promote latest model]
    E --> G[5. Optional Baseline & Milestone Benchmark<br/>vs Random, Heuristic, MCTS-Heuristic, Milestone]
    F --> G
    G --> H[Atomic Checkpointing &<br/>metrics.jsonl Logging]
```

---

## 2. Self-Play Generation (`training/selfplay.py`)

`run_self_play_game(model, config, seed)` plays a full match using `NeuralEvaluator` + `MCTS` and returns `(samples, result, total_plies)`.

### Key Techniques
1. **Temperature Schedule**:
   - Opening plies (`state.ply < temp_threshold_plies`, default `16`): samples actions with `opening_temperature = 1.0` for diverse opening exploration.
   - Late game (`state.ply >= 16`): sharpens to `late_temperature = 0.1` for strong tactical play.
2. **Subtree Reuse (`reuse_tree = True`)**: After selecting an action, the corresponding child `MCTSNode` becomes the next ply's root (with `parent = None`), carrying forward already-computed visits and values.
3. **KataGo Playout Cap Randomization & Sharp-Turn Boost**:
   - Controlled by `full_search_prob` (default `0.25` in `run.py`, `1.0` in `SelfPlayConfig`).
   - With probability `full_search_prob`, the move gets a **full search** (`num_simulations`, default `80`) with root Dirichlet noise (`alpha = 0.3`, `epsilon = 0.25`), and the resulting `(EncodedGraph, EncodedActions, pi, current_player)` tuple is recorded as a training target.
   - Otherwise, the move gets a **fast search** (`fast_simulations`, default `16`) with **no Dirichlet noise** to advance the game cheaply without polluting the replay buffer with noisy low-visit policy targets.
   - Optional `--sharp-full-search-prob` and `--sharp-sims` override the full-search probability and simulation budget on sharp tactical positions (Queen surrounded 4/6+, covered Queen, or Pillbug adjacent to a Queen).
4. **Outcome Assignment & Tempo Discount**: When the game terminates (Queen surrounded, double surround, 2 consecutive passes, 3-fold repetition, or `max_plies`), every recorded sample receives its final outcome $z \in \{-1.0, 0.0, +1.0\}$ from that ply's `current_player` perspective, optionally scaled by `value_discount ** (total_plies - sample_ply)` (`--value-discount`, default `1.0` = disabled) to reward faster wins and longer defense.
5. **Sparring Opponent (`--sparring-checkpoint`)**: Optionally plays a fraction (`--sparring-prob`, e.g. `0.25`) of self-play games against a frozen opponent `.pt` checkpoint (with alternating colors; only the learning model's turns are recorded in the replay buffer). When `--milestone-checkpoint` is also active, sparring automatically disables itself once `vsMilestone` reaches `--sparring-stop-threshold` (default `0.70`) for 2 consecutive benchmark evaluations.
6. **Game & Endgame Seeding (`training/seed_games.py`)**: Optionally seeds a fraction of self-play games (`--seed-from-games`, `--seed-prob`, `--seed-all-games`, `--seed-endgame-only`, and an optional second `--endgame-seed-games` pool) from logged online or tournament JSONL games (such as `online_games.jsonl` or `wc2026_games.jsonl`), with optional `--seed-full-search-prob` / `--endgame-seed-full-search-prob` overrides for sharp tactical positions.

---

## 3. Parallel Self-Play Worker Pool & GPU Inference (`training/parallel.py`, `training/gpu_inference.py`)

`SelfPlayPool` eliminates per-iteration process startup cost by maintaining a persistent `ProcessPoolExecutor` using the `spawn` multiprocessing context:
- At the start of each iteration, the model's `GNNConfig` and CPU `state_dict` are shipped once per worker chunk, along with deterministic per-game seeds (`base_seed + i * 100`).
- Each worker calls `torch.set_num_threads(1)` to prevent PyTorch OpenMP thread oversubscription across CPU cores.
- `run.py` defaults to `min(12, max(1, cpu_count - 2))` workers, leaving headroom for the OS and the main training process.
- **Centralized GPU Inference (`--gpu-inference`)**: When enabled (typically paired with `--mcts-batch-size 8` and `--gpu-max-batch-size 64`), workers forward encoded leaf graphs over IPC queues to a centralized MPS/GPU inference server that dynamically batches requests across all workers — useful when scaling to wider/deeper models (e.g., `256×8` Hex Graph Transformer).

---

## 4. Experience Replay Buffer (`training/buffer.py`)

`ReplayBuffer` is a fixed-capacity FIFO `collections.deque` (default `capacity = 50_000`) holding `TrainingSample` objects (`encoded_graph`, `encoded_actions`, `policy_target`, `value_target`).
- `sample(batch_size, rng)` draws uniformly without replacement.
- `save(path)` atomically persists the buffer to `replay_buffer.pkl` using a `.tmp` file and `os.replace`.
- `load(path, capacity_override=...)` restores the buffer when resuming training.

---

## 5. Optimization & Loss Function (`training/trainer.py`)

`train_step()` performs one mini-batch update on `train_device` (`mps` on Apple Silicon if available, else `cpu`):

1. **On-the-fly $D_6$ Augmentation**: If `use_symmetry_augmentation=True`, each sample's `EncodedGraph` is transformed by a uniformly random symmetry in `0..11`.
2. **Collation**: Variable-size graphs and legal actions are packed into a single `GraphBatch` and moved to `train_device`.
3. **AlphaZero Loss**:
   $$\mathcal{L} = \underbrace{\frac{1}{B} \sum_{i=1}^{B} \left( -\sum_{a \in \mathcal{A}_i} \pi_i(a) \log \text{softmax}(z_i)_a \right)}_{\text{policy\_loss (cross-entropy)}} + \lambda_v \underbrace{\frac{1}{B} \sum_{i=1}^{B} (v_i - y_i)^2}_{\text{value\_loss (MSE)}}$$
   where $\lambda_v = \text{value\_loss\_weight}$ (default `1.0`).
4. **Optimizer & Schedule**:
   - **AdamW** (`lr = 1e-3`, `weight_decay = 1e-4`)
   - **Gradient clipping**: `clip_grad_norm_(parameters, 1.0)`
   - **CosineAnnealingLR**: decays from `lr` to `min_lr` (`1e-4`) over `lr_decay_iters` (`200`) iterations (stepped once per iteration).

---

### Architecture Transfer & Replay Buffer Bootstrapping (`pretrain_from_buffer`)
When upgrading to a new or larger network architecture (for example, moving from a 4-layer `HiveGNN` to a wider `HexGraphTransformer` with `--global-attention`), `AlphaZeroTrainer.pretrain_from_buffer(buffer_path, steps=300, batch_size=None)` allows bootstrapping the new model from an existing `replay_buffer.pkl` before starting self-play:
1. Loads the existing `replay_buffer.pkl` into `self.buffer` (respecting `buffer_capacity`).
2. Runs `steps` supervised gradient updates (`train_step` with $D_6$ symmetry augmentation) on mini-batches sampled from that buffer.
3. Copies the bootstrapped weights into `best_model` and atomically persists `best_model.pt`, `latest_state.pt`, and `replay_buffer.pkl` into `checkpoint_dir`.

In `training/run.py`, pass `--init-from-buffer path/to/replay_buffer.pkl --init-steps 300` (skipped automatically if `--resume` successfully restores an existing `latest_state.pt`).

---

## 6. Arena Gating & Baseline Benchmarks

### Arena Gating (`training/arena.py`)
When `arena_games > 0`, the newly trained `model` (challenger) plays `arena_games` MCTS games (`--arena-sims`, default `35`, `dirichlet_epsilon=0.0`, balanced colors, with Q-guarded opening temperature `0.4` on the first 4 plies for distinct openings) against `best_model` (champion):
- Score rate is `(challenger_wins + 0.5 * draws) / total_games`.
- If `score_rate >= arena_win_threshold` (default `0.55`), the challenger replaces `best_model` and is saved to `best_model.pt`.
- When `arena_games == 0` (the default in `run.py`), every iteration's updated model is immediately promoted to `best_model` (modern KataGo / AlphaZero style).

### Baseline & Milestone Benchmarking (`training/benchmark_eval.py`)
Every `benchmark_every` iterations (default `5` in `run.py`), `evaluate_against_baselines()` pits `best_model` (MCTS with `--benchmark-sims`, default `50`, and Q-guarded opening temperature `0.4` on the first 4 plies) with swapped colors against up to four opponents:
- **`RandomAgent`** (`benchmark_games`, default `6`)
- **`HeuristicAgent(epsilon=0.05)`** (`benchmark_games`, default `6`)
- **MCTS-Heuristic** (`benchmark_mcts_games`, default `0`; `benchmark_mcts_sims`, default `40`): `MCTSAgent` backed by `HeuristicEvaluator` — a stronger tactical benchmark once the model saturates 1-ply Heuristic.
- **Frozen Milestone Checkpoint** (`milestone_checkpoint`, `milestone_games`, default `6`): pits `best_model` against a frozen `.pt` checkpoint from an earlier run or architecture (e.g., a v1 `HiveGNN` champion) at equal `benchmark_sims`, measuring direct head-to-head progress.

If `--target-vs-heuristic` is configured (e.g. `0.80`), the training loop stops automatically once `vs_heuristic_score` meets or exceeds the target.

---

## 7. Checkpointing, Resumability & Telemetry

When `checkpoint_dir` is set (default `checkpoints/`), every iteration writes atomically:

| File | Contents | Purpose |
| :--- | :--- | :--- |
| `ckpt_iter_XXXX.pt` | `gnn_config`, `model_state_dict`, `optimizer_state_dict`, `iteration`, `metadata` | Historical per-iteration snapshot |
| `best_model.pt` | `gnn_config`, `model_state_dict`, `iteration`, `metadata` | Best model for web UI, analysis, and play |
| `latest_state.pt` | `model`, `best_model`, `optimizer`, `scheduler`, `iteration`, `total_games_played` | Full resumable training state |
| `replay_buffer.pkl` | Serialized `ReplayBuffer` items and capacity (saved every `save_buffer_every` iters and on graceful stop) | Preserves experience across restarts |
| `metrics.jsonl` | One JSON object per iteration (`IterationMetrics` + nested `arena_result` / `benchmark_result`) | Append-only telemetry log |

### Graceful Shutdown, Resume & Checkpoint Pruning
- `training/run.py` traps `SIGINT` (`Ctrl-C`) and `SIGTERM`, calling `trainer.request_stop()`. The trainer finishes the active iteration, forces a full state + replay buffer save, and exits cleanly.
- Passing `--resume` loads `latest_state.pt` and `replay_buffer.pkl` via `trainer.resume_from_dir()`, continuing from the exact iteration, optimizer momentum, LR schedule, and replay buffer. Pass `--reset-lr` alongside `--resume` to reset the learning rate and cosine schedule to the current CLI flags.
- Rolling checkpoint pruning keeps the last `--keep-last-ckpts` (default `5`) `ckpt_iter_*.pt` files plus permanent snapshots every `--milestone-every` iterations (default `100`).

### Inspecting Progress & Opening Theory
- **`alphahive.training.status`**: Reads `metrics.jsonl` and summarizes total iterations, games played, games/min, buffer size, decisive game rate, latest losses, and the last 10 baseline benchmark results (including `vsRandom`, `vsHeuristic`, and optional `vsMCTS-H` and `vsMilestone` scores).
- **`alphahive.engine.analyze`**: Loads any checkpoint (default `checkpoints/best_model.pt`) and runs deterministic deep MCTS (`--sims 300`) to inspect:
  1. Best first move (raw GNN priors vs. MCTS visit counts and Q-values).
  2. Principal Variation (PV) over the first `--pv-plies` plies (default 8 = 4 full moves) with an ASCII board rendering.
  3. Optimal Queen placement timing along the PV and across `--sample-games` stochastic opening lines (`temp = 0.5`).
