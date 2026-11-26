# Plan: True Multi-Game Concurrency for `alphahive-bot`

## Goal
Allow `alphahive-bot` to play multiple simultaneous RealTime, Correspondence, and Untimed games (`--max-concurrent-games N`, e.g. `2–8+`) at full MCTS strength without head-of-line blocking, GIL contention, or flagging on fast clocks.

All changes remain strictly inside `bot/` with zero imports from `alphahive.training`, `alphahive.engine`, or `alphahive.web`.

---

## Current State & Bottlenecks

The WebSocket/session/logging layers (`GameSessionManager`, `GameLogRecorder`, `PlayAt` turn guards) are already multi-game safe. Three bottlenecks limit concurrent RealTime play today:

1. **Single serialized search lock** (`BotRunner._search_lock` in `bot/src/alphahive_bot/runner.py`): only one game can search at a time.
2. **Stale clock snapshots**: `ParsedGame.white_time_left_s` / `black_time_left_s` are captured when the WebSocket frame arrives, not adjusted for time spent waiting in the search queue.
3. **Python GIL**: MCTS tree traversal (`state.clone()`, `legal_actions()`, `select_child()`) is pure Python, so threads in one process cannot run parallel searches at full speed.

---

## Planned Changes

### 1. Clock-Age Tracking (`game_session.py`)
- Add `received_monotonic: float = field(default_factory=time.monotonic)` to `ParsedGame`.
- Add helper `effective_time_left_s(my_uid: str, now_monotonic: float | None = None) -> float | None`:
  - For `RealTime` games when it is our turn, returns `max(0.0, raw_time_left_s - elapsed_since_receipt)`.
  - Returns `raw_time_left_s` unchanged for non-`RealTime` modes or `None` if untimed.

### 2. Multi-Process Search Worker Pool (`search_pool.py` — new module)
- Add a thin `SearchPool` abstraction behind `BotRunner`:
  - **`search_workers == 1` (default / MPS mode)**: keeps the existing in-process `asyncio.to_thread` path (zero extra memory).
  - **`search_workers > 1` (CPU parallel mode)**: uses `concurrent.futures.ProcessPoolExecutor(max_workers=W, mp_context=multiprocessing.get_context("spawn"))`.
  - Worker initializer loads the `.pt` checkpoint once per process via `AlphaHiveEngine.from_checkpoint(..., device="cpu")` and calls `torch.set_num_threads(1)` to avoid OpenMP/BLAS oversubscription across workers.
  - Worker task receives only lightweight, picklable inputs (`history`, `game_type`, `tournament_queen_rule`, `effective_time_left_s`, `increment_s`, `time_mode`, `max_move_time_override_s`) and returns `(uhp_move, MoveStats)`.
  - Cleanly shuts down the pool on `BotRunner` exit / `SIGINT` / `SIGTERM`.

### 3. Urgency Priority Queue & Backpressure (`runner.py`)
- Replace direct `_search_lock` waiting with an `asyncio.PriorityQueue` fed by `_process_game_payload` and drained by `W` concurrent dispatcher coroutines.
- **Priority key** `(mode_rank, effective_time_left_s, received_monotonic)`:
  - `RealTime` (`mode_rank=0`) always preempts `Correspondence` (`1`) and `Untimed` (`2`).
  - Within `RealTime`, the game with the lowest remaining clock is dispatched first.
- **Stale-turn skip**: when a dispatcher pops `(game_id, turn)` from the queue, verify the game is still active and still at that exact `turn` before launching search (avoids wasted work after aborts/timeouts/reconnects).
- **Queue backpressure**: when `queued_realtime_turns > 0`, temporarily scale down `max_move_time_s` (e.g., `max(1.0, max_move_time_s / (1 + queued_realtime_turns))`) so queued RealTime games don't bleed clock while waiting.

### 4. Configuration & CLI (`config.py`, `cli.py`)
- Add `search_workers: int = 1` to `BotConfig` and `--search-workers N` to `cli.py`.
- Validate: if `--search-workers > 1` and `--device mps`, fail fast (or warn and force `cpu` for worker processes) since MPS does not safely share across spawned processes.

### 5. Verification Plan (`bot/tests/test_search_pool.py`, `bot/tests/test_runner.py`)
- **Unit tests**:
  - `effective_time_left_s` subtracts queue wait time accurately and floors at `0.0`.
  - Priority queue dispatches a `60+2` RealTime game ahead of a `600+10` RealTime game and a `Correspondence` game.
  - Stale/aborted queued turns are skipped without invoking search.
  - Backpressure scales down per-move budget when queue depth > 0.
- **Integration tests**:
  - `SearchPool(search_workers=2)` with a synthetic `.pt` checkpoint runs two searches in parallel and returns valid UHP moves + `MoveStats`.
  - AST import-isolation check confirms `search_pool.py` has zero imports from `alphahive.training`, `alphahive.engine`, or `alphahive.web`.
- **Live benchmark**:
  - Run `--max-concurrent-games 3 --search-workers 3 --device cpu` against online bots and verify zero flags, steady per-sim throughput, and clean shutdown.
