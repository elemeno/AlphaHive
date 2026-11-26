"""Centralized MPS/GPU Batched Inference Server + Persistent Worker Pool for Self-Play.

Architecture:
- ``num_workers`` persistent CPU worker processes run Hive game logic, virtual-loss
  batched MCTS, and local ``encode_state``/``encode_actions`` (sending only tiny
  NumPy arrays over direct OS ``multiprocessing.Queue`` pipes).
- The main process runs a single batched GPU inference loop on Apple Silicon ``mps``
  (accumulating up to ``max_batch_size`` graphs across all workers per forward pass),
  achieving ~6,000+ graphs/s with zero extra Metal contexts and zero weight-copy IPC.
"""

from __future__ import annotations

import multiprocessing
import queue
import time
from typing import Any

import torch

from alphahive.core.state import GameState
from alphahive.core.types import Action, GameResult
from alphahive.nn.features import (
    EncodedActions,
    EncodedGraph,
    collate_graph_batch,
    encode_actions,
    encode_state,
)
from alphahive.nn.model import HiveGNN
from alphahive.training.buffer import TrainingSample
from alphahive.training.selfplay import SelfPlayConfig, run_self_play_game


class RemoteGPUEvaluator:
    """MCTS ``Evaluator`` inside a CPU worker that sends encoded graph batches to the GPU server."""

    def __init__(
        self,
        worker_id: int,
        request_queue: Any,
        response_queue: Any,
    ) -> None:
        self._worker_id = worker_id
        self._request_queue = request_queue
        self._response_queue = response_queue

    def evaluate(
        self, state: GameState, legal_actions: list[Action]
    ) -> tuple[dict[Action, float], float]:
        if not legal_actions:
            return {}, 0.0
        return self.evaluate_batch([state], [legal_actions])[0]

    def evaluate_batch(
        self,
        states: list[GameState],
        legal_actions_list: list[list[Action]],
    ) -> list[tuple[dict[Action, float], float]]:
        if not states:
            return []
        enc_graphs = [encode_state(s) for s in states]
        enc_actions = [encode_actions(g, acts) for g, acts in zip(enc_graphs, legal_actions_list)]

        self._request_queue.put((self._worker_id, enc_graphs, enc_actions))
        probs_list, vals_list = self._response_queue.get()

        results: list[tuple[dict[Action, float], float]] = []
        for acts, probs, val in zip(legal_actions_list, probs_list, vals_list):
            results.append(({a: float(p) for a, p in zip(acts, probs)}, float(val)))
        return results


def _gpu_selfplay_worker_loop(
    worker_id: int,
    task_queue: Any,
    result_queue: Any,
    request_queue: Any,
    response_queue: Any,
) -> None:
    """Persistent CPU worker loop: pulls game tasks, runs MCTS via RemoteGPUEvaluator."""
    torch.set_num_threads(1)
    remote_eval = RemoteGPUEvaluator(worker_id, request_queue, response_queue)

    while True:
        task = task_queue.get()
        if task is None:
            break
        seed, sp_config = task
        samples, result, plies = run_self_play_game(
            model=None,
            config=sp_config,
            seed=seed,
            evaluator_override=remote_eval,
        )
        result_queue.put((samples, result, plies))


class GPUSelfPlayPool:
    """Persistent CPU worker pool backed by a centralized MPS/GPU batched inference loop."""

    def __init__(
        self,
        num_workers: int = 8,
        *,
        max_batch_size: int = 64,
        max_wait_ms: float = 2.0,
    ) -> None:
        self.num_workers = max(1, num_workers)
        self.max_batch_size = max(1, max_batch_size)
        self.max_wait_s = max(0.0002, max_wait_ms / 1000.0)

        ctx = multiprocessing.get_context("spawn")
        self._task_queue = ctx.Queue()
        self._result_queue = ctx.Queue()
        self._request_queue = ctx.Queue()
        self._response_queues = [ctx.Queue() for _ in range(self.num_workers)]
        self._workers = [
            ctx.Process(
                target=_gpu_selfplay_worker_loop,
                args=(
                    wid,
                    self._task_queue,
                    self._result_queue,
                    self._request_queue,
                    self._response_queues[wid],
                ),
                daemon=True,
            )
            for wid in range(self.num_workers)
        ]
        for p in self._workers:
            p.start()

    @torch.inference_mode()
    def generate(
        self,
        model: HiveGNN,
        num_games: int,
        config: SelfPlayConfig,
        *,
        device: torch.device | str = "mps",
        base_seed: int = 42,
    ) -> tuple[list[TrainingSample], list[GameResult], list[int]]:
        """Generate ``num_games`` self-play games serving all neural evals batched on ``device``."""
        if num_games <= 0:
            return [], [], []

        dev = torch.device(device)
        was_training = model.training
        orig_device = next(model.parameters()).device
        if orig_device != dev:
            model = model.to(dev)
        model.eval()

        for i in range(num_games):
            self._task_queue.put((base_seed + i * 100, config))

        all_samples: list[TrainingSample] = []
        all_results: list[GameResult] = []
        all_plies: list[int] = []
        completed = 0

        try:
            while completed < num_games:
                # 1. Harvest any finished games first
                while True:
                    try:
                        samples, res, plies = self._result_queue.get_nowait()
                        all_samples.extend(samples)
                        all_results.append(res)
                        all_plies.append(plies)
                        completed += 1
                    except queue.Empty:
                        break

                if completed >= num_games:
                    break

                # 2. Drain pending inference requests into one GPU batch
                pending_reqs: list[tuple[int, list[EncodedGraph], list[EncodedActions]]] = []
                total_graphs = 0

                try:
                    first_req = self._request_queue.get(timeout=0.005)
                    pending_reqs.append(first_req)
                    total_graphs += len(first_req[1])
                except queue.Empty:
                    continue

                deadline = time.perf_counter() + self.max_wait_s
                while total_graphs < self.max_batch_size:
                    remaining_time = deadline - time.perf_counter()
                    if remaining_time <= 0:
                        break
                    try:
                        req = self._request_queue.get(timeout=min(remaining_time, 0.0005))
                        pending_reqs.append(req)
                        total_graphs += len(req[1])
                    except queue.Empty:
                        break

                # 3. Run single batched forward pass on MPS/GPU
                flat_graphs: list[EncodedGraph] = []
                flat_actions: list[EncodedActions] = []
                slices: list[tuple[int, int, int]] = []  # (worker_id, start, end)

                for wid, gs, acts in pending_reqs:
                    start = len(flat_graphs)
                    flat_graphs.extend(gs)
                    flat_actions.extend(acts)
                    slices.append((wid, start, len(flat_graphs)))

                batch = collate_graph_batch(flat_graphs, flat_actions).to(dev)
                logits_list, values = model(batch)
                vals_cpu = values.cpu().tolist()
                probs_cpu = [torch.softmax(logits, dim=-1).cpu().tolist() for logits in logits_list]

                # 4. Dispatch responses back to each worker
                for wid, start, end in slices:
                    self._response_queues[wid].put((probs_cpu[start:end], vals_cpu[start:end]))
        finally:
            if was_training:
                model.train()

        return all_samples, all_results, all_plies

    def close(self) -> None:
        for _ in self._workers:
            self._task_queue.put(None)
        for p in self._workers:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()
        self._workers.clear()

    def __enter__(self) -> GPUSelfPlayPool:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
