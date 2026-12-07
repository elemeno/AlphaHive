"""Centralized MPS/GPU Batched Inference Server + Persistent Worker Pool for Self-Play.

Architecture:
- ``num_workers`` persistent CPU worker processes run Hive game logic, virtual-loss
  batched MCTS, and local ``encode_state``/``encode_actions`` (sending only lean
  NumPy array tuples over direct OS ``multiprocessing.Queue`` pipes).
- Each worker runs ``games_per_worker`` pipelined game threads (default 2) so while
  one game thread waits on the GPU response queue (releasing the GIL), sibling
  threads prepare the next MCTS leaf batch — keeping MPS batch sizes saturated.
- The main process runs a single batched GPU inference loop on Apple Silicon ``mps``
  in ``float16`` (by default on MPS) with a single GPU->CPU synchronization per batch.
"""

from __future__ import annotations

import copy
import multiprocessing
import queue
import threading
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
    """MCTS ``Evaluator`` inside a CPU worker that sends lean graph batches to the GPU server."""

    def __init__(
        self,
        slot_id: int,
        request_queue: Any,
        response_queue: Any,
    ) -> None:
        self._slot_id = slot_id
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
        raw_graphs = []
        raw_actions = []
        for s, acts in zip(states, legal_actions_list):
            g = encode_state(s)
            a = encode_actions(g, acts)
            # Strip coord_to_idx dict from IPC payload (unused by GPU server)
            raw_graphs.append((g.node_features, g.edge_src, g.edge_dst, g.edge_dir, g.global_features))
            raw_actions.append((a.action_kind, a.piece_type, a.src_node, a.dst_node))

        self._request_queue.put((self._slot_id, raw_graphs, raw_actions))
        probs_list, vals_list = self._response_queue.get()

        results: list[tuple[dict[Action, float], float]] = []
        for acts, probs, val in zip(legal_actions_list, probs_list, vals_list):
            results.append(({a: float(p) for a, p in zip(acts, probs)}, float(val)))
        return results


def _run_slot_loop(
    slot_id: int,
    task_queue: Any,
    result_queue: Any,
    request_queue: Any,
    response_queue: Any,
) -> None:
    remote_eval = RemoteGPUEvaluator(slot_id, request_queue, response_queue)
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


def _gpu_selfplay_worker_loop(
    slots: list[tuple[int, Any]],
    task_queue: Any,
    result_queue: Any,
    request_queue: Any,
) -> None:
    """Persistent CPU worker loop running ``len(slots)`` pipelined game threads."""
    torch.set_num_threads(1)
    if len(slots) == 1:
        slot_id, resp_q = slots[0]
        _run_slot_loop(slot_id, task_queue, result_queue, request_queue, resp_q)
        return

    threads = [
        threading.Thread(
            target=_run_slot_loop,
            args=(slot_id, task_queue, result_queue, request_queue, resp_q),
            daemon=True,
        )
        for slot_id, resp_q in slots
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


class GPUSelfPlayPool:
    """Persistent CPU worker pool backed by a centralized MPS/GPU batched inference loop."""

    def __init__(
        self,
        num_workers: int = 8,
        *,
        max_batch_size: int = 64,
        max_wait_ms: float = 2.0,
        games_per_worker: int = 2,
        use_fp16: bool = True,
    ) -> None:
        self.num_workers = max(1, num_workers)
        self.max_batch_size = max(1, max_batch_size)
        self.max_wait_s = max(0.0002, max_wait_ms / 1000.0)
        self.games_per_worker = max(1, games_per_worker)
        self.use_fp16 = bool(use_fp16)

        ctx = multiprocessing.get_context("spawn")
        self._task_queue = ctx.Queue()
        self._result_queue = ctx.Queue()
        self._request_queue = ctx.Queue()
        total_slots = self.num_workers * self.games_per_worker
        self._response_queues = [ctx.Queue() for _ in range(total_slots)]
        self._workers = []
        for wid in range(self.num_workers):
            base = wid * self.games_per_worker
            worker_slots = [
                (base + offset, self._response_queues[base + offset])
                for offset in range(self.games_per_worker)
            ]
            p = ctx.Process(
                target=_gpu_selfplay_worker_loop,
                args=(
                    worker_slots,
                    self._task_queue,
                    self._result_queue,
                    self._request_queue,
                ),
                daemon=True,
            )
            self._workers.append(p)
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
        run_fp16 = self.use_fp16 and dev.type == "mps"
        was_training = model.training
        if run_fp16:
            inf_model = copy.deepcopy(model).to(device=dev, dtype=torch.float16)
            inf_model.eval()
        else:
            orig_device = next(model.parameters()).device
            inf_model = model if orig_device == dev else model.to(dev)
            inf_model.eval()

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
                pending_reqs: list[tuple[int, list[tuple[Any, ...]], list[tuple[Any, ...]]]] = []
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

                # 3. Run single batched forward pass on MPS/GPU with single GPU->CPU sync
                flat_graphs: list[EncodedGraph] = []
                flat_actions: list[EncodedActions] = []
                slices: list[tuple[int, int, int]] = []  # (slot_id, start, end)

                for slot_id, gs, acts in pending_reqs:
                    start = len(flat_graphs)
                    for nf, es, ed, edir, gf in gs:
                        flat_graphs.append(EncodedGraph(nf, es, ed, edir, gf, {}))
                    for ak, pt, sn, dn in acts:
                        flat_actions.append(EncodedActions(ak, pt, sn, dn))
                    slices.append((slot_id, start, len(flat_graphs)))

                batch = collate_graph_batch(flat_graphs, flat_actions).to(dev)
                if run_fp16:
                    batch.node_features = batch.node_features.to(torch.float16)
                    batch.global_features = batch.global_features.to(torch.float16)

                logits_list, values = inf_model(batch)
                flat_probs = torch.cat(
                    [torch.softmax(logits.float(), dim=-1) for logits in logits_list], dim=0
                )
                vals_cpu = values.float().cpu().tolist()
                flat_cpu = flat_probs.cpu().tolist()

                probs_cpu: list[list[float]] = []
                idx = 0
                for count in batch.action_counts:
                    probs_cpu.append(flat_cpu[idx : idx + count])
                    idx += count

                # 4. Dispatch responses back to each slot
                for slot_id, start, end in slices:
                    self._response_queues[slot_id].put((probs_cpu[start:end], vals_cpu[start:end]))
        finally:
            if not run_fp16 and was_training:
                model.train()

        return all_samples, all_results, all_plies

    def close(self) -> None:
        total_slots = self.num_workers * self.games_per_worker
        for _ in range(total_slots):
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
