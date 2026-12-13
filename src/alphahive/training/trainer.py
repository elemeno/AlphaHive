"""AlphaZero training step, atomic checkpointing, resumable state, and iterative trainer."""

from __future__ import annotations

import copy
import os
import random
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from alphahive.core.types import GameResult
from alphahive.nn.evaluator import get_best_device
from alphahive.nn.features import collate_graph_batch
from alphahive.nn.model import GNNConfig, HiveGNN
from alphahive.nn.symmetry import apply_symmetry_to_graph, random_symmetry_id
from alphahive.training.arena import ArenaConfig, ArenaResult, evaluate_models
from alphahive.training.benchmark_eval import (
    BenchmarkResult,
    append_metrics_jsonl,
    evaluate_against_baselines,
    metrics_to_dict,
)
from alphahive.training.buffer import ReplayBuffer, TrainingSample
from alphahive.training.distill import load_distillation_samples
from alphahive.training.inference_server import GPUSelfPlayPool
from alphahive.training.parallel import SelfPlayPool
from alphahive.training.selfplay import SelfPlayConfig


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Hyperparameters for the AlphaZero training loop."""

    lr: float = 1e-3
    min_lr: float = 1e-4
    lr_decay_iters: int = 200
    weight_decay: float = 1e-4
    batch_size: int = 64
    train_steps_per_iter: int = 20
    games_per_iter: int = 4
    num_workers: int = 1
    use_gpu_inference: bool = False
    gpu_max_batch_size: int = 64
    gpu_games_per_worker: int = 2
    gpu_fp16: bool = True
    num_iterations: int = 3  # 0 = run indefinitely until target_vs_heuristic or stop_requested
    buffer_capacity: int = 50_000
    grad_clip_norm: float = 1.0
    value_loss_weight: float = 1.0
    use_symmetry_augmentation: bool = True
    arena_games: int = 0
    arena_sims: int = 35
    arena_win_threshold: float = 0.55
    benchmark_every: int = 0
    benchmark_games: int = 4
    benchmark_sims: int = 50
    benchmark_mcts_games: int = 0
    benchmark_mcts_sims: int = 40
    milestone_checkpoint: str | None = None
    milestone_games: int = 6
    sparring_stop_threshold: float | None = 0.70
    distill_games_paths: tuple[str, ...] = ()
    distill_min_rating: float = 2200.0
    distill_ratio: float = 0.15
    distill_policy_smoothing: float = 0.05
    distill_warmup_steps: int = 0
    target_vs_heuristic: float | None = None
    save_buffer_every: int = 1
    keep_last_checkpoints: int = 5  # Rolling window of recent ckpt_iter_*.pt to keep (<=0 = keep all)
    milestone_every: int = 100      # Permanently retain ckpt_iter_*.pt every N iters (0 = none)
    train_device: str | None = None
    checkpoint_dir: str | None = None
    seed: int = 42


@dataclass(slots=True)
class IterationMetrics:
    """Summary metrics for one AlphaZero iteration (self-play + training + optional arena/benchmark)."""

    iteration: int
    games_played: int
    total_games_played: int
    samples_generated: int
    buffer_size: int
    white_wins: int
    black_wins: int
    draws: int
    avg_plies: float
    avg_loss: float
    avg_policy_loss: float
    avg_value_loss: float
    learning_rate: float
    elapsed_seconds: float
    games_per_min: float = 0.0
    arena_result: ArenaResult | None = None
    benchmark_result: BenchmarkResult | None = None


def train_step(
    model: HiveGNN,
    optimizer: torch.optim.Optimizer,
    samples: list[TrainingSample],
    device: torch.device | str,
    *,
    value_loss_weight: float = 1.0,
    grad_clip_norm: float = 1.0,
    use_symmetry_augmentation: bool = False,
    rng: random.Random | None = None,
) -> dict[str, float]:
    """Run one AlphaZero gradient update step on a mini-batch of ``TrainingSample``s."""
    model.train()
    graphs = [
        apply_symmetry_to_graph(s.encoded_graph, random_symmetry_id(rng))
        if use_symmetry_augmentation
        else s.encoded_graph
        for s in samples
    ]
    batch = collate_graph_batch(
        graphs,
        [s.encoded_actions for s in samples],
    ).to(device)

    target_values = torch.tensor(
        [s.value_target for s in samples], dtype=torch.float32, device=device
    )
    target_pis = [
        torch.from_numpy(s.policy_target).to(device=device, dtype=torch.float32)
        for s in samples
    ]

    optimizer.zero_grad()
    logits_list, pred_values = model(batch)

    value_loss = F.mse_loss(pred_values, target_values)
    policy_losses = [
        -(pi * F.log_softmax(logits, dim=-1)).sum()
        for pi, logits in zip(target_pis, logits_list)
    ]
    policy_loss = torch.stack(policy_losses).mean()
    total_loss = policy_loss + value_loss_weight * value_loss

    total_loss.backward()
    if grad_clip_norm > 0.0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
    optimizer.step()

    return {
        "loss": float(total_loss.item()),
        "policy_loss": float(policy_loss.item()),
        "value_loss": float(value_loss.item()),
    }


def _atomic_torch_save(payload: dict[str, Any], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, out_path)
    return out_path


def save_checkpoint(
    path: str | Path,
    model: HiveGNN,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    iteration: int = 0,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Atomically save model weights, GNN config, and optional optimizer state to disk."""
    out_path = Path(path)
    payload: dict[str, Any] = {
        "gnn_config": asdict(model.config),
        "model_state_dict": model.state_dict(),
        "iteration": iteration,
        "metadata": metadata or {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    return _atomic_torch_save(payload, out_path)


def _gnn_config_from_dict(
    cfg_dict: dict[str, Any],
    state_dict: dict[str, torch.Tensor] | None = None,
) -> GNNConfig:
    """Reconstruct ``GNNConfig`` with backwards-compatible defaults for legacy checkpoints."""
    d = dict(cfg_dict)
    if "node_feat_dim" not in d:
        if state_dict is not None and "node_encoder.0.weight" in state_dict:
            d["node_feat_dim"] = int(state_dict["node_encoder.0.weight"].shape[1])
        else:
            d["node_feat_dim"] = 21
    return GNNConfig(**d)


_CKPT_ITER_RE = re.compile(r"^ckpt_iter_(\d+)\.pt$")


def prune_checkpoints(
    checkpoint_dir: str | Path,
    *,
    keep_last: int = 5,
    milestone_every: int = 100,
) -> list[Path]:
    """Delete old ``ckpt_iter_*.pt`` files outside the rolling window and milestone cadence.

    Leaves ``best_model.pt``, ``latest_state.pt``, ``replay_buffer.pkl``, and any
    non-matching files untouched. When ``keep_last <= 0``, no files are deleted.
    """
    if keep_last <= 0:
        return []
    ckpt_dir = Path(checkpoint_dir)
    if not ckpt_dir.exists():
        return []

    matched: list[tuple[int, Path]] = []
    for path in ckpt_dir.iterdir():
        m = _CKPT_ITER_RE.match(path.name)
        if m and path.is_file():
            matched.append((int(m.group(1)), path))

    matched.sort(key=lambda item: item[0])
    recent_iters = {it for it, _ in matched[-keep_last:]}

    deleted: list[Path] = []
    for it, path in matched:
        is_milestone = milestone_every > 0 and it % milestone_every == 0
        if is_milestone or it in recent_iters:
            continue
        path.unlink(missing_ok=True)
        deleted.append(path)
    return deleted


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[HiveGNN, dict[str, Any]]:
    """Load a ``HiveGNN`` model and checkpoint metadata from disk."""
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    cfg = _gnn_config_from_dict(payload["gnn_config"], payload.get("model_state_dict"))
    model = HiveGNN(cfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload


class AlphaZeroTrainer:
    """Orchestrates crash-safe, resumable self-play and GNN optimization iterations."""

    def __init__(
        self,
        model: HiveGNN,
        train_config: TrainConfig | None = None,
        selfplay_config: SelfPlayConfig | None = None,
    ) -> None:
        self.train_config = train_config or TrainConfig()
        self.selfplay_config = selfplay_config or SelfPlayConfig()
        self.train_device = (
            torch.device(self.train_config.train_device)
            if self.train_config.train_device is not None
            else get_best_device(prefer_mps=True)
        )
        self.model = model.to(self.train_device)
        self.best_model = copy.deepcopy(self.model).to("cpu")
        self.best_model.eval()
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.train_config.lr,
            weight_decay=self.train_config.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, self.train_config.lr_decay_iters),
            eta_min=self.train_config.min_lr,
        )
        self.buffer = ReplayBuffer(capacity=self.train_config.buffer_capacity)
        self._rng = random.Random(self.train_config.seed)
        self.iteration = 0
        self.total_games_played = 0
        self._stop_requested = False
        self._sparring_disabled = False
        self._sparring_threshold_hits = 0
        self._milestone_model: HiveGNN | None = None
        self._milestone_label: str | None = None
        if self.train_config.milestone_checkpoint is not None:
            ms_path = Path(self.train_config.milestone_checkpoint)
            if ms_path.exists():
                self._milestone_model, ms_payload = load_checkpoint(ms_path, device="cpu")
                self._milestone_label = f"{ms_path.name} (iter {ms_payload.get('iteration', '?')})"

        self._distill_samples: list[TrainingSample] = []
        self._distill_stats: dict[str, int] = {}
        if self.train_config.distill_games_paths:
            self._distill_samples, self._distill_stats = load_distillation_samples(
                self.train_config.distill_games_paths,
                expansions=self.selfplay_config.expansions,
                min_rating=self.train_config.distill_min_rating,
                policy_smoothing=self.train_config.distill_policy_smoothing,
                value_discount=self.selfplay_config.value_discount,
            )

    def request_stop(self) -> None:
        """Signal the training loop to stop cleanly after the current iteration."""
        self._stop_requested = True

    def _sample_mixed_batch(
        self,
        batch_size: int,
        *,
        distill_ratio: float | None = None,
    ) -> list[TrainingSample]:
        """Sample a mini-batch mixing self-play replay buffer and optional high-Elo distillation."""
        ratio = self.train_config.distill_ratio if distill_ratio is None else distill_ratio
        if not self._distill_samples or ratio <= 0.0:
            return self.buffer.sample(batch_size, rng=self._rng)
        if len(self.buffer) == 0:
            n_d = min(batch_size, len(self._distill_samples))
            return self._rng.sample(self._distill_samples, n_d)
        n_distill = max(1, min(batch_size - 1, int(round(batch_size * ratio))))
        n_distill = min(n_distill, len(self._distill_samples))
        n_buf = batch_size - n_distill
        buf_part = self.buffer.sample(n_buf, rng=self._rng)
        distill_part = self._rng.sample(self._distill_samples, n_distill)
        return buf_part + distill_part

    def warmup_from_distill(
        self,
        steps: int = 200,
        *,
        batch_size: int | None = None,
        distill_ratio: float = 0.50,
    ) -> dict[str, float]:
        """Run a 50/50 self-play + high-Elo distillation warmup pass without overwriting self-play."""
        if not self._distill_samples or steps <= 0:
            return {"steps": 0, "avg_loss": 0.0, "avg_policy_loss": 0.0, "avg_value_loss": 0.0}

        bs = batch_size or self.train_config.batch_size
        loss_sum = 0.0
        pol_sum = 0.0
        val_sum = 0.0
        for _ in range(steps):
            batch_samples = self._sample_mixed_batch(bs, distill_ratio=distill_ratio)
            stats = train_step(
                self.model,
                self.optimizer,
                batch_samples,
                self.train_device,
                value_loss_weight=self.train_config.value_loss_weight,
                grad_clip_norm=self.train_config.grad_clip_norm,
                use_symmetry_augmentation=self.train_config.use_symmetry_augmentation,
                rng=self._rng,
            )
            loss_sum += stats["loss"]
            pol_sum += stats["policy_loss"]
            val_sum += stats["value_loss"]

        self.best_model = copy.deepcopy(self.model).to("cpu")
        self.best_model.eval()
        return {
            "steps": steps,
            "avg_loss": loss_sum / steps,
            "avg_policy_loss": pol_sum / steps,
            "avg_value_loss": val_sum / steps,
        }

    def pretrain_from_buffer(
        self,
        buffer_path: str | Path,
        *,
        steps: int = 300,
        batch_size: int | None = None,
    ) -> dict[str, float]:
        """Bootstrap this model from an existing persisted ``replay_buffer.pkl`` (architecture transfer)."""
        self.buffer = ReplayBuffer.load(buffer_path, capacity_override=self.train_config.buffer_capacity)
        if len(self.buffer) == 0:
            raise ValueError(f"Replay buffer at {buffer_path} is empty")

        bs = batch_size or self.train_config.batch_size
        loss_sum = 0.0
        pol_sum = 0.0
        val_sum = 0.0

        for _ in range(steps):
            batch_samples = self.buffer.sample(bs, rng=self._rng)
            stats = train_step(
                self.model,
                self.optimizer,
                batch_samples,
                self.train_device,
                value_loss_weight=self.train_config.value_loss_weight,
                grad_clip_norm=self.train_config.grad_clip_norm,
                use_symmetry_augmentation=self.train_config.use_symmetry_augmentation,
                rng=self._rng,
            )
            loss_sum += stats["loss"]
            pol_sum += stats["policy_loss"]
            val_sum += stats["value_loss"]

        self.best_model = copy.deepcopy(self.model).to("cpu")
        self.best_model.eval()

        if self.train_config.checkpoint_dir is not None:
            ckpt_dir = Path(self.train_config.checkpoint_dir)
            save_checkpoint(
                ckpt_dir / "best_model.pt",
                self.best_model,
                iteration=self.iteration,
                metadata={"bootstrapped_from": str(buffer_path), "steps": steps},
            )
            self.save_full_state(ckpt_dir, save_buffer=True)

        denom = max(1, steps)
        return {
            "loss": loss_sum / denom,
            "policy_loss": pol_sum / denom,
            "value_loss": val_sum / denom,
            "buffer_size": float(len(self.buffer)),
        }

    def save_full_state(self, checkpoint_dir: str | Path, *, save_buffer: bool = True) -> Path:
        """Atomically save full resumable training state (model, best, optimizer, scheduler, buffer)."""
        ckpt_dir = Path(checkpoint_dir)
        state_payload: dict[str, Any] = {
            "gnn_config": asdict(self.model.config),
            "model_state_dict": self.model.state_dict(),
            "best_model_state_dict": self.best_model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "iteration": self.iteration,
            "total_games_played": self.total_games_played,
        }
        state_path = _atomic_torch_save(state_payload, ckpt_dir / "latest_state.pt")
        if save_buffer and len(self.buffer) > 0:
            self.buffer.save(ckpt_dir / "replay_buffer.pkl")
        return state_path

    def resume_from_dir(self, checkpoint_dir: str | Path, *, reset_lr: bool = False) -> bool:
        """Restore full training state from ``checkpoint_dir/latest_state.pt`` if present.

        When ``reset_lr=True``, keeps model weights, optimizer moments, and replay
        buffer, but resets the learning rate and cosine schedule to the current
        ``train_config`` (``lr``, ``min_lr``, ``lr_decay_iters``).

        Returns True if a previous state was restored, False if starting fresh.
        """
        ckpt_dir = Path(checkpoint_dir)
        state_path = ckpt_dir / "latest_state.pt"
        if not state_path.exists():
            return False

        payload = torch.load(state_path, map_location=self.train_device, weights_only=True)
        cfg = _gnn_config_from_dict(payload["gnn_config"], payload.get("model_state_dict"))
        self.model = HiveGNN(cfg).to(self.train_device)
        self.model.load_state_dict(payload["model_state_dict"])

        self.best_model = HiveGNN(cfg).to("cpu")
        self.best_model.load_state_dict(payload["best_model_state_dict"])
        self.best_model.eval()

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.train_config.lr,
            weight_decay=self.train_config.weight_decay,
        )
        self.optimizer.load_state_dict(payload["optimizer_state_dict"])

        if reset_lr:
            for pg in self.optimizer.param_groups:
                pg["lr"] = self.train_config.lr
                pg["initial_lr"] = self.train_config.lr

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, self.train_config.lr_decay_iters),
            eta_min=self.train_config.min_lr,
        )
        if not reset_lr and "scheduler_state_dict" in payload:
            self.scheduler.load_state_dict(payload["scheduler_state_dict"])

        self.iteration = int(payload.get("iteration", 0))
        self.total_games_played = int(payload.get("total_games_played", 0))

        buf_path = ckpt_dir / "replay_buffer.pkl"
        if buf_path.exists():
            self.buffer = ReplayBuffer.load(buf_path, capacity_override=self.train_config.buffer_capacity)

        return True

    def run_iteration(
        self,
        *,
        pool: SelfPlayPool | None = None,
        gpu_pool: GPUSelfPlayPool | None = None,
    ) -> IterationMetrics:
        """Execute one full AlphaZero iteration: self-play -> train -> optional arena/benchmark."""
        t0 = time.perf_counter()
        self.iteration += 1

        sp_source = self.best_model if self.train_config.arena_games > 0 else self.model
        base_seed = self.train_config.seed + self.iteration * 10_000
        iter_sp_cfg = (
            replace(self.selfplay_config, sparring_prob=0.0)
            if self._sparring_disabled and self.selfplay_config.sparring_prob > 0.0
            else self.selfplay_config
        )

        if gpu_pool is not None:
            samples, results, plies_list = gpu_pool.generate(
                sp_source,
                num_games=self.train_config.games_per_iter,
                config=iter_sp_cfg,
                device=self.train_device,
                base_seed=base_seed,
            )
        elif pool is not None:
            samples, results, plies_list = pool.generate(
                sp_source,
                num_games=self.train_config.games_per_iter,
                config=iter_sp_cfg,
                base_seed=base_seed,
            )
        else:
            with SelfPlayPool(num_workers=self.train_config.num_workers) as temp_pool:
                samples, results, plies_list = temp_pool.generate(
                    sp_source,
                    num_games=self.train_config.games_per_iter,
                    config=iter_sp_cfg,
                    base_seed=base_seed,
                )

        self.buffer.extend(samples)
        samples_generated = len(samples)
        self.total_games_played += len(results)
        white_wins = sum(1 for r in results if r is GameResult.WHITE_WINS)
        black_wins = sum(1 for r in results if r is GameResult.BLACK_WINS)
        draws = len(results) - white_wins - black_wins
        avg_plies = sum(plies_list) / max(1, len(plies_list))

        # Train on replay buffer batches on M4 Max MPS (or configured device)
        loss_sum = 0.0
        pol_sum = 0.0
        val_sum = 0.0
        steps = self.train_config.train_steps_per_iter if len(self.buffer) > 0 else 0

        for _ in range(steps):
            batch_samples = self._sample_mixed_batch(self.train_config.batch_size)
            stats = train_step(
                self.model,
                self.optimizer,
                batch_samples,
                self.train_device,
                value_loss_weight=self.train_config.value_loss_weight,
                grad_clip_norm=self.train_config.grad_clip_norm,
                use_symmetry_augmentation=self.train_config.use_symmetry_augmentation,
                rng=self._rng,
            )
            loss_sum += stats["loss"]
            pol_sum += stats["policy_loss"]
            val_sum += stats["value_loss"]

        current_lr = float(self.optimizer.param_groups[0]["lr"])
        if steps > 0 and self.scheduler.last_epoch < self.scheduler.T_max:
            self.scheduler.step()

        arena_result: ArenaResult | None = None
        if self.train_config.arena_games > 0:
            arena_cfg = ArenaConfig(
                num_games=self.train_config.arena_games,
                num_simulations=self.train_config.arena_sims,
                max_plies=self.selfplay_config.max_plies,
                win_threshold=self.train_config.arena_win_threshold,
                device=self.selfplay_config.mcts_device,
                expansions=self.selfplay_config.expansions,
                tournament_rule_no_first_turn_queen=self.selfplay_config.tournament_rule_no_first_turn_queen,
            )
            arena_result = evaluate_models(
                challenger=self.model,
                champion=self.best_model,
                config=arena_cfg,
                seed=self.train_config.seed + self.iteration * 100_000,
                pool=pool,
            )
            if arena_result.promoted:
                self.best_model = copy.deepcopy(self.model).to("cpu")
                self.best_model.eval()
        else:
            self.best_model = copy.deepcopy(self.model).to("cpu")
            self.best_model.eval()

        benchmark_result: BenchmarkResult | None = None
        if (
            self.train_config.benchmark_every > 0
            and self.iteration % self.train_config.benchmark_every == 0
        ):
            benchmark_result = evaluate_against_baselines(
                self.best_model,
                games_vs_random=self.train_config.benchmark_games,
                games_vs_heuristic=self.train_config.benchmark_games,
                games_vs_mcts_heuristic=self.train_config.benchmark_mcts_games,
                mcts_heuristic_sims=self.train_config.benchmark_mcts_sims,
                milestone_model=self._milestone_model,
                milestone_label=self._milestone_label,
                games_vs_milestone=self.train_config.milestone_games if self._milestone_model else 0,
                mcts_sims=self.train_config.benchmark_sims,
                max_plies=self.selfplay_config.max_plies,
                expansions=self.selfplay_config.expansions,
                device=self.selfplay_config.mcts_device,
                seed=self.train_config.seed + self.iteration * 1_000_000,
                num_workers=self.train_config.num_workers,
                pool=pool,
            )
            if (
                not self._sparring_disabled
                and self.selfplay_config.sparring_checkpoint is not None
                and self.selfplay_config.sparring_prob > 0.0
                and self.train_config.sparring_stop_threshold is not None
                and benchmark_result.vs_milestone_score is not None
            ):
                if benchmark_result.vs_milestone_score >= self.train_config.sparring_stop_threshold:
                    self._sparring_threshold_hits += 1
                    if self._sparring_threshold_hits >= 2:
                        self._sparring_disabled = True
                        print(
                            f"Sparring auto-disabled at iter {self.iteration}: "
                            f"vsMilestone={benchmark_result.vs_milestone_score * 100:.0f}% "
                            f">= {self.train_config.sparring_stop_threshold * 100:.0f}% (2 consecutive)",
                            flush=True,
                        )
                else:
                    self._sparring_threshold_hits = 0

        elapsed = time.perf_counter() - t0
        metrics = IterationMetrics(
            iteration=self.iteration,
            games_played=self.train_config.games_per_iter,
            total_games_played=self.total_games_played,
            samples_generated=samples_generated,
            buffer_size=len(self.buffer),
            white_wins=white_wins,
            black_wins=black_wins,
            draws=draws,
            avg_plies=round(avg_plies, 2),
            avg_loss=loss_sum / max(1, steps),
            avg_policy_loss=pol_sum / max(1, steps),
            avg_value_loss=val_sum / max(1, steps),
            learning_rate=current_lr,
            elapsed_seconds=round(elapsed, 3),
            games_per_min=round((self.train_config.games_per_iter / max(1e-6, elapsed)) * 60.0, 2),
            arena_result=arena_result,
            benchmark_result=benchmark_result,
        )

        if self.train_config.checkpoint_dir is not None:
            ckpt_dir = Path(self.train_config.checkpoint_dir)
            ckpt_path = ckpt_dir / f"ckpt_iter_{self.iteration:04d}.pt"
            save_checkpoint(
                ckpt_path,
                self.model,
                iteration=self.iteration,
                metadata={
                    "buffer_size": len(self.buffer),
                    "total_games_played": self.total_games_played,
                    "avg_loss": metrics.avg_loss,
                },
            )
            prune_checkpoints(
                ckpt_dir,
                keep_last=self.train_config.keep_last_checkpoints,
                milestone_every=self.train_config.milestone_every,
            )
            if arena_result is None or arena_result.promoted:
                save_checkpoint(
                    ckpt_dir / "best_model.pt",
                    self.best_model,
                    iteration=self.iteration,
                    metadata={
                        "buffer_size": len(self.buffer),
                        "total_games_played": self.total_games_played,
                        "avg_loss": metrics.avg_loss,
                    },
                )
            should_save_buf = (
                self.train_config.save_buffer_every > 0
                and self.iteration % self.train_config.save_buffer_every == 0
            )
            self.save_full_state(ckpt_dir, save_buffer=should_save_buf)
            append_metrics_jsonl(ckpt_dir / "metrics.jsonl", metrics_to_dict(metrics))

        return metrics

    def run(
        self,
        *,
        on_iteration: Callable[[IterationMetrics], None] | None = None,
    ) -> list[IterationMetrics]:
        """Run training iterations using a persistent worker pool until done, goal reached, or stopped."""
        history: list[IterationMetrics] = []
        max_iters = self.train_config.num_iterations
        completed = 0

        use_gpu_sp = self.train_config.use_gpu_inference and self.train_config.num_workers >= 1
        gpu_pool = (
            GPUSelfPlayPool(
                num_workers=self.train_config.num_workers,
                max_batch_size=self.train_config.gpu_max_batch_size,
                games_per_worker=self.train_config.gpu_games_per_worker,
                use_fp16=self.train_config.gpu_fp16,
            )
            if use_gpu_sp
            else None
        )
        need_cpu_pool = (
            not use_gpu_sp
            or self.train_config.arena_games > 0
            or self.train_config.benchmark_every > 0
        )
        cpu_pool = SelfPlayPool(num_workers=self.train_config.num_workers) if need_cpu_pool else None

        try:
            while not self._stop_requested:
                if max_iters > 0 and completed >= max_iters:
                    break

                metrics = self.run_iteration(pool=cpu_pool, gpu_pool=gpu_pool)
                history.append(metrics)
                completed += 1

                if on_iteration is not None:
                    on_iteration(metrics)

                if (
                    self.train_config.target_vs_heuristic is not None
                    and metrics.benchmark_result is not None
                    and metrics.benchmark_result.vs_heuristic_score
                    >= self.train_config.target_vs_heuristic
                ):
                    break
        finally:
            if gpu_pool is not None:
                gpu_pool.close()
            if cpu_pool is not None:
                cpu_pool.close()

        # Ensure replay buffer is persisted on graceful stop even if save_buffer_every > 1
        if self._stop_requested and self.train_config.checkpoint_dir is not None:
            self.save_full_state(self.train_config.checkpoint_dir, save_buffer=True)

        return history
