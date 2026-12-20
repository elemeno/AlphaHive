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

import numpy as np
import torch
import torch.nn.functional as F

from alphahive.core.types import GameResult
from alphahive.nn.evaluator import get_best_device
from alphahive.nn.features import collate_graph_batch
from alphahive.nn.model import GNNConfig, HiveGNN, gnn_config_from_dict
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
from alphahive.training.validation import (
    ValidationResult,
    ValidationSample,
    evaluate_validation_set,
    load_exclusion_manifest,
    load_validation_samples,
)


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Hyperparameters for the AlphaZero training loop."""

    lr: float = 1e-3
    min_lr: float = 1e-4
    lr_decay_iters: int = 200
    weight_decay: float = 1e-4
    batch_size: int = 64
    train_steps_per_iter: int = 20
    target_replay_ratio: float | None = None  # If > 0, derive steps from new_samples * ratio / batch_size
    min_train_steps: int = 10
    max_train_steps: int = 200
    ema_decay: float = 0.0  # e.g. 0.99 for exponential moving average weights used in self-play/eval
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
    ladder_checkpoints: tuple[str, ...] = ()
    ladder_games: int = 16
    sparring_stop_threshold: float | None = 0.70
    distill_games_paths: tuple[str, ...] = ()
    distill_min_rating: float = 2200.0
    distill_ratio: float = 0.15
    distill_policy_smoothing: float = 0.05
    distill_warmup_steps: int = 0
    val_games_paths: tuple[str, ...] = ()
    val_min_rating: float = 2200.0
    val_fraction: float = 0.10
    val_max_samples: int = 2000
    val_every: int = 1
    selfplay_val_games: int = 0  # Opt-in: whole held-out self-play games per val_every iters
    exclude_game_ids_path: str | None = None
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
    selfplay_games_per_min: float = 0.0
    train_samples_per_sec: float = 0.0
    selfplay_seconds: float = 0.0
    train_seconds: float = 0.0
    arena_seconds: float = 0.0
    benchmark_seconds: float = 0.0
    val_seconds: float = 0.0
    checkpoint_seconds: float = 0.0
    train_steps: int = 0
    policy_samples_generated: int = 0
    policy_samples_consumed: int = 0
    value_samples_consumed: int = 0
    replay_policy_reads: int = 0
    replay_value_reads: int = 0
    replay_policy_weight_sum: float = 0.0
    distill_policy_reads: int = 0
    distill_value_reads: int = 0
    distill_policy_weight_sum: float = 0.0
    realized_selfplay_policy_ratio: float | None = None
    realized_selfplay_value_ratio: float | None = None
    best_model_iteration: int = 0
    arena_result: ArenaResult | None = None
    benchmark_result: BenchmarkResult | None = None
    validation_result: ValidationResult | None = None
    raw_validation_result: ValidationResult | None = None
    ema_validation_result: ValidationResult | None = None
    sp_val_samples_count: int = 0
    sp_val_policy_count: int = 0
    sp_val_policy_kl: float | None = None
    sp_val_value_loss: float | None = None
    sp_samegen_policy_kl: float | None = None
    sp_samegen_value_loss: float | None = None
    sp_train_eval_policy_kl: float | None = None
    sp_train_eval_value_loss: float | None = None


def _compute_batch_losses(
    model: HiveGNN,
    samples: list[TrainingSample],
    device: torch.device | str,
    *,
    use_symmetry_augmentation: bool = False,
    rng: random.Random | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute vectorized ``(policy_ce, policy_kl, value_loss, pw_sum)`` for a batch."""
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
    flat_target_pi = torch.from_numpy(
        np.concatenate([s.policy_target for s in samples], axis=0)
    ).to(device=device, dtype=torch.float32)

    flat_logits, pred_values, wdl_logits = model.forward_training(batch)

    if model.config.use_wdl_value_head and wdl_logits is not None:
        # Train WDL head on exact categorical outcomes (0=loss, 1=draw, 2=win)
        # so value_discount never leaks into the draw class.
        wdl_classes = [
            int(wdl)
            if (wdl := getattr(s, "outcome_wdl", None)) is not None
            else (2 if s.value_target > 1e-6 else (0 if s.value_target < -1e-6 else 1))
            for s in samples
        ]
        wdl_target_idx = torch.tensor(wdl_classes, dtype=torch.int64, device=device)
        value_loss = F.cross_entropy(wdl_logits.float(), wdl_target_idx)
    else:
        value_loss = F.mse_loss(pred_values.float(), target_values)

    # Vectorized padded-masked policy cross-entropy & KL divergence
    bs = batch.batch_size
    max_a = max(batch.action_counts)
    counts = torch.tensor(batch.action_counts, dtype=torch.int64, device=device)
    offsets = torch.cumsum(counts, dim=0) - counts
    pos_in_graph = torch.arange(flat_logits.shape[0], device=device) - offsets[batch.action_batch]

    padded_logits = torch.full((bs, max_a), float("-inf"), dtype=torch.float32, device=device)
    padded_logits[batch.action_batch, pos_in_graph] = flat_logits.float()
    padded_pi = torch.zeros((bs, max_a), dtype=torch.float32, device=device)
    padded_pi[batch.action_batch, pos_in_graph] = flat_target_pi
    valid_mask = torch.zeros((bs, max_a), dtype=torch.bool, device=device)
    valid_mask[batch.action_batch, pos_in_graph] = True

    log_probs = F.log_softmax(padded_logits, dim=-1)
    safe_log_probs = torch.where(valid_mask, log_probs, torch.zeros_like(log_probs))
    per_sample_ce = -(padded_pi * safe_log_probs).sum(dim=-1)

    safe_log_pi = torch.where(
        padded_pi > 1e-12,
        torch.log(padded_pi.clamp_min(1e-12)),
        torch.zeros_like(padded_pi),
    )
    target_entropy = -(padded_pi * safe_log_pi).sum(dim=-1)
    per_sample_kl = (per_sample_ce - target_entropy).clamp_min(0.0)

    policy_weights = torch.tensor(
        [float(getattr(s, "policy_weight", 1.0)) for s in samples],
        dtype=torch.float32,
        device=device,
    )
    pw_sum = policy_weights.sum()
    denom = pw_sum.clamp_min(1e-6)
    policy_ce = (per_sample_ce * policy_weights).sum() / denom
    policy_kl = (per_sample_kl * policy_weights).sum() / denom
    return policy_ce, policy_kl, value_loss, pw_sum


def _queen_safety_targets(samples: list[TrainingSample], device: torch.device | str) -> torch.Tensor:
    """Compute 4 auxiliary Queen-safety targets per sample from ``EncodedGraph`` + ``EncodedActions``."""
    rows: list[list[float]] = []
    for s in samples:
        nf = s.encoded_graph.node_features
        ea = s.encoded_actions
        move_mask = ea.action_kind == 1
        num_moves = int(move_mask.sum())
        mobility = min(num_moves, 60) / 60.0

        move_srcs = ea.src_node[move_mask]
        can_escape = 1.0 if (num_moves > 0 and bool((nf[move_srcs, 14] > 0.5).any())) else 0.0
        has_rescue = 1.0 if (num_moves > 0 and bool((nf[move_srcs, 19] > 0.5).any())) else 0.0

        non_pass_mask = ea.action_kind != 2
        dsts = ea.dst_node[non_pass_mask]
        opp_threat = 1.0 if (dsts.size > 0 and bool((nf[dsts, 20] > 0.5).any())) else 0.0
        rows.append([mobility, can_escape, has_rescue, opp_threat])
    return torch.tensor(rows, dtype=torch.float32, device=device)


def train_step(
    model: HiveGNN,
    optimizer: torch.optim.Optimizer,
    samples: list[TrainingSample],
    device: torch.device | str,
    *,
    value_loss_weight: float = 1.0,
    queen_safety_loss_weight: float = 0.15,
    grad_clip_norm: float = 1.0,
    use_symmetry_augmentation: bool = False,
    rng: random.Random | None = None,
) -> dict[str, float]:
    """Run one AlphaZero gradient update step on a mini-batch of ``TrainingSample``s."""
    model.train()
    optimizer.zero_grad()
    policy_loss, _policy_kl, value_loss, _pw_sum = _compute_batch_losses(
        model,
        samples,
        device,
        use_symmetry_augmentation=use_symmetry_augmentation,
        rng=rng,
    )
    total_loss = policy_loss + value_loss_weight * value_loss
    qs_logits = getattr(model, "_last_queen_safety_logits", None)
    if model.config.use_queen_safety_head and qs_logits is not None and queen_safety_loss_weight > 0.0:
        qs_targets = _queen_safety_targets(samples, device)
        qs_loss = F.mse_loss(torch.sigmoid(qs_logits.float()), qs_targets)
        total_loss = total_loss + queen_safety_loss_weight * qs_loss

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
    return gnn_config_from_dict(cfg_dict, state_dict)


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
        self.ema_model: HiveGNN | None = None
        if self.train_config.ema_decay > 0.0:
            self.ema_model = copy.deepcopy(self.model).to(self.train_device)
            self.ema_model.eval()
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
        self.best_model_iteration = 0
        self._buffer_saved_iteration = 0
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

        self._ladder_models: list[tuple[str, HiveGNN]] = []
        for raw_lp in self.train_config.ladder_checkpoints:
            lp = Path(raw_lp)
            if lp.exists():
                lm, l_payload = load_checkpoint(lp, device="cpu")
                self._ladder_models.append((f"{lp.name} (iter {l_payload.get('iteration', '?')})", lm))

        self._excluded_game_ids: set[str] = set()
        if self.train_config.exclude_game_ids_path is not None:
            self._excluded_game_ids |= load_exclusion_manifest(self.train_config.exclude_game_ids_path)

        self._val_samples: list[ValidationSample] = []
        self._val_stats: dict[str, int] = {}
        if self.train_config.val_games_paths:
            self._val_samples, heldout_ids, self._val_stats = load_validation_samples(
                self.train_config.val_games_paths,
                expansions=self.selfplay_config.expansions,
                min_rating=self.train_config.val_min_rating,
                val_fraction=self.train_config.val_fraction,
                max_samples=self.train_config.val_max_samples,
                seed=self.train_config.seed,
            )
            self._excluded_game_ids |= heldout_ids

        if self._excluded_game_ids:
            self.selfplay_config = replace(
                self.selfplay_config,
                seed_exclude_game_ids=self.selfplay_config.seed_exclude_game_ids
                | frozenset(self._excluded_game_ids),
            )

        self._distill_samples: list[TrainingSample] = []
        self._distill_stats: dict[str, int] = {}
        if self.train_config.distill_games_paths:
            self._distill_samples, self._distill_stats = load_distillation_samples(
                self.train_config.distill_games_paths,
                expansions=self.selfplay_config.expansions,
                min_rating=self.train_config.distill_min_rating,
                policy_smoothing=self.train_config.distill_policy_smoothing,
                value_discount=self.selfplay_config.value_discount,
                exclude_game_ids=self._excluded_game_ids or None,
            )

    def request_stop(self) -> None:
        """Signal the training loop to stop cleanly after the current iteration."""
        self._stop_requested = True

    @torch.no_grad()
    def _evaluate_samples_loss(
        self, model: HiveGNN, samples: list[TrainingSample]
    ) -> tuple[float | None, float, int]:
        """Evaluate ``model`` in eval mode returning ``(policy_kl_or_none, value_loss, active_policy_count)``."""
        if not samples:
            return None, 0.0, 0
        was_training = model.training
        model.eval()
        bs = max(1, self.train_config.batch_size)
        kl_num = 0.0
        kl_den = 0.0
        val_num = 0.0
        n_total = 0
        active_pol = 0
        for start in range(0, len(samples), bs):
            chunk = samples[start : start + bs]
            _ce, kl, v_loss, pw_sum = _compute_batch_losses(model, chunk, self.train_device)
            pw_val = float(pw_sum.item())
            kl_num += float(kl.item()) * pw_val
            kl_den += pw_val
            active_pol += sum(1 for s in chunk if float(getattr(s, "policy_weight", 1.0)) > 0.0)
            val_num += float(v_loss.item()) * len(chunk)
            n_total += len(chunk)
        if was_training:
            model.train()
        return (
            round(kl_num / kl_den, 4) if kl_den > 1e-9 else None,
            round(val_num / max(1, n_total), 4),
            active_pol,
        )

    def _sync_ema_from_model(self) -> None:
        """Copy current ``self.model`` weights directly into ``self.ema_model``."""
        if self.ema_model is None:
            return
        with torch.no_grad():
            for ema_p, p in zip(self.ema_model.parameters(), self.model.parameters()):
                ema_p.copy_(p.detach())
            for ema_b, b in zip(self.ema_model.buffers(), self.model.buffers()):
                ema_b.copy_(b.detach())

    def _update_ema(self, *, step_decay: float | None = None) -> None:
        """Update on-device exponential moving average copy of ``self.model`` weights."""
        if self.ema_model is None or self.train_config.ema_decay <= 0.0:
            return
        d = float(self.train_config.ema_decay if step_decay is None else step_decay)
        with torch.no_grad():
            for ema_p, p in zip(self.ema_model.parameters(), self.model.parameters()):
                ema_p.mul_(d).add_(p.detach(), alpha=1.0 - d)
            for ema_b, b in zip(self.ema_model.buffers(), self.model.buffers()):
                ema_b.copy_(b.detach())

    def _sample_mixed_batch_with_counts(
        self,
        batch_size: int,
        *,
        distill_ratio: float | None = None,
    ) -> tuple[list[TrainingSample], int, int]:
        """Sample a mini-batch and return ``(samples, replay_count, distill_count)``."""
        ratio = self.train_config.distill_ratio if distill_ratio is None else distill_ratio
        if not self._distill_samples or ratio <= 0.0:
            buf_part = self.buffer.sample(batch_size, rng=self._rng)
            return buf_part, len(buf_part), 0
        if len(self.buffer) == 0:
            n_d = min(batch_size, len(self._distill_samples))
            return self._rng.sample(self._distill_samples, n_d), 0, n_d
        n_distill = max(1, min(batch_size - 1, int(round(batch_size * ratio))))
        n_distill = min(n_distill, len(self._distill_samples))
        n_buf = batch_size - n_distill
        buf_part = self.buffer.sample(n_buf, rng=self._rng)
        distill_part = self._rng.sample(self._distill_samples, n_distill)
        # Keep distillation's share of total policy gradient equal to `ratio` when
        # replay mixes policy-bearing and value-only samples, while preserving expert
        # supervision if the sampled replay slice has zero active policy weight.
        replay_pw = sum(float(getattr(s, "policy_weight", 1.0)) for s in buf_part)
        if 0.0 < replay_pw < n_buf - 1e-6 and ratio < 1.0:
            target_distill_pw = (replay_pw * ratio / (1.0 - ratio)) / max(1, n_distill)
            scaled_pw = min(1.0, max(0.0, target_distill_pw))
            distill_part = [
                TrainingSample(
                    encoded_graph=s.encoded_graph,
                    encoded_actions=s.encoded_actions,
                    policy_target=s.policy_target,
                    value_target=s.value_target,
                    policy_weight=scaled_pw,
                    outcome_wdl=getattr(s, "outcome_wdl", None),
                )
                for s in distill_part
            ]
        return buf_part + distill_part, len(buf_part), len(distill_part)

    def _sample_mixed_batch(
        self,
        batch_size: int,
        *,
        distill_ratio: float | None = None,
    ) -> list[TrainingSample]:
        """Sample a mini-batch mixing self-play replay buffer and optional high-Elo distillation."""
        samples, _, _ = self._sample_mixed_batch_with_counts(
            batch_size, distill_ratio=distill_ratio
        )
        return samples

    def warmup_from_distill(
        self,
        steps: int = 200,
        *,
        batch_size: int | None = None,
        distill_ratio: float = 0.50,
        update_best: bool | None = None,
        sync_ema: bool = True,
    ) -> dict[str, float]:
        """Run a self-play + high-Elo distillation warmup pass.

        When ``update_best`` is None, ``best_model`` is updated only if arena
        gating is disabled (``arena_games <= 0``); otherwise the warmed-up
        weights remain in the challenger slot (``self.model``) until promoted.
        """
        if not self._distill_samples or steps <= 0:
            return {
                "steps": 0,
                "avg_loss": 0.0,
                "avg_policy_loss": 0.0,
                "avg_value_loss": 0.0,
                "replay_samples": 0,
                "distill_samples": 0,
            }

        bs = batch_size or self.train_config.batch_size
        loss_sum = 0.0
        pol_sum = 0.0
        val_sum = 0.0
        replay_total = 0
        distill_total = 0
        for _ in range(steps):
            batch_samples, n_buf, n_distill = self._sample_mixed_batch_with_counts(
                bs, distill_ratio=distill_ratio
            )
            replay_total += n_buf
            distill_total += n_distill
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

        if sync_ema:
            self._sync_ema_from_model()
        should_update_best = (
            (self.train_config.arena_games <= 0) if update_best is None else update_best
        )
        if should_update_best:
            self.best_model = copy.deepcopy(self.model).to("cpu")
            self.best_model.eval()
            self.best_model_iteration = self.iteration
        return {
            "steps": steps,
            "avg_loss": loss_sum / steps,
            "avg_policy_loss": pol_sum / steps,
            "avg_value_loss": val_sum / steps,
            "replay_samples": replay_total,
            "distill_samples": distill_total,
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

        self._sync_ema_from_model()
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
        """Atomically save full resumable training state (model, best, optimizer, scheduler, RNGs, buffer)."""
        ckpt_dir = Path(checkpoint_dir)
        if save_buffer and len(self.buffer) > 0:
            self.buffer.save(ckpt_dir / "replay_buffer.pkl")
            self._buffer_saved_iteration = self.iteration
        state_payload: dict[str, Any] = {
            "gnn_config": asdict(self.model.config),
            "model_state_dict": self.model.state_dict(),
            "best_model_state_dict": self.best_model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "iteration": self.iteration,
            "total_games_played": self.total_games_played,
            "best_model_iteration": self.best_model_iteration,
            "buffer_saved_iteration": self._buffer_saved_iteration,
            "sparring_disabled": self._sparring_disabled,
            "sparring_threshold_hits": self._sparring_threshold_hits,
            "python_rng_state": self._rng.getstate(),
            "torch_rng_state": torch.get_rng_state(),
        }
        if self.ema_model is not None:
            state_payload["ema_model_state_dict"] = self.ema_model.state_dict()
        state_path = _atomic_torch_save(state_payload, ckpt_dir / "latest_state.pt")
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

        if self.train_config.ema_decay > 0.0:
            self.ema_model = HiveGNN(cfg).to(self.train_device)
            ema_sd = payload.get("ema_model_state_dict")
            if ema_sd is not None:
                self.ema_model.load_state_dict(ema_sd)
            else:
                self.ema_model.load_state_dict(payload["model_state_dict"])
            self.ema_model.eval()
        else:
            self.ema_model = None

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
        self.best_model_iteration = int(payload.get("best_model_iteration", self.iteration))
        self._buffer_saved_iteration = int(payload.get("buffer_saved_iteration", 0))
        self._sparring_disabled = bool(payload.get("sparring_disabled", False))
        self._sparring_threshold_hits = int(payload.get("sparring_threshold_hits", 0))

        py_rng_state = payload.get("python_rng_state")
        if py_rng_state is not None:
            self._rng.setstate(py_rng_state)
        torch_rng_state = payload.get("torch_rng_state")
        if torch_rng_state is not None:
            torch.set_rng_state(torch_rng_state.to(device="cpu", dtype=torch.uint8))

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

        sp_source = (
            self.best_model
            if (self.train_config.arena_games > 0 or self.ema_model is not None)
            else self.model
        )
        # Advance by 1_000_000 per iter so i * 100 game seeds never overlap up to 10k games/iter
        base_seed = self.train_config.seed + self.iteration * 1_000_000
        iter_sp_cfg = (
            replace(self.selfplay_config, sparring_prob=0.0)
            if self._sparring_disabled and self.selfplay_config.sparring_prob > 0.0
            else self.selfplay_config
        )

        t_sp0 = time.perf_counter()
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
        selfplay_seconds = time.perf_counter() - t_sp0

        # Generate held-out self-play validation games from the EXACT pre-update sp_source
        # while isolating torch RNG so validation never perturbs subsequent training.
        val_sp_samples: list[TrainingSample] = []
        val_sp_gen_seconds = 0.0
        if (
            self.train_config.selfplay_val_games > 0
            and self.train_config.val_every > 0
            and self.iteration % self.train_config.val_every == 0
        ):
            t_vgen0 = time.perf_counter()
            torch_rng_snap = torch.get_rng_state()
            sp_val_seed = (
                self.train_config.seed * 7919 + 1_000_000_000 + self.iteration * 10_000
            )
            try:
                if gpu_pool is not None:
                    val_sp_samples, _, _ = gpu_pool.generate(
                        sp_source,
                        num_games=self.train_config.selfplay_val_games,
                        config=iter_sp_cfg,
                        device=self.train_device,
                        base_seed=sp_val_seed,
                    )
                elif pool is not None:
                    val_sp_samples, _, _ = pool.generate(
                        sp_source,
                        num_games=self.train_config.selfplay_val_games,
                        config=iter_sp_cfg,
                        base_seed=sp_val_seed,
                    )
                else:
                    with SelfPlayPool(num_workers=self.train_config.num_workers) as temp_pool:
                        val_sp_samples, _, _ = temp_pool.generate(
                            sp_source,
                            num_games=self.train_config.selfplay_val_games,
                            config=iter_sp_cfg,
                            base_seed=sp_val_seed,
                        )
            finally:
                torch.set_rng_state(torch_rng_snap)
            val_sp_gen_seconds = time.perf_counter() - t_vgen0

        self.buffer.extend(samples)
        samples_generated = len(samples)
        self.total_games_played += len(results)
        white_wins = sum(1 for r in results if r is GameResult.WHITE_WINS)
        black_wins = sum(1 for r in results if r is GameResult.BLACK_WINS)
        draws = len(results) - white_wins - black_wins
        avg_plies = sum(plies_list) / max(1, len(plies_list))

        # Train on replay buffer batches on M4 Max MPS (or configured device)
        t_tr0 = time.perf_counter()
        loss_sum = 0.0
        pol_sum = 0.0
        val_sum = 0.0
        policy_samples_generated = sum(
            1 for s in samples if float(getattr(s, "policy_weight", 1.0)) > 0.0
        )
        effective_new_samples = policy_samples_generated if policy_samples_generated > 0 else samples_generated
        if len(self.buffer) == 0:
            steps = 0
        elif (
            self.train_config.target_replay_ratio is not None
            and self.train_config.target_replay_ratio > 0.0
            and effective_new_samples > 0
        ):
            raw_steps = int(
                round(
                    effective_new_samples
                    * self.train_config.target_replay_ratio
                    / max(1, self.train_config.batch_size)
                )
            )
            steps = max(
                self.train_config.min_train_steps,
                min(self.train_config.max_train_steps, raw_steps),
            )
        else:
            steps = self.train_config.train_steps_per_iter

        ema_step_decay = (
            float(self.train_config.ema_decay) ** (1.0 / max(1, steps))
            if self.train_config.ema_decay > 0.0
            else None
        )
        policy_samples_consumed = 0
        value_samples_consumed = 0
        replay_policy_reads = 0
        replay_value_reads = 0
        replay_policy_weight_sum = 0.0
        distill_policy_reads = 0
        distill_value_reads = 0
        distill_policy_weight_sum = 0.0
        for _ in range(steps):
            batch_samples, n_buf, n_distill = self._sample_mixed_batch_with_counts(
                self.train_config.batch_size
            )
            value_samples_consumed += len(batch_samples)
            replay_value_reads += n_buf
            distill_value_reads += n_distill
            for s in batch_samples[:n_buf]:
                pw = float(getattr(s, "policy_weight", 1.0))
                replay_policy_weight_sum += pw
                if pw > 0.0:
                    replay_policy_reads += 1
                    policy_samples_consumed += 1
            for s in batch_samples[n_buf:]:
                pw = float(getattr(s, "policy_weight", 1.0))
                distill_policy_weight_sum += pw
                if pw > 0.0:
                    distill_policy_reads += 1
                    policy_samples_consumed += 1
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
            self._update_ema(step_decay=ema_step_decay)
            loss_sum += stats["loss"]
            pol_sum += stats["policy_loss"]
            val_sum += stats["value_loss"]

        current_lr = float(self.optimizer.param_groups[0]["lr"])
        if steps > 0 and self.scheduler.last_epoch < self.scheduler.T_max:
            self.scheduler.step()
        train_seconds = time.perf_counter() - t_tr0

        t_ar0 = time.perf_counter()
        eval_candidate_cpu = copy.deepcopy(
            self.ema_model if self.ema_model is not None else self.model
        ).to("cpu")
        eval_candidate_cpu.eval()
        weight_source = "ema" if self.ema_model is not None else "raw"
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
                challenger=eval_candidate_cpu,
                champion=self.best_model,
                config=arena_cfg,
                seed=self.train_config.seed + self.iteration * 100_000,
                pool=pool,
            )
            if arena_result.promoted:
                self.best_model = copy.deepcopy(eval_candidate_cpu)
                self.best_model.eval()
                self.best_model_iteration = self.iteration
        else:
            self.best_model = copy.deepcopy(eval_candidate_cpu)
            self.best_model.eval()
            self.best_model_iteration = self.iteration
        arena_seconds = time.perf_counter() - t_ar0

        t_val0 = time.perf_counter()
        validation_result: ValidationResult | None = None
        raw_validation_result: ValidationResult | None = None
        ema_validation_result: ValidationResult | None = None
        sp_val_samples_count = len(val_sp_samples)
        sp_val_policy_count = 0
        sp_val_policy_kl: float | None = None
        sp_val_value_loss: float | None = None
        sp_samegen_policy_kl: float | None = None
        sp_samegen_value_loss: float | None = None
        sp_train_eval_policy_kl: float | None = None
        sp_train_eval_value_loss: float | None = None
        if (
            self._val_samples
            and self.train_config.val_every > 0
            and self.iteration % self.train_config.val_every == 0
        ):
            validation_result = evaluate_validation_set(
                self.best_model,
                self._val_samples,
                device=self.train_device,
            )
            if self.ema_model is not None or self.train_config.arena_games > 0:
                raw_validation_result = evaluate_validation_set(
                    self.model,
                    self._val_samples,
                    device=self.train_device,
                )
            if (
                self.ema_model is not None
                and arena_result is not None
                and not arena_result.promoted
            ):
                ema_validation_result = evaluate_validation_set(
                    self.ema_model,
                    self._val_samples,
                    device=self.train_device,
                )
        if val_sp_samples:
            # Dedicated validation RNG so baseline sampling never perturbs training RNG
            val_rng = random.Random(self.train_config.seed * 104729 + self.iteration)
            sp_val_policy_kl, sp_val_value_loss, sp_val_policy_count = self._evaluate_samples_loss(
                self.model, val_sp_samples
            )
            if samples:
                samegen_subset = (
                    val_rng.sample(samples, len(val_sp_samples))
                    if len(samples) > len(val_sp_samples)
                    else samples
                )
                sp_samegen_policy_kl, sp_samegen_value_loss, _ = self._evaluate_samples_loss(
                    self.model, samegen_subset
                )
            if len(self.buffer) > 0:
                matched_buf = self.buffer.sample(len(val_sp_samples), rng=val_rng)
                sp_train_eval_policy_kl, sp_train_eval_value_loss, _ = (
                    self._evaluate_samples_loss(self.model, matched_buf)
                )
        val_seconds = val_sp_gen_seconds + (time.perf_counter() - t_val0)

        t_bm0 = time.perf_counter()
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
                ladder_models=self._ladder_models,
                games_vs_ladder=self.train_config.ladder_games if self._ladder_models else 0,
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
        benchmark_seconds = time.perf_counter() - t_bm0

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
            selfplay_games_per_min=round(
                (self.train_config.games_per_iter / max(1e-6, selfplay_seconds)) * 60.0, 2
            ),
            train_samples_per_sec=round(
                value_samples_consumed / max(1e-6, train_seconds), 1
            )
            if value_samples_consumed > 0
            else 0.0,
            selfplay_seconds=round(selfplay_seconds, 3),
            train_seconds=round(train_seconds, 3),
            arena_seconds=round(arena_seconds, 3),
            benchmark_seconds=round(benchmark_seconds, 3),
            val_seconds=round(val_seconds, 3),
            train_steps=steps,
            policy_samples_generated=policy_samples_generated,
            policy_samples_consumed=policy_samples_consumed,
            value_samples_consumed=value_samples_consumed,
            replay_policy_reads=replay_policy_reads,
            replay_value_reads=replay_value_reads,
            replay_policy_weight_sum=round(replay_policy_weight_sum, 3),
            distill_policy_reads=distill_policy_reads,
            distill_value_reads=distill_value_reads,
            distill_policy_weight_sum=round(distill_policy_weight_sum, 3),
            realized_selfplay_policy_ratio=(
                round(replay_policy_reads / policy_samples_generated, 3)
                if policy_samples_generated > 0
                else None
            ),
            realized_selfplay_value_ratio=(
                round(replay_value_reads / samples_generated, 3)
                if samples_generated > 0
                else None
            ),
            best_model_iteration=self.best_model_iteration,
            arena_result=arena_result,
            benchmark_result=benchmark_result,
            validation_result=validation_result,
            raw_validation_result=raw_validation_result,
            ema_validation_result=ema_validation_result,
            sp_val_samples_count=sp_val_samples_count,
            sp_val_policy_count=sp_val_policy_count,
            sp_val_policy_kl=sp_val_policy_kl,
            sp_val_value_loss=sp_val_value_loss,
            sp_samegen_policy_kl=sp_samegen_policy_kl,
            sp_samegen_value_loss=sp_samegen_value_loss,
            sp_train_eval_policy_kl=sp_train_eval_policy_kl,
            sp_train_eval_value_loss=sp_train_eval_value_loss,
        )

        if self.train_config.checkpoint_dir is not None:
            t_ck0 = time.perf_counter()
            ckpt_dir = Path(self.train_config.checkpoint_dir)
            ckpt_path = ckpt_dir / f"ckpt_iter_{self.iteration:04d}.pt"
            is_champion = arena_result is None or arena_result.promoted
            save_checkpoint(
                ckpt_path,
                eval_candidate_cpu,
                iteration=self.iteration,
                metadata={
                    "buffer_size": len(self.buffer),
                    "total_games_played": self.total_games_played,
                    "avg_loss": metrics.avg_loss,
                    "is_champion": is_champion,
                    "weight_source": weight_source,
                    "best_model_iteration": self.best_model_iteration,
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
            metrics.checkpoint_seconds = round(time.perf_counter() - t_ck0, 3)
            total_elapsed = time.perf_counter() - t0
            metrics.elapsed_seconds = round(total_elapsed, 3)
            metrics.games_per_min = round(
                (self.train_config.games_per_iter / max(1e-6, total_elapsed)) * 60.0, 2
            )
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
