"""AlphaZero self-play, replay buffer, and PyTorch MPS training pipeline."""

from alphahive.training.arena import ArenaConfig, ArenaResult, evaluate_models
from alphahive.training.benchmark_eval import (
    BenchmarkResult,
    append_metrics_jsonl,
    evaluate_against_baselines,
)
from alphahive.training.buffer import ReplayBuffer, TrainingSample
from alphahive.training.parallel import generate_self_play_games
from alphahive.training.selfplay import SelfPlayConfig, run_self_play_game
from alphahive.training.trainer import (
    AlphaZeroTrainer,
    IterationMetrics,
    TrainConfig,
    load_checkpoint,
    save_checkpoint,
    train_step,
)

__all__ = [
    "AlphaZeroTrainer",
    "ArenaConfig",
    "ArenaResult",
    "BenchmarkResult",
    "IterationMetrics",
    "ReplayBuffer",
    "SelfPlayConfig",
    "TrainConfig",
    "TrainingSample",
    "append_metrics_jsonl",
    "evaluate_against_baselines",
    "evaluate_models",
    "generate_self_play_games",
    "load_checkpoint",
    "run_self_play_game",
    "save_checkpoint",
    "train_step",
]
