"""Multi-process self-play worker pool optimized for Apple Silicon multi-core CPUs."""

from __future__ import annotations

import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any

import torch

from alphahive.core.types import GameConfig, GameResult
from alphahive.engine.agents import Agent, HeuristicAgent, RandomAgent
from alphahive.engine.playout import MatchStats, play_game
from alphahive.mcts.evaluator import HeuristicEvaluator
from alphahive.mcts.search import MCTSAgent, MCTSConfig
from alphahive.nn.evaluator import NeuralEvaluator
from alphahive.nn.model import GNNConfig, HiveGNN
from alphahive.training.buffer import TrainingSample
from alphahive.training.selfplay import SelfPlayConfig, run_self_play_game


@dataclass(frozen=True, slots=True)
class AgentSpec:
    """Picklable specification for constructing an ``Agent`` inside a worker process."""

    kind: str  # "neural", "mcts_heuristic", "heuristic", "random"
    gnn_config: dict[str, Any] | None = None
    state_dict: dict[str, torch.Tensor] | None = None
    sims: int = 20
    c_puct: float = 1.5
    device: str = "cpu"
    epsilon: float = 0.05
    opening_temperature: float = 0.4
    opening_temp_plies: int = 4

    @classmethod
    def from_model(
        cls,
        model: HiveGNN,
        *,
        sims: int = 20,
        c_puct: float = 1.5,
        device: str = "cpu",
    ) -> AgentSpec:
        return cls(
            kind="neural",
            gnn_config=asdict(model.config),
            state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
            sims=sims,
            c_puct=c_puct,
            device=device,
        )


def _build_agent(spec: AgentSpec, seed: int) -> Agent:
    if spec.kind == "random":
        return RandomAgent(seed=seed)
    if spec.kind == "heuristic":
        return HeuristicAgent(seed=seed, epsilon=spec.epsilon)
    if spec.kind == "mcts_heuristic":
        return MCTSAgent(
            evaluator=HeuristicEvaluator(),
            config=MCTSConfig(
                num_simulations=spec.sims,
                c_puct=spec.c_puct,
                dirichlet_epsilon=0.0,
                temperature=0.0,
            ),
            seed=seed,
            opening_temperature=spec.opening_temperature,
            opening_temp_plies=spec.opening_temp_plies,
        )
    if spec.kind == "neural":
        assert spec.gnn_config is not None and spec.state_dict is not None
        model = HiveGNN(GNNConfig(**spec.gnn_config)).to(spec.device)
        model.load_state_dict(spec.state_dict)
        model.eval()
        return MCTSAgent(
            evaluator=NeuralEvaluator(model, device=spec.device),
            config=MCTSConfig(
                num_simulations=spec.sims,
                c_puct=spec.c_puct,
                dirichlet_epsilon=0.0,
                temperature=0.0,
            ),
            seed=seed,
            opening_temperature=spec.opening_temperature,
            opening_temp_plies=spec.opening_temp_plies,
        )
    raise ValueError(f"Unknown AgentSpec kind: {spec.kind}")


def _match_worker(
    args: tuple[AgentSpec, AgentSpec, GameConfig, list[tuple[int, bool]]],
) -> tuple[int, int, int, int]:
    """Play a chunk of match games in one worker process."""
    spec_a, spec_b, game_cfg, game_jobs = args
    torch.set_num_threads(1)

    a_wins = 0
    b_wins = 0
    draws = 0
    total_plies = 0

    # Construct agents once per worker chunk (avoids reloading neural weights per game)
    base_seed = game_jobs[0][0]
    agent_a = _build_agent(spec_a, seed=base_seed)
    agent_b = _build_agent(spec_b, seed=base_seed + 50_000)

    for _seed, a_is_white in game_jobs:
        if a_is_white:
            rec = play_game(agent_a, agent_b, config=game_cfg, max_plies=game_cfg.max_plies or 200)
            if rec.result is GameResult.WHITE_WINS:
                a_wins += 1
            elif rec.result is GameResult.BLACK_WINS:
                b_wins += 1
            else:
                draws += 1
        else:
            rec = play_game(agent_b, agent_a, config=game_cfg, max_plies=game_cfg.max_plies or 200)
            if rec.result is GameResult.BLACK_WINS:
                a_wins += 1
            elif rec.result is GameResult.WHITE_WINS:
                b_wins += 1
            else:
                draws += 1
        total_plies += rec.plies

    return a_wins, b_wins, draws, total_plies


def _self_play_worker(
    args: tuple[dict[str, Any], dict[str, torch.Tensor], SelfPlayConfig, list[int]],
) -> tuple[list[TrainingSample], list[GameResult], list[int]]:
    """Top-level picklable worker function for ``spawn`` multiprocessing."""
    gnn_cfg_dict, state_dict, sp_config, game_seeds = args

    # Prevent PyTorch OpenMP thread oversubscription across worker processes
    torch.set_num_threads(1)

    model = HiveGNN(GNNConfig(**gnn_cfg_dict)).to(sp_config.mcts_device)
    model.load_state_dict(state_dict)
    model.eval()

    all_samples: list[TrainingSample] = []
    all_results: list[GameResult] = []
    all_plies: list[int] = []

    for seed in game_seeds:
        samples, res, plies = run_self_play_game(model, config=sp_config, seed=seed)
        all_samples.extend(samples)
        all_results.append(res)
        all_plies.append(plies)

    return all_samples, all_results, all_plies


class SelfPlayPool:
    """Persistent multi-process worker pool avoiding per-iteration spawn overhead."""

    def __init__(self, num_workers: int = 1) -> None:
        self.num_workers = max(1, num_workers)
        self._pool: ProcessPoolExecutor | None = None
        if self.num_workers > 1:
            ctx = multiprocessing.get_context("spawn")
            self._pool = ProcessPoolExecutor(max_workers=self.num_workers, mp_context=ctx)

    def generate(
        self,
        model: HiveGNN,
        num_games: int,
        config: SelfPlayConfig,
        *,
        base_seed: int = 42,
    ) -> tuple[list[TrainingSample], list[GameResult], list[int]]:
        if num_games <= 0:
            return [], [], []

        game_seeds = [base_seed + i * 100 for i in range(num_games)]
        effective_workers = max(1, min(self.num_workers, num_games))

        if effective_workers == 1 or self._pool is None:
            sp_model = HiveGNN(model.config).to(config.mcts_device)
            sp_model.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
            sp_model.eval()

            all_samples: list[TrainingSample] = []
            all_results: list[GameResult] = []
            all_plies: list[int] = []
            for seed in game_seeds:
                samples, res, plies = run_self_play_game(sp_model, config=config, seed=seed)
                all_samples.extend(samples)
                all_results.append(res)
                all_plies.append(plies)
            return all_samples, all_results, all_plies

        chunks: list[list[int]] = [[] for _ in range(effective_workers)]
        for idx, seed in enumerate(game_seeds):
            chunks[idx % effective_workers].append(seed)

        gnn_cfg_dict = asdict(model.config)
        state_dict_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        tasks = [(gnn_cfg_dict, state_dict_cpu, config, chunk) for chunk in chunks if chunk]

        all_samples = []
        all_results = []
        all_plies = []
        for samples, results, plies in self._pool.map(_self_play_worker, tasks):
            all_samples.extend(samples)
            all_results.extend(results)
            all_plies.extend(plies)
        return all_samples, all_results, all_plies

    def run_match_parallel(
        self,
        spec_a: AgentSpec,
        spec_b: AgentSpec,
        num_games: int,
        game_cfg: GameConfig,
        *,
        swap_colors: bool = True,
        base_seed: int = 42,
    ) -> MatchStats:
        """Run ``num_games`` head-to-head across this persistent worker pool."""
        stats = MatchStats()
        if num_games <= 0:
            return stats

        t0 = time.perf_counter()
        jobs = [
            (base_seed + i * 100, (i % 2 == 0) if swap_colors else True)
            for i in range(num_games)
        ]
        effective_workers = max(1, min(self.num_workers, num_games))

        if effective_workers == 1 or self._pool is None:
            a_w, b_w, d, plies = _match_worker((spec_a, spec_b, game_cfg, jobs))
            stats.agent_a_wins = a_w
            stats.agent_b_wins = b_w
            stats.draws = d
            stats.total_games = num_games
            stats.total_plies = plies
            stats.elapsed_seconds = time.perf_counter() - t0
            return stats

        chunks: list[list[tuple[int, bool]]] = [[] for _ in range(effective_workers)]
        for idx, job in enumerate(jobs):
            chunks[idx % effective_workers].append(job)

        tasks = [(spec_a, spec_b, game_cfg, chunk) for chunk in chunks if chunk]
        for a_w, b_w, d, plies in self._pool.map(_match_worker, tasks):
            stats.agent_a_wins += a_w
            stats.agent_b_wins += b_w
            stats.draws += d
            stats.total_plies += plies

        stats.total_games = num_games
        stats.elapsed_seconds = time.perf_counter() - t0
        return stats

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def __enter__(self) -> SelfPlayPool:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def generate_self_play_games(
    model: HiveGNN,
    num_games: int,
    config: SelfPlayConfig,
    *,
    num_workers: int = 1,
    base_seed: int = 42,
) -> tuple[list[TrainingSample], list[GameResult], list[int]]:
    """Convenience one-shot wrapper around ``SelfPlayPool``."""
    with SelfPlayPool(num_workers=num_workers) as pool:
        return pool.generate(model, num_games=num_games, config=config, base_seed=base_seed)
