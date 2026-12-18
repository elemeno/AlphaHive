"""Multi-process self-play worker pool optimized for Apple Silicon multi-core CPUs."""

from __future__ import annotations

import multiprocessing
import random
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any

import torch

from alphahive.core.state import GameState
from alphahive.core.types import Action, GameConfig, GameResult
from alphahive.engine.agents import Agent, HeuristicAgent, RandomAgent
from alphahive.engine.playout import MatchStats, play_game
from alphahive.mcts.evaluator import HeuristicEvaluator
from alphahive.mcts.search import MCTSAgent, MCTSConfig
from alphahive.nn.evaluator import NeuralEvaluator
from alphahive.nn.model import GNNConfig, HiveGNN, gnn_config_from_dict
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
        model = HiveGNN(gnn_config_from_dict(spec.gnn_config, spec.state_dict)).to(spec.device)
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


def _generate_opening_prefix(
    game_cfg: GameConfig,
    num_plies: int,
    seed: int,
) -> tuple[Action, ...]:
    """Deterministically sample a short legal opening prefix for paired matches."""
    if num_plies <= 0:
        return ()
    rng = random.Random(seed)
    state = GameState(game_cfg)
    prefix: list[Action] = []
    for _ in range(num_plies):
        if state.is_terminal:
            break
        actions = state.legal_actions()
        if not actions:
            break
        act = rng.choice(actions)
        state.apply_action(act, validate=False)
        prefix.append(act)
    return tuple(prefix)


def _reseed_agent(agent: Agent, seed: int) -> None:
    reseed_fn = getattr(agent, "reseed", None)
    if callable(reseed_fn):
        reseed_fn(seed)


def _match_worker(
    args: tuple[
        AgentSpec,
        AgentSpec,
        GameConfig,
        list[tuple[int, int, bool, tuple[Action, ...]]],
    ],
) -> list[tuple[int, float, int]]:
    """Play a chunk of match games in one worker process.

    Reseeds both agents per game so results are identical across worker counts
    and returns ``(game_idx, score_for_a, plies)`` for each game.
    """
    spec_a, spec_b, game_cfg, game_jobs = args
    torch.set_num_threads(1)

    # Construct agents once per worker chunk (avoids reloading neural weights per game)
    first_seed = game_jobs[0][1]
    agent_a = _build_agent(spec_a, seed=first_seed)
    agent_b = _build_agent(spec_b, seed=first_seed + 50_000)

    outcomes: list[tuple[int, float, int]] = []
    max_plies = game_cfg.max_plies or 200

    for game_idx, game_seed, a_is_white, opening_actions in game_jobs:
        _reseed_agent(agent_a, game_seed)
        _reseed_agent(agent_b, game_seed + 50_000)

        init_state: GameState | None = None
        if opening_actions:
            init_state = GameState(game_cfg)
            for act in opening_actions:
                if init_state.is_terminal:
                    break
                init_state.apply_action(act, validate=False)

        if a_is_white:
            rec = play_game(
                agent_a,
                agent_b,
                config=game_cfg,
                max_plies=max_plies,
                initial_state=init_state,
            )
            if rec.result is GameResult.WHITE_WINS:
                score_a = 1.0
            elif rec.result is GameResult.BLACK_WINS:
                score_a = 0.0
            else:
                score_a = 0.5
        else:
            rec = play_game(
                agent_b,
                agent_a,
                config=game_cfg,
                max_plies=max_plies,
                initial_state=init_state,
            )
            if rec.result is GameResult.BLACK_WINS:
                score_a = 1.0
            elif rec.result is GameResult.WHITE_WINS:
                score_a = 0.0
            else:
                score_a = 0.5
        outcomes.append((game_idx, score_a, rec.plies))

    return outcomes


def _self_play_worker(
    args: tuple[dict[str, Any], dict[str, torch.Tensor], SelfPlayConfig, list[int]],
) -> tuple[list[TrainingSample], list[GameResult], list[int]]:
    """Top-level picklable worker function for ``spawn`` multiprocessing."""
    gnn_cfg_dict, state_dict, sp_config, game_seeds = args

    # Prevent PyTorch OpenMP thread oversubscription across worker processes
    torch.set_num_threads(1)

    model = HiveGNN(gnn_config_from_dict(gnn_cfg_dict, state_dict)).to(sp_config.mcts_device)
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
        paired_openings: bool = False,
        opening_plies: int = 4,
        opening_prefixes: Sequence[Sequence[Action]] | None = None,
    ) -> MatchStats:
        """Run ``num_games`` head-to-head across this persistent worker pool.

        Each game is seeded deterministically by its game index, so results are
        identical across worker counts. When ``paired_openings=True`` (with
        ``swap_colors=True``), consecutive pairs ``(2k, 2k+1)`` start from the
        same opening position with colours swapped and populate ``stats.pair_scores``.
        """
        stats = MatchStats()
        if num_games <= 0:
            return stats

        t0 = time.perf_counter()
        jobs: list[tuple[int, int, bool, tuple[Action, ...]]] = []
        if paired_openings and swap_colors:
            num_pairs = (num_games + 1) // 2
            prefixes: list[tuple[Action, ...]] = []
            for k in range(num_pairs):
                if opening_prefixes:
                    prefixes.append(tuple(opening_prefixes[k % len(opening_prefixes)]))
                else:
                    prefixes.append(
                        _generate_opening_prefix(game_cfg, opening_plies, seed=base_seed + k * 997)
                    )
            for i in range(num_games):
                pair_idx = i // 2
                jobs.append((i, base_seed + i * 100, i % 2 == 0, prefixes[pair_idx]))
        else:
            for i in range(num_games):
                prefix = (
                    tuple(opening_prefixes[i % len(opening_prefixes)])
                    if opening_prefixes
                    else ()
                )
                jobs.append((i, base_seed + i * 100, (i % 2 == 0) if swap_colors else True, prefix))

        effective_workers = max(1, min(self.num_workers, num_games))

        all_outcomes: list[tuple[int, float, int]] = []
        if effective_workers == 1 or self._pool is None:
            all_outcomes = _match_worker((spec_a, spec_b, game_cfg, jobs))
        else:
            chunks: list[list[tuple[int, int, bool, tuple[Action, ...]]]] = [
                [] for _ in range(effective_workers)
            ]
            for idx, job in enumerate(jobs):
                chunks[idx % effective_workers].append(job)

            tasks = [(spec_a, spec_b, game_cfg, chunk) for chunk in chunks if chunk]
            for chunk_outcomes in self._pool.map(_match_worker, tasks):
                all_outcomes.extend(chunk_outcomes)

        all_outcomes.sort(key=lambda item: item[0])
        scores_by_idx: list[float] = []
        for _idx, score_a, plies in all_outcomes:
            if score_a > 0.75:
                stats.agent_a_wins += 1
            elif score_a < 0.25:
                stats.agent_b_wins += 1
            else:
                stats.draws += 1
            stats.total_plies += plies
            scores_by_idx.append(score_a)

        if paired_openings and swap_colors:
            for k in range(0, len(scores_by_idx) - 1, 2):
                stats.pair_scores.append(0.5 * (scores_by_idx[k] + scores_by_idx[k + 1]))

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
