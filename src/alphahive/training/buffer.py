"""Experience replay buffer storing graph-encoded self-play training samples."""

from __future__ import annotations

import os
import pickle
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from alphahive.nn.features import EncodedActions, EncodedGraph


@dataclass(slots=True)
class TrainingSample:
    """One training example ``(graph, legal_actions, pi, z)`` from self-play."""

    encoded_graph: EncodedGraph
    encoded_actions: EncodedActions
    policy_target: np.ndarray  # (num_legal_actions,) float32 summing to 1.0
    value_target: float        # -1.0, 0.0, or +1.0 from current_player's perspective


class ReplayBuffer:
    """Fixed-capacity FIFO replay buffer for AlphaZero self-play samples."""

    def __init__(self, capacity: int = 50_000) -> None:
        if capacity <= 0:
            raise ValueError("ReplayBuffer capacity must be positive")
        self._buffer: deque[TrainingSample] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self._buffer)

    @property
    def capacity(self) -> int:
        assert self._buffer.maxlen is not None
        return self._buffer.maxlen

    def add(self, sample: TrainingSample) -> None:
        self._buffer.append(sample)

    def extend(self, samples: list[TrainingSample]) -> None:
        self._buffer.extend(samples)

    def sample(self, batch_size: int, rng: random.Random | None = None) -> list[TrainingSample]:
        if len(self._buffer) == 0:
            raise ValueError("Cannot sample from an empty ReplayBuffer")
        r = rng or random
        k = min(batch_size, len(self._buffer))
        return r.sample(list(self._buffer), k)

    def save(self, path: str | Path) -> Path:
        """Atomically persist the replay buffer to disk."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        with tmp.open("wb") as fh:
            pickle.dump({"capacity": self.capacity, "items": list(self._buffer)}, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, out)
        return out

    @classmethod
    def load(cls, path: str | Path, *, capacity_override: int | None = None) -> ReplayBuffer:
        """Load a persisted replay buffer from disk."""
        with Path(path).open("rb") as fh:
            data = pickle.load(fh)
        cap = capacity_override if capacity_override is not None else int(data["capacity"])
        buf = cls(capacity=cap)
        buf.extend(data["items"])
        return buf
