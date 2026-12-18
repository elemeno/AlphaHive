"""Experience replay buffer storing graph-encoded self-play training samples."""

from __future__ import annotations

import os
import pickle
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from alphahive.nn.features import EncodedActions, EncodedGraph


@dataclass(slots=True)
class TrainingSample:
    """One training example ``(graph, legal_actions, pi, z, policy_weight, outcome_wdl)``."""

    encoded_graph: EncodedGraph
    encoded_actions: EncodedActions
    policy_target: np.ndarray      # (num_legal_actions,) float32 summing to 1.0
    value_target: float            # -1.0..+1.0 (possibly discounted) from current_player's perspective
    policy_weight: float = 1.0     # 1.0 on full-search turns, 0.0 on fast-search value-only turns
    outcome_wdl: int | None = None # Exact game outcome: 0=loss, 1=draw, 2=win (None for legacy)

    def __setstate__(self, state: object) -> None:
        if isinstance(state, tuple) and len(state) == 2 and isinstance(state[1], dict):
            slot_state = state[1]
        elif isinstance(state, dict):
            slot_state = state
        else:
            slot_state = {}
        for k, v in slot_state.items():
            setattr(self, k, v)
        if "policy_weight" not in slot_state:
            self.policy_weight = 1.0
        if "outcome_wdl" not in slot_state:
            self.outcome_wdl = None


class ReplayBuffer:
    """Fixed-capacity FIFO ring replay buffer with O(k) batch sampling."""

    def __init__(self, capacity: int = 50_000) -> None:
        if capacity <= 0:
            raise ValueError("ReplayBuffer capacity must be positive")
        self._capacity: int = int(capacity)
        self._items: list[TrainingSample] = []
        self._pos: int = 0

    def __len__(self) -> int:
        return len(self._items)

    @property
    def capacity(self) -> int:
        return self._capacity

    def add(self, sample: TrainingSample) -> None:
        if len(self._items) < self._capacity:
            self._items.append(sample)
        else:
            self._items[self._pos] = sample
            self._pos = (self._pos + 1) % self._capacity

    def extend(self, samples: list[TrainingSample]) -> None:
        for s in samples:
            self.add(s)

    def _ordered_items(self) -> list[TrainingSample]:
        if len(self._items) < self._capacity or self._pos == 0:
            return list(self._items)
        return self._items[self._pos :] + self._items[: self._pos]

    def sample(self, batch_size: int, rng: random.Random | None = None) -> list[TrainingSample]:
        if len(self._items) == 0:
            raise ValueError("Cannot sample from an empty ReplayBuffer")
        r = rng or random
        k = min(batch_size, len(self._items))
        return r.sample(self._items, k)

    def save(self, path: str | Path) -> Path:
        """Atomically persist the replay buffer (including ring write pointer for exact resume)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        with tmp.open("wb") as fh:
            pickle.dump(
                {
                    "capacity": self.capacity,
                    "items": list(self._items),
                    "pos": self._pos,
                },
                fh,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        os.replace(tmp, out)
        return out

    @classmethod
    def load(cls, path: str | Path, *, capacity_override: int | None = None) -> ReplayBuffer:
        """Load a persisted replay buffer from disk.

        Preserves exact physical ring layout when ``len(items) == capacity`` for
        deterministic resume; rotates to chronological oldest-first order whenever
        growing or shrinking capacity so FIFO eviction always drops oldest items first.
        """
        with Path(path).open("rb") as fh:
            data = pickle.load(fh)
        cap = capacity_override if capacity_override is not None else int(data["capacity"])
        items = list(data["items"])
        buf = cls(capacity=cap)
        if "pos" in data and len(items) == cap:
            buf._items = items
            buf._pos = int(data["pos"]) % cap
        else:
            if "pos" in data and len(items) > 0:
                pos = int(data["pos"]) % len(items)
                if pos > 0:
                    items = items[pos:] + items[:pos]
            buf.extend(items)
        return buf
