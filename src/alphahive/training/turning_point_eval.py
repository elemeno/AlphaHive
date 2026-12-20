"""Middlegame turning-point value-calibration benchmark for AlphaHive checkpoints.

Extracts positions 2, 4, and 6 bot moves *before* the first turning point
(the ply after which the bot's Q stayed <= -0.3) from held-out logged losses
in ``online_games.jsonl``. Better checkpoints should stop over-evaluating these
losing middlegame positions (lower mean predicted value, lower value MSE, and
lower fraction rated > 0.0).

Usage::

    uv run python -m alphahive.training.turning_point_eval \
        --checkpoint checkpoints_mlp_256x8/best_model.pt \
        --games online_games.jsonl --val-fraction 0.20
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from alphahive.core.types import GameConfig
from alphahive.nn.evaluator import get_best_device
from alphahive.nn.features import (
    EncodedActions,
    EncodedGraph,
    collate_graph_batch,
    encode_actions,
    encode_state,
)
from alphahive.nn.model import HiveGNN
from alphahive.training.seed_games import _game_matches_expansions, replay_uhp_prefix
from alphahive.training.validation import is_validation_game_id


@dataclass(frozen=True, slots=True)
class TurningPointSample:
    """One pre-turning-point position from a logged bot loss (true outcome = -1.0)."""

    game_id: str
    ply: int
    turning_point_ply: int
    bot_moves_before_tp: int
    encoded_graph: EncodedGraph
    encoded_actions: EncodedActions


@dataclass(slots=True)
class TurningPointResult:
    """Calibration metrics on losing middlegame turning-point positions."""

    num_games: int
    num_positions: int
    mean_pred_value: float
    value_mse: float
    over_optimism_rate: float  # Fraction of losing positions rated > 0.0
    elapsed_seconds: float


def find_loss_turning_point_ply(
    record: dict[str, Any],
    *,
    q_threshold: float = -0.30,
) -> int | None:
    """Return the first bot turn after which non-shortcut ``q_value`` stays ``<= q_threshold``."""
    moves = [
        m
        for m in (record.get("bot_moves") or [])
        if int(m.get("simulations", 0)) > 1 and not m.get("shortcut")
    ]
    if not moves:
        return None

    # Walk backwards to find the earliest move where all subsequent moves are <= q_threshold
    tp_idx: int | None = None
    for idx in range(len(moves) - 1, -1, -1):
        if float(moves[idx].get("q_value", 0.0)) <= q_threshold:
            tp_idx = idx
        else:
            break
    if tp_idx is None:
        return None
    return int(moves[tp_idx]["turn"])


def load_turning_point_samples(
    jsonl_path: str | Path,
    *,
    expansions: str = "mlp",
    val_fraction: float = 0.20,
    include_game_ids: set[str] | frozenset[str] | None = None,
    offsets_bot_moves: Sequence[int] = (2, 4, 6),
    q_threshold: float = -0.30,
    salt: str = "alphahive-val-v1",
) -> tuple[list[TurningPointSample], set[str], dict[str, int]]:
    """Extract held-out pre-turning-point positions from logged bot losses."""
    path = Path(jsonl_path)
    if not path.is_file():
        return [], set(), {"games_scanned": 0, "games_used": 0, "samples_loaded": 0}

    samples: list[TurningPointSample] = []
    heldout_ids: set[str] = set()
    seen_ids: set[str] = set()
    games_scanned = 0
    games_used = 0
    offsets = sorted({int(o) for o in offsets_bot_moves if int(o) >= 1})

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue

        games_scanned += 1
        gid = str(rec.get("game_id") or "").strip()
        if not gid or gid in seen_ids:
            continue
        seen_ids.add(gid)

        if include_game_ids is not None:
            if gid not in include_game_ids:
                continue
        elif not is_validation_game_id(gid, val_fraction=val_fraction, salt=salt):
            continue

        heldout_ids.add(gid)
        if rec.get("bot_result") != "loss":
            continue

        history = rec.get("history") or []
        if len(history) < 16:
            continue

        game_cfg = GameConfig.from_expansions(
            expansions,
            tournament_rule_no_first_turn_queen=bool(rec.get("tournament_queen_rule", True)),
            max_plies=max(200, len(history) + 20),
        )
        gt = str(rec.get("game_type") or "")
        if gt and not _game_matches_expansions(gt, game_cfg):
            continue

        tp_ply = find_loss_turning_point_ply(rec, q_threshold=q_threshold)
        if tp_ply is None:
            continue

        game_added = False
        for k in offsets:
            target_ply = tp_ply - 2 * k
            if target_ply < 4 or target_ply >= len(history):
                continue
            try:
                state = replay_uhp_prefix(history, game_cfg, num_plies=target_ply)
            except Exception:
                continue
            if state.is_terminal:
                continue
            legal = state.legal_actions()
            if not legal:
                continue
            g = encode_state(state)
            a = encode_actions(g, legal)
            samples.append(
                TurningPointSample(
                    game_id=gid,
                    ply=target_ply,
                    turning_point_ply=tp_ply,
                    bot_moves_before_tp=k,
                    encoded_graph=g,
                    encoded_actions=a,
                )
            )
            game_added = True

        if game_added:
            games_used += 1

    stats = {
        "games_scanned": games_scanned,
        "games_used": games_used,
        "samples_loaded": len(samples),
    }
    return samples, heldout_ids, stats


@torch.no_grad()
def evaluate_turning_points(
    model: HiveGNN,
    samples: Sequence[TurningPointSample],
    *,
    device: torch.device | str = "cpu",
    batch_size: int = 128,
) -> TurningPointResult:
    """Evaluate value calibration of ``model`` on losing pre-turning-point positions."""
    t0 = time.perf_counter()
    if not samples:
        return TurningPointResult(
            num_games=0,
            num_positions=0,
            mean_pred_value=0.0,
            value_mse=0.0,
            over_optimism_rate=0.0,
            elapsed_seconds=0.0,
        )

    was_training = model.training
    eval_device = torch.device(device)
    orig_device = next(model.parameters()).device
    if orig_device != eval_device:
        model = model.to(eval_device)
    model.eval()

    pred_vals: list[float] = []
    bs = max(1, int(batch_size))
    for start in range(0, len(samples), bs):
        chunk = samples[start : start + bs]
        batch = collate_graph_batch(
            [s.encoded_graph for s in chunk],
            [s.encoded_actions for s in chunk],
        ).to(eval_device)
        _, vals = model(batch)
        pred_vals.extend(vals.float().detach().cpu().tolist())

    if orig_device != eval_device:
        model.to(orig_device)
    if was_training:
        model.train()

    n = len(pred_vals)
    mean_v = sum(pred_vals) / n
    # True outcome for the mover (the bot, which lost) is -1.0
    mse = sum((v + 1.0) ** 2 for v in pred_vals) / n
    over_opt = sum(1 for v in pred_vals if v > 0.0) / n
    num_games = len({s.game_id for s in samples})

    return TurningPointResult(
        num_games=num_games,
        num_positions=n,
        mean_pred_value=round(mean_v, 4),
        value_mse=round(mse, 4),
        over_optimism_rate=round(over_opt, 4),
        elapsed_seconds=round(time.perf_counter() - t0, 3),
    )


def main() -> None:
    from alphahive.training.trainer import load_checkpoint

    parser = argparse.ArgumentParser(
        description="Evaluate middlegame turning-point value calibration on held-out losses"
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--games", type=str, default="online_games.jsonl")
    parser.add_argument("--expansions", type=str, default="mlp")
    parser.add_argument("--val-fraction", type=float, default=0.20)
    parser.add_argument("--q-threshold", type=float, default=-0.30)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    samples, _ids, stats = load_turning_point_samples(
        args.games,
        expansions=args.expansions,
        val_fraction=args.val_fraction,
        q_threshold=args.q_threshold,
    )
    device = get_best_device(prefer_mps=True)
    model, payload = load_checkpoint(args.checkpoint, device=device)
    res = evaluate_turning_points(model, samples, device=device, batch_size=args.batch_size)
    print(
        f"Turning-Point Eval ({args.checkpoint}, iter={payload.get('iteration', '?')}) | "
        f"games={res.num_games} pos={res.num_positions} | "
        f"mean_v={res.mean_pred_value:+.4f} (true=-1.0) | "
        f"val_mse={res.value_mse:.4f} | over_optimistic(>0)={res.over_optimism_rate * 100:.1f}% | "
        f"{res.elapsed_seconds:.2f}s"
    )


if __name__ == "__main__":
    main()
