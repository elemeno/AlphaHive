"""Leak-free game-ID held-out validation split and fast batched checkpoint evaluation.

Splits logged JSONL games by complete ``game_id`` (via deterministic hashing or
an explicit exclusion manifest) so held-out validation games are never leaked
into distillation or seeded self-play.

Usage::

    uv run python -m alphahive.training.validation \
        --checkpoint checkpoints_mlp_256x8/best_model.pt \
        --games online_games.jsonl --expansions mlp --min-rating 2200
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from alphahive.core.state import GameState
from alphahive.core.types import ORIGIN, Action, Color, Coord, GameConfig, GameResult
from alphahive.nn.evaluator import get_best_device
from alphahive.nn.features import (
    EncodedActions,
    EncodedGraph,
    collate_graph_batch,
    encode_actions,
    encode_state,
)
from alphahive.nn.model import HiveGNN
from alphahive.training.distill import _outcome_for_color, _parse_game_result
from alphahive.training.seed_games import (
    _game_matches_expansions,
    _parse_piece_type,
    _parse_ref,
)


@dataclass(frozen=True, slots=True)
class ValidationSample:
    """One held-out position with the expert move index and game outcome."""

    encoded_graph: EncodedGraph
    encoded_actions: EncodedActions
    target_action_idx: int
    value_target: float
    game_id: str
    ply: int
    total_plies: int


@dataclass(slots=True)
class ValidationResult:
    """Held-out validation metrics evaluated without MCTS."""

    num_positions: int
    policy_ce: float
    top1_acc: float
    top3_acc: float
    top5_acc: float
    value_mse: float
    value_sign_acc: float
    elapsed_seconds: float


def is_validation_game_id(
    game_id: str,
    *,
    val_fraction: float = 0.10,
    salt: str = "alphahive-val-v1",
) -> bool:
    """Deterministically assign a ``game_id`` to the validation split."""
    if not game_id or val_fraction <= 0.0:
        return False
    if val_fraction >= 1.0:
        return True
    digest = hashlib.blake2b(f"{salt}:{game_id}".encode("utf-8"), digest_size=8).digest()
    bucket = int.from_bytes(digest, "big") / float(1 << 64)
    return bucket < val_fraction


def load_exclusion_manifest(path: str | Path) -> set[str]:
    """Load a set of excluded ``game_id`` strings from a JSON or newline-delimited file."""
    p = Path(path)
    if not p.is_file():
        return set()
    raw = p.read_text(encoding="utf-8").strip()
    if not raw:
        return set()
    if raw.startswith("[") or raw.startswith("{"):
        data = json.loads(raw)
        if isinstance(data, list):
            return {str(x).strip() for x in data if str(x).strip()}
        if isinstance(data, dict) and "game_ids" in data:
            return {str(x).strip() for x in data["game_ids"] if str(x).strip()}
    return {line.strip() for line in raw.splitlines() if line.strip() and not line.startswith("#")}


def save_exclusion_manifest(path: str | Path, game_ids: Iterable[str]) -> Path:
    """Persist a sorted JSON exclusion manifest of held-out ``game_id`` values."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ids = sorted({str(g).strip() for g in game_ids if str(g).strip()})
    out.write_text(json.dumps({"game_ids": ids}, indent=2) + "\n", encoding="utf-8")
    return out


def _parse_winner_fallback(record: dict[str, Any]) -> GameResult | None:
    res = _parse_game_result(record)
    if res is not None:
        return res
    raw = record.get("winner")
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low == "white":
            return GameResult.WHITE_WINS
        if low == "black":
            return GameResult.BLACK_WINS
        if low == "draw":
            return GameResult.DRAW
    return None


def load_validation_samples(
    paths: Sequence[str | Path],
    *,
    expansions: str = "mlp",
    min_rating: float = 2200.0,
    val_fraction: float = 0.10,
    include_game_ids: set[str] | frozenset[str] | None = None,
    stages: Sequence[str] = (),
    max_samples: int | None = 2000,
    seed: int = 42,
    salt: str = "alphahive-val-v1",
) -> tuple[list[ValidationSample], set[str], dict[str, int]]:
    """Extract held-out ``ValidationSample`` positions split by complete ``game_id``.

    Returns ``(samples, heldout_game_ids, stats)`` where ``heldout_game_ids``
    contains every game ID included in the validation split so callers can pass
    it to ``load_distillation_samples`` / ``load_seed_candidates`` as
    ``exclude_game_ids``.
    """
    samples: list[ValidationSample] = []
    heldout_game_ids: set[str] = set()
    seen_game_ids: set[str] = set()
    games_scanned = 0
    games_used = 0
    games_skipped_error = 0

    wanted_stages = {s.strip().lower() for s in stages if s and s.strip()}

    for raw_path in paths:
        p = Path(raw_path)
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue

                games_scanned += 1
                gid = str(record.get("game_id") or "").strip()
                if not gid or gid in seen_game_ids:
                    continue

                if include_game_ids is not None:
                    if gid not in include_game_ids:
                        continue
                elif not is_validation_game_id(gid, val_fraction=val_fraction, salt=salt):
                    continue

                # Record every game ID in the validation split before rating/stage filtering
                # so lower-rated validation-bucket games cannot leak into distillation/seeding.
                heldout_game_ids.add(gid)

                stage = str(record.get("stage") or "").strip().lower()
                if wanted_stages and stage not in wanted_stages:
                    continue

                result = _parse_winner_fallback(record)
                if result is None:
                    continue

                history = record.get("history") or []
                if len(history) < 8:
                    continue

                tqr = bool(record.get("tournament_queen_rule", True))
                game_cfg = GameConfig.from_expansions(
                    expansions,
                    tournament_rule_no_first_turn_queen=tqr,
                    max_plies=max(200, len(history) + 20),
                )
                game_type = str(record.get("game_type") or "")
                if game_type and not _game_matches_expansions(game_type, game_cfg):
                    continue

                wr = float(record.get("white_rating") or 0.0)
                br = float(record.get("black_rating") or 0.0)
                white_qualifies = wr >= min_rating
                black_qualifies = br >= min_rating
                if not (white_qualifies or black_qualifies):
                    continue

                state = GameState(game_cfg)
                label_to_coord: dict[str, Coord] = {}
                total_plies = len(history)
                game_samples: list[ValidationSample] = []
                replay_ok = True

                for ply_idx, entry in enumerate(history):
                    piece_tok = str(entry[0]).strip()
                    pos_tok = str(entry[1]).strip() if len(entry) > 1 else ""
                    if not pos_tok and " " in piece_tok:
                        piece_tok, pos_tok = piece_tok.split(None, 1)

                    try:
                        if piece_tok.lower() == "pass":
                            action = Action.pass_turn()
                            next_coord: Coord | None = None
                        elif piece_tok not in label_to_coord:
                            pt = _parse_piece_type(piece_tok)
                            if state.ply == 0 or not pos_tok:
                                target = ORIGIN
                            else:
                                ref_label, direction = _parse_ref(pos_tok)
                                ref_coord = label_to_coord[ref_label]
                                target = (
                                    ref_coord if direction is None else direction.step(ref_coord)
                                )
                            action = Action.place(pt, target)
                            next_coord = target
                        else:
                            source = label_to_coord[piece_tok]
                            ref_label, direction = _parse_ref(pos_tok)
                            ref_coord = label_to_coord[ref_label]
                            target = ref_coord if direction is None else direction.step(ref_coord)
                            action = Action.move(source, target)
                            next_coord = target
                    except (KeyError, ValueError):
                        replay_ok = False
                        break

                    mover = state.current_player
                    should_extract = (
                        (mover is Color.WHITE and white_qualifies)
                        or (mover is Color.BLACK and black_qualifies)
                    )
                    if should_extract and not state.is_terminal:
                        legal_actions = state.legal_actions()
                        if len(legal_actions) > 1:
                            try:
                                act_idx = legal_actions.index(action)
                            except ValueError:
                                act_idx = -1
                            if act_idx >= 0:
                                enc_graph = encode_state(state)
                                enc_actions = encode_actions(enc_graph, legal_actions)
                                z = _outcome_for_color(result, mover)
                                game_samples.append(
                                    ValidationSample(
                                        encoded_graph=enc_graph,
                                        encoded_actions=enc_actions,
                                        target_action_idx=act_idx,
                                        value_target=float(z),
                                        game_id=gid,
                                        ply=ply_idx,
                                        total_plies=total_plies,
                                    )
                                )

                    try:
                        state.apply_action(action, validate=False)
                        if next_coord is not None:
                            label_to_coord[piece_tok] = next_coord
                    except Exception:
                        replay_ok = False
                        break

                seen_game_ids.add(gid)
                if replay_ok and game_samples:
                    samples.extend(game_samples)
                    heldout_game_ids.add(gid)
                    games_used += 1
                elif not replay_ok:
                    games_skipped_error += 1

    if max_samples is not None and max_samples > 0 and len(samples) > max_samples:
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(len(samples)), max_samples))
        samples = [samples[i] for i in indices]

    stats = {
        "games_scanned": games_scanned,
        "games_used": games_used,
        "games_skipped_error": games_skipped_error,
        "samples_loaded": len(samples),
    }
    return samples, heldout_game_ids, stats


@torch.no_grad()
def evaluate_validation_set(
    model: HiveGNN,
    samples: Sequence[ValidationSample],
    *,
    device: torch.device | str = "cpu",
    batch_size: int = 128,
) -> ValidationResult:
    """Compute held-out policy CE, top-1/3/5 accuracy, and value MSE/sign accuracy."""
    t0 = time.perf_counter()
    if not samples:
        return ValidationResult(
            num_positions=0,
            policy_ce=0.0,
            top1_acc=0.0,
            top3_acc=0.0,
            top5_acc=0.0,
            value_mse=0.0,
            value_sign_acc=0.0,
            elapsed_seconds=0.0,
        )

    was_training = model.training
    eval_device = torch.device(device)
    model_device = next(model.parameters()).device
    if model_device != eval_device:
        model = model.to(eval_device)
    model.eval()

    ce_sum = 0.0
    mse_sum = 0.0
    top1_hits = 0
    top3_hits = 0
    top5_hits = 0
    sign_hits = 0
    sign_total = 0

    bs = max(1, int(batch_size))
    for start in range(0, len(samples), bs):
        chunk = samples[start : start + bs]
        batch = collate_graph_batch(
            [s.encoded_graph for s in chunk],
            [s.encoded_actions for s in chunk],
        ).to(eval_device)
        logits_list, pred_values = model(batch)
        pred_vals_cpu = pred_values.detach().cpu().tolist()

        for s, logits, pv in zip(chunk, logits_list, pred_vals_cpu):
            log_probs = F.log_softmax(logits, dim=-1)
            ce_sum += float(-log_probs[s.target_action_idx].item())

            k_max = min(5, int(logits.numel()))
            top_indices = torch.topk(logits, k=k_max).indices.tolist()
            if s.target_action_idx == top_indices[0]:
                top1_hits += 1
            if s.target_action_idx in top_indices[: min(3, k_max)]:
                top3_hits += 1
            if s.target_action_idx in top_indices:
                top5_hits += 1

            diff = float(pv) - s.value_target
            mse_sum += diff * diff
            if abs(s.value_target) > 1e-6:
                sign_total += 1
                if (pv > 0.0 and s.value_target > 0.0) or (pv < 0.0 and s.value_target < 0.0):
                    sign_hits += 1

    if model_device != eval_device:
        model.to(model_device)
    if was_training:
        model.train()

    n = len(samples)
    return ValidationResult(
        num_positions=n,
        policy_ce=round(ce_sum / n, 4),
        top1_acc=round(top1_hits / n, 4),
        top3_acc=round(top3_hits / n, 4),
        top5_acc=round(top5_hits / n, 4),
        value_mse=round(mse_sum / n, 4),
        value_sign_acc=round(sign_hits / sign_total, 4) if sign_total > 0 else 0.0,
        elapsed_seconds=round(time.perf_counter() - t0, 3),
    )


def main() -> None:
    from alphahive.training.trainer import load_checkpoint

    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on a held-out game-ID split")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--games", type=str, required=True, help="Comma-separated JSONL game logs")
    parser.add_argument("--expansions", type=str, default="mlp")
    parser.add_argument("--min-rating", type=float, default=2200.0)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--max-samples", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--write-manifest",
        type=str,
        default=None,
        help="Optional path to save the held-out game_id exclusion manifest JSON",
    )
    args = parser.parse_args()

    paths = [p.strip() for p in args.games.split(",") if p.strip()]
    samples, heldout_ids, stats = load_validation_samples(
        paths,
        expansions=args.expansions,
        min_rating=args.min_rating,
        val_fraction=args.val_fraction,
        max_samples=args.max_samples,
    )
    if args.write_manifest:
        save_exclusion_manifest(args.write_manifest, heldout_ids)
        print(f"Wrote {len(heldout_ids)} held-out game IDs to {args.write_manifest}")

    device = get_best_device(prefer_mps=True)
    model, payload = load_checkpoint(args.checkpoint, device=device)
    res = evaluate_validation_set(model, samples, device=device, batch_size=args.batch_size)
    print(
        f"Validation ({args.checkpoint}, iter={payload.get('iteration', '?')}) | "
        f"games={stats['games_used']} pos={res.num_positions} | "
        f"pol_ce={res.policy_ce:.4f} top1={res.top1_acc * 100:.1f}% "
        f"top3={res.top3_acc * 100:.1f}% top5={res.top5_acc * 100:.1f}% | "
        f"val_mse={res.value_mse:.4f} val_sign={res.value_sign_acc * 100:.1f}% | "
        f"{res.elapsed_seconds:.2f}s"
    )


if __name__ == "__main__":
    main()
