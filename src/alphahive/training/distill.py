"""Supervised distillation from high-Elo logged JSONL games (e.g., Formi, Antsy, WC2026).

Self-contained inside ``alphahive.training`` (zero imports from ``alphahive_bot``):
replays finished UHP games and converts moves played by high-rated players into
label-smoothed ``TrainingSample`` objects that can be mixed into AlphaZero
gradient updates alongside self-play experience (with full D6 symmetry augmentation).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from alphahive.core.state import GameState
from alphahive.core.types import ORIGIN, Action, Color, Coord, GameConfig, GameResult
from alphahive.nn.features import encode_actions, encode_state
from alphahive.training.buffer import TrainingSample
from alphahive.training.seed_games import (
    _game_matches_expansions,
    _parse_piece_type,
    _parse_ref,
)


def _parse_game_result(record: dict[str, Any]) -> GameResult | None:
    """Extract terminal ``GameResult`` from a logged JSONL game record."""
    status = record.get("game_status")
    if isinstance(status, dict) and "Finished" in status:
        fin = status["Finished"]
        if fin == "Draw":
            return GameResult.DRAW
        if isinstance(fin, dict):
            winner = fin.get("Winner")
            if winner == "White":
                return GameResult.WHITE_WINS
            if winner == "Black":
                return GameResult.BLACK_WINS
    return None


def _outcome_for_color(result: GameResult, color: Color) -> float:
    if result is GameResult.DRAW:
        return 0.0
    if result is GameResult.WHITE_WINS:
        return 1.0 if color is Color.WHITE else -1.0
    if result is GameResult.BLACK_WINS:
        return 1.0 if color is Color.BLACK else -1.0
    return 0.0


def load_distillation_samples(
    paths: Sequence[str | Path],
    *,
    expansions: str = "mlp",
    min_rating: float = 2200.0,
    policy_smoothing: float = 0.05,
    value_discount: float = 0.995,
    winners_only: bool = False,
    max_games: int | None = None,
    exclude_game_ids: set[str] | frozenset[str] | None = None,
    exclude_stages: Sequence[str] = (),
) -> tuple[list[TrainingSample], dict[str, int]]:
    """Replay high-Elo JSONL games and extract supervised ``TrainingSample`` objects.

    Only moves played by players with ``rating >= min_rating`` (and optionally only
    on the winning side when ``winners_only=True``) are extracted as policy+value
    targets, with ``policy_smoothing`` applied over all legal actions to preserve
    MCTS exploration entropy.

    Returns ``(samples, stats_dict)``.
    """
    samples: list[TrainingSample] = []
    games_scanned = 0
    games_used = 0
    games_skipped_error = 0
    seen_game_ids: set[str] = set()
    excluded_ids = set(exclude_game_ids) if exclude_game_ids else set()
    excluded_stages = {s.strip().lower() for s in exclude_stages if s and s.strip()}

    eps = max(0.0, min(0.5, float(policy_smoothing)))
    discount = max(0.0, min(1.0, float(value_discount)))

    for raw_path in paths:
        p = Path(raw_path)
        if not p.exists():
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
                gid = str(record.get("game_id") or "")
                if gid and (gid in seen_game_ids or gid in excluded_ids):
                    continue

                stage = str(record.get("stage") or "").strip().lower()
                if excluded_stages and stage in excluded_stages:
                    continue

                result = _parse_game_result(record)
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
                white_qualifies = wr >= min_rating and (
                    not winners_only or result is GameResult.WHITE_WINS
                )
                black_qualifies = br >= min_rating and (
                    not winners_only or result is GameResult.BLACK_WINS
                )
                if not (white_qualifies or black_qualifies):
                    continue

                # Replay game ply-by-ply and extract qualifying moves
                state = GameState(game_cfg)
                label_to_coord: dict[str, Coord] = {}
                total_plies = len(history)
                game_samples: list[TrainingSample] = []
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
                                target = ref_coord if direction is None else direction.step(ref_coord)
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
                                n_acts = len(legal_actions)
                                pi = np.full(n_acts, eps / n_acts, dtype=np.float32)
                                pi[act_idx] += np.float32(1.0 - eps)
                                raw_z = _outcome_for_color(result, mover)
                                z = raw_z * (discount ** (total_plies - ply_idx))
                                outcome_wdl = 2 if raw_z > 0.0 else (0 if raw_z < 0.0 else 1)
                                game_samples.append(
                                    TrainingSample(
                                        encoded_graph=enc_graph,
                                        encoded_actions=enc_actions,
                                        policy_target=pi,
                                        value_target=float(z),
                                        outcome_wdl=outcome_wdl,
                                    )
                                )

                    try:
                        state.apply_action(action, validate=False)
                        if next_coord is not None:
                            label_to_coord[piece_tok] = next_coord
                    except Exception:
                        replay_ok = False
                        break

                if replay_ok and game_samples:
                    samples.extend(game_samples)
                    games_used += 1
                    if gid:
                        seen_game_ids.add(gid)
                    if max_games is not None and games_used >= max_games:
                        break
                elif not replay_ok:
                    games_skipped_error += 1

    stats = {
        "games_scanned": games_scanned,
        "games_used": games_used,
        "games_skipped_error": games_skipped_error,
        "samples_loaded": len(samples),
    }
    return samples, stats
