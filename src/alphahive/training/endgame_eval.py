"""Held-out WC 2026 Knockout endgame benchmark for AlphaHive checkpoints.

Evaluates a trained ``HiveGNN`` checkpoint on sharp endgame positions extracted
from decisive (``Board``) human games (default: WC 2026 Knockout stage, mean
rating ~1992):

1. **Raw Network Value Calibration**: sign accuracy, MSE, and signed confidence
   at ``4, 6, 8, 10`` plies before checkmate.
2. **Winner Policy Accuracy**: top-1 / top-3 / top-5 match rate and mean
   probability assigned to the winning player's actual move.
3. **Optional MCTS Conversion Rate**: plays out winning ``N - k`` positions
   using greedy MCTS to measure how often the model converts the win.

Usage::

    PYTHONPATH=src uv run python -m alphahive.training.endgame_eval \
        --checkpoint checkpoints_mlp/best_model.pt \
        --games wc2026_games.jsonl \
        --conversion-games 16 --conversion-sims 40
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch

from alphahive.core.state import GameState
from alphahive.core.types import ORIGIN, Action, Color, GameConfig, GameResult
from alphahive.mcts.search import MCTS, MCTSConfig
from alphahive.nn.evaluator import NeuralEvaluator, get_best_device
from alphahive.nn.model import GNNConfig, HiveGNN, gnn_config_from_dict
from alphahive.training.seed_games import _parse_piece_type, _parse_ref


@dataclass(frozen=True, slots=True)
class EndgamePosition:
    """One extracted human endgame test position."""

    game_id: str
    stage: str
    ply: int
    plies_to_mate: int
    state: GameState
    played_action: Action
    winner: Color

    @property
    def is_winner_to_move(self) -> bool:
        return self.state.current_player is self.winner

    @property
    def outcome_for_mover(self) -> float:
        return 1.0 if self.is_winner_to_move else -1.0


@dataclass(frozen=True, slots=True)
class OffsetMetrics:
    """Aggregated policy & value metrics for one ``plies_to_mate`` slice."""

    plies_to_mate: int
    num_positions: int
    value_sign_acc: float
    value_mse: float
    mean_signed_value: float
    winner_positions: int
    winner_top1: float
    winner_top3: float
    winner_top5: float
    winner_mean_prob: float


@dataclass(frozen=True, slots=True)
class ConversionSummary:
    """MCTS endgame conversion results on winning human positions."""

    games: int
    converted: int
    draws: int
    flipped: int
    avg_plies_played: float

    @property
    def conversion_rate(self) -> float:
        return self.converted / self.games if self.games > 0 else 0.0


@dataclass(frozen=True, slots=True)
class EndgameEvalResult:
    """Full held-out endgame evaluation report."""

    num_games: int
    num_positions: int
    overall: OffsetMetrics
    by_offset: tuple[OffsetMetrics, ...]
    conversion: ConversionSummary | None = None


def _parse_winner(raw: object) -> Color | None:
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low == "white":
            return Color.WHITE
        if low == "black":
            return Color.BLACK
    return None


def _decode_uhp_action(
    state: GameState,
    label_to_coord: dict[str, tuple[int, int]],
    piece_tok: str,
    pos_tok: str,
) -> Action:
    if piece_tok.lower() == "pass":
        return Action.pass_turn()
    if piece_tok not in label_to_coord:
        pt = _parse_piece_type(piece_tok)
        if state.ply == 0 or not pos_tok:
            target = ORIGIN
        else:
            ref_label, direction = _parse_ref(pos_tok)
            ref_coord = label_to_coord[ref_label]
            target = ref_coord if direction is None else direction.step(ref_coord)
        return Action.place(pt, target)
    src = label_to_coord[piece_tok]
    ref_label, direction = _parse_ref(pos_tok)
    ref_coord = label_to_coord[ref_label]
    target = ref_coord if direction is None else direction.step(ref_coord)
    return Action.move(src, target)


def load_endgame_positions(
    jsonl_path: str | Path,
    *,
    stages: Sequence[str] = ("knockout",),
    offsets: Sequence[int] = (3, 5, 7, 9),
    min_rating: float = 0.0,
    conclusions: Sequence[str] = ("Board",),
) -> tuple[int, list[EndgamePosition]]:
    """Extract endgame positions ``offsets`` plies before mate from a JSONL game log."""
    path = Path(jsonl_path)
    if not path.is_file():
        return 0, []

    wanted_stages = {s.strip().lower() for s in stages if s and s.strip()}
    wanted_conclusions = {c.strip() for c in conclusions if c and c.strip()}
    offset_set = sorted({int(o) for o in offsets if int(o) >= 1})

    positions: list[EndgamePosition] = []
    matched_games = 0

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue

        stage = str(rec.get("stage", "") or "").strip().lower()
        if wanted_stages and stage not in wanted_stages:
            continue
        if wanted_conclusions and str(rec.get("conclusion", "")) not in wanted_conclusions:
            continue

        winner = _parse_winner(rec.get("winner"))
        if winner is None:
            continue

        if min_rating > 0.0:
            wr, br = rec.get("white_rating"), rec.get("black_rating")
            if wr is None or br is None or min(float(wr), float(br)) < min_rating:
                continue

        history = rec.get("history") or []
        n = len(history)
        if n < max(offset_set, default=4) + 6:
            continue

        target_plies = {n - o: o for o in offset_set if 4 <= (n - o) < n}
        if not target_plies:
            continue

        gt = str(rec.get("game_type", "MLP")).strip().upper()
        expansions = "mlp" if gt in ("MLP", "BASE+MLP") else ""
        cfg = GameConfig.from_expansions(
            expansions,
            tournament_rule_no_first_turn_queen=bool(rec.get("tournament_queen_rule", True)),
            max_plies=max(500, n + 100),
        )
        state = GameState(cfg)
        label_to_coord: dict[str, tuple[int, int]] = {}
        game_added = False

        for ply, item in enumerate(history):
            if state.is_terminal:
                break
            piece_tok = str(item[0]).strip()
            pos_tok = str(item[1]).strip() if len(item) > 1 else ""
            if not pos_tok and " " in piece_tok:
                piece_tok, pos_tok = piece_tok.split(None, 1)

            try:
                action = _decode_uhp_action(state, label_to_coord, piece_tok, pos_tok)
            except Exception:
                break

            if ply in target_plies:
                legal = state.legal_actions()
                if action in legal:
                    positions.append(
                        EndgamePosition(
                            game_id=str(rec.get("game_id", "")),
                            stage=stage,
                            ply=ply,
                            plies_to_mate=target_plies[ply],
                            state=state.clone(),
                            played_action=action,
                            winner=winner,
                        )
                    )
                    game_added = True

            state.apply_action(action, validate=False)
            if piece_tok.lower() != "pass" and action.target is not None:
                label_to_coord[piece_tok] = action.target

        if game_added:
            matched_games += 1

    return matched_games, positions


def _aggregate_metrics(
    plies_to_mate: int,
    rows: list[tuple[EndgamePosition, dict[Action, float], float]],
) -> OffsetMetrics:
    n = len(rows)
    if n == 0:
        return OffsetMetrics(plies_to_mate, 0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0)

    sign_ok = 0
    mse_sum = 0.0
    signed_sum = 0.0

    w_count = 0
    top1 = 0
    top3 = 0
    top5 = 0
    prob_sum = 0.0

    for pos, priors, val in rows:
        target = pos.outcome_for_mover
        if (val > 0.0 and target > 0.0) or (val < 0.0 and target < 0.0):
            sign_ok += 1
        mse_sum += (val - target) ** 2
        signed_sum += val * target

        if pos.is_winner_to_move and priors:
            w_count += 1
            ranked = sorted(priors.items(), key=lambda kv: kv[1], reverse=True)
            top_actions = [a for a, _ in ranked]
            if top_actions[0] == pos.played_action:
                top1 += 1
            if pos.played_action in top_actions[:3]:
                top3 += 1
            if pos.played_action in top_actions[:5]:
                top5 += 1
            prob_sum += float(priors.get(pos.played_action, 0.0))

    return OffsetMetrics(
        plies_to_mate=plies_to_mate,
        num_positions=n,
        value_sign_acc=sign_ok / n,
        value_mse=mse_sum / n,
        mean_signed_value=signed_sum / n,
        winner_positions=w_count,
        winner_top1=(top1 / w_count) if w_count else 0.0,
        winner_top3=(top3 / w_count) if w_count else 0.0,
        winner_top5=(top5 / w_count) if w_count else 0.0,
        winner_mean_prob=(prob_sum / w_count) if w_count else 0.0,
    )


def evaluate_endgame_conversion(
    evaluator: NeuralEvaluator,
    positions: Sequence[EndgamePosition],
    *,
    num_games: int = 16,
    sims: int = 40,
    target_offset: int = 6,
    runway_plies: int = 60,
) -> ConversionSummary:
    """Play out winning human endgame positions with greedy MCTS and measure conversion."""
    # Prefer positions at target_offset where winner is to move (fallback to any winner-to-move)
    candidates = [
        p for p in positions if p.is_winner_to_move and p.plies_to_mate == target_offset
    ]
    if len(candidates) < num_games:
        seen_ids = {p.game_id for p in candidates}
        extras = [
            p
            for p in sorted(positions, key=lambda x: abs(x.plies_to_mate - target_offset))
            if p.is_winner_to_move and p.game_id not in seen_ids
        ]
        candidates.extend(extras)
    selected = candidates[:num_games]
    if not selected:
        return ConversionSummary(0, 0, 0, 0, 0.0)

    mcts = MCTS(
        evaluator=evaluator,
        config=MCTSConfig(
            num_simulations=sims,
            c_puct=1.5,
            dirichlet_epsilon=0.0,
            temperature=0.0,
        ),
        seed=0,
    )

    converted = 0
    draws = 0
    flipped = 0
    total_extra_plies = 0

    for pos in selected:
        st = pos.state.clone()
        st.config = GameConfig(
            include_mosquito=st.config.include_mosquito,
            include_ladybug=st.config.include_ladybug,
            include_pillbug=st.config.include_pillbug,
            tournament_rule_no_first_turn_queen=st.config.tournament_rule_no_first_turn_queen,
            max_plies=st.ply + runway_plies,
        )
        start_ply = st.ply
        root = None
        while not st.is_terminal:
            action, _pi, searched_root = mcts.search(
                st,
                root=root,
                num_simulations=sims,
                temperature=0.0,
                add_dirichlet_noise=False,
            )
            if action in searched_root.children:
                root = searched_root.children[action]
                root.parent = None
                root.action = None
            else:
                root = None
            st.apply_action(action, validate=False)

        total_extra_plies += st.ply - start_ply
        res = st.result()
        expected = GameResult.WHITE_WINS if pos.winner is Color.WHITE else GameResult.BLACK_WINS
        if res is expected:
            converted += 1
        elif res is GameResult.DRAW:
            draws += 1
        else:
            flipped += 1

    n = len(selected)
    return ConversionSummary(
        games=n,
        converted=converted,
        draws=draws,
        flipped=flipped,
        avg_plies_played=total_extra_plies / n,
    )


def evaluate_checkpoint_endgames(
    model: HiveGNN,
    jsonl_path: str | Path,
    *,
    stages: Sequence[str] = ("knockout",),
    offsets: Sequence[int] = (3, 5, 7, 9),
    min_rating: float = 0.0,
    device: str | torch.device | None = None,
    batch_size: int = 32,
    conversion_games: int = 0,
    conversion_sims: int = 40,
    conversion_offset: int = 6,
) -> EndgameEvalResult:
    """Evaluate ``model`` on held-out endgame positions from ``jsonl_path``."""
    num_games, positions = load_endgame_positions(
        jsonl_path,
        stages=stages,
        offsets=offsets,
        min_rating=min_rating,
    )
    dev = get_best_device() if device is None else torch.device(device)
    evaluator = NeuralEvaluator(model, device=dev)

    evaluated: list[tuple[EndgamePosition, dict[Action, float], float]] = []
    for i in range(0, len(positions), batch_size):
        chunk = positions[i : i + batch_size]
        states = [p.state for p in chunk]
        legals = [s.legal_actions() for s in states]
        preds = evaluator.evaluate_batch(states, legals)
        for pos, (priors, val) in zip(chunk, preds):
            evaluated.append((pos, priors, val))

    overall = _aggregate_metrics(0, evaluated)
    by_offset_list: list[OffsetMetrics] = []
    for off in sorted({int(o) for o in offsets}):
        sub = [row for row in evaluated if row[0].plies_to_mate == off]
        if sub:
            by_offset_list.append(_aggregate_metrics(off, sub))

    conv: ConversionSummary | None = None
    if conversion_games > 0 and positions:
        conv = evaluate_endgame_conversion(
            evaluator,
            positions,
            num_games=conversion_games,
            sims=conversion_sims,
            target_offset=conversion_offset,
        )

    return EndgameEvalResult(
        num_games=num_games,
        num_positions=len(positions),
        overall=overall,
        by_offset=tuple(by_offset_list),
        conversion=conv,
    )


def load_model_from_checkpoint(checkpoint_path: str | Path) -> tuple[HiveGNN, dict[str, object]]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    gnn_cfg = gnn_config_from_dict(ckpt["gnn_config"], ckpt.get("model_state_dict"))
    model = HiveGNN(gnn_cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def format_report(result: EndgameEvalResult, label: str = "") -> str:
    ov = result.overall
    lines = [
        f"=== Endgame Eval{f' ({label})' if label else ''} ===",
        f"Games: {result.num_games} | Positions: {result.num_positions}",
        (
            f"Overall: val_acc={ov.value_sign_acc * 100:.1f}% | val_mse={ov.value_mse:.4f} | "
            f"signed_val={ov.mean_signed_value:+.3f} | "
            f"win_top1={ov.winner_top1 * 100:.1f}% top3={ov.winner_top3 * 100:.1f}% "
            f"top5={ov.winner_top5 * 100:.1f}% (p={ov.winner_mean_prob:.3f}, n={ov.winner_positions})"
        ),
        "By plies-to-mate:",
    ]
    for m in result.by_offset:
        lines.append(
            f"  N-{m.plies_to_mate:2d} (n={m.num_positions:3d}): "
            f"val_acc={m.value_sign_acc * 100:5.1f}%  mse={m.value_mse:.4f}  "
            f"signed={m.mean_signed_value:+.3f}  |  "
            f"win_top1={m.winner_top1 * 100:5.1f}%  top3={m.winner_top3 * 100:5.1f}%  "
            f"top5={m.winner_top5 * 100:5.1f}%  p={m.winner_mean_prob:.3f}"
        )
    if result.conversion is not None:
        c = result.conversion
        lines.append(
            f"MCTS Conversion ({c.games} winning games): "
            f"{c.converted}W-{c.draws}D-{c.flipped}L "
            f"(convert={c.conversion_rate * 100:.1f}%, avg_plies={c.avg_plies_played:.1f})"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate an AlphaHive checkpoint on held-out WC 2026 endgame positions"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints_mlp/best_model.pt"),
        help="Path to model checkpoint (.pt)",
    )
    parser.add_argument(
        "--games",
        type=Path,
        default=Path("wc2026_games.jsonl"),
        help="Path to WC 2026 JSONL game file",
    )
    parser.add_argument(
        "--stages",
        type=str,
        default="knockout",
        help="Comma-separated stages to evaluate (default: knockout)",
    )
    parser.add_argument(
        "--offsets",
        type=str,
        default="3,5,7,9",
        help="Comma-separated plies-before-mate offsets (default: 3,5,7,9 = winner to move)",
    )
    parser.add_argument("--min-rating", type=float, default=0.0)
    parser.add_argument("--device", type=str, default="auto", help="auto, mps, or cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--conversion-games",
        type=int,
        default=0,
        help="Optional number of winning endgames to play out with greedy MCTS (0=skip)",
    )
    parser.add_argument("--conversion-sims", type=int, default=40)
    parser.add_argument("--conversion-offset", type=int, default=5)
    args = parser.parse_args()

    t0 = time.perf_counter()
    model, ckpt = load_model_from_checkpoint(args.checkpoint)
    dev = None if args.device == "auto" else args.device
    stages = tuple(s.strip() for s in args.stages.split(",") if s.strip())
    offsets = tuple(int(o.strip()) for o in args.offsets.split(",") if o.strip())

    result = evaluate_checkpoint_endgames(
        model,
        args.games,
        stages=stages,
        offsets=offsets,
        min_rating=args.min_rating,
        device=dev,
        batch_size=args.batch_size,
        conversion_games=args.conversion_games,
        conversion_sims=args.conversion_sims,
        conversion_offset=args.conversion_offset,
    )
    elapsed = time.perf_counter() - t0
    iter_num = ckpt.get("iteration", "?")
    label = f"{args.checkpoint.name}, iter={iter_num}, {elapsed:.1f}s"
    print(format_report(result, label=label))


if __name__ == "__main__":
    main()
