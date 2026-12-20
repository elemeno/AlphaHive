"""CLI harness for long-running, resumable AlphaZero self-play training."""

from __future__ import annotations

import argparse
import os
import signal
from typing import Any

from alphahive.nn.model import GNNConfig, HiveGNN
from alphahive.training.selfplay import SelfPlayConfig
from alphahive.training.trainer import AlphaZeroTrainer, IterationMetrics, TrainConfig


def _format_iteration_line(m: IterationMetrics) -> str:
    arena_str = ""
    if m.arena_result is not None:
        ar = m.arena_result
        arena_str = (
            f" | arena={ar.challenger_wins}W-{ar.champion_wins}L-{ar.draws}D "
            f"({'PROMOTED' if ar.promoted else 'kept'})"
        )
    bench_str = ""
    if m.benchmark_result is not None:
        br = m.benchmark_result
        bench_str = (
            f" | vsRand={br.vs_random_score * 100:.0f}% "
            f"vsHeur={br.vs_heuristic_score * 100:.0f}%"
        )
        if br.vs_mcts_heuristic_score is not None:
            bench_str += f" vsMCTS-H={br.vs_mcts_heuristic_score * 100:.0f}%"
        if br.vs_milestone_score is not None:
            bench_str += f" vsMilestone={br.vs_milestone_score * 100:.0f}%"
        if br.ladder_results:
            ladder_parts = [
                f"{lr.label.split()[0]}={lr.score * 100:.0f}%({lr.elo_diff:+.0f})"
                for lr in br.ladder_results
            ]
            bench_str += " ladder=[" + ", ".join(ladder_parts) + "]"
    val_str = ""
    if m.validation_result is not None and m.validation_result.num_positions > 0:
        vr = m.validation_result
        val_str = (
            f" | val_ce={vr.policy_ce:.3f} top1={vr.top1_acc * 100:.1f}% "
            f"val_mse={vr.value_mse:.3f}"
        )
    if m.sp_val_value_loss is not None:
        gap_parts: list[str] = []
        if m.sp_samegen_value_loss is not None:
            gap_parts.append(f"samegen={m.sp_val_value_loss - m.sp_samegen_value_loss:+.3f}")
        if m.sp_train_eval_value_loss is not None:
            gap_parts.append(f"hist={m.sp_val_value_loss - m.sp_train_eval_value_loss:+.3f}")
        gap_str = f" ({', '.join(gap_parts)})" if gap_parts else ""
        kl_str = f" kl={m.sp_val_policy_kl:.3f}" if m.sp_val_policy_kl is not None else ""
        val_str += f" | sp_val={m.sp_val_value_loss:.3f}{gap_str}{kl_str}"
    return (
        f"Iter {m.iteration:03d} (total={m.total_games_played}g) | "
        f"{m.games_per_min:.1f}g/min, avg_ply={m.avg_plies:.1f}, "
        f"W/B/D={m.white_wins}/{m.black_wins}/{m.draws} | "
        f"buf={m.buffer_size} (+{m.samples_generated}) | "
        f"loss={m.avg_loss:.4f} (pol={m.avg_policy_loss:.4f}, val={m.avg_value_loss:.4f}) | "
        f"lr={m.learning_rate:.1e} | {m.elapsed_seconds:.1f}s "
        f"(sp={m.selfplay_seconds:.1f}s tr={m.train_seconds:.1f}s){val_str}{arena_str}{bench_str}"
    )


def main() -> None:
    default_workers = max(1, min(12, (os.cpu_count() or 4) - 2))

    parser = argparse.ArgumentParser(
        description="Run AlphaHive resumable long-running AlphaZero self-play training",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=0,
        help="Number of iterations to run (0 = unlimited until --target-vs-heuristic or Ctrl-C)",
    )
    parser.add_argument("--games-per-iter", type=int, default=24)
    parser.add_argument("--workers", type=int, default=default_workers)
    parser.add_argument("--sims", type=int, default=80, help="Full-search MCTS simulations")
    parser.add_argument("--fast-sims", type=int, default=16, help="Fast-search MCTS simulations")
    parser.add_argument(
        "--mcts-batch-size",
        type=int,
        default=1,
        help="Virtual-loss MCTS leaf batch size (e.g. 8 with --gpu-inference)",
    )
    parser.add_argument(
        "--gpu-inference",
        action="store_true",
        help="Serve batched MCTS leaf inference centrally on MPS/GPU across all workers",
    )
    parser.add_argument(
        "--gpu-max-batch-size",
        type=int,
        default=64,
        help="Max graphs per batched GPU inference pass when --gpu-inference is set",
    )
    parser.add_argument(
        "--gpu-games-per-worker",
        type=int,
        default=2,
        help="Pipelined concurrent games per CPU worker when --gpu-inference is set (default: 2)",
    )
    parser.add_argument(
        "--no-gpu-fp16",
        action="store_true",
        help="Disable float16 inference on MPS when --gpu-inference is set (use float32)",
    )
    parser.add_argument(
        "--full-search-prob",
        type=float,
        default=0.25,
        help="Probability of full search (KataGo playout cap randomization; 1.0 disables)",
    )
    parser.add_argument(
        "--fast-value-targets",
        action="store_true",
        help="Opt-in: record fast-search turns as value-only (policy_weight=0) training samples",
    )
    parser.add_argument(
        "--fast-value-prob",
        type=float,
        default=0.35,
        help="Subsample probability for fast-search value turns when --fast-value-targets is set (default: 0.35)",
    )
    parser.add_argument(
        "--dirichlet-alpha-scale",
        type=float,
        default=0.0,
        help="Opt-in dynamic root Dirichlet alpha scale (e.g. 10.0 -> clamp(scale/num_legal, 0.03, 1.0); 0 uses fixed 0.3)",
    )
    parser.add_argument(
        "--sharp-full-search-prob",
        type=float,
        default=None,
        help="Override full-search probability on sharp turns (4/6+ Queen, covered Queen, or Pillbug by Queen)",
    )
    parser.add_argument(
        "--sharp-sims",
        type=int,
        default=None,
        help="Full-search MCTS sims on sharp turns when --sharp-full-search-prob is set (default: --sims)",
    )
    parser.add_argument(
        "--value-discount",
        type=float,
        default=1.0,
        help="Per-ply tempo discount on value targets (e.g. 0.995 rewards faster wins & longer defense; 1.0 disables)",
    )
    parser.add_argument("--max-plies", type=int, default=200)
    parser.add_argument("--train-steps", type=int, default=40)
    parser.add_argument(
        "--replay-ratio",
        type=float,
        default=None,
        help="Optional target reads per new sample (derives train steps dynamically; overrides --train-steps)",
    )
    parser.add_argument(
        "--ema-decay-per-iter",
        type=float,
        default=0.0,
        help="Per-iteration exponential moving average decay for self-play/eval weights (e.g. 0.85-0.95; 0.0 disables)",
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--buffer-capacity", type=int, default=50_000, help="Replay buffer max samples (default: 50000)")
    parser.add_argument("--save-buffer-every", type=int, default=1, help="Save replay_buffer.pkl every N iters (always saved on stop)")
    parser.add_argument(
        "--keep-last-ckpts",
        type=int,
        default=5,
        help="Rolling window of recent ckpt_iter_*.pt files to keep (0 = keep all; default: 5)",
    )
    parser.add_argument(
        "--milestone-every",
        type=int,
        default=100,
        help="Permanently keep ckpt_iter_*.pt every N iterations (0 = none; default: 100)",
    )
    parser.add_argument("--value-loss-weight", type=float, default=1.0, help="Weight on value MSE loss (default: 1.0)")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--lr-decay-iters", type=int, default=200)
    parser.add_argument(
        "--reset-lr",
        action="store_true",
        help="When --resume is set, reset LR and cosine schedule to --lr/--min-lr/--lr-decay-iters",
    )
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument(
        "--global-attention",
        action="store_true",
        help="Enable Hex Graph Transformer multi-head self-attention in every layer",
    )
    parser.add_argument("--num-heads", type=int, default=4, help="Attention heads when --global-attention is set")
    parser.add_argument(
        "--wdl-value-head",
        action="store_true",
        help="Use 3-way Win/Draw/Loss cross-entropy value head (returns P(win)-P(loss) to MCTS)",
    )
    parser.add_argument(
        "--queen-safety-head",
        action="store_true",
        help="Enable auxiliary Queen-safety head (mobility, Queen escape, rescue, and counter-threat)",
    )
    parser.add_argument("--arena-games", type=int, default=0, help="Arena games per iter (0=disabled)")
    parser.add_argument("--arena-sims", type=int, default=35, help="MCTS simulations per move in arena matches (default: 35)")
    parser.add_argument("--benchmark-every", type=int, default=5, help="Benchmark vs baselines every N iters (0=off)")
    parser.add_argument("--benchmark-games", type=int, default=6, help="Games vs Random & Heuristic per benchmark")
    parser.add_argument("--benchmark-sims", type=int, default=50, help="MCTS simulations per move in benchmark & milestone matches (default: 50)")
    parser.add_argument("--benchmark-mcts-games", type=int, default=0, help="Games vs MCTS-Heuristic per benchmark")
    parser.add_argument("--benchmark-mcts-sims", type=int, default=40, help="Sims for MCTS-Heuristic opponent")
    parser.add_argument("--milestone-checkpoint", type=str, default=None, help="Frozen milestone .pt to benchmark against")
    parser.add_argument("--milestone-games", type=int, default=6, help="Games vs milestone checkpoint per benchmark")
    parser.add_argument(
        "--ladder-checkpoints",
        type=str,
        default=None,
        help="Comma-separated frozen .pt checkpoints for paired-opening Elo ladder benchmarking",
    )
    parser.add_argument(
        "--ladder-games",
        type=int,
        default=16,
        help="Paired-opening games per ladder checkpoint when benchmark runs (default: 16)",
    )
    parser.add_argument(
        "--sparring-checkpoint",
        type=str,
        default=None,
        help="Frozen .pt opponent checkpoint to play against during a fraction of self-play games",
    )
    parser.add_argument(
        "--sparring-prob",
        type=float,
        default=0.0,
        help="Fraction of self-play games played against --sparring-checkpoint (e.g. 0.25)",
    )
    parser.add_argument(
        "--sparring-stop-threshold",
        type=float,
        default=0.70,
        help="Auto-disable sparring once vsMilestone reaches this score (0.0 disables auto-stop; default: 0.70)",
    )
    parser.add_argument(
        "--init-from-buffer",
        type=str,
        default=None,
        help="Bootstrap a fresh model from an existing replay_buffer.pkl before starting self-play",
    )
    parser.add_argument("--init-steps", type=int, default=300, help="Pre-training gradient steps for --init-from-buffer")
    parser.add_argument(
        "--target-vs-heuristic",
        type=float,
        default=None,
        help="Auto-stop once vsHeuristic score reaches this threshold (e.g. 0.80)",
    )
    parser.add_argument("--no-symmetry", action="store_true", help="Disable D6 symmetry augmentation")
    parser.add_argument(
        "--expansions",
        type=str,
        default="",
        help="Enabled Hive expansions shorthand: '', 'm', 'ml', 'mlp' (Mosquito, Ladybug, Pillbug)",
    )
    parser.add_argument(
        "--seed-from-games",
        type=str,
        default=None,
        help="Path to online_games.jsonl or wc2026_games.jsonl to seed a fraction of self-play starts",
    )
    parser.add_argument(
        "--seed-prob",
        type=float,
        default=0.20,
        help="Fraction of self-play games seeded from --seed-from-games (default: 0.20)",
    )
    parser.add_argument(
        "--seed-all-games",
        action="store_true",
        help="Seed from all qualifying games in --seed-from-games (not just bot_result=='loss')",
    )
    parser.add_argument(
        "--seed-endgame-only",
        action="store_true",
        help="Sample deep endgame & tactical conversion positions (4-30 plies before finish)",
    )
    parser.add_argument(
        "--seed-min-rating",
        type=float,
        default=0.0,
        help="Minimum rating for both players in seeded games (default: 0.0 = no filter)",
    )
    parser.add_argument(
        "--seed-exclude-stages",
        type=str,
        default="",
        help="Comma-separated tournament stages to exclude from seeding (e.g. 'knockout')",
    )
    parser.add_argument(
        "--seed-full-search-prob",
        type=float,
        default=None,
        help="Override --full-search-prob on seeded games (e.g. 0.75 or 1.0 for sharp endgames)",
    )
    parser.add_argument(
        "--endgame-seed-games",
        type=str,
        default=None,
        help="Optional second JSONL file (e.g. wc2026_games.jsonl) for deep endgame seeding alongside --seed-from-games",
    )
    parser.add_argument(
        "--endgame-seed-prob",
        type=float,
        default=0.15,
        help="Fraction of self-play games seeded from --endgame-seed-games (default: 0.15)",
    )
    parser.add_argument(
        "--endgame-seed-min-rating",
        type=float,
        default=1750.0,
        help="Minimum rating for both players in --endgame-seed-games (default: 1750.0)",
    )
    parser.add_argument(
        "--endgame-seed-exclude-stages",
        type=str,
        default="knockout",
        help="Comma-separated stages to exclude from --endgame-seed-games (default: 'knockout')",
    )
    parser.add_argument(
        "--endgame-seed-full-search-prob",
        type=float,
        default=0.75,
        help="Override --full-search-prob on --endgame-seed-games starts (default: 0.75)",
    )
    parser.add_argument(
        "--distill-games",
        type=str,
        default=None,
        help="Comma-separated JSONL game logs (e.g. online_games.jsonl) for high-Elo supervised distillation",
    )
    parser.add_argument(
        "--distill-min-rating",
        type=float,
        default=2200.0,
        help="Minimum player rating to imitate in --distill-games (default: 2200.0)",
    )
    parser.add_argument(
        "--distill-ratio",
        type=float,
        default=0.15,
        help="Fraction of each training mini-batch drawn from --distill-games (default: 0.15)",
    )
    parser.add_argument(
        "--distill-smoothing",
        type=float,
        default=0.05,
        help="Label smoothing applied to expert policy targets in --distill-games (default: 0.05)",
    )
    parser.add_argument(
        "--distill-warmup-steps",
        type=int,
        default=0,
        help="Optional 50/50 self-play+distillation warmup steps at fresh startup before self-play (default: 0)",
    )
    parser.add_argument(
        "--warmup-on-resume",
        action="store_true",
        help="Allow --distill-warmup-steps to run even when --resume restored an existing checkpoint",
    )
    parser.add_argument(
        "--val-games",
        type=str,
        default=None,
        help="Comma-separated JSONL game logs for game-ID held-out validation (excluded from distillation)",
    )
    parser.add_argument("--val-min-rating", type=float, default=2200.0)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--val-max-samples", type=int, default=2000)
    parser.add_argument("--val-every", type=int, default=1, help="Run held-out validation every N iters (default: 1)")
    parser.add_argument(
        "--selfplay-val-games",
        type=int,
        default=0,
        help="Opt-in whole held-out self-play games generated per --val-every iters for direct overfitting tracking",
    )
    parser.add_argument(
        "--exclude-game-ids",
        type=str,
        default=None,
        help="Optional JSON/text manifest of game_ids to exclude from distillation",
    )
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from latest_state.pt + replay_buffer.pkl in --checkpoint-dir if present",
    )
    args = parser.parse_args()

    if args.ema_decay is not None:
        parser.error(
            "--ema-decay was replaced by --ema-decay-per-iter (per-iteration decay, e.g. 0.90). "
            "For an old per-step decay d at S steps/iter, use --ema-decay-per-iter (d ** S)."
        )

    if args.wdl_value_head and args.value_discount < 1.0:
        print(
            "Warning: --wdl-value-head trains on exact categorical outcomes (outcome_wdl), "
            "so --value-discount does not affect the WDL value loss.",
            flush=True,
        )

    model = HiveGNN(
        GNNConfig(
            hidden_dim=args.hidden_dim,
            num_layers=args.layers,
            use_global_attention=args.global_attention,
            num_heads=args.num_heads,
            use_wdl_value_head=args.wdl_value_head,
            use_queen_safety_head=args.queen_safety_head,
        )
    )
    trainer = AlphaZeroTrainer(
        model=model,
        train_config=TrainConfig(
            lr=args.lr,
            min_lr=args.min_lr,
            lr_decay_iters=args.lr_decay_iters,
            num_iterations=args.iterations,
            games_per_iter=args.games_per_iter,
            num_workers=args.workers,
            use_gpu_inference=args.gpu_inference,
            gpu_max_batch_size=args.gpu_max_batch_size,
            gpu_games_per_worker=args.gpu_games_per_worker,
            gpu_fp16=not args.no_gpu_fp16,
            train_steps_per_iter=args.train_steps,
            target_replay_ratio=args.replay_ratio,
            ema_decay=args.ema_decay_per_iter,
            batch_size=args.batch_size,
            buffer_capacity=args.buffer_capacity,
            save_buffer_every=args.save_buffer_every,
            keep_last_checkpoints=args.keep_last_ckpts,
            milestone_every=args.milestone_every,
            value_loss_weight=args.value_loss_weight,
            use_symmetry_augmentation=not args.no_symmetry,
            arena_games=args.arena_games,
            arena_sims=args.arena_sims,
            benchmark_every=args.benchmark_every,
            benchmark_games=args.benchmark_games,
            benchmark_sims=args.benchmark_sims,
            benchmark_mcts_games=args.benchmark_mcts_games,
            benchmark_mcts_sims=args.benchmark_mcts_sims,
            milestone_checkpoint=args.milestone_checkpoint,
            milestone_games=args.milestone_games,
            ladder_checkpoints=tuple(
                p.strip() for p in (args.ladder_checkpoints or "").split(",") if p.strip()
            ),
            ladder_games=args.ladder_games,
            sparring_stop_threshold=(
                args.sparring_stop_threshold if args.sparring_stop_threshold > 0.0 else None
            ),
            distill_games_paths=tuple(
                p.strip() for p in (args.distill_games or "").split(",") if p.strip()
            ),
            distill_min_rating=args.distill_min_rating,
            distill_ratio=args.distill_ratio,
            distill_policy_smoothing=args.distill_smoothing,
            distill_warmup_steps=args.distill_warmup_steps,
            val_games_paths=tuple(
                p.strip() for p in (args.val_games or "").split(",") if p.strip()
            ),
            val_min_rating=args.val_min_rating,
            val_fraction=args.val_fraction,
            val_max_samples=args.val_max_samples,
            val_every=args.val_every,
            selfplay_val_games=args.selfplay_val_games,
            exclude_game_ids_path=args.exclude_game_ids,
            target_vs_heuristic=args.target_vs_heuristic,
            checkpoint_dir=args.checkpoint_dir,
        ),
        selfplay_config=SelfPlayConfig(
            num_simulations=args.sims,
            fast_simulations=args.fast_sims,
            full_search_prob=args.full_search_prob,
            record_fast_search_value=args.fast_value_targets,
            fast_value_sample_prob=args.fast_value_prob,
            dirichlet_alpha_scale=(
                args.dirichlet_alpha_scale if args.dirichlet_alpha_scale > 0.0 else None
            ),
            reuse_tree=True,
            eval_batch_size=args.mcts_batch_size,
            max_plies=args.max_plies,
            expansions=args.expansions,
            seed_games_path=args.seed_from_games,
            seed_game_prob=args.seed_prob if args.seed_from_games else 0.0,
            seed_losses_only=not args.seed_all_games,
            seed_min_rating=args.seed_min_rating,
            seed_exclude_stages=tuple(
                s.strip() for s in args.seed_exclude_stages.split(",") if s.strip()
            ),
            seed_endgame_only=args.seed_endgame_only,
            seed_full_search_prob=args.seed_full_search_prob,
            endgame_seed_games_path=args.endgame_seed_games,
            endgame_seed_prob=args.endgame_seed_prob if args.endgame_seed_games else 0.0,
            endgame_seed_min_rating=args.endgame_seed_min_rating,
            endgame_seed_exclude_stages=tuple(
                s.strip() for s in args.endgame_seed_exclude_stages.split(",") if s.strip()
            ),
            endgame_seed_full_search_prob=args.endgame_seed_full_search_prob,
            sharp_full_search_prob=args.sharp_full_search_prob,
            sharp_simulations=args.sharp_sims,
            value_discount=args.value_discount,
            sparring_checkpoint=args.sparring_checkpoint,
            sparring_prob=args.sparring_prob if args.sparring_checkpoint else 0.0,
        ),
    )

    resumed = False
    if args.resume and trainer.resume_from_dir(args.checkpoint_dir, reset_lr=args.reset_lr):
        resumed = True
        print(
            f"Resumed from {args.checkpoint_dir} at iter={trainer.iteration} "
            f"(total_games={trainer.total_games_played}, buffer={len(trainer.buffer)}/{trainer.buffer.capacity}, "
            f"lr={trainer.optimizer.param_groups[0]['lr']:.1e})",
            flush=True,
        )

    if not resumed and args.init_from_buffer is not None:
        print(
            f"Bootstrapping model from {args.init_from_buffer} for {args.init_steps} steps "
            f"on {trainer.train_device}...",
            flush=True,
        )
        boot = trainer.pretrain_from_buffer(
            args.init_from_buffer,
            steps=args.init_steps,
            batch_size=args.batch_size,
        )
        print(
            f"Bootstrap complete | buffer={int(boot['buffer_size'])} | "
            f"avg_loss={boot['loss']:.4f} (pol={boot['policy_loss']:.4f}, val={boot['value_loss']:.4f})",
            flush=True,
        )

    if trainer._distill_samples:
        st = trainer._distill_stats
        print(
            f"Distillation pool loaded: {st.get('samples_loaded', 0)} strong moves from "
            f"{st.get('games_used', 0)} games (min_rating={args.distill_min_rating:.0f}, "
            f"ratio={args.distill_ratio:.2f}, smoothing={args.distill_smoothing:.2f})",
            flush=True,
        )
        if args.distill_warmup_steps > 0 and (not resumed or args.warmup_on_resume):
            update_best = (not resumed) and (args.arena_games <= 0)
            print(
                f"Running {args.distill_warmup_steps} distillation warmup steps "
                f"on {trainer.train_device} (update_best={update_best})...",
                flush=True,
            )
            wstats = trainer.warmup_from_distill(
                steps=args.distill_warmup_steps,
                batch_size=args.batch_size,
                update_best=update_best,
            )
            print(
                f"Distillation warmup complete | avg_loss={wstats['avg_loss']:.4f} "
                f"(pol={wstats['avg_policy_loss']:.4f}, val={wstats['avg_value_loss']:.4f}) | "
                f"sources: replay={int(wstats['replay_samples'])}, distill={int(wstats['distill_samples'])}",
                flush=True,
            )
        elif args.distill_warmup_steps > 0 and resumed:
            print(
                "Skipping --distill-warmup-steps on resumed run (pass --warmup-on-resume to force).",
                flush=True,
            )

    def _handle_stop(signum: int, _frame: Any) -> None:
        print(
            f"\nReceived signal {signum} — finishing current iteration and saving state cleanly...",
            flush=True,
        )
        trainer.request_stop()

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    iter_label = "unlimited" if args.iterations == 0 else str(args.iterations)
    arch_label = (
        f"HexGraphTransformer(d={trainer.model.config.hidden_dim},L={trainer.model.config.num_layers},H={trainer.model.config.num_heads})"
        if trainer.model.config.use_global_attention
        else f"HiveGNN(d={trainer.model.config.hidden_dim},L={trainer.model.config.num_layers})"
    )
    exp_label = args.expansions.upper() if args.expansions else "BASE"
    sp_mode = (
        f"GPU-Batched(bs={args.mcts_batch_size},max={args.gpu_max_batch_size},gpw={args.gpu_games_per_worker},fp16={not args.no_gpu_fp16})"
        if args.gpu_inference
        else f"CPU(bs={args.mcts_batch_size})"
    )
    print(
        f"AlphaHive Training ({exp_label}) | {arch_label} | train={trainer.train_device} | "
        f"selfplay={sp_mode} x{args.workers} | iters={iter_label} | sims={args.sims}/{args.fast_sims} "
        f"(p={args.full_search_prob}) | D6_sym={not args.no_symmetry} | dir={args.checkpoint_dir}",
        flush=True,
    )

    trainer.run(on_iteration=lambda m: print(_format_iteration_line(m), flush=True))
    print("Training stopped cleanly. Latest state & best_model.pt saved.", flush=True)


if __name__ == "__main__":
    main()
