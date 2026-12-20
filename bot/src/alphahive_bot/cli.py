"""Command-line interface for the standalone hivegame.com AlphaHive bot."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
import sys
from pathlib import Path

from alphahive_bot.client import DEFAULT_HOST, HiveError
from alphahive_bot.config import BotConfig, load_dotenv
from alphahive_bot.model_engine import AlphaHiveEngine
from alphahive_bot.runner import BotRunner, ChallengePolicy

logger = logging.getLogger(__name__)


def _parse_csv(raw: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="alphahive-bot",
        description="Run a standalone AlphaHive bot on hivegame.com via WebSocket.",
    )

    # Environment & credentials
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Path to .env file (defaults to .env or bot/.env if present).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to AlphaHive model checkpoint (.pt).",
    )
    parser.add_argument(
        "--email",
        default=None,
        help="hivegame.com bot account email (overrides HIVEGAME_EMAIL).",
    )
    parser.add_argument(
        "--password",
        default=None,
        help="hivegame.com bot account password (overrides HIVEGAME_PASSWORD).",
    )
    parser.add_argument(
        "--host",
        default=None,
        help=f"hivegame.com host (overrides HIVEGAME_HOST, default: {DEFAULT_HOST}).",
    )
    parser.add_argument(
        "--insecure",
        action="store_true",
        help="Use plain http/ws instead of https/wss (for local dev servers).",
    )

    # Engine / search settings
    engine_group = parser.add_argument_group("engine")
    engine_group.add_argument(
        "--sims",
        type=int,
        default=100,
        help="Default MCTS simulations per move (default: 100).",
    )
    engine_group.add_argument(
        "--min-sims",
        type=int,
        default=25,
        help="Minimum MCTS simulations under clock management (default: 25).",
    )
    engine_group.add_argument(
        "--max-sims",
        type=int,
        default=12000,
        help="Maximum MCTS simulations under clock management (default: 12000).",
    )
    engine_group.add_argument(
        "--max-move-time",
        type=float,
        default=35.0,
        help="Maximum wall-clock seconds to think on a single RealTime move (default: 35.0).",
    )
    engine_group.add_argument(
        "--c-puct",
        type=float,
        default=1.5,
        help="MCTS PUCT exploration constant (default: 1.5).",
    )
    engine_group.add_argument(
        "--device",
        choices=("auto", "cpu", "mps"),
        default="auto",
        help="Torch device for neural network evaluation (default: auto).",
    )
    engine_group.add_argument(
        "--eval-batch-size",
        type=int,
        default=None,
        help="Virtual-loss MCTS leaf batch size (default: 8 on MPS, 1 on CPU).",
    )
    engine_group.add_argument(
        "--no-fp16",
        action="store_true",
        help="Disable float16 inference when running on MPS (use float32).",
    )
    engine_group.add_argument(
        "--no-clock-management",
        action="store_true",
        help="Disable dynamic clock-based simulation scaling and always use --sims.",
    )
    engine_group.add_argument(
        "--opening-temp",
        type=float,
        default=0.45,
        help="Sampling temperature on opening plies for move variety (0.0 disables, default: 0.45).",
    )
    engine_group.add_argument(
        "--opening-temp-plies",
        type=int,
        default=4,
        help="Number of initial plies using --opening-temp before switching to greedy argmax (default: 4).",
    )
    engine_group.add_argument(
        "--no-ab-verify",
        action="store_true",
        help="Disable post-MCTS selective top-K Alpha-Beta verification.",
    )

    # Matchmaking & challenge settings
    match_group = parser.add_argument_group("matchmaking")
    match_group.add_argument(
        "--game-types",
        default="Base,MLP",
        help="Comma-separated allowed game types (default: Base,MLP).",
    )
    match_group.add_argument(
        "--accept-direct",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Accept direct challenges addressed to this bot (default: True).",
    )
    match_group.add_argument(
        "--accept-public",
        action="store_true",
        default=False,
        help="Accept matching public lobby challenges (default: False).",
    )
    match_group.add_argument(
        "--allow-users",
        default="",
        help="Comma-separated allowlist of challenger usernames (case-insensitive).",
    )
    rated_group = match_group.add_mutually_exclusive_group()
    rated_group.add_argument(
        "--rated-only",
        action="store_true",
        default=False,
        help="Only accept rated challenges.",
    )
    rated_group.add_argument(
        "--unrated-only",
        action="store_true",
        default=False,
        help="Only accept unrated challenges.",
    )
    match_group.add_argument(
        "--realtime-only",
        action="store_true",
        default=False,
        help="Reject Correspondence and Untimed challenges (accept RealTime only).",
    )
    match_group.add_argument(
        "--min-time-base",
        type=int,
        default=60,
        help="Minimum RealTime base clock in seconds to accept (default: 60).",
    )
    match_group.add_argument(
        "--max-time-base",
        type=int,
        default=3600,
        help="Maximum RealTime base clock in seconds to accept (default: 3600).",
    )
    match_group.add_argument(
        "--max-time-increment",
        type=int,
        default=None,
        help="Maximum RealTime increment in seconds to accept (default: no limit).",
    )
    match_group.add_argument(
        "--min-opponent-rating",
        type=int,
        default=None,
        help="Minimum challenger rating to accept and band_lower for posted challenges.",
    )
    match_group.add_argument(
        "--max-opponent-rating",
        type=int,
        default=None,
        help="Maximum challenger rating to accept and band_upper for posted challenges.",
    )
    match_group.add_argument(
        "--missing-rating-policy",
        choices=("allow", "reject"),
        default="allow",
        help="How to handle challenges without a challenger rating when rating bounds are set (default: allow).",
    )
    match_group.add_argument(
        "--max-games-per-opponent",
        type=int,
        default=None,
        help="Optional cap on completed+active games against any single opponent username in this session.",
    )
    match_group.add_argument(
        "--max-concurrent-games",
        type=int,
        default=2,
        help="Maximum simultaneous active games (default: 2).",
    )
    match_group.add_argument(
        "--max-games",
        type=int,
        default=None,
        help="Optional total finished games limit; stops accepting/posting and exits cleanly once reached.",
    )
    match_group.add_argument(
        "--not-started-timeout",
        type=float,
        default=300.0,
        help="Auto-abort non-Correspondence games stuck waiting for the opponent's first move (turn <= 1) after N seconds (default: 300; 0 to disable).",
    )

    # Open challenge posting
    post_group = parser.add_argument_group("open challenge posting")
    post_group.add_argument(
        "--post-challenge",
        action="store_true",
        default=False,
        help="Automatically post an open public challenge when idle.",
    )
    post_group.add_argument(
        "--challenge-game-type",
        choices=("Base", "MLP"),
        default="Base",
        help="Game type for posted open challenges (default: Base).",
    )
    post_group.add_argument(
        "--challenge-rated",
        action="store_true",
        default=False,
        help="Post rated open challenges (requires --challenge-game-type MLP and non-Untimed).",
    )
    post_group.add_argument(
        "--challenge-time-mode",
        choices=("RealTime", "Correspondence", "Untimed"),
        default="RealTime",
        help="Time mode for posted open challenges (default: RealTime).",
    )
    post_group.add_argument(
        "--challenge-time-base",
        type=int,
        default=300,
        help="Base time in seconds for posted open challenges (default: 300).",
    )
    post_group.add_argument(
        "--challenge-time-increment",
        type=int,
        default=3,
        help="Increment in seconds for posted open challenges (default: 3).",
    )
    post_group.add_argument(
        "--challenge-color",
        choices=("Random", "White", "Black"),
        default="Random",
        help="Color choice for posted open challenges (default: Random).",
    )

    # Logging
    parser.add_argument(
        "--game-log",
        type=Path,
        default=Path("online_games.jsonl"),
        help="Append finished games and per-turn MCTS evals to this JSONL file (default: online_games.jsonl).",
    )
    parser.add_argument(
        "--no-game-log",
        action="store_true",
        default=False,
        help="Disable JSONL recording of finished games.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default: INFO).",
    )

    return parser


def _resolve_env_file(explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit
    for candidate in (Path(".env"), Path("bot/.env")):
        if candidate.is_file():
            return candidate
    return None


def _build_config(args: argparse.Namespace) -> BotConfig:
    env_file = _resolve_env_file(args.env_file)
    if env_file is not None:
        load_dotenv(env_file, override=False)

    email = args.email or os.environ.get("HIVEGAME_EMAIL", "")
    password = args.password or os.environ.get("HIVEGAME_PASSWORD", "")
    host = args.host or os.environ.get("HIVEGAME_HOST", DEFAULT_HOST)

    if not email or not password:
        raise ValueError(
            "Missing credentials: set HIVEGAME_EMAIL and HIVEGAME_PASSWORD in .env/environment "
            "or pass --email and --password."
        )

    game_types = _parse_csv(args.game_types)
    if not game_types:
        raise ValueError("--game-types must include at least one game type (e.g. Base,MLP)")

    accept_rated = not args.unrated_only
    accept_unrated = not args.rated_only

    config = BotConfig(
        model_path=args.model,
        email=email,
        password=password,
        host=host,
        secure=not args.insecure,
        sims=args.sims,
        min_sims=args.min_sims,
        max_sims=args.max_sims,
        max_move_time_s=args.max_move_time,
        c_puct=args.c_puct,
        device=args.device,
        eval_batch_size=args.eval_batch_size,
        use_fp16=not args.no_fp16,
        use_clock_management=not args.no_clock_management,
        opening_temperature=args.opening_temp,
        opening_temp_plies=args.opening_temp_plies,
        use_ab_verify=not args.no_ab_verify,
        game_types=game_types,
        accept_direct=args.accept_direct,
        accept_public=args.accept_public,
        allow_users=_parse_csv(args.allow_users),
        accept_rated=accept_rated,
        accept_unrated=accept_unrated,
        accept_correspondence=not args.realtime_only,
        accept_untimed=not args.realtime_only,
        min_time_base=args.min_time_base,
        max_time_base=args.max_time_base,
        max_time_increment=args.max_time_increment,
        min_opponent_rating=args.min_opponent_rating,
        max_opponent_rating=args.max_opponent_rating,
        missing_rating_policy=args.missing_rating_policy,
        max_games_per_opponent=args.max_games_per_opponent,
        max_concurrent_games=args.max_concurrent_games,
        max_games=args.max_games,
        post_challenge=args.post_challenge,
        challenge_game_type=args.challenge_game_type,
        challenge_rated=args.challenge_rated,
        challenge_time_mode=args.challenge_time_mode,
        challenge_time_base=args.challenge_time_base,
        challenge_time_increment=args.challenge_time_increment,
        challenge_color_choice=args.challenge_color,
        not_started_timeout_s=args.not_started_timeout,
        game_log_path=None if args.no_game_log else args.game_log,
        log_level=args.log_level,
    )

    if config.post_challenge:
        # Fail fast if the requested open challenge violates server rules.
        ChallengePolicy.build_open_challenge_payload(config)

    return config


async def _run_bot(config: BotConfig) -> None:
    engine = AlphaHiveEngine.from_checkpoint(
        config.model_path,
        device=config.device,
        eval_batch_size=config.eval_batch_size,
        use_fp16=config.use_fp16,
        sims=config.sims,
        min_sims=config.min_sims,
        max_sims=config.max_sims,
        max_move_time_s=config.max_move_time_s,
        c_puct=config.c_puct,
        use_clock_management=config.use_clock_management,
        opening_temperature=config.opening_temperature,
        opening_temp_plies=config.opening_temp_plies,
        use_ab_verify=config.use_ab_verify,
    )
    runner = BotRunner(config, engine)

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _request_shutdown(sig_name: str) -> None:
        if not stop_event.is_set():
            logger.info("Received %s; shutting down gracefully...", sig_name)
            stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_shutdown, sig.name)
        except NotImplementedError:
            # Windows event loops do not support add_signal_handler.
            pass

    await runner.run_forever(stop_event=stop_event)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level, logging.INFO),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )

    try:
        config = _build_config(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    try:
        asyncio.run(_run_bot(config))
    except KeyboardInterrupt:
        return 0
    except HiveError as exc:
        logger.error("Stopping bot due to HiveError: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
