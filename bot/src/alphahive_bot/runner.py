"""Async WebSocket runner and matchmaking policy for the hivegame.com bot."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable

from alphahive_bot.client import HiveBot, HiveError, fetch_token
from alphahive_bot.config import BotConfig
from alphahive_bot.game_log import GameLogRecorder
from alphahive_bot.game_session import (
    GameSessionManager,
    ParsedGame,
    build_game_config,
    normalize_game_type,
    parse_game_payload,
)
from alphahive_bot.model_engine import AlphaHiveEngine, MoveEngine, MoveStats
from alphahive_bot.uhp import UHPCodecError, replay_history

logger = logging.getLogger(__name__)

VALID_GAME_TYPES = ("Base", "MLP")
VALID_TIME_MODES = ("RealTime", "Correspondence", "Untimed")


class ChallengePolicy:
    """Rules for filtering incoming challenges and building outgoing open challenges."""

    @staticmethod
    def should_accept(
        challenge: dict[str, Any],
        *,
        my_uid: str,
        active_games: int,
        realtime_paused: bool,
        config: BotConfig,
        opponent_game_counts: dict[str, int] | None = None,
    ) -> bool:
        """Return True iff the bot should accept *challenge* under *config*."""
        challenger = challenge.get("challenger")
        challenger_uid = challenger.get("uid") if isinstance(challenger, dict) else None
        if challenger_uid == my_uid:
            return False

        if active_games >= config.max_concurrent_games:
            return False

        game_type = normalize_game_type(challenge.get("game_type"))
        if game_type not in config.game_types:
            return False

        rated = bool(challenge.get("rated", False))
        if rated and not config.accept_rated:
            return False
        if not rated and not config.accept_unrated:
            return False

        time_mode = challenge.get("time_mode")
        if time_mode == "RealTime":
            if not config.accept_realtime or realtime_paused:
                return False
            time_base = challenge.get("time_base")
            if time_base is None:
                return False
            if time_base < config.min_time_base or time_base > config.max_time_base:
                return False
            if config.max_time_increment is not None:
                time_inc = challenge.get("time_increment") or 0
                if time_inc > config.max_time_increment:
                    return False
        elif time_mode == "Correspondence":
            if not config.accept_correspondence:
                return False
        elif time_mode == "Untimed":
            if not config.accept_untimed:
                return False
        else:
            return False

        visibility = challenge.get("visibility")
        if visibility == "Direct":
            if not config.accept_direct:
                return False
            opponent = challenge.get("opponent")
            opp_uid = opponent.get("uid") if isinstance(opponent, dict) else None
            if opp_uid != my_uid:
                return False
        elif visibility == "Public":
            if not config.accept_public:
                return False
        elif visibility == "Private":
            return False
        else:
            return False

        if config.allow_users:
            allowed = {u.lower() for u in config.allow_users}
            username = challenger.get("username") if isinstance(challenger, dict) else None
            if not isinstance(username, str) or username.lower() not in allowed:
                return False

        if config.max_games_per_opponent is not None and opponent_game_counts is not None:
            username = challenger.get("username") if isinstance(challenger, dict) else None
            if isinstance(username, str) and username:
                if opponent_game_counts.get(username.lower(), 0) >= config.max_games_per_opponent:
                    return False

        if config.min_opponent_rating is not None or config.max_opponent_rating is not None:
            raw_rating = (
                challenger.get("rating")
                if isinstance(challenger, dict)
                else None
            )
            if raw_rating is None:
                raw_rating = challenge.get("challenger_rating")
            if raw_rating is None:
                if config.missing_rating_policy == "reject":
                    return False
            else:
                opp_rating = float(raw_rating)
                if config.min_opponent_rating is not None and opp_rating < config.min_opponent_rating:
                    return False
                if config.max_opponent_rating is not None and opp_rating > config.max_opponent_rating:
                    return False

        return True

    @staticmethod
    def build_open_challenge_payload(config: BotConfig) -> dict[str, Any]:
        """Build a `Challenge.Create` payload enforcing hivegame.com server rules."""
        game_type = config.challenge_game_type
        if game_type not in VALID_GAME_TYPES:
            raise ValueError(
                f"Invalid challenge game_type {game_type!r}; expected one of {VALID_GAME_TYPES}"
            )

        time_mode = config.challenge_time_mode
        if time_mode not in VALID_TIME_MODES:
            raise ValueError(
                f"Invalid challenge time_mode {time_mode!r}; expected one of {VALID_TIME_MODES}"
            )

        if config.challenge_rated:
            if game_type != "MLP":
                raise ValueError("Rated challenges on hivegame.com must use game_type='MLP'")
            if time_mode == "Untimed":
                raise ValueError("Rated challenges on hivegame.com cannot use time_mode='Untimed'")

        if time_mode == "Untimed":
            time_base: int | None = None
            time_increment: int | None = None
        else:
            time_base = config.challenge_time_base
            time_increment = config.challenge_time_increment

        return {
            "rated": config.challenge_rated,
            "game_type": game_type,
            "visibility": "Public",
            "opponent": None,
            "color_choice": config.challenge_color_choice,
            "time_mode": time_mode,
            "time_base": time_base,
            "time_increment": time_increment,
            "band_upper": config.max_opponent_rating,
            "band_lower": config.min_opponent_rating,
        }


def _is_own_challenge(challenge: dict[str, Any], my_uid: str) -> bool:
    challenger = challenge.get("challenger")
    return isinstance(challenger, dict) and challenger.get("uid") == my_uid


def _extract_challenge_id(challenge: Any) -> str | None:
    if isinstance(challenge, str):
        return challenge
    if isinstance(challenge, dict):
        cid = challenge.get("challenge_id") or challenge.get("id")
        return cid if isinstance(cid, str) else None
    return None


class BotRunner:
    """Connects to hivegame.com, manages challenges, and plays moves with a MoveEngine."""

    def __init__(
        self,
        config: BotConfig,
        engine: MoveEngine,
        *,
        bot_factory: Callable[[str, str, bool], Any] | None = None,
        token_fetcher: Callable[[str, str, str, bool], str] | None = None,
        initial_backoff_s: float = 2.0,
        max_backoff_s: float = 60.0,
    ) -> None:
        self.config = config
        self.engine = engine
        self._bot_factory = bot_factory or HiveBot
        self._token_fetcher = token_fetcher or fetch_token
        self._initial_backoff_s = initial_backoff_s
        self._max_backoff_s = max_backoff_s

        self._search_lock = asyncio.Lock()
        self._realtime_paused = False
        self._my_uid: str | None = None
        self._my_username: str | None = None
        self._session_mgr: GameSessionManager | None = None
        self._own_challenges: set[str] = set()
        self._accepted_challenges: set[str] = set()
        self._pending_challenge_post = False
        self._tasks: set[asyncio.Task[Any]] = set()
        self._not_started_timers: dict[str, asyncio.Task[None]] = {}
        self._did_connect = False
        self._completed_game_ids: set[str] = set()
        self._completed_by_opponent: dict[str, int] = {}
        self._stop_event: asyncio.Event | None = None
        self._game_log = GameLogRecorder(config.game_log_path)

    @property
    def my_uid(self) -> str | None:
        return self._my_uid

    @property
    def my_username(self) -> str | None:
        return self._my_username

    @property
    def realtime_paused(self) -> bool:
        return self._realtime_paused

    async def run_once(self, stop_event: asyncio.Event | None = None) -> None:
        """Fetch a fresh JWT, connect, and process messages until disconnect or *stop_event*."""
        self._stop_event = stop_event
        self._did_connect = False
        self._realtime_paused = False
        self._own_challenges.clear()
        self._accepted_challenges.clear()
        self._pending_challenge_post = False
        self._tasks.clear()

        token = await asyncio.to_thread(
            self._token_fetcher,
            self.config.email,
            self.config.password,
            self.config.host,
            self.config.secure,
        )

        bot = self._bot_factory(token, self.config.host, self.config.secure)
        try:
            # Call connect() explicitly instead of `async with bot:` because
            # HiveBot.__aenter__ discards the returned account dict containing our uid.
            account = await bot.connect()
            self._did_connect = True
            self._my_uid = str(account["uid"])
            self._my_username = str(account.get("username", ""))
            self._session_mgr = GameSessionManager(
                self._my_uid,
                allowed_game_types=self.config.game_types,
            )
            logger.info(
                "Authenticated as %s (uid=%s) on %s",
                self._my_username,
                self._my_uid,
                self.config.host,
            )

            await bot.get_ongoing_games()
            await bot.get_pending_games()
            await bot.resync()

            await self._message_loop(bot, stop_event)
        finally:
            await self._cancel_tasks()
            if (
                stop_event is not None
                and stop_event.is_set()
                and self._did_connect
                and self._own_challenges
            ):
                try:
                    await bot.delete_challenges(sorted(self._own_challenges))
                    logger.info("Deleted %d open challenge(s) on shutdown", len(self._own_challenges))
                except Exception:
                    logger.debug("Failed to delete open challenges on shutdown", exc_info=True)
                self._own_challenges.clear()
            try:
                await bot.close()
            except Exception:
                logger.debug("Error while closing bot connection", exc_info=True)

    async def run_forever(self, stop_event: asyncio.Event | None = None) -> None:
        """Run with exponential backoff reconnection until *stop_event* or fatal auth error."""
        backoff = self._initial_backoff_s
        while True:
            if stop_event is not None and stop_event.is_set():
                return
            try:
                await self.run_once(stop_event=stop_event)
                if stop_event is not None and stop_event.is_set():
                    return
                logger.warning("Connection ended unexpectedly; reconnecting in %.1fs", backoff)
            except asyncio.CancelledError:
                raise
            except HiveError as exc:
                logger.error("Fatal HiveError (authentication/account refusal): %s", exc)
                raise
            except Exception as exc:
                if self._did_connect:
                    backoff = self._initial_backoff_s
                logger.warning(
                    "Connection error (%s: %s); reconnecting in %.1fs",
                    type(exc).__name__,
                    exc,
                    backoff,
                )

            if stop_event is not None:
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=backoff)
                    return
                except asyncio.TimeoutError:
                    pass
            else:
                await asyncio.sleep(backoff)

            backoff = min(backoff * 2.0, self._max_backoff_s)

    async def _message_loop(self, bot: Any, stop_event: asyncio.Event | None) -> None:
        stream = bot.messages()
        if stop_event is None:
            async for message in stream:
                await self._handle_message(bot, message)
            return

        stop_task = asyncio.create_task(stop_event.wait())
        try:
            while not stop_event.is_set():
                next_task = asyncio.create_task(stream.__anext__())
                done, _ = await asyncio.wait(
                    {next_task, stop_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if stop_task in done:
                    next_task.cancel()
                    try:
                        await next_task
                    except (asyncio.CancelledError, StopAsyncIteration):
                        pass
                    except Exception:
                        pass
                    break

                try:
                    message = next_task.result()
                except StopAsyncIteration:
                    break
                await self._handle_message(bot, message)
        finally:
            if not stop_task.done():
                stop_task.cancel()
                try:
                    await stop_task
                except asyncio.CancelledError:
                    pass

    async def _cancel_tasks(self) -> None:
        tasks = list(self._tasks) + list(self._not_started_timers.values())
        self._tasks.clear()
        self._not_started_timers.clear()
        if not tasks:
            return
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _handle_message(self, bot: Any, message: dict[str, Any]) -> None:
        if "Err" in message:
            self._handle_err(message["Err"])
            return

        if "Error" in message:
            logger.warning("Server error message: %s", message["Error"])
            self._pending_challenge_post = False
            return

        if "RealtimeGamesPaused" in message:
            self._realtime_paused = bool(message["RealtimeGamesPaused"])
            logger.info("RealtimeGamesPaused=%s", self._realtime_paused)
            await self._maybe_post_challenge(bot)
            return

        if "LobbySnapshot" in message:
            await self._handle_lobby_snapshot(bot, message["LobbySnapshot"])
            return

        if "Game" in message:
            await self._handle_game_message(bot, message["Game"])
            return

        if "Challenge" in message:
            await self._handle_challenge_message(bot, message["Challenge"])
            return

    def _handle_err(self, err: Any) -> None:
        logger.warning("Server refused request: %s", err)
        if isinstance(err, dict):
            if "Game" in err and isinstance(err["Game"], dict):
                game_err = err["Game"]
                game_id = str(game_err.get("game_id", ""))
                reason = str(game_err.get("reason", ""))
                if self._session_mgr is not None and game_id:
                    self._session_mgr.handle_game_error(game_id, reason)
            if "Request" in err:
                self._pending_challenge_post = False

    async def _handle_lobby_snapshot(self, bot: Any, snapshot: Any) -> None:
        if not isinstance(snapshot, dict):
            return

        for raw_game in snapshot.get("urgent_games") or []:
            self._process_game_payload(bot, raw_game)

        self._own_challenges.clear()
        self._pending_challenge_post = False
        challenges = snapshot.get("challenges") or []
        for challenge in challenges:
            if not isinstance(challenge, dict):
                continue
            cid = _extract_challenge_id(challenge)
            if self._my_uid is not None and _is_own_challenge(challenge, self._my_uid):
                if cid is not None:
                    self._own_challenges.add(cid)
            else:
                await self._maybe_accept_challenge(bot, challenge)

        await self._maybe_post_challenge(bot)

    async def _handle_game_message(self, bot: Any, game_msg: Any) -> None:
        if not isinstance(game_msg, dict):
            return

        if "Reaction" in game_msg:
            self._process_game_payload(bot, game_msg["Reaction"])
            await self._maybe_post_challenge(bot)
        elif "Urgent" in game_msg:
            for raw_game in game_msg["Urgent"] or []:
                self._process_game_payload(bot, raw_game)
        elif "Ongoing" in game_msg:
            for raw_game in game_msg["Ongoing"] or []:
                self._process_game_payload(bot, raw_game)
            await self._maybe_post_challenge(bot)
        elif "Fetched" in game_msg:
            self._process_game_payload(bot, game_msg["Fetched"])
        elif "OwnGameRemoved" in game_msg:
            game_id = game_msg["OwnGameRemoved"]
            if isinstance(game_id, str) and self._session_mgr is not None:
                self._cancel_not_started_timer(game_id)
                self._session_mgr.remove_game(game_id)
                logger.info("Game %s removed from active list", game_id)
            if (
                self.config.accept_public
                and self._session_mgr is not None
                and self._session_mgr.active_game_count() + len(self._accepted_challenges)
                < self.config.max_concurrent_games
            ):
                await bot.resync()
            await self._maybe_post_challenge(bot)

    async def _handle_challenge_message(self, bot: Any, ch_msg: Any) -> None:
        if not isinstance(ch_msg, dict):
            return

        if "Created" in ch_msg:
            challenge = ch_msg["Created"]
            if isinstance(challenge, dict):
                cid = _extract_challenge_id(challenge)
                if self._my_uid is not None and _is_own_challenge(challenge, self._my_uid):
                    if cid is not None:
                        self._own_challenges.add(cid)
                    self._pending_challenge_post = False
                    logger.info("Own open challenge created: %s", cid)
                else:
                    await self._maybe_accept_challenge(bot, challenge)
        elif "Direct" in ch_msg:
            challenge = ch_msg["Direct"]
            if isinstance(challenge, dict):
                await self._maybe_accept_challenge(bot, challenge)
        elif "Removed" in ch_msg:
            cid = _extract_challenge_id(ch_msg["Removed"])
            if cid is not None:
                self._own_challenges.discard(cid)
                self._accepted_challenges.discard(cid)
            await self._maybe_post_challenge(bot)

    def _process_game_payload(self, bot: Any, payload: Any) -> None:
        if not isinstance(payload, dict) or self._session_mgr is None:
            return
        try:
            parsed = parse_game_payload(payload)
        except Exception:
            logger.warning("Failed to parse game payload", exc_info=True)
            return

        self._session_mgr.update_game(parsed)
        if parsed.finished and self._my_uid is not None:
            self._cancel_not_started_timer(parsed.game_id)
            ckpt_meta = getattr(self.engine, "checkpoint_metadata", {}) or {}
            raw_iter = ckpt_meta.get("iteration")
            model_iteration = int(raw_iter) if isinstance(raw_iter, int) else None
            raw_sha = ckpt_meta.get("model_sha256")
            model_sha256 = str(raw_sha) if isinstance(raw_sha, str) else None
            self._game_log.record_finished_game(
                parsed,
                my_uid=self._my_uid,
                my_username=self._my_username or "",
                model_path=self.config.model_path,
                model_iteration=model_iteration,
                model_sha256=model_sha256,
            )
            result_label = parsed.bot_result(self._my_uid)
            if result_label in ("win", "loss", "draw"):
                if parsed.game_id not in self._completed_game_ids:
                    self._completed_game_ids.add(parsed.game_id)
                    opp_name = parsed.opponent_username(self._my_uid).lower()
                    if opp_name:
                        self._completed_by_opponent[opp_name] = (
                            self._completed_by_opponent.get(opp_name, 0) + 1
                        )
                if self.config.max_games is not None and self.config.max_games > 0:
                    logger.info(
                        "Completed game %s (%s) — %d/%d completed games",
                        parsed.game_id,
                        result_label,
                        len(self._completed_game_ids),
                        self.config.max_games,
                    )
            elif self.config.max_games is not None and self.config.max_games > 0:
                logger.info(
                    "Game %s aborted/uncounted (%s) — %d/%d completed games",
                    parsed.game_id,
                    result_label,
                    len(self._completed_game_ids),
                    self.config.max_games,
                )
            if (
                self.config.max_games is not None
                and self.config.max_games > 0
                and len(self._completed_game_ids) >= self.config.max_games
                and self._session_mgr.active_game_count() == 0
            ):
                logger.info(
                    "Completed %d/%d games; stopping bot cleanly.",
                    len(self._completed_game_ids),
                    self.config.max_games,
                )
                if self._stop_event is not None:
                    self._stop_event.set()
            return

        self._sync_not_started_timer(bot, parsed)

        if self._session_mgr.should_play(parsed):
            self._session_mgr.mark_in_flight(parsed.game_id, parsed.turn)
            task = asyncio.create_task(self._play_turn(bot, parsed))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    def _cancel_not_started_timer(self, game_id: str) -> None:
        task = self._not_started_timers.pop(game_id, None)
        if task is not None and not task.done():
            task.cancel()

    def _sync_not_started_timer(self, bot: Any, game: ParsedGame) -> None:
        """Start or cancel an auto-abort timer for games stuck waiting on the opponent's first move."""
        timeout_s = self.config.not_started_timeout_s
        if (
            timeout_s <= 0
            or self._my_uid is None
            or game.finished
            or game.turn > 1
            or game.time_mode == "Correspondence"
            or game.current_player_id == self._my_uid
        ):
            self._cancel_not_started_timer(game.game_id)
            return

        my_color = game.my_color(self._my_uid)
        if my_color is None or game.game_id in self._not_started_timers:
            return

        task = asyncio.create_task(self._abort_if_stale(bot, game.game_id, my_color, timeout_s))
        self._not_started_timers[game.game_id] = task

    async def _abort_if_stale(
        self,
        bot: Any,
        game_id: str,
        my_color: str,
        timeout_s: float,
    ) -> None:
        try:
            await asyncio.sleep(timeout_s)
            if self._session_mgr is None or self._my_uid is None:
                return
            current = self._session_mgr.active_games.get(game_id)
            if (
                current is None
                or current.finished
                or current.turn > 1
                or current.current_player_id == self._my_uid
            ):
                return
            logger.warning(
                "Aborting unstarted game %s (turn=%d, vs %s) after %.0fs waiting for opponent's first move",
                game_id,
                current.turn,
                current.opponent_username(self._my_uid),
                timeout_s,
            )
            await bot.control(game_id, "Abort", my_color)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Failed to auto-abort stale game %s", game_id, exc_info=True)
        finally:
            if self._not_started_timers.get(game_id) is asyncio.current_task():
                self._not_started_timers.pop(game_id, None)

    def _compute_concurrent_time_cap_s(self, game: ParsedGame) -> float | None:
        """Cap search time so a slow game cannot starve other active RealTime games waiting on ``_search_lock``."""
        if self._session_mgr is None or self._my_uid is None:
            return None
        min_cap: float | None = None
        for other_id, other in self._session_mgr.active_games.items():
            if other_id == game.game_id or other.finished or other.time_mode != "RealTime":
                continue
            other_tl = other.my_time_left_s(self._my_uid)
            if other_tl is None:
                if other.time_base is None:
                    continue
                other_tl = float(other.time_base)
            # Reserve at least 5s (or 75-80% of clock) for the other active game since its
            # opponent may reply immediately while we hold the shared search lock.
            if other_tl > 5.5:
                cap = max(0.5, min(other_tl * 0.25, other_tl - 5.0))
            else:
                cap = max(0.5, other_tl * 0.20)
            if min_cap is None or cap < min_cap:
                min_cap = cap
        return min_cap

    def _think(
        self,
        game: ParsedGame,
        *,
        waited_s: float = 0.0,
        max_time_override_s: float | None = None,
    ) -> tuple[str, MoveStats]:
        if self._my_uid is None:
            raise RuntimeError("BotRunner is not authenticated")
        game_cfg = build_game_config(game)
        tracker = replay_history(game.history, config=game_cfg)
        time_left_s = game.my_time_left_s(self._my_uid)
        if time_left_s is not None and game.time_mode == "RealTime" and waited_s > 0.0:
            time_left_s = max(0.25, time_left_s - waited_s)
        increment_s = float(game.time_increment) if game.time_increment is not None else None
        if isinstance(self.engine, AlphaHiveEngine):
            action, stats = self.engine.choose_move(
                tracker.state,
                time_left_s=time_left_s,
                increment_s=increment_s,
                time_mode=game.time_mode,
                game_id=game.game_id,
                last_opponent_action=tracker.last_action,
                max_time_override_s=max_time_override_s,
            )
        else:
            action, stats = self.engine.choose_move(
                tracker.state,
                time_left_s=time_left_s,
                increment_s=increment_s,
                time_mode=game.time_mode,
            )
        uhp_move = tracker.format_action(action)
        return uhp_move, stats

    async def _play_turn(self, bot: Any, game: ParsedGame) -> None:
        assert self._session_mgr is not None
        queued_at = time.monotonic()
        try:
            async with self._search_lock:
                current = self._session_mgr.active_games.get(game.game_id)
                if current is None or current.finished or current.turn != game.turn:
                    logger.debug(
                        "Skipping stale/finished turn %d in game %s after lock wait",
                        game.turn,
                        game.game_id,
                    )
                    self._session_mgr.clear_in_flight(game.game_id, game.turn)
                    return
                waited_s = max(0.0, time.monotonic() - queued_at)
                concurrent_cap_s = self._compute_concurrent_time_cap_s(current)
                uhp_move, stats = await asyncio.to_thread(
                    self._think,
                    current,
                    waited_s=waited_s,
                    max_time_override_s=concurrent_cap_s,
                )
            cur_after = self._session_mgr.active_games.get(game.game_id)
            if cur_after is None or cur_after.finished or cur_after.turn != game.turn:
                logger.debug(
                    "Skipping send for finished/stale turn %d in game %s",
                    game.turn,
                    game.game_id,
                )
                self._session_mgr.clear_in_flight(game.game_id, game.turn)
                return
            await bot.play(game.game_id, uhp_move, turn=game.turn)
            self._session_mgr.mark_submitted(game.game_id, game.turn)
            my_color = game.my_color(self._my_uid or "")
            my_tl = game.my_time_left_s(self._my_uid or "")
            if my_tl is not None and game.time_mode == "RealTime" and waited_s > 0.0:
                my_tl = max(0.0, my_tl - waited_s)
            opp_tl = (
                game.black_time_left_s
                if my_color == "White"
                else (game.white_time_left_s if my_color == "Black" else None)
            )
            self._game_log.record_bot_move(
                game.game_id,
                turn=game.turn,
                move=uhp_move,
                stats=stats,
                my_time_left_s=my_tl,
                opp_time_left_s=opp_tl,
            )
            logger.info(
                "Played %s in game %s (turn=%d, vs %s, sims=%d, %.2fs, Q=%+.3f)",
                uhp_move,
                game.game_id,
                game.turn,
                game.opponent_username(self._my_uid or ""),
                stats.simulations,
                stats.elapsed_s,
                stats.q_value,
            )
        except asyncio.CancelledError:
            self._session_mgr.clear_in_flight(game.game_id, game.turn)
            raise
        except UHPCodecError:
            logger.exception("UHP codec error on game %s turn %d", game.game_id, game.turn)
            self._session_mgr.clear_in_flight(game.game_id, game.turn)
        except Exception:
            logger.exception("Failed to play turn %d in game %s", game.turn, game.game_id)
            self._session_mgr.clear_in_flight(game.game_id, game.turn)

    def _reached_game_limit(self) -> bool:
        if self.config.max_games is None or self.config.max_games <= 0:
            return False
        active = self._session_mgr.active_game_count() if self._session_mgr is not None else 0
        total_committed = len(self._completed_game_ids) + active + len(self._accepted_challenges)
        return total_committed >= self.config.max_games

    def _opponent_game_counts(self) -> dict[str, int]:
        counts = dict(self._completed_by_opponent)
        if self._session_mgr is not None and self._my_uid is not None:
            for active in self._session_mgr.active_games.values():
                if not active.finished:
                    opp_name = active.opponent_username(self._my_uid).lower()
                    if opp_name:
                        counts[opp_name] = counts.get(opp_name, 0) + 1
        return counts

    async def _maybe_accept_challenge(self, bot: Any, challenge: dict[str, Any]) -> None:
        if self._my_uid is None or self._session_mgr is None:
            return
        if self._reached_game_limit():
            return
        cid = _extract_challenge_id(challenge)
        if cid is None or cid in self._accepted_challenges:
            return

        opp_counts = self._opponent_game_counts()
        if ChallengePolicy.should_accept(
            challenge,
            my_uid=self._my_uid,
            active_games=self._session_mgr.active_game_count() + len(self._accepted_challenges),
            realtime_paused=self._realtime_paused,
            config=self.config,
            opponent_game_counts=opp_counts,
        ):
            self._accepted_challenges.add(cid)
            challenger = challenge.get("challenger") or {}
            challenger_name = (
                challenger.get("username", "unknown")
                if isinstance(challenger, dict)
                else "unknown"
            )
            raw_rating = (
                challenger.get("rating") if isinstance(challenger, dict) else None
            )
            if raw_rating is None:
                raw_rating = challenge.get("challenger_rating")
            rating_reason = (
                f"rating={raw_rating}"
                if raw_rating is not None
                else f"rating=missing(policy={self.config.missing_rating_policy})"
            )
            opp_prior = opp_counts.get(challenger_name.lower(), 0)
            logger.info(
                "Accepting %s challenge %s from %s (%s, %s, rated=%s, %s, opp_games=%d)",
                challenge.get("visibility"),
                cid,
                challenger_name,
                challenge.get("game_type"),
                challenge.get("time_mode"),
                challenge.get("rated"),
                rating_reason,
                opp_prior,
            )
            await bot.accept_challenge(cid)

    async def _maybe_post_challenge(self, bot: Any) -> None:
        if not self.config.post_challenge:
            return
        if self._session_mgr is None:
            return
        if self._reached_game_limit():
            return
        if self._own_challenges or self._pending_challenge_post:
            return
        if self._session_mgr.active_game_count() >= self.config.max_concurrent_games:
            return
        if self.config.challenge_time_mode == "RealTime" and self._realtime_paused:
            return

        payload = ChallengePolicy.build_open_challenge_payload(self.config)
        self._pending_challenge_post = True
        try:
            logger.info(
                "Posting open %s challenge (rated=%s, mode=%s, base=%s, inc=%s)",
                payload["game_type"],
                payload["rated"],
                payload["time_mode"],
                payload["time_base"],
                payload["time_increment"],
            )
            await bot.create_challenge(**payload)
        except Exception:
            self._pending_challenge_post = False
            raise
