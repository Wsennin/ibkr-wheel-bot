"""
Wheel Trading Bot — Entry Point.

Connects to PostgreSQL and IB Gateway, then runs the wheel strategy
engine in a continuous loop until interrupted.
"""

import asyncio
import functools
import logging
import signal
import sys
from datetime import date

from config import settings
from db.connection import db
from ibkr.client import ibkr
from notifier import notify, notifier, AlertLevel
from reporting.eod_report import run_eod_scheduler
from strategy.wheel import engine
from strategy.zero_dte import zero_dte_engine
from strategy.zero_dte_cc import zero_dte_cc_engine
from strategy.portfolio_snapshot import take_portfolio_snapshot
from telegram_commands import command_handler

# ── Logging Configuration ──────────────────────────────────────────────────

from logging_config import configure_logging

configure_logging()
logger = logging.getLogger("system")


# ── Startup Banner ─────────────────────────────────────────────────────────

def print_banner() -> None:
    """Print the application startup banner."""
    banner = r"""
 ╔══════════════════════════════════════════════╗
 ║         Wheel Trading Bot v0.2.0             ║
 ║     Cash-Secured Puts & Covered Calls        ║
 ╚══════════════════════════════════════════════╝
    """
    print(banner)
    logger.info("Starting Wheel Trading Bot ...")
    logger.info("IB Gateway:    %s:%s", settings.ib_host, settings.ib_port)
    logger.info("PostgreSQL:    %s:%s/%s", settings.db_host, settings.db_port, settings.db_name)
    logger.info("Credentials:   %s", "configured" if settings.ib_credentials_configured else "NOT configured (placeholders)")


# ── Main Logic ─────────────────────────────────────────────────────────────

async def main() -> int:
    """
    Application entry point.

    1. Connect to PostgreSQL and verify health.
    2. Connect to IB Gateway and verify health.
    3. Run the wheel strategy engine.
    4. On shutdown, disconnect cleanly.

    Returns 0 on success, 1 on failure.
    """
    print_banner()

    # ── Step 0: Self-Improving Config Bridge ────────────────────────────────
    # Apply schema-driven params BEFORE engines read config values.
    # This is how the self-improving module actually controls the engines.
    try:
        from self_improving.bridge import apply_params_to_config
        bridge_summary = apply_params_to_config()
        applied = bridge_summary.get("applied", 0)
        new_params = bridge_summary.get("skipped_new", 0)
        logger.info("✓ Self-improving bridge: %d params applied, %d new (dynamic)",
                     applied, new_params)
        # Log any overrides at INFO level
        overrides = [d for d in bridge_summary.get("details", []) if d.get("changed")]
        if overrides:
            for ov in overrides:
                logger.info("  %s: %s → %s", ov["param"], ov["old"], ov["new"])
    except Exception as exc:
        logger.warning("Self-improving bridge unavailable — using config defaults: %s", exc)

    # ── Step 1: PostgreSQL Connection ──────────────────────────────────────
    logger.info("─" * 50)
    logger.info("STEP 1/2: PostgreSQL Connection")

    db_healthy = False
    try:
        await db.connect()
        db_healthy = await db.health_check()
    except Exception as exc:
        logger.error("PostgreSQL connection failed with unexpected error: %s", exc)

    if db_healthy:
        logger.info("✓ PostgreSQL: CONNECTED and HEALTHY")
    else:
        logger.error("✗ PostgreSQL: FAILED — cannot proceed without database.")
        return 1

    # ── Step 2: IB Gateway Connection ──────────────────────────────────────
    logger.info("─" * 50)
    logger.info("STEP 2/2: IB Gateway Connection")

    ibkr_healthy = False
    try:
        connected = await ibkr.connect()
        if connected:
            ibkr_healthy = await ibkr.health_check()
    except Exception as exc:
        logger.error("IB Gateway connection failed with unexpected error: %s", exc)
        ibkr_healthy = False

    if ibkr_healthy:
        logger.info("✓ IB Gateway: CONNECTED and HEALTHY")
    else:
        logger.error("✗ IB Gateway: FAILED — cannot proceed without broker connection.")
        await db.disconnect()
        return 1

    # ── Summary ────────────────────────────────────────────────────────────
    logger.info("─" * 50)
    logger.info("CONNECTION SUMMARY:")
    logger.info("  PostgreSQL:  ✓ HEALTHY")
    logger.info("  IB Gateway:  ✓ HEALTHY")
    logger.info("─" * 50)

    # ── Portfolio Snapshot (pre-trade account state dump) ──────────────────
    await take_portfolio_snapshot()

    # ── Step 3: Run the Wheel Engine ───────────────────────────────────────
    # Register shutdown handler
    loop = asyncio.get_event_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, lambda s=sig: asyncio.create_task(_shutdown()))
        except NotImplementedError:
            # Windows doesn't support add_signal_handler
            pass

    # Launch the EOD report scheduler as a background task
    eod_task = asyncio.create_task(run_eod_scheduler())

    # Launch 0DTE engine as a parallel task (if enabled)
    zero_dte_task = None
    zero_dte_cc_task = None
    watchdog_task = None
    if settings.zero_dte_enabled:
        logger.info("0DTE strategy ENABLED — launching parallel engines.")
        zero_dte_task = _register_zero_dte_task(
            "0dte_put", asyncio.create_task(zero_dte_engine.run()))
        zero_dte_cc_task = _register_zero_dte_task(
            "0dte_cc", asyncio.create_task(zero_dte_cc_engine.run()))
        # Covers the failure the done-callbacks structurally cannot: a task that
        # hangs never finishes, so it never reports anything.
        watchdog_task = asyncio.create_task(_zero_dte_watchdog())
        logger.info(
            "0DTE watchdog armed — restarts an engine after %ds without loop progress.",
            getattr(settings, "zero_dte_watchdog_stall_seconds", 300),
        )
    else:
        logger.info("0DTE strategy DISABLED.")

    # ── Launch Telegram command handler ────────────────────────────────────
    cmd_task = asyncio.create_task(command_handler.run())

    # ── Send startup notification to Telegram ─────────────────────────────
    await _send_startup_notification()

    try:
        await engine.run()
    except asyncio.CancelledError:
        logger.info("Engine cancelled — shutting down.")
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt — shutting down.")
    except Exception as exc:
        logger.critical("Unhandled exception in engine: %s", exc, exc_info=True)
        await notify(
            f"\U0001f534 UNHANDLED EXCEPTION: {type(exc).__name__}: {str(exc)[:200]}",
            AlertLevel.CRITICAL,
        )
    finally:
        eod_task.cancel()
        cmd_task.cancel()
        # Before the engines, so it cannot mistake an intentional shutdown for
        # a stall and restart what we are trying to stop.
        if watchdog_task:
            watchdog_task.cancel()
        await command_handler.stop()
        if zero_dte_task:
            await zero_dte_engine.stop()
            zero_dte_task.cancel()
        if zero_dte_cc_task:
            await zero_dte_cc_engine.stop()
            zero_dte_cc_task.cancel()
        await _cleanup()

    logger.info("Bot exiting with code 0.")
    return 0


async def _send_startup_notification() -> None:
    """Send a Telegram notification confirming all systems are healthy and ready."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    eastern = ZoneInfo("America/New_York")
    now = datetime.now(eastern)
    time_str = now.strftime("%H:%M ET")
    date_str = now.strftime("%Y-%m-%d (%A)")

    engines = ["Wheel"]
    if settings.zero_dte_enabled:
        engines.append("0DTE")
    engines_str = " + ".join(engines)

    watchlist_str = ", ".join(settings.wheel_tickers)
    zero_dte_str = ", ".join(settings.zero_dte_ticker_list) if settings.zero_dte_enabled else "N/A"

    msg = (
        f"\U0001f7e2 BOT ONLINE — {date_str}\n"
        f"\n"
        f"\u2705 PostgreSQL: HEALTHY\n"
        f"\u2705 IB Gateway: HEALTHY\n"
        f"\u2705 Engines: {engines_str}\n"
        f"\n"
        f"\U0001f552 Connected at: {time_str}\n"
        f"\U0001f4cb Wheel watchlist: {watchlist_str}\n"
        f"\u26a1 0DTE tickers: {zero_dte_str}\n"
        f"\n"
        f"\U0001f4c8 Trade day starting. All systems GO."
    )

    await notify(msg, AlertLevel.INFO)
    logger.info("Startup notification sent to Telegram.")


# ── 0DTE Engine Auto-Restart ──────────────────────────────────────────────

_restart_count: dict[str, int] = {"0dte_put": 0, "0dte_cc": 0}
_MAX_RESTARTS = 3  # Per engine per trading day — see _reset_restart_budget_if_new_day()
#: Trading day each engine's restart count belongs to. Without this the budget is
#: per-process, and a container that stays up for days silently accumulates
#: unrelated stalls until an engine is refused a restart on a day it has not
#: failed yet.
_restart_day: dict[str, date | None] = {"0dte_put": None, "0dte_cc": None}
_shutting_down = False  # Set by _shutdown() to prevent auto-restart race

#: Currently-running task per engine. The done-callbacks only ever see the task
#: that finished; the watchdog needs a handle on one that has NOT finished, in
#: order to cancel it. Kept current by _register_zero_dte_task().
_zero_dte_tasks: dict[str, asyncio.Task] = {}


def _register_zero_dte_task(engine: str, task: asyncio.Task) -> asyncio.Task:
    """Track a 0DTE task and attach its done-callback in one place."""
    _zero_dte_tasks[engine] = task
    task.add_done_callback(
        _on_zero_dte_task_done if engine == "0dte_put" else _on_zero_dte_cc_task_done
    )
    return task


def _on_zero_dte_task_done(task: asyncio.Task) -> None:
    """Callback when the 0DTE task finishes — log if it crashed, auto-restart."""
    if task.cancelled():
        return
    if _shutting_down:
        logger.info("0DTE engine stopped (intentional shutdown — not restarting).")
        return
    exc = task.exception()
    if exc:
        logger.critical("0DTE engine CRASHED: %s: %s", type(exc).__name__, exc)
        asyncio.ensure_future(notify(
            f"\U0001f534 0DTE engine CRASHED: {type(exc).__name__}: {str(exc)[:200]}",
            AlertLevel.CRITICAL,
        ))
        _auto_restart_zero_dte("0dte_put")
    else:
        # Task completed without exception — silent death (no traceback)
        logger.critical("0DTE engine STOPPED silently — no exception raised.")
        asyncio.ensure_future(notify(
            "\U0001f534 0DTE engine STOPPED silently (no exception). Attempting auto-restart.",
            AlertLevel.CRITICAL,
        ))
        _auto_restart_zero_dte("0dte_put")


def _on_zero_dte_cc_task_done(task: asyncio.Task) -> None:
    """Callback when the 0DTE CC task finishes — log if it crashed, auto-restart."""
    if task.cancelled():
        return
    if _shutting_down:
        logger.info("0DTE-CC engine stopped (intentional shutdown — not restarting).")
        return
    exc = task.exception()
    if exc:
        logger.critical("0DTE-CC engine CRASHED: %s: %s", type(exc).__name__, exc)
        asyncio.ensure_future(notify(
            f"\U0001f534 0DTE-CC engine CRASHED: {type(exc).__name__}: {str(exc)[:200]}",
            AlertLevel.CRITICAL,
        ))
        _auto_restart_zero_dte("0dte_cc")
    else:
        logger.critical("0DTE-CC engine STOPPED silently — no exception raised.")
        asyncio.ensure_future(notify(
            "\U0001f534 0DTE-CC engine STOPPED silently (no exception). Attempting auto-restart.",
            AlertLevel.CRITICAL,
        ))
        _auto_restart_zero_dte("0dte_cc")


def _reset_restart_budget_if_new_day(engine: str) -> None:
    """Roll the restart budget over at the start of a new trading day."""
    today = date.today()
    if _restart_day[engine] != today:
        if _restart_count[engine]:
            logger.info(
                "%s: new day (%s) — restart budget reset from %d/%d.",
                engine, today, _restart_count[engine], _MAX_RESTARTS,
            )
        _restart_count[engine] = 0
        _restart_day[engine] = today


def _auto_restart_zero_dte(engine: str) -> None:
    """Spawn a new 0DTE task if under the max restart limit."""
    _reset_restart_budget_if_new_day(engine)
    if _restart_count[engine] >= _MAX_RESTARTS:
        logger.critical("%s: max restarts (%d) reached — NOT restarting.", engine, _MAX_RESTARTS)
        asyncio.ensure_future(notify(
            f"\U0001f534 {engine}: max auto-restarts ({_MAX_RESTARTS}) reached. Manual intervention required.",
            AlertLevel.CRITICAL,
        ))
        return
    _restart_count[engine] += 1
    logger.warning("%s: auto-restart attempt %d/%d", engine, _restart_count[engine], _MAX_RESTARTS)
    if engine == "0dte_put":
        _register_zero_dte_task(engine, asyncio.create_task(zero_dte_engine.run()))
    else:
        _register_zero_dte_task(engine, asyncio.create_task(zero_dte_cc_engine.run()))
    asyncio.ensure_future(notify(
        f"\U0001f7e1 {engine}: auto-restarted (attempt {_restart_count[engine]}/{_MAX_RESTARTS}).",
        AlertLevel.WARNING,
    ))


async def _zero_dte_watchdog() -> None:
    """Restart a 0DTE engine whose loop has stopped advancing.

    add_done_callback only fires when a task *finishes* — crash or clean exit.
    A task that hangs does neither, so nothing above notices: the engine stops
    cycling while still holding open positions, with no profit target, no stop
    loss and no hard exit running (seen when an IBKR chain request on
    IWM never returned).

    Each engine stamps _last_loop_at at the top of every loop pass. If that
    stamp goes stale the task is cancelled, which makes it finish — and a
    cancelled task is deliberately ignored by the done-callbacks, so the
    restart is issued here explicitly, reusing _auto_restart_zero_dte() for its
    cap and alerting.

    Belt and braces: the request timeouts in strategy/utils.py::ibkr_request
    should stop the known hang at source. This catches the ones we have not
    found yet.
    """
    stall_after = getattr(settings, "zero_dte_watchdog_stall_seconds", 300)
    check_every = max(30, stall_after // 5)

    while not _shutting_down:
        await asyncio.sleep(check_every)
        if _shutting_down:
            return
        now = asyncio.get_event_loop().time()

        for name, eng, task_ref in (
            ("0dte_put", zero_dte_engine, _zero_dte_tasks.get("0dte_put")),
            ("0dte_cc", zero_dte_cc_engine, _zero_dte_tasks.get("0dte_cc")),
        ):
            last = getattr(eng, "_last_loop_at", None)
            if last is None or task_ref is None or task_ref.done():
                continue  # not started, or already handled by the done-callback
            stalled_for = now - last
            if stalled_for < stall_after:
                continue

            logger.critical(
                "%s: no loop progress for %.0fs (limit %ds) — cancelling the "
                "hung task and restarting it.", name, stalled_for, stall_after,
            )
            asyncio.ensure_future(notify(
                f"\U0001f534 {name}: HUNG — no progress for {stalled_for:.0f}s. "
                f"Cancelling and restarting.",
                AlertLevel.CRITICAL,
            ))
            task_ref.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(task_ref), timeout=10)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
            except Exception:
                logger.exception("%s: error while cancelling hung task", name)
            _auto_restart_zero_dte(name)


async def _shutdown() -> None:
    """Signal the engine to stop gracefully."""
    global _shutting_down
    _shutting_down = True
    logger.info("Shutdown signal received.")
    await engine.stop()
    if settings.zero_dte_enabled:
        await zero_dte_engine.stop()
        await zero_dte_cc_engine.stop()


async def _cleanup() -> None:
    """Disconnect from all services."""
    logger.info("Cleaning up connections ...")
    try:
        ibkr.disconnect()
    except Exception as exc:
        logger.error("IBKR disconnect error: %s", exc)

    try:
        await db.disconnect()
    except Exception as exc:
        logger.error("PostgreSQL disconnect error: %s", exc)

    try:
        await notifier.close()
    except Exception as exc:
        logger.error("Notifier cleanup error: %s", exc)

    try:
        from strategy.monitor import _executor
        _executor.shutdown(wait=False)
        logger.info("ThreadPoolExecutor shut down.")
    except Exception as exc:
        logger.error("Executor shutdown error: %s", exc)


# ── Entry Point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
