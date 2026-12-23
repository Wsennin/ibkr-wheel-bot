"""
0DTE (Zero Days to Expiration) Strategy Engine.

Sells cash-secured puts on highly liquid ETFs (SPY, QQQ, IWM) with
same-day expiration. Fully compartmentalized from the standard wheel
engine to avoid interference.

State Machine per ticker per day:
    WAITING → ENTRY → MONITORING → DONE_FOR_DAY
    WAITING → RESTRICTED_FOR_DAY (gap too large)
    WAITING → SKIPPED (insufficient cash, no chain, etc.)

MONITORING exit paths:
    → DONE_FOR_DAY (profit target, stop-loss, or assignment zone)
    → EXITING → DONE_FOR_DAY (hard exit at 15:45)

Key Rules:
    - Wait 5 minutes after open for price discovery (no trades before 9:35 AM ET)
    - Gap filter: skip if overnight gap > MAX_GAP_PERCENT (disabled by default)
    - Dynamic cash: uses all settled cash minus buffer + already-committed 0DTE strikes
    - No fixed per-ticker reserve — cash is consumed in ticker-list order
    - Round-robin allocation: sells 1 contract per ticker per round, up to 75% of (settled − buffer)
    - Target delta: -0.10 (far OTM)
    - Profit target: 75% of entry premium → Buy to Close
    - Stop-loss: 75% loss (premium > 175% entry) → Buy to Close at -75%
    - Assignment zone: loss ≥ 100% (premium ≥ 2× entry) → let expire/assign, no BTC
    - Hard exit: 15:45 ET — forced BTC with escalating price
    - One trade per ticker per day — no re-entry
    - Strict SettledCash check before every entry
"""

import asyncio
import json
import logging
import math
from datetime import datetime, date, time, timedelta
from enum import Enum

import pandas as pd
import yfinance as yf
from ib_insync import LimitOrder, MarketOrder, Contract

from config import settings
from ibkr.client import ibkr
from db.connection import db
from notifier import notify, AlertLevel
from strategy.market_hours import is_market_open, EASTERN
from strategy.zero_dte_scanner import find_zero_dte_put, get_option_current_price
from strategy.scanner import OptionCandidate
from strategy.utils import wait_for_fill, sandbox_sell_price, sandbox_buy_price, upsert_heartbeat

logger = logging.getLogger("zero_dte")
trade_logger = logging.getLogger("trade")

# Event to signal that 0DTE PUT reconciliation is complete.
# The 0DTE CC engine waits on this before reconciling its own share inventory,
# ensuring yesterday's assigned shares (added by PUT Step 3) are visible.
_put_reconcile_complete = asyncio.Event()


class TickerState(Enum):
    """Daily state for each 0DTE ticker."""
    WAITING = "WAITING"
    ENTRY = "ENTRY"
    MONITORING = "MONITORING"
    EXITING = "EXITING"
    DONE_FOR_DAY = "DONE_FOR_DAY"
    RESTRICTED_FOR_DAY = "RESTRICTED_FOR_DAY"
    SKIPPED = "SKIPPED"


class ZeroDTEPosition:
    """Tracks open 0DTE positions intraday for a ticker (can be multi-contract)."""

    def __init__(
        self,
        ticker: str,
        contract: Contract,
        strike: float,
        entry_premium: float,
        delta: float,
        quantity: int = 1,
    ):
        self.ticker = ticker
        self.contract = contract
        self.strike = strike
        self.entry_premium = entry_premium
        self.delta = delta
        self.opened_at = datetime.now(EASTERN)
        self.commission = 0.0
        self.quantity = quantity


class ZeroDTEEngine:
    """
    Independent 0DTE strategy engine.

    Runs as a parallel asyncio task alongside the wheel engine.
    Uses a 60-second loop interval for tighter intraday monitoring.
    """

    # Tickers owned by the 0DTE strategy — assignments on these
    # tickers belong to this engine, not the wheel.
    ETF_TICKERS: frozenset[str] = frozenset({"SPY", "QQQ", "IWM"})

    @staticmethod
    def _compute_assignment_pnl(
        strike: float, close: float, entry_premium: float,
        quantity: int = 1, commission: float = 0.0,
    ) -> tuple[float, float]:
        """
        Compute the true P&L for an assigned 0DTE put.

        intrinsic = max(0, strike - close) × 100 × quantity
        corrected_pnl = (entry_premium × 100 × qty) − intrinsic − commission

        Returns (corrected_pnl, intrinsic).
        Commission is STO-only — no BTC leg on assignment.

        This is the single source of truth for assignment P&L — used by
        both the daily sweep and the backward audit.
        """
        intrinsic = max(0.0, strike - close) * 100.0 * quantity
        pnl = round((entry_premium * 100.0 * quantity) - intrinsic - commission, 2)
        return pnl, intrinsic

    def __init__(self) -> None:
        self._running = False
        self._daily_state: dict[str, TickerState] = {}
        self._positions: dict[str, list[ZeroDTEPosition]] = {}
        self._gap_cache: dict[str, float | None] = {}  # Cache gap results per day
        self._last_reset_date: date | None = None
        self._exit_tasks: dict[str, asyncio.Task] = {}  # Concurrent hard-exit tasks
        self._assignment_zone_notified: set[str] = set()  # Tickers where ASSIGNMENT ZONE was already warned
        self._last_heartbeat: dict[str, float] = {}  # ticker → last heartbeat timestamp
        self._trend_cache: dict | None = None  # Cache trend gate result for the day (resets daily)
        self._last_closed_log: float = 0.0  # Throttle market-closed log (once per hour)

    async def run(self) -> None:
        """Start the 0DTE engine loop. Runs until stopped."""
        self._running = True
        # Reset on every (re)start so a restarted engine is not
        # instantly judged stalled by its predecessor's last stamp.
        self._last_loop_at = asyncio.get_event_loop().time()
        logger.info("=" * 60)
        logger.info("0DTE ENGINE STARTED")
        logger.info("  Tickers:       %s", settings.zero_dte_ticker_list)
        logger.info("  Target delta:  %.2f", settings.zero_dte_delta)
        logger.info("  Max gap:       %.2f%% (%s)", settings.zero_dte_max_gap_pct,
                    "ENABLED" if settings.zero_dte_gap_check_enabled else "DISABLED")
        logger.info("  Cash buffer:   %.0f%% / min $%d", settings.zero_dte_cash_buffer_pct * 100,
                    settings.zero_dte_cash_buffer_min)
        logger.info("  Cash model:    round-robin allocation, %.0f%% of (settled − buffer)",
                    settings.zero_dte_available_pct * 100)
        logger.info("  Hard exit:     %s ET", settings.zero_dte_hard_exit_time)
        logger.info("  Loop interval: %d seconds", settings.zero_dte_loop_interval_seconds)
        logger.info("=" * 60)

        while self._running:
            await upsert_heartbeat("zero_dte_put")
            # In-process liveness stamp for the watchdog in main.py. The DB
            # heartbeat above is for monitoring; this one has to survive a
            # dead DB connection, since a task wedged mid-cycle is exactly when
            # the DB write may also be what is stuck.
            self._last_loop_at = asyncio.get_event_loop().time()

            if not is_market_open():
                # Log once per hour when market is closed (monitoring visibility)
                now_ts = asyncio.get_event_loop().time()
                if now_ts - self._last_closed_log >= 3600:
                    self._last_closed_log = now_ts
                    logger.info("[0DTE] Market CLOSED (weekend/holiday). Sleeping 60 s ...")
                await asyncio.sleep(60)
                continue

            now = datetime.now(EASTERN)

            # Reset daily state at the start of each new trading day
            if self._last_reset_date != now.date():
                self._reset_daily_state()
                self._last_reset_date = now.date()
                # Reconcile: re-import any open 0DTE positions from IBKR portfolio
                # (handles bot restart mid-day with live positions)
                try:
                    await self._reconcile_from_ibkr()
                except Exception as exc:
                    logger.critical("[0DTE] Reconciliation CRASHED: %s — engine will run without restored state.", exc, exc_info=True)
                    await notify(
                        f"\U0001f534 [0DTE] Reconciliation CRASHED: {exc}",
                        AlertLevel.CRITICAL,
                    )
                finally:
                    _put_reconcile_complete.set()
                # Sweep: close any OPEN rows from expired trade_dates.
                # This is the primary assignment-detection path — no OPEN
                # row from a past day survives into a new trading day.
                try:
                    await self._sweep_expired_rows()
                except Exception as exc:
                    logger.critical("[0DTE] Sweep CRASHED: %s", exc, exc_info=True)

            try:
                await self._run_cycle(now)
            except Exception as exc:
                logger.error("[0DTE] Cycle error: %s", exc, exc_info=True)

            if self._running:
                await asyncio.sleep(settings.zero_dte_loop_interval_seconds)

    async def stop(self) -> None:
        """Signal the engine to stop."""
        self._running = False
        logger.info("[0DTE] Engine stop requested.")

    def _reset_daily_state(self) -> None:
        """Reset all ticker states for a new trading day."""
        self._daily_state = {
            ticker: TickerState.WAITING
            for ticker in settings.zero_dte_ticker_list
        }
        self._positions = {}
        self._gap_cache = {}
        self._exit_tasks = {}
        self._assignment_zone_notified = set()
        self._trend_cache = None  # Reset trend gate cache for new day
        logger.info("[0DTE] Daily state reset for %s.", date.today())

    async def _reconcile_from_ibkr(self) -> None:
        """
        Reconcile 0DTE state from the database after a restart.

        1. Marks tickers with terminal states (PROFIT_TAKEN, EOD_CLOSED,
           SKIPPED, RESTRICTED, FAILED) as done — prevents re-entry.
        2. Re-imports OPEN positions from IBKR portfolio so the engine
           can continue managing them (profit target + hard exit).
        """
        from ib_insync import Option as _Option

        today = date.today()

        # Step 1: Restore terminal states — prevents "one trade per day" violation
        # Only mark as DONE_FOR_DAY if the ticker has terminal rows AND NO open rows.
        terminal_rows = await db.run_query(
            "SELECT ticker, status FROM zero_dte_log WHERE trade_date = $1 AND status IN ('PROFIT_TAKEN', 'EOD_CLOSED', 'STOP_LOSS', 'ASSIGNED', 'SKIPPED', 'RESTRICTED', 'FAILED', 'FROZEN')",
            today,
        )
        open_rows = await db.run_query(
            "SELECT DISTINCT ticker FROM zero_dte_log WHERE trade_date = $1 AND status = 'OPEN'",
            today,
        )
        open_tickers = {row["ticker"] for row in open_rows} if open_rows else set()
        if terminal_rows:
            for row in terminal_rows:
                ticker = row["ticker"]
                db_status = row["status"]
                if ticker in self._daily_state:
                    if ticker in open_tickers:
                        continue  # Has open positions — don't pre-mark as done
                    if db_status == "RESTRICTED":
                        self._daily_state[ticker] = TickerState.RESTRICTED_FOR_DAY
                    elif db_status == "SKIPPED" or db_status == "FAILED":
                        self._daily_state[ticker] = TickerState.SKIPPED
                    else:
                        self._daily_state[ticker] = TickerState.DONE_FOR_DAY
                    logger.info(
                        "[0DTE] %s already %s today — marked %s (no re-entry).",
                        ticker, db_status, self._daily_state[ticker].value,
                    )

        # Step 2: Recover OPEN positions still live in IBKR (one row per strike)
        rows = await db.run_query(
            "SELECT ticker, strike_price, entry_premium, delta_at_entry, quantity FROM zero_dte_log WHERE trade_date = $1 AND status = 'OPEN'",
            today,
        )
        if not rows:
            return

        portfolio_items = ibkr.ib.portfolio()
        ibkr_positions: set[tuple[str, float, str]] = set()
        for item in portfolio_items:
            c = item.contract
            if c.secType != "OPT" or item.position >= 0:
                continue
            ibkr_positions.add((c.symbol, c.strike, c.right))

        for row in rows:
            ticker = row["ticker"]
            strike = float(row["strike_price"])
            entry_premium = float(row["entry_premium"])
            delta = float(row["delta_at_entry"]) if row["delta_at_entry"] else 0.0
            qty = int(row["quantity"]) if row["quantity"] else 1

            if (ticker, strike, "P") not in ibkr_positions:
                logger.warning(
                    "[0DTE] %s OPEN in zero_dte_log but NOT in IBKR portfolio — marking EOD_CLOSED.",
                    ticker,
                )
                dummy = ZeroDTEPosition(ticker, None, strike, entry_premium, delta, quantity=qty)
                await self._log_eod_closed(ticker, dummy, entry_premium)
                continue

            today_str = today.strftime("%Y%m%d")
            contract = _Option(ticker, today_str, strike, "P", "SMART")
            try:
                qualified = await ibkr.ib.qualifyContractsAsync(contract)
                if qualified and qualified[0].conId > 0:
                    contract = qualified[0]
                else:
                    logger.warning("[0DTE] Failed to qualify contract for reconciled %s $%.2f.", ticker, strike)
                    continue
            except Exception:
                logger.warning("[0DTE] Qualification failed for reconciled %s $%.2f.", ticker, strike)
                continue

            pos = ZeroDTEPosition(
                ticker=ticker,
                contract=contract,
                strike=strike,
                entry_premium=entry_premium,
                delta=delta,
                quantity=qty,
            )
            if ticker not in self._positions:
                self._positions[ticker] = []
            self._positions[ticker].append(pos)
            self._daily_state[ticker] = TickerState.MONITORING
            logger.info(
                "[0DTE] RECONCILED from IBKR: %s 0DTE Put $%.2f (entry=$%.2f, delta=%.4f) — monitoring resumed.",
                ticker, strike, entry_premium, delta,
            )
            await notify(
                f"[0DTE] \U0001f504 RECONCILED: {ticker} ${strike:.0f}P 0DTE — monitoring resumed after restart",
                AlertLevel.WARNING,
            )

        # Step 3: Detect shares from yesterday's ASSIGNED 0DTE positions.
        # The 0DTE engine logs ASSIGNED when puts enter the assignment zone,
        # but underlyings must only be updated AFTER the shares actually
        # appear in the IBKR portfolio (next trading day).
        yesterday = today - timedelta(days=1)
        assigned_rows = await db.run_query(
            "SELECT DISTINCT ticker FROM zero_dte_log WHERE trade_date = $1 AND status = 'ASSIGNED'",
            yesterday,
        )
        if assigned_rows:
            stock_positions = {
                pos.contract.symbol: pos.position
                for pos in ibkr.ib.positions()
                if pos.contract.secType == "STK"
            }
            for row in assigned_rows:
                ticker = row["ticker"]
                shares = stock_positions.get(ticker, 0)
                if shares >= 100:
                    # Get strike/qty pairs from the ASSIGNED log rows
                    strike_rows = await db.run_query(
                        "SELECT strike_price, quantity FROM zero_dte_log "
                        "WHERE trade_date = $1 AND ticker = $2 AND status = 'ASSIGNED'",
                        yesterday, ticker,
                    )
                    if strike_rows:
                        pairs = [
                            (float(r["strike_price"]), int(r["quantity"]) if r["quantity"] else 1)
                            for r in strike_rows
                        ]
                        await self._upsert_underlyings(ticker, pairs)
                        logger.info(
                            "[0DTE] %s: %d shares detected in IBKR from yesterday's 0DTE assignment — underlyings updated.",
                            ticker, shares,
                        )
                        # Re-price ASSIGNED rows with true intrinsic loss
                        await self._reprice_assignment_pnl(ticker, yesterday, pairs)
                else:
                    logger.warning(
                        "[0DTE] %s: ASSIGNED yesterday but only %d shares in IBKR — waiting for settlement.",
                        ticker, shares,
                    )


    def _get_committed_cash(self) -> float:
        """
        Return total cash already locked by active 0DTE positions today.
        Used to calculate available cash for the next ticker in line.
        """
        total = 0.0
        for pos_list in self._positions.values():
            for pos in pos_list:
                total += pos.strike * 100 * pos.quantity
        return total

    def _get_aggregate(self, ticker: str) -> tuple[list, int, float, float]:
        """
        Return (position_list, total_quantity, weighted_avg_entry, total_commission)
        for a ticker, or ([], 0, 0.0, 0.0) if no positions.
        """
        pos_list = self._positions.get(ticker, [])
        if not pos_list:
            return [], 0, 0.0, 0.0
        total_qty = sum(p.quantity for p in pos_list)
        weighted_entry = sum(p.entry_premium * p.quantity for p in pos_list) / total_qty if total_qty > 0 else 0.0
        total_comm = sum(p.commission for p in pos_list)
        return pos_list, total_qty, weighted_entry, total_comm

    async def _run_cycle(self, now: datetime) -> None:
        """Execute one cycle of the 0DTE strategy."""
        now_time = now.time()

        # ── VIX Gate (self-improving) ──
        # Skip all 0DTE entry if VIX is above threshold. Fetched once per cycle.
        try:
            from self_improving.risk_gate import check_vix_gate
            vix_ok, vix_reason = check_vix_gate()
            if not vix_ok:
                if not getattr(self, '_vix_blocked_logged', False):
                    self._vix_blocked_logged = True
                    logger.warning("[0DTE] VIX GATE: %s — skipping all entries this cycle.", vix_reason)
                    await notify(f"[0DTE] VIX GATE: {vix_reason} — no new entries", AlertLevel.WARNING)
                # Still allow monitoring/hard-exit of existing positions
        except ImportError:
            pass  # self_improving module not available — skip gate

        # ── Trend Filter Gate (self-improving) ──
        # Skip all 0DTE PUT entries when SPY is below its SMA (bearish regime).
        # Short puts in downtrends = guaranteed assignment. Checked once per day.
        # Only blocks new entries; existing positions still monitored/hard-exited.
        try:
            if settings.zero_dte_trend_filter_enabled:
                trend = await self._check_trend_gate()
                if not trend["bullish"]:
                    if not getattr(self, '_trend_blocked_logged', False):
                        self._trend_blocked_logged = True
                        logger.warning(
                            "[0DTE] TREND GATE: SPY $%.2f < %d-SMA $%.2f — bearish regime. "
                            "Blocking all PUT entries today.",
                            trend["price"], settings.zero_dte_trend_filter_sma_period, trend["sma"],
                        )
                        await notify(
                            f"[0DTE] TREND GATE: SPY ${trend['price']:.2f} < "
                            f"{settings.zero_dte_trend_filter_sma_period}-SMA ${trend['sma']:.2f} "
                            f"— no PUT entries today (bearish regime)",
                            AlertLevel.WARNING,
                        )
                    # Mark all WAITING tickers as RESTRICTED so they skip entry
                    for ticker in settings.zero_dte_ticker_list:
                        if self._daily_state.get(ticker) == TickerState.WAITING:
                            self._daily_state[ticker] = TickerState.RESTRICTED_FOR_DAY
                            logger.info(
                                "[0DTE] %s RESTRICTED — trend gate (SPY bearish).", ticker
                            )
        except Exception as e:
            logger.warning("[0DTE] TREND GATE: check failed (%s) — allowing entries.", e)

        # Calculate entry time safely (handles delay > 29 minutes)
        entry_minutes = 30 + settings.zero_dte_entry_delay_minutes
        entry_time = time(9 + entry_minutes // 60, entry_minutes % 60)
        hard_exit_parts = settings.zero_dte_hard_exit_time.split(":")
        hard_exit_time = time(int(hard_exit_parts[0]), int(hard_exit_parts[1]))
        # Late-start cutoff: don't enter if we connected too late
        cutoff_parts = settings.zero_dte_latest_entry_time.split(":")
        latest_entry_time = time(int(cutoff_parts[0]), int(cutoff_parts[1]))

        # Phase 1: Gap check + entry gate (per-ticker, transitions WAITING → ENTRY)
        for ticker in settings.zero_dte_ticker_list:
            self._mark_progress()
            state = self._daily_state.get(ticker, TickerState.WAITING)
            if state != TickerState.WAITING:
                continue

            # Overnight gap check (disabled by default)
            if settings.zero_dte_gap_check_enabled:
                if ticker not in self._gap_cache:
                    self._gap_cache[ticker] = await self._check_gap(ticker)
                gap_pct = self._gap_cache[ticker]
                if gap_pct is not None and abs(gap_pct) > settings.zero_dte_max_gap_pct:
                    self._daily_state[ticker] = TickerState.RESTRICTED_FOR_DAY
                    await self._log_restricted(ticker, gap_pct)
                    logger.warning(
                        "[0DTE] %s RESTRICTED — gap %.2f%% exceeds %.2f%% threshold.",
                        ticker, gap_pct, settings.zero_dte_max_gap_pct,
                    )
                    await notify(
                        f"[0DTE] {ticker} SKIPPED — overnight gap {gap_pct:.2f}% "
                        f"exceeds {settings.zero_dte_max_gap_pct:.2f}% limit",
                        AlertLevel.INFO,
                    )
                    continue

            # Late-start cutoff: if past the latest allowed entry time, skip
            if now_time > latest_entry_time:
                self._daily_state[ticker] = TickerState.SKIPPED
                logger.warning(
                    "[0DTE] %s SKIPPED — connected too late (%s > %s cutoff).",
                    ticker, now_time.strftime("%H:%M"), settings.zero_dte_latest_entry_time,
                )
                await self._log_skipped(
                    ticker, f"late_start: current={now_time.strftime('%H:%M')}, "
                            f"cutoff={settings.zero_dte_latest_entry_time}"
                )
                await notify(
                    f"[0DTE] {ticker} SKIPPED — bot started after "
                    f"{settings.zero_dte_latest_entry_time} ET cutoff",
                    AlertLevel.WARNING,
                )
                continue

            # Still too early — wait for the 5-min price discovery window
            if now_time < entry_time:
                continue

            # Time is >= entry_time and <= cutoff → transition to ENTRY
            self._daily_state[ticker] = TickerState.ENTRY

        # Phase 2: Round-robin allocation across all ENTRY-ready tickers (once per day)
        entry_ready = [t for t in settings.zero_dte_ticker_list
                       if self._daily_state.get(t) == TickerState.ENTRY]
        if entry_ready:
            await self._allocate_round_robin(entry_ready)

        # Phase 3: Monitoring open positions (per-ticker)
        for ticker in settings.zero_dte_ticker_list:
            self._mark_progress()
            state = self._daily_state.get(ticker, TickerState.WAITING)

            # Skip terminal and in-flight states
            if state in (TickerState.DONE_FOR_DAY, TickerState.RESTRICTED_FOR_DAY,
                         TickerState.SKIPPED, TickerState.EXITING,
                         TickerState.WAITING, TickerState.ENTRY):
                continue

            # Heartbeat: periodic status log during silent monitoring.
            # Log once per 5 minutes per ticker.
            now_ts = now.timestamp()
            last_beat = self._last_heartbeat.get(ticker, 0)
            if now_ts - last_beat >= 300:
                self._last_heartbeat[ticker] = now_ts
                logger.info("[0DTE] %s heartbeat — monitoring %d position(s), state=%s.",
                            ticker, len(self._positions.get(ticker, [])), str(state))

            # Profit target check (before hard exit — catch profit at the wire)
            closed = await self._check_profit_target(ticker)
            if closed:
                self._daily_state[ticker] = TickerState.DONE_FOR_DAY
                continue

            # Stop-loss / assignment zone check (before hard exit)
            # Guarded by zero_dte_stop_loss_enabled — when disabled, positions
            # ride to profit target or hard exit, eliminating manufactured losers
            # from stop-loss triggers that fire before theta decay has had time.
            done = False
            if settings.zero_dte_stop_loss_enabled:
                done = await self._check_stop_loss(ticker)
            if done:
                self._daily_state[ticker] = TickerState.DONE_FOR_DAY
                continue

            # Hard exit check — spawn concurrent task so tickers don't block each other
            if now_time >= hard_exit_time:
                if ticker not in self._exit_tasks:
                    task = asyncio.create_task(
                        self._hard_exit_task(ticker),
                        name=f"hard_exit_{ticker}",
                    )
                    self._exit_tasks[ticker] = task
                self._daily_state[ticker] = TickerState.EXITING
                continue

        # Reap completed hard-exit tasks: transition EXITING → DONE_FOR_DAY or back to MONITORING
        done_tasks = [t for t, task in self._exit_tasks.items() if task.done()]
        for t in done_tasks:
            task = self._exit_tasks.pop(t)
            if task.exception():
                logger.error("[0DTE] Hard exit task for %s raised: %s", t, task.exception())
            if t in self._positions:
                # Hard exit failed — position still tracked in memory, retry next cycle
                self._daily_state[t] = TickerState.MONITORING
                logger.warning("[0DTE] %s hard exit FAILED, position remains — retrying next cycle.", t)
            else:
                # Verify IBKR is actually clean before declaring done
                if not await self._verify_no_ibkr_positions(t):
                    logger.critical("[0DTE] %s hard exit: IBKR still shows positions! Keeping MONITORING.", t)
                    self._daily_state[t] = TickerState.MONITORING
                else:
                    self._daily_state[t] = TickerState.DONE_FOR_DAY
                    logger.info("[0DTE] %s hard exit complete → DONE_FOR_DAY.", t)

    # ─── Trend Filter Gate ────────────────────────────────────────────────────

    async def _check_trend_gate(self) -> dict:
        """
        Check if SPY is in a bullish regime (price >= SMA).

        Uses yfinance to fetch SPY's historical closes and computes SMA.
        Result is cached for the entire day — trend doesn't change intraday.

        Returns:
            {"bullish": bool, "price": float, "sma": float}
            {"bullish": True, "price": 0, "sma": 0} on data failure (fail-open)
        """
        # Return cached result if already checked today
        if self._trend_cache is not None:
            return self._trend_cache

        period = settings.zero_dte_trend_filter_sma_period
        try:
            data = await asyncio.to_thread(
                lambda: yf.download("SPY", period="3mo", interval="1d", progress=False)
            )
            if data is None or len(data) < period:
                logger.warning(
                    "[0DTE] Trend gate: yfinance returned %d days for SPY (need %d). Allowing entries.",
                    len(data) if data is not None else 0, period,
                )
                return {"bullish": True, "price": 0, "sma": 0}

            # Flatten MultiIndex columns BEFORE indexing, the same way
            # _check_gap_yfinance() does. yfinance >= 1.x returns columns as
            # (Price, Ticker) tuples even for a single ticker, so data["Close"]
            # is a one-column DataFrame rather than a Series — and float() on a
            # DataFrame row raises TypeError. The previous branch tested
            # hasattr(closes, "iloc"), which is true for a DataFrame too, so it
            # never flattened anything and the gate failed open on every run.
            if hasattr(data.columns, "droplevel"):
                try:
                    data.columns = data.columns.droplevel(1)
                except (IndexError, ValueError):
                    pass

            closes = data["Close"]
            closes_vals = closes.iloc[-period:].astype(float)
            current_price = float(closes.iloc[-1])

            sma = float(closes_vals.mean())
            bullish = current_price >= sma

            self._trend_cache = {
                "bullish": bullish,
                "price": current_price,
                "sma": sma,
            }

            logger.info(
                "[0DTE] Trend gate: SPY $%.2f vs %d-SMA $%.2f → %s.",
                current_price, period, sma,
                "BULLISH (allowing PUT entries)" if bullish else "BEARISH (blocking PUT entries)",
            )
            return self._trend_cache

        except Exception as e:
            # Fail open, but do NOT cache the failure. The cache exists because
            # a real trend verdict cannot change intraday; an error is not a
            # verdict. Caching it meant one transient yfinance blip disabled
            # this risk filter for the entire session with a single WARNING
            # line — leaving it uncached retries on the next cycle instead.
            logger.error(
                "[0DTE] Trend gate: yfinance failed for SPY (%s) — allowing entries "
                "this cycle and retrying next. The filter is NOT active right now.",
                e, exc_info=True,
            )
            return {"bullish": True, "price": 0, "sma": 0}

    # ─── Gap Filter ───────────────────────────────────────────────────────────

    async def _check_gap(self, ticker: str) -> float | None:
        """
        Calculate overnight gap percentage.
        Uses yfinance as primary source, falls back to IBKR.

        Returns gap_percent or None if data unavailable.
        """
        gap = await self._check_gap_yfinance(ticker)
        if gap is not None:
            return gap

        # Fallback: IBKR historical data
        gap = await self._check_gap_ibkr(ticker)
        return gap

    async def _check_gap_yfinance(self, ticker: str) -> float | None:
        """Get gap using yfinance."""
        try:
            data = await asyncio.to_thread(
                lambda: yf.download(ticker, period="2d", interval="1d", progress=False)
            )
            if data is None or len(data) < 2:
                return None

            # yfinance may return MultiIndex columns (Close, ticker) — flatten
            if hasattr(data.columns, "droplevel"):
                try:
                    data.columns = data.columns.droplevel(1)
                except (IndexError, ValueError):
                    pass

            prev_close = float(data["Close"].iloc[-2])
            today_open = float(data["Open"].iloc[-1])

            # Guard against NaN or zero values
            if math.isnan(prev_close) or math.isnan(today_open) or prev_close == 0:
                logger.warning("[0DTE] yfinance returned invalid data for %s (close=%s, open=%s)",
                               ticker, prev_close, today_open)
                return None

            gap_pct = ((today_open - prev_close) / prev_close) * 100
            logger.info("[0DTE] %s gap (yfinance): %.3f%% (prev_close=$%.2f, open=$%.2f)",
                        ticker, gap_pct, prev_close, today_open)
            return gap_pct
        except Exception as exc:
            logger.warning("[0DTE] yfinance gap check failed for %s: %s", ticker, exc)
            return None

    async def _check_gap_ibkr(self, ticker: str) -> float | None:
        """Get gap using IBKR historical data as fallback."""
        try:
            from ib_insync import Stock
            stock = Stock(ticker, "SMART", "USD")
            await ibkr.ib.qualifyContractsAsync(stock)

            bars = await ibkr.ib.reqHistoricalDataAsync(
                stock,
                endDateTime="",
                durationStr="2 D",
                barSizeSetting="1 day",
                whatToShow="TRADES",
                useRTH=True,
            )
            if not bars or len(bars) < 2:
                return None

            prev_close = bars[-2].close
            today_open = bars[-1].open

            if prev_close == 0:
                return None

            gap_pct = ((today_open - prev_close) / prev_close) * 100
            logger.info("[0DTE] %s gap (IBKR): %.3f%% (prev_close=$%.2f, open=$%.2f)",
                        ticker, gap_pct, prev_close, today_open)
            return gap_pct
        except Exception as exc:
            logger.warning("[0DTE] IBKR gap check failed for %s: %s", ticker, exc)
            return None

    # ─── Entry Logic ──────────────────────────────────────────────────────────

    async def _allocate_round_robin(self, tickers: list[str]) -> None:
        """
        Round-robin contract allocation across all ENTRY-ready tickers.
        Sells 1 contract per ticker per round, looping until pool exhausted
        or all tickers are tapped out (no more candidate, no more cash).

        Uses zero_dte_available_pct of (settled - buffer) as the max pool.
        """
        settled_cash = await ibkr.get_settled_cash()
        buffer = max(
            settled_cash * settings.zero_dte_cash_buffer_pct,
            settings.zero_dte_cash_buffer_min,
        )
        pool = (settled_cash - buffer) * settings.zero_dte_available_pct

        logger.info(
            "[0DTE] Round-robin allocation START: settled=$%.0f, buffer=$%.0f, "
            "available_pct=%.0f%%, pool=$%.0f",
            settled_cash, buffer, settings.zero_dte_available_pct * 100, pool,
        )

        # Count contracts assigned per ticker this round
        contracts: dict[str, int] = {t: 0 for t in tickers}
        any_traded = True
        min_cash_floor = 5000  # Don't bother placing orders below this

        while any_traded:
            any_traded = False
            for ticker in tickers:
                state = self._daily_state.get(ticker)
                if state not in (TickerState.ENTRY, TickerState.MONITORING):
                    continue

                already_committed = self._get_committed_cash()
                available = pool - already_committed

                if available < min_cash_floor:
                    logger.info("[0DTE] Round-robin: pool exhausted (available=$%.0f). Stopping.", available)
                    any_traded = False
                    break

                # Get current candidate (chain may have moved)
                candidate = await find_zero_dte_put(ticker)
                if candidate is None:
                    logger.info("[0DTE] Round-robin: no candidate for %s — marking done.", ticker)
                    if state == TickerState.ENTRY:
                        self._daily_state[ticker] = TickerState.SKIPPED
                        await self._log_skipped(ticker, "no_candidate_at_allocation")
                    else:
                        self._daily_state[ticker] = TickerState.MONITORING  # already has contracts
                    continue

                cash_needed = candidate.strike * 100
                if cash_needed > available:
                    logger.info(
                        "[0DTE] Round-robin: %s needs $%.0f, have $%.0f — done for this ticker.",
                        ticker, cash_needed, available,
                    )
                    if contracts[ticker] == 0:
                        # First contract couldn't fit — skip entirely
                        self._daily_state[ticker] = TickerState.SKIPPED
                        await self._log_skipped(
                            ticker,
                            f"insufficient_cash_round_robin: need=${cash_needed:.0f}, available=${available:.0f}"
                        )
                        await notify(
                            f"[0DTE] {ticker} SKIPPED — insufficient cash "
                            f"(need ${cash_needed:,.0f}, available ${available:,.0f})",
                            AlertLevel.WARNING,
                        )
                    else:
                        # Already has contracts, just stop adding more
                        self._daily_state[ticker] = TickerState.MONITORING
                    continue

                # Place one contract
                round_num = contracts[ticker] + 1

                # ── Contract Cap Gate (self-improving) ──
                try:
                    from self_improving.risk_gate import check_contract_cap
                    current_ct = sum(p.quantity for p in self._positions.get(ticker, []))
                    cap_ok, cap_reason = check_contract_cap(ticker, current_ct)
                    if not cap_ok:
                        logger.info("[0DTE] CONTRACT CAP: %s", cap_reason)
                        if contracts[ticker] == 0:
                            self._daily_state[ticker] = TickerState.SKIPPED
                            await self._log_skipped(ticker, f"contract_cap: {cap_reason}")
                        else:
                            self._daily_state[ticker] = TickerState.MONITORING
                        continue
                except ImportError:
                    pass

                # ── Spread Gate (self-improving) ──
                try:
                    from self_improving.risk_gate import check_spread
                    spread_ok, spread_reason = check_spread(candidate)
                    if not spread_ok:
                        logger.info("[0DTE] SPREAD GATE: %s — skipping candidate.", spread_reason)
                        if contracts[ticker] == 0:
                            # Refresh candidate once — spread may improve
                            candidate = await find_zero_dte_put(ticker)
                            if candidate is None:
                                self._daily_state[ticker] = TickerState.SKIPPED
                                await self._log_skipped(ticker, f"spread_rejected: {spread_reason}")
                                continue
                            spread_ok2, spread_reason2 = check_spread(candidate)
                            if not spread_ok2:
                                self._daily_state[ticker] = TickerState.SKIPPED
                                await self._log_skipped(ticker, f"spread_rejected: {spread_reason2}")
                                continue
                        else:
                            self._daily_state[ticker] = TickerState.MONITORING
                            continue
                except ImportError:
                    pass

                logger.info(
                    "[0DTE] Round-robin: %s contract #%d (strike=$%.0f, available=$%.0f)",
                    ticker, round_num, candidate.strike, available,
                )
                success = await self._execute_entry(ticker, candidate, round_num)
                if success:
                    contracts[ticker] = round_num
                    any_traded = True
                else:
                    logger.warning("[0DTE] Round-robin: %s entry failed on contract #%d.", ticker, round_num)
                    if contracts[ticker] == 0:
                        self._daily_state[ticker] = TickerState.SKIPPED
                    else:
                        self._daily_state[ticker] = TickerState.MONITORING

        # Finalize states
        for ticker in tickers:
            if self._daily_state.get(ticker) == TickerState.ENTRY:
                if contracts[ticker] > 0:
                    self._daily_state[ticker] = TickerState.MONITORING
                else:
                    self._daily_state[ticker] = TickerState.SKIPPED
            if contracts[ticker] > 0:
                pos_list = self._positions.get(ticker, [])
                agg_qty = sum(p.quantity for p in pos_list) if pos_list else 0
                if agg_qty > 0:
                    committed = sum(p.strike * 100 * p.quantity for p in pos_list)
                    logger.info(
                        "[0DTE] %s ALLOCATED: %d contracts, total committed=$%.0f",
                        ticker, agg_qty, committed,
                    )

        total_committed = self._get_committed_cash()
        logger.info(
            "[0DTE] Round-robin allocation DONE: contracts=%s, committed=$%.0f, pool=$%.0f",
            {t: contracts[t] for t in tickers}, total_committed, pool,
        )

    async def _execute_entry(self, ticker: str, candidate: OptionCandidate | None = None, round_num: int = 1) -> bool:
        """
        Execute 0DTE entry: place limit order with retry loop.
        If called from round-robin allocator, candidate is pre-fetched.
        Uses a price improvement loop (3 attempts, conceding $0.01 each) to avoid
        skipping the entire day over a 1-penny miss.
        Returns True if position opened successfully.
        """
        # Find candidate if not provided (standalone call path)
        if candidate is None:
            candidate = await find_zero_dte_put(ticker)
            if candidate is None:
                logger.info("[0DTE] No 0DTE candidate for %s — skipping today.", ticker)
                await self._log_skipped(ticker, "no_candidate")
                return False

        # Cash check: when called from round-robin, already validated.
        # When called standalone, do the dynamic check.
        if round_num == 1 and not self._positions.get(ticker, []):
            cash_needed = candidate.strike * 100
            settled_cash = await ibkr.get_settled_cash()
            buffer = max(
                settled_cash * settings.zero_dte_cash_buffer_pct,
                settings.zero_dte_cash_buffer_min,
            )
            already_committed = self._get_committed_cash()
            pool = (settled_cash - buffer) * settings.zero_dte_available_pct
            available = pool - already_committed

            if cash_needed > available:
                logger.warning(
                    "[0DTE] Insufficient cash for %s: need $%.2f, have $%.2f "
                    "(settled=$%.2f − buffer=$%.2f − committed=$%.2f).",
                    ticker, cash_needed, available, settled_cash, buffer, already_committed,
                )
                await self._log_skipped(
                    ticker,
                    f"insufficient_cash: need=${cash_needed:.0f}, settled=${settled_cash:.0f}, "
                    f"buffer=${buffer:.0f}, committed=${already_committed:.0f}",
                )
                await notify(
                    f"[0DTE] {ticker} SKIPPED — insufficient cash "
                    f"(need ${cash_needed:,.0f}, available ${available:,.0f})",
                    AlertLevel.WARNING,
                )
                return False

        # Price improvement loop: try up to N attempts, conceding slippage each time
        max_attempts = settings.zero_dte_entry_max_attempts
        slippage_step = settings.zero_dte_entry_slippage_step
        base_price = sandbox_sell_price(candidate.bid, candidate.mid, settings.sandbox_mode)

        for attempt in range(max_attempts):
            # Each retry concedes $0.01 more (sell for less)
            price_adjustment = attempt * slippage_step
            limit_price = round(base_price - price_adjustment, 2)

            if limit_price < settings.zero_dte_min_premium:
                logger.warning(
                    "[0DTE] Adjusted price $%.2f below min premium for %s. Giving up.",
                    limit_price, ticker,
                )
                break

            order = LimitOrder(
                action="SELL",
                totalQuantity=1,
                lmtPrice=limit_price,
                tif="DAY",
                outsideRth=False,
            )

            if attempt == 0:
                logger.info(
                    "[0DTE] Placing SELL %s 0DTE Put $%.2f strike, limit $%.2f (delta=%.4f)",
                    ticker, candidate.strike, limit_price, candidate.delta,
                )
            else:
                logger.info(
                    "[0DTE] Entry retry %d/%d for %s: limit $%.2f (-$%.2f slippage)",
                    attempt + 1, max_attempts, ticker, limit_price, price_adjustment,
                )

            trade = ibkr.ib.placeOrder(candidate.contract, order)
            await asyncio.sleep(1)

            # Check for immediate rejection (multiple terminal statuses)
            if trade.orderStatus.status in ("Inactive", "Cancelled", "ApiCancelled", "SystemCancelled"):
                reason = trade.orderStatus.whyHeld or trade.orderStatus.status or "unknown"
                logger.error("[0DTE] Order REJECTED for %s: %s", ticker, reason)
                await self._log_failed(ticker, candidate, "order_rejected")
                await notify(
                    f"[0DTE] {ticker} STO REJECTED — {reason}",
                    AlertLevel.WARNING,
                )
                return False

            # Wait for fill (60 seconds per attempt)
            filled = await self._wait_for_fill(trade, timeout=60)
            if filled:
                fill_price = trade.orderStatus.avgFillPrice
                logger.info(
                    "[0DTE] FILLED: %s 0DTE Put $%.2f at $%.2f premium (attempt %d).",
                    ticker, candidate.strike, fill_price, attempt + 1,
                )

                # Capture IBKR commission
                exec_id = trade.fills[-1].execution.execId if trade.fills else None
                st_commission = await ibkr.get_commission(exec_id) if exec_id else 0.0

                # Track the position: find matching strike in list, increment quantity; else append new
                if ticker not in self._positions:
                    self._positions[ticker] = []
                pos_list = self._positions[ticker]
                matched = None
                for p in pos_list:
                    if abs(p.strike - candidate.strike) < 0.01:
                        p.quantity += 1
                        p.commission += st_commission
                        matched = p
                        break
                if matched is None:
                    matched = ZeroDTEPosition(
                        ticker=ticker,
                        contract=candidate.contract,
                        strike=candidate.strike,
                        entry_premium=fill_price,
                        delta=candidate.delta,
                        quantity=1,
                    )
                    matched.commission = st_commission
                    pos_list.append(matched)
                pos = matched

                # Log to database for this specific strike
                # Pass accumulated quantity so DB reflects total contracts at this strike
                await self._log_open(ticker, candidate, fill_price, st_commission, matched.quantity)

                # Log per-contract trade event for reconstruction
                exec_id = trade.fills[-1].execution.execId if trade.fills else ""
                self._log_trade_event("STO", ticker, candidate.strike, 1, fill_price, exec_id)

                await notify(
                    f"[0DTE] STO {pos.quantity}x {ticker} ${candidate.strike:.0f}P 0DTE "
                    f"filled at ${fill_price:.2f} (delta={candidate.delta:.3f})",
                    AlertLevel.TRADE,
                )
                return True

            # Not filled — cancel and try with worse price
            ibkr.ib.cancelOrder(trade.order)
            await asyncio.sleep(2)

            if attempt < max_attempts - 1:
                logger.info("[0DTE] %s not filled at $%.2f, will retry with more slippage.", ticker, limit_price)

        # All attempts failed
        logger.warning("[0DTE] All %d entry attempts failed for %s. Skipping today.", max_attempts, ticker)
        await self._log_skipped(ticker, f"order_not_filled_after_{max_attempts}_attempts")
        await notify(
            f"[0DTE] {ticker} STO not filled after {max_attempts} attempts — skipped for day",
            AlertLevel.WARNING,
        )
        return False

    # ─── Monitoring Logic ─────────────────────────────────────────────────────

    async def _check_profit_target(self, ticker: str) -> bool:
        """
        Check if the open 0DTE positions have reached profit target (75%).
        Uses weighted average entry premium across all strikes.
        If triggered, BTC all positions for the ticker. Returns True if all closed.
        """
        pos_list, total_qty, avg_entry, total_comm = self._get_aggregate(ticker)
        if not pos_list:
            return False

        # Get current price from any position's contract (all same expiry)
        current_price = await get_option_current_price(pos_list[0].contract)
        if current_price is None:
            return False

        # Profit target: if current premium is <= 25% of weighted avg entry, BTC all
        profit_threshold = avg_entry * (1 - settings.zero_dte_profit_target_pct)

        if current_price <= profit_threshold:
            logger.info(
                "[0DTE] %s profit target reached: avg_entry=$%.2f, current=$%.2f (target<=$%.2f), %d contracts",
                ticker, avg_entry, current_price, profit_threshold, total_qty,
            )
            # Save position data before closing (positions will be removed from list by _buy_to_close)
            positions_to_close = [(p.strike, p.entry_premium, p.quantity, p.commission) for p in pos_list]
            all_closed = True
            for pos in list(pos_list):  # copy — _buy_to_close mutates the list
                closed = await self._buy_to_close(ticker, pos, current_price)
                if not closed:
                    all_closed = False
                    logger.error("[0DTE] %s profit-take BTC failed for strike $%.2f x%d.", ticker, pos.strike, pos.quantity)
            if all_closed:
                # Log per-position so each strike row gets its own P&L — DB first, always
                for strike, entry, qty, comm in positions_to_close:
                    await self._log_status(
                        ticker, "PROFIT_TAKEN", strike=strike,
                        entry_premium=entry, exit_premium=current_price,
                        commission=comm, quantity=qty,
                    )
                pnl = (avg_entry - current_price) * 100 * total_qty - total_comm
                await notify(
                    f"[0DTE] BTC {ticker} x{total_qty} — PROFIT TAKEN "
                    f"(avg_entry=${avg_entry:.2f}, exit=${current_price:.2f}, "
                    f"P&L=${pnl:+.2f})",
                    AlertLevel.TRADE,
                )
                # Verify IBKR portfolio to decide state transition
                # (DB already updated — this only affects in-memory state)
                if not await self._verify_no_ibkr_positions(ticker):
                    logger.critical("[0DTE] %s profit-take: IBKR still shows positions! Keeping MONITORING (DB updated).", ticker)
                    return False
                return True
            else:
                logger.error("[0DTE] %s profit-take partially failed — some positions remain.", ticker)

        return False

    async def _check_stop_loss(self, ticker: str) -> bool:
        """
        Check if the open 0DTE positions have hit stop-loss (-75%) or assignment zone (≥-100%).
        Uses weighted average entry premium across all strikes.

        Two tiers:
        - Loss ≥ 75% but < 100%: BTC ALL positions immediately to cut loss → STOP_LOSS
        - Loss ≥ 100%: too late, let expire/assign for full premium → ASSIGNED

        Returns True if all positions are done.
        """
        pos_list, total_qty, avg_entry, total_comm = self._get_aggregate(ticker)
        if not pos_list:
            return False

        # Get current price from any position's contract
        current_price = await get_option_current_price(pos_list[0].contract)
        if current_price is None:
            return False

        stop_loss_threshold = avg_entry * (1 + settings.zero_dte_stop_loss_pct)
        assign_threshold = avg_entry * 2.0

        if current_price >= stop_loss_threshold:
            if current_price >= assign_threshold:
                if ticker not in self._assignment_zone_notified:
                    self._assignment_zone_notified.add(ticker)
                    pnl = round(avg_entry * 100 * total_qty - total_comm, 2)
                    logger.warning(
                        "[0DTE] %s ASSIGNMENT ZONE: avg_entry=$%.2f, current=$%.2f (≥2× entry). "
                        "Keeping %d contracts alive — may exit zone if market reverses.",
                        ticker, avg_entry, current_price, total_qty,
                    )
                    await notify(
                        f"[0DTE] {ticker} x{total_qty} — ASSIGNMENT ZONE "
                        f"(avg_entry=${avg_entry:.2f}, current=${current_price:.2f}, "
                        f"est P&L=${pnl:+.2f} if assigned). "
                        f"Monitoring continues — will finalize at hard exit if still ITM.",
                        AlertLevel.WARNING,
                    )
                return False  # Keep alive — market may reverse

            # Exiting assignment zone — keep the notification flag set
            # to avoid re-warning on subsequent bounces in the same day

            logger.warning(
                "[0DTE] %s STOP-LOSS triggered: avg_entry=$%.2f, current=$%.2f (≥%.0f%% of entry), %d contracts",
                ticker, avg_entry, current_price, (1 + settings.zero_dte_stop_loss_pct) * 100, total_qty,
            )
            positions_to_close = [(p.strike, p.entry_premium, p.quantity, p.commission) for p in pos_list]
            all_closed = True
            for pos in list(pos_list):  # copy — _buy_to_close mutates the list
                closed = await self._buy_to_close(ticker, pos, current_price, is_stop_loss=True)
                if not closed:
                    all_closed = False
                    logger.error("[0DTE] %s STOP-LOSS BTC failed for strike $%.2f x%d.", ticker, pos.strike, pos.quantity)
            if all_closed:
                # Log per-position DB update FIRST — always record the trade
                for strike, entry, qty, comm in positions_to_close:
                    await self._log_status(
                        ticker, "STOP_LOSS", strike=strike,
                        entry_premium=entry, exit_premium=current_price,
                        commission=comm, quantity=qty,
                    )
                pnl = (avg_entry - current_price) * 100 * total_qty - total_comm
                await notify(
                    f"[0DTE] BTC {ticker} x{total_qty} — STOP-LOSS "
                    f"(avg_entry=${avg_entry:.2f}, exit=${current_price:.2f}, "
                    f"P&L=${pnl:.2f})",
                    AlertLevel.WARNING,
                )
                # Verify IBKR portfolio for state transition (DB already updated)
                if not await self._verify_no_ibkr_positions(ticker):
                    logger.critical("[0DTE] %s stop-loss: IBKR still shows positions! Keeping MONITORING (DB updated).", ticker)
                    return False
                return True
            else:
                logger.error("[0DTE] %s STOP-LOSS partially failed — some positions remain.", ticker)

        return False

    # ─── Hard Exit Logic ──────────────────────────────────────────────────────

    async def _hard_exit(self, ticker: str) -> None:
        """
        Force-close all 0DTE positions for a ticker at 15:45 ET.
        Iterates over each position (potentially at different strikes),
        running the escalating BTC loop for each one.

        Exception: positions in the assignment zone (premium ≥ 2× entry)
        are NOT bought back — they are logged as ASSIGNED and left to expire.
        """
        pos_list = self._positions.get(ticker, [])
        if not pos_list:
            return

        # Check if any/all positions are in assignment zone
        _, total_qty, avg_entry, total_comm = self._get_aggregate(ticker)
        current_price = await get_option_current_price(pos_list[0].contract)
        assign_threshold = avg_entry * 2.0

        if current_price is not None and current_price >= assign_threshold:
            # Assignment zone — log ASSIGNED, skip BTC
            logger.warning(
                "[0DTE] %s HARD EXIT: still in ASSIGNMENT ZONE (avg_entry=$%.2f, current=$%.2f). "
                "Logging as ASSIGNED — no BTC attempted.",
                ticker, avg_entry, current_price,
            )
            for pos in pos_list:
                await self._log_assigned(ticker, pos)
            pnl = round(avg_entry * 100 * total_qty - total_comm, 2)
            await notify(
                f"[0DTE] {ticker} x{total_qty} — HARD EXIT: ASSIGNED "
                f"(avg_entry=${avg_entry:.2f}, current=${current_price:.2f}, "
                f"P&L=${pnl:+.2f})",
                AlertLevel.WARNING,
            )
            del self._positions[ticker]
            return

        # Not in assignment zone — proceed with normal BTC escalation
        all_closed = True
        for pos in list(pos_list):  # iterate copy since we modify during loop
            closed = await self._hard_exit_position(ticker, pos)
            if not closed:
                all_closed = False

        if all_closed:
            if ticker in self._positions:
                del self._positions[ticker]

    async def _hard_exit_position(self, ticker: str, pos: ZeroDTEPosition) -> bool:
        """
        Force-close a single 0DTE position (one strike) at 15:45 ET.
        Starts at midpoint, escalates toward ask by $0.05 every 15 seconds.
        Returns True if the position was successfully closed.
        """
        closed_successfully = False
        try:
            logger.warning("[0DTE] HARD EXIT triggered for %s $%.0f x%d at %s ET.", ticker, pos.strike, pos.quantity, settings.zero_dte_hard_exit_time)

            slippage_step = settings.zero_dte_exit_slippage_step
            wait_seconds = settings.zero_dte_exit_wait_seconds
            max_attempts = 8

            # Fetch real ask for sandbox spread crossing
            try:
                ticks = await ibkr.ib.reqTickersAsync(pos.contract)
                await asyncio.sleep(0.3)
                real_ask = ticks[0].ask if ticks and ticks[0].ask and ticks[0].ask > 0 else None
            except Exception:
                real_ask = None

            # Determine starting price: real ask (sandbox) or current mid
            current_mid = await get_option_current_price(pos.contract)
            if current_mid is None:
                current_mid = pos.entry_premium

            for attempt in range(max_attempts):
                if attempt == 0 and real_ask and settings.sandbox_mode:
                    current_price = real_ask
                elif attempt == 0:
                    current_price = current_mid
                else:
                    # Refresh price for later attempts
                    fresh = await get_option_current_price(pos.contract)
                    current_price = fresh if fresh else current_mid
                if current_price is None:
                    current_price = pos.entry_premium  # Fallback: close at entry price

                escalation = attempt * slippage_step
                buy_price = round(current_price + escalation, 2)

                logger.info(
                    "[0DTE] Hard exit attempt %d/%d for %s $%.0f: BTC at $%.2f (+$%.2f escalation)",
                    attempt + 1, max_attempts, ticker, pos.strike, buy_price, escalation,
                )

                order = LimitOrder(
                    action="BUY",
                    totalQuantity=pos.quantity,
                    lmtPrice=buy_price,
                    tif="DAY",
                    outsideRth=False,
                )

                trade = ibkr.ib.placeOrder(pos.contract, order)
                await asyncio.sleep(1)

                filled = await self._wait_for_fill(trade, timeout=wait_seconds)
                if filled:
                    exit_price = trade.orderStatus.avgFillPrice
                    pnl = (pos.entry_premium - exit_price) * 100 * pos.quantity - pos.commission
                    logger.info(
                        "[0DTE] Hard exit FILLED for %s $%.0f x%d at $%.2f (P&L=$%.2f).",
                        ticker, pos.strike, pos.quantity, exit_price, pnl,
                    )
                    await self._log_eod_closed(ticker, pos, exit_price)
                    await notify(
                        f"[0DTE] EOD BTC {ticker} ${pos.strike:.0f}P x{pos.quantity} "
                        f"(entry=${pos.entry_premium:.2f}, exit=${exit_price:.2f}, "
                        f"P&L=${pnl:.2f})",
                        AlertLevel.TRADE,
                    )
                    closed_successfully = True
                    # Remove this position from the list
                    if ticker in self._positions:
                        try:
                            self._positions[ticker].remove(pos)
                        except ValueError:
                            pass
                        if not self._positions[ticker]:
                            del self._positions[ticker]
                    return True

                ibkr.ib.cancelOrder(trade.order)
                await asyncio.sleep(2)

            # Last resort: market-like aggressive price
            logger.error("[0DTE] All hard exit attempts failed for %s $%.0f. Trying aggressive price.", ticker, pos.strike)
            current_price = await get_option_current_price(pos.contract)
            base_price = max(current_price or pos.entry_premium, 0.01)
            aggressive_price = round(base_price * 1.5, 2)

            order = LimitOrder(
                action="BUY",
                totalQuantity=pos.quantity,
                lmtPrice=aggressive_price,
                tif="DAY",
                outsideRth=False,
            )
            trade = ibkr.ib.placeOrder(pos.contract, order)
            filled = await self._wait_for_fill(trade, timeout=30)

            if filled:
                exit_price = trade.orderStatus.avgFillPrice
                pnl = (pos.entry_premium - exit_price) * 100 * pos.quantity - pos.commission
                await self._log_eod_closed(ticker, pos, exit_price)
                await notify(
                    f"[0DTE] \U0001f6a8 FORCED EOD BTC {ticker} x{pos.quantity} at ${exit_price:.2f} (P&L=${pnl:.2f})",
                    AlertLevel.WARNING,
                )
                closed_successfully = True
                if ticker in self._positions:
                    try:
                        self._positions[ticker].remove(pos)
                    except ValueError:
                        pass
                    if not self._positions[ticker]:
                        del self._positions[ticker]
                return True
            else:
                ibkr.ib.cancelOrder(trade.order)
                logger.critical("[0DTE] FAILED to close %s $%.0f x%d! Manual intervention required.", ticker, pos.strike, pos.quantity)
                await notify(
                    f"\U0001f534 [0DTE] CRITICAL: Failed to close {ticker} ${pos.strike:.0f}P x{pos.quantity}! "
                    f"Manual intervention required!",
                    AlertLevel.CRITICAL,
                )
                await self._log_status(
                    ticker, "FROZEN", strike=pos.strike,
                    entry_premium=pos.entry_premium, exit_premium=0.0,
                    commission=pos.commission, quantity=pos.quantity,
                    notes=f"CRITICAL: Hard exit failed for ${pos.strike:.0f}. Manual intervention required.",
                )
                return False

        except Exception as exc:
            logger.critical("[0DTE] Hard exit CRASHED for %s $%.0f: %s", ticker, pos.strike, exc, exc_info=True)
            await notify(
                f"\U0001f534 [0DTE] Hard exit CRASHED for {ticker} ${pos.strike:.0f}P: {exc}",
                AlertLevel.CRITICAL,
            )
            return False

    async def _hard_exit_task(self, ticker: str) -> None:
        """
        Wrapper for _hard_exit that runs as a standalone asyncio task.
        Catches all exceptions to prevent unhandled-task warnings.
        """
        try:
            await self._hard_exit(ticker)
        except Exception as exc:
            logger.critical("[0DTE] Hard exit task CRASHED for %s: %s", ticker, exc, exc_info=True)
            await notify(
                f"\U0001f534 [0DTE] Hard exit CRASHED for {ticker}: {exc}",
                AlertLevel.CRITICAL,
            )

    # ─── Buy to Close ─────────────────────────────────────────────────────────

    async def _buy_to_close(self, ticker: str, pos: ZeroDTEPosition, target_price: float, is_stop_loss: bool = False) -> bool:
        """
        Place a BTC limit order for a specific position (one strike).
        Uses escalating price loop (ask → ask + slippage × N) with aggressive fallback.
        If is_stop_loss and aggressive fallback fails, fires a MarketOrder as last resort.
        Returns True if filled. On success, removes the position from self._positions.
        """
        slippage_step = settings.zero_dte_entry_slippage_step
        max_attempts = 7

        # Fetch current ask to start from a realistic price
        try:
            ticks = await ibkr.ib.reqTickersAsync(pos.contract)
            await asyncio.sleep(0.3)
            ask = ticks[0].ask if ticks and ticks[0].ask and ticks[0].ask > 0 else None
        except Exception:
            ask = None

        base_price = ask if ask else round(target_price + settings.order_slippage_step, 2)

        for attempt in range(max_attempts):
            escalation = attempt * slippage_step
            buy_limit = round(base_price + escalation, 2)

            order = LimitOrder(
                action="BUY",
                totalQuantity=pos.quantity,
                lmtPrice=buy_limit,
                tif="DAY",
                outsideRth=False,
            )
            trade = ibkr.ib.placeOrder(pos.contract, order)
            await asyncio.sleep(1)

            logger.info("[0DTE] BTC attempt %d/%d: %s $%.2f x%d at $%.2f (+$%.2f escalation)",
                        attempt + 1, max_attempts, ticker, pos.strike, pos.quantity, buy_limit, escalation)

            filled = await self._wait_for_fill(trade, timeout=30)
            if filled:
                fill_price = trade.orderStatus.avgFillPrice
                logger.info("[0DTE] BTC FILLED: %s $%.2f x%d at $%.2f (attempt %d)",
                            ticker, pos.strike, pos.quantity, fill_price, attempt + 1)
                if trade.fills:
                    exec_id = trade.fills[-1].execution.execId
                    btc_comm = await ibkr.get_commission(exec_id) if exec_id else 0.0
                    pos.commission += btc_comm
                else:
                    exec_id = ""
                self._log_trade_event("BTC", ticker, pos.strike, pos.quantity, fill_price, exec_id)
                self._remove_position(ticker, pos)
                return True

            ibkr.ib.cancelOrder(trade.order)
            await asyncio.sleep(1)

        # Aggressive fallback: 1.5× current price
        logger.warning("[0DTE] BTC escalation failed for %s $%.2f. Trying aggressive price.", ticker, pos.strike)
        current_price = await get_option_current_price(pos.contract)
        aggressive_price = round(max(current_price or base_price, 0.01) * 1.5, 2)

        order = LimitOrder(
            action="BUY",
            totalQuantity=pos.quantity,
            lmtPrice=aggressive_price,
            tif="DAY",
            outsideRth=False,
        )
        trade = ibkr.ib.placeOrder(pos.contract, order)
        filled = await self._wait_for_fill(trade, timeout=30)
        if filled:
            fill_price = trade.orderStatus.avgFillPrice
            logger.info("[0DTE] BTC FILLED (aggressive): %s $%.2f x%d at $%.2f",
                        ticker, pos.strike, pos.quantity, fill_price)
            if trade.fills:
                exec_id = trade.fills[-1].execution.execId
                btc_comm = await ibkr.get_commission(exec_id) if exec_id else 0.0
                pos.commission += btc_comm
            else:
                exec_id = ""
            self._log_trade_event("BTC", ticker, pos.strike, pos.quantity, fill_price, exec_id)
            self._remove_position(ticker, pos)
            return True

        ibkr.ib.cancelOrder(trade.order)
        logger.warning("[0DTE] BTC FAILED: %s $%.2f x%d not filled after all attempts. Will retry next cycle.",
                       ticker, pos.strike, pos.quantity)

        # ── Market order last resort (stop-loss only) ──
        if is_stop_loss and settings.zero_dte_stop_loss_market_fallback:
            logger.warning(
                "[0DTE] %s STOP-LOSS: all limit attempts + aggressive failed. "
                "Firing MARKET order as last resort for $%.2f x%d.",
                ticker, pos.strike, pos.quantity,
            )
            await notify(
                f"[0DTE] {ticker} ${pos.strike:.2f} x{pos.quantity} — LAST RESORT: market order "
                f"(all limit attempts failed, taking whatever fill)",
                AlertLevel.CRITICAL,
            )
            order = MarketOrder(
                action="BUY",
                totalQuantity=pos.quantity,
                tif="DAY",
                outsideRth=False,
            )
            trade = ibkr.ib.placeOrder(pos.contract, order)
            filled = await self._wait_for_fill(trade, timeout=30)
            if filled:
                fill_price = trade.orderStatus.avgFillPrice
                logger.info("[0DTE] BTC FILLED (market): %s $%.2f x%d at $%.2f",
                            ticker, pos.strike, pos.quantity, fill_price)
                if trade.fills:
                    exec_id = trade.fills[-1].execution.execId
                    btc_comm = await ibkr.get_commission(exec_id) if exec_id else 0.0
                    pos.commission += btc_comm
                else:
                    exec_id = ""
                self._log_trade_event("BTC", ticker, pos.strike, pos.quantity, fill_price, exec_id)
                self._remove_position(ticker, pos)
                return True
            ibkr.ib.cancelOrder(trade.order)
            logger.error("[0DTE] BTC MARKET ORDER FAILED: %s $%.2f x%d — no fill even at market.",
                         ticker, pos.strike, pos.quantity)

        return False

    def _remove_position(self, ticker: str, pos: ZeroDTEPosition) -> None:
        """Remove a specific position from the tracking list."""
        if ticker in self._positions:
            pos_list = self._positions[ticker]
            try:
                pos_list.remove(pos)
            except ValueError:
                pass
            if not pos_list:
                del self._positions[ticker]

    # ─── Trade Event Logging ──────────────────────────────────────────────────

    def _log_trade_event(self, side: str, ticker: str, strike: float, quantity: int, fill_price: float, exec_id: str = "") -> None:
        """
        Log a per-contract 0DTE trade event as structured JSON.
        Written to logs/trades.log (stdout-excluded) for full-day reconstruction.
        """
        try:
            trade_logger.info(json.dumps({
                "event": "zero_dte.fill",
                "side": side,
                "ticker": ticker,
                "strike": strike,
                "quantity": quantity,
                "fill_price": fill_price,
                "exec_id": exec_id,
            }))
        except Exception:
            pass  # Never crash on trade logging

    # ─── IBKR Portfolio Verification ──────────────────────────────────────────

    async def _verify_no_ibkr_positions(self, ticker: str) -> bool:
        """
        Safety check: verify IBKR portfolio has NO short puts for this ticker
        expiring today. Returns True if clean (no positions), False if orphaned
        positions still exist.

        Used before DONE_FOR_DAY transitions to prevent silent orphans.
        """
        try:
            today_str = datetime.now(EASTERN).strftime("%Y%m%d")
            portfolio_items = ibkr.ib.portfolio()
            for item in portfolio_items:
                c = item.contract
                if c.secType != "OPT" or item.position >= 0:
                    continue
                if c.symbol != ticker or c.right != "P":
                    continue
                if c.lastTradeDateOrContractMonth != today_str:
                    continue
                # Found a short put for this ticker expiring today — orphan!
                logger.critical(
                    "[0DTE] VERIFICATION FAILED: %s still has %d short %s $%.0fP in IBKR!",
                    ticker, abs(item.position), today_str, c.strike,
                )
                return False
            return True
        except Exception as exc:
            logger.warning("[0DTE] Portfolio verification failed for %s: %s", ticker, exc)
            return True  # Can't verify — assume clean to not block normal flow

    # ─── Order Helpers ────────────────────────────────────────────────────────

    def _mark_progress(self) -> None:
        """
        Re-stamp the watchdog liveness clock mid-cycle.

        The watchdog in main.py measures time since ``_last_loop_at``. Stamping
        it only at the top of the loop makes it measure *cycle duration*, not
        forward progress, so a legitimately slow cycle — a 7-attempt BTC
        escalation ladder at ~30 s per attempt — reads as a hang and gets a
        healthy engine cancelled. Called at each point where the
        engine demonstrably advanced; a task genuinely wedged between two of
        them still stalls the clock and is still caught.
        """
        self._last_loop_at = asyncio.get_event_loop().time()

    async def _wait_for_fill(self, trade, timeout: float = 60) -> bool:
        """Wait for an order to fill, with timeout. Delegates to shared utility."""
        # Every slow path in the engine funnels through here: entry attempts and
        # each rung of the BTC ladder. Stamping on both sides bounds the
        # watchdog's view to one attempt rather than the whole ladder.
        self._mark_progress()
        try:
            return await wait_for_fill(trade, timeout)
        finally:
            self._mark_progress()

    # ─── Database Logging ─────────────────────────────────────────────────────

    async def _log_status(
        self,
        ticker: str,
        status: str,
        strike: float | None = None,
        delta: float | None = None,
        entry_premium: float | None = None,
        exit_premium: float | None = None,
        gap_pct: float | None = None,
        notes: str | None = None,
        commission: float = 0.0,
        quantity: int = 1,
    ) -> None:
        """
        Unified 0DTE database logging.

        Handles all status transitions (RESTRICTED, SKIPPED, FAILED, OPEN,
        PROFIT_TAKEN, EOD_CLOSED) via INSERT...ON CONFLICT for registration
        events or UPDATE for terminal events.
        """
        today = date.today()
        try:
            if status in ("RESTRICTED", "SKIPPED", "FAILED", "OPEN"):
                # Upsert: register new record or update existing (per strike)
                await db.execute(
                    """
                    INSERT INTO zero_dte_log (
                        trade_date, ticker, strike_price, delta_at_entry,
                        entry_premium, gap_percent, status, notes, opened_at, commission, quantity
                    ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
                    ON CONFLICT (trade_date, ticker, strike_price) DO UPDATE SET
                        delta_at_entry = COALESCE(EXCLUDED.delta_at_entry, zero_dte_log.delta_at_entry),
                        entry_premium = CASE 
                            WHEN zero_dte_log.entry_premium IS NOT NULL AND EXCLUDED.entry_premium IS NOT NULL
                            THEN (zero_dte_log.entry_premium * zero_dte_log.quantity 
                                  + EXCLUDED.entry_premium * EXCLUDED.quantity) 
                                 / NULLIF(zero_dte_log.quantity + EXCLUDED.quantity, 0)
                            ELSE COALESCE(EXCLUDED.entry_premium, zero_dte_log.entry_premium)
                        END,
                        gap_percent = COALESCE(EXCLUDED.gap_percent, zero_dte_log.gap_percent),
                        status = EXCLUDED.status,
                        notes = EXCLUDED.notes,
                        opened_at = COALESCE(EXCLUDED.opened_at, zero_dte_log.opened_at),
                        commission = zero_dte_log.commission + COALESCE(EXCLUDED.commission, 0),
                        quantity = zero_dte_log.quantity + COALESCE(EXCLUDED.quantity, 1)
                    """,
                    today, ticker, strike, delta, entry_premium, gap_pct,
                    status, notes or "", datetime.now(EASTERN), commission, quantity,
                )
            else:
                # PROFIT_TAKEN, EOD_CLOSED, STOP_LOSS, ASSIGNED, FROZEN: update existing record(s)
                qty = quantity
                pnl = round(((entry_premium or 0) - (exit_premium or 0)) * 100 * qty, 2) - (commission or 0) if entry_premium else None
                update_fields = ["status = $1", "closed_at = $2"]
                params: list = [status, datetime.now(EASTERN)]
                if exit_premium is not None:
                    update_fields.append("exit_premium = $3")
                    params.append(exit_premium)
                if commission > 0:
                    idx = len(params) + 1
                    update_fields.append(f"commission = ${idx}")
                    params.append(commission)
                if pnl is not None:
                    idx = len(params) + 1
                    update_fields.append(f"pnl = ${idx}")
                    params.append(pnl)
                params.extend([today, ticker])
                placeholders = ", ".join(update_fields)
                if strike is not None:
                    # Per-strike close: update only the matching strike row
                    await db.execute(
                        f"UPDATE zero_dte_log SET {placeholders} WHERE trade_date = ${len(params) - 1} AND ticker = ${len(params)} AND strike_price = ${len(params) + 1}",
                        *params, strike,
                    )
                else:
                    # Aggregate close: update all rows for the ticker+date
                    await db.execute(
                        f"UPDATE zero_dte_log SET {placeholders} WHERE trade_date = ${len(params) - 1} AND ticker = ${len(params)}",
                        *params,
                    )
        except Exception as exc:
            logger.error("[0DTE] DB log (%s) failed for %s: %s", status, ticker, exc)

    async def _log_restricted(self, ticker: str, gap_pct: float) -> None:
        """Log a RESTRICTED status (gap too large)."""
        await self._log_status(
            ticker, "RESTRICTED", gap_pct=round(gap_pct, 3),
            notes=f"Gap {gap_pct:.3f}% exceeds {settings.zero_dte_max_gap_pct}% threshold",
        )

    async def _log_skipped(self, ticker: str, reason: str) -> None:
        """Log a SKIPPED status."""
        await self._log_status(ticker, "SKIPPED", notes=reason)

    async def _log_failed(self, ticker: str, candidate: OptionCandidate, reason: str) -> None:
        """Log a FAILED status."""
        await self._log_status(
            ticker, "FAILED", strike=candidate.strike,
            delta=abs(candidate.delta), notes=reason,
        )

    async def _log_open(self, ticker: str, candidate: OptionCandidate, fill_price: float, commission: float = 0.0, quantity: int = 1) -> None:
        """Log an OPEN status when position is filled."""
        await self._log_status(
            ticker, "OPEN", strike=candidate.strike,
            delta=abs(candidate.delta), entry_premium=fill_price,
            commission=commission, quantity=quantity,
            notes="Entry filled",
        )

    async def _log_profit_taken_agg(self, ticker: str, avg_entry: float, exit_price: float, total_comm: float, total_qty: int) -> None:
        """Update log to PROFIT_TAKEN with aggregate stats."""
        await self._log_status(
            ticker, "PROFIT_TAKEN",
            entry_premium=avg_entry, exit_premium=exit_price,
            commission=total_comm, quantity=total_qty,
        )

    async def _log_stop_loss_agg(self, ticker: str, avg_entry: float, exit_price: float, total_comm: float, total_qty: int) -> None:
        """Update log to STOP_LOSS with aggregate stats."""
        await self._log_status(
            ticker, "STOP_LOSS",
            entry_premium=avg_entry, exit_premium=exit_price,
            commission=total_comm, quantity=total_qty,
        )

    async def _log_assigned_agg(self, ticker: str, avg_entry: float, total_comm: float, total_qty: int) -> None:
        """Log assignment zone with aggregate stats."""
        await self._log_status(
            ticker, "ASSIGNED",
            entry_premium=avg_entry, exit_premium=0.0,
            commission=total_comm, quantity=total_qty,
            notes="Assignment zone — let expire ITM, full premium kept",
        )

    async def _log_profit_taken(self, ticker: str, pos: ZeroDTEPosition, exit_price: float) -> None:
        """Update log to PROFIT_TAKEN status (per-position)."""
        await self._log_status(
            ticker, "PROFIT_TAKEN", strike=pos.strike,
            entry_premium=pos.entry_premium, exit_premium=exit_price,
            commission=pos.commission, quantity=pos.quantity,
        )

    async def _log_stop_loss(self, ticker: str, pos: ZeroDTEPosition, exit_price: float) -> None:
        """Update log to STOP_LOSS status (per-position)."""
        await self._log_status(
            ticker, "STOP_LOSS", strike=pos.strike,
            entry_premium=pos.entry_premium, exit_premium=exit_price,
            commission=pos.commission, quantity=pos.quantity,
        )

    async def _log_assigned(self, ticker: str, pos: ZeroDTEPosition) -> None:
        """
        Log assignment zone — option expired ITM, full premium kept.
        No exit_premium because no BTC occurred.
        """
        await self._log_status(
            ticker, "ASSIGNED", strike=pos.strike,
            entry_premium=pos.entry_premium, exit_premium=0.0,
            commission=pos.commission, quantity=pos.quantity,
            notes="Assignment zone — let expire ITM, full premium kept",
        )

    async def _upsert_underlyings(self, ticker: str, strike_qty_pairs: list[tuple[float, int]]) -> None:
        """
        Update underlyings table when 0DTE PUTs are assigned.
        strike_qty_pairs: list of (strike, quantity) for each assigned position.
        """
        total_shares = sum(qty * 100 for _, qty in strike_qty_pairs)
        if total_shares == 0:
            return
        weighted_strike = sum(strike * qty * 100 for strike, qty in strike_qty_pairs) / total_shares
        try:
            await db.execute("""
                INSERT INTO underlyings (ticker, shares_held, avg_cost_basis, last_updated)
                VALUES ($1, $2, $3, NOW())
                ON CONFLICT (ticker) DO UPDATE SET
                    shares_held = underlyings.shares_held + $2,
                    avg_cost_basis = (
                        (underlyings.avg_cost_basis * underlyings.shares_held + $3 * $2)
                        / (underlyings.shares_held + $2)
                    ),
                    last_updated = NOW()
            """, ticker, total_shares, weighted_strike)
            logger.info("[0DTE] %s underlyings updated: +%d shares @ $%.2f", ticker, total_shares, weighted_strike)
        except Exception as exc:
            logger.error("[0DTE] Failed to update underlyings for %s: %s", ticker, exc)

    async def _sweep_expired_rows(self) -> None:
        """
        Daily-reset sweep: close every OPEN row in zero_dte_log whose
        trade_date has passed, booking the true P&L.

        For each OPEN row with trade_date < today:
          - Fetch the trade_date close via yfinance
          - If strike > close → ASSIGNED with intrinsic loss
          - If strike ≤ close → EOD_CLOSED (OTM, keep full premium)

        Runs once per day at engine startup (daily reset).  Past-date rows
        always price immediately; a today-dated OPEN row is skipped
        (close not yet final).

        This is the primary assignment-detection path.  _reprice_assignment_pnl()
        handles only the stragglers that this sweep couldn't price (mid-day
        restart before the expiration close is available).
        """
        from datetime import date as date_type

        today = date_type.today()
        rows = await db.run_query(
            """
            SELECT id, ticker, trade_date, strike_price, entry_premium,
                   quantity, commission
            FROM zero_dte_log
            WHERE status = 'OPEN' AND trade_date < $1
            ORDER BY trade_date, ticker
            """,
            today,
        )

        if not rows:
            logger.info("[0DTE] Sweep: no expired OPEN rows to close.")
            return

        logger.info("[0DTE] Sweep: %d expired OPEN row(s) found — closing.", len(rows))

        import yfinance as yf

        # Group by trade_date for batch yfinance calls
        by_date: dict[date_type, list[dict]] = {}
        for row in rows:
            td = row["trade_date"]
            if isinstance(td, str):
                td = date_type.fromisoformat(td)
            by_date.setdefault(td, []).append(row)

        closed_assigned = 0
        closed_otm = 0
        skipped = 0

        for trade_date, date_rows in by_date.items():
            # Fetch all needed tickers' closes for this trade_date in one batch
            tickers = sorted({r["ticker"] for r in date_rows})
            ticker_str = " ".join(tickers)
            end_date = (trade_date + timedelta(days=1)).isoformat()
            start_date = trade_date.isoformat()

            try:
                data = await asyncio.to_thread(
                    lambda: yf.download(
                        ticker_str, start=start_date, end=end_date,
                        interval="1d", progress=False,
                    )
                )
            except Exception as exc:
                logger.warning(
                    "[0DTE] Sweep: yfinance failed for %s — skipping %d row(s). %s",
                    trade_date, len(date_rows), exc,
                )
                skipped += len(date_rows)
                continue

            if data is None or len(data) == 0:
                logger.warning(
                    "[0DTE] Sweep: yfinance returned no data for %s — "
                    "skipping %d row(s).", trade_date, len(date_rows),
                )
                skipped += len(date_rows)
                continue

            # Extract closes per ticker (handle MultiIndex)
            closes: dict[str, float] = {}
            if isinstance(data.columns, pd.MultiIndex):
                for t in tickers:
                    try:
                        if ("Close", t) in data.columns:
                            closes[t] = float(data[("Close", t)].iloc[-1])
                    except Exception:
                        pass
            else:
                # Single-ticker response
                try:
                    close_val = float(data["Close"].iloc[-1])
                    for t in tickers:
                        closes[t] = close_val
                except Exception:
                    pass

            if not closes:
                logger.warning(
                    "[0DTE] Sweep: no close prices extracted for %s.", trade_date,
                )
                skipped += len(date_rows)
                continue

            for row in date_rows:
                ticker = row["ticker"]
                close = closes.get(ticker)
                if close is None or math.isnan(close) or close <= 0:
                    logger.warning(
                        "[0DTE] Sweep: no valid close for %s on %s — skipping row id=%s.",
                        ticker, trade_date, row["id"],
                    )
                    skipped += 1
                    continue

                strike = float(row["strike_price"])
                qty = int(row.get("quantity", 1))
                entry_prem = float(row["entry_premium"])
                comm = float(row.get("commission", 0))

                if strike > close:
                    # ITM → assigned — compute intrinsic loss
                    corrected_pnl, intrinsic = self._compute_assignment_pnl(
                        strike, close, entry_prem, qty, comm,
                    )
                    naive_pnl = round(entry_prem * 100 * qty - comm, 2)
                    notes = (
                        f"ASSIGNED by sweep: close=${close:.2f} "
                        f"intrinsic=${intrinsic:.2f} "
                        f"(was ${naive_pnl:+.2f})"
                    )
                    await db.execute(
                        "UPDATE zero_dte_log SET status = 'ASSIGNED', pnl = $1, "
                        "notes = $2 WHERE id = $3",
                        corrected_pnl, notes, row["id"],
                    )
                    logger.info(
                        "[0DTE] Sweep: %s $%.0f x%d ASSIGNED close=$%.2f "
                        "intrinsic=$%.2f → pnl $%.2f (was $%.2f)",
                        ticker, strike, qty, close, intrinsic,
                        corrected_pnl, naive_pnl,
                    )
                    closed_assigned += 1
                else:
                    # OTM → expired worthless, keep full premium.
                    # EOD_CLOSED, not 'COMPLETED': the latter is not in
                    # zero_dte_log_status_check, so this UPDATE raised
                    # CheckViolationError and aborted the sweep. That left the
                    # rows OPEN — the exact state that triggers the sweep next
                    # startup, so it fired on every restart and never settled.
                    pnl = round(entry_prem * 100 * qty - comm, 2)
                    await db.execute(
                        "UPDATE zero_dte_log SET status = 'EOD_CLOSED', pnl = $1, "
                        "notes = 'OTM expiry (sweep): close >= strike' WHERE id = $2",
                        pnl, row["id"],
                    )
                    logger.info(
                        "[0DTE] Sweep: %s $%.0f x%d OTM close=$%.2f → "
                        "EOD_CLOSED pnl=$%.2f",
                        ticker, strike, qty, close, pnl,
                    )
                    closed_otm += 1

        logger.info(
            "[0DTE] Sweep complete: %d ASSIGNED, %d OTM, %d skipped (total %d).",
            closed_assigned, closed_otm, skipped, len(rows),
        )

        if closed_assigned > 0:
            await notify(
                f"🧹 [0DTE] Daily sweep: {closed_assigned} ASSIGNED, "
                f"{closed_otm} OTM expired closed. {skipped} skipped.",
                AlertLevel.INFO,
            )

    async def _reprice_assignment_pnl(
        self, ticker: str, assignment_date: date, strike_qty_pairs: list[tuple[float, int]],
    ) -> None:
        """
        Re-price ASSIGNED 0DTE rows with the true intrinsic loss.

        When a put is assigned, the stored pnl = entry_premium × 100 × qty − commission
        (full premium capture). The real P&L must subtract the intrinsic loss:
            pnl = (entry_premium − intrinsic) × 100 × qty − commission
        where intrinsic = max(0, strike − underlying_close).

        Called from _reconcile_from_ibkr() Step 3, the day after assignment,
        when the official close price is available via yfinance.
        """
        try:
            import yfinance as yf

            # Fetch the underlying close price for the assignment date
            end_date = (assignment_date + timedelta(days=1)).isoformat()
            start_date = assignment_date.isoformat()
            data = await asyncio.to_thread(
                lambda: yf.download(
                    ticker, start=start_date, end=end_date,
                    interval="1d", progress=False,
                )
            )
            if data is None or len(data) == 0:
                logger.warning(
                    "[0DTE] Cannot re-price %s ASSIGNED: yfinance returned no data for %s.",
                    ticker, assignment_date,
                )
                return

            # yfinance may return MultiIndex columns — flatten
            if hasattr(data.columns, "droplevel"):
                try:
                    data.columns = data.columns.droplevel(1)
                except (IndexError, ValueError):
                    pass

            close = float(data["Close"].iloc[-1])
            if math.isnan(close) or close <= 0:
                logger.warning(
                    "[0DTE] Cannot re-price %s ASSIGNED: invalid close=%.2f for %s.",
                    ticker, close, assignment_date,
                )
                return

            logger.info(
                "[0DTE] %s ASSIGNED re-pricing: underlying close = $%.2f on %s.",
                ticker, close, assignment_date,
            )

            # Re-price each assigned position
            for strike, qty in strike_qty_pairs:
                intrinsic = max(0.0, strike - close)
                if intrinsic == 0:
                    # Option expired OTM despite assignment zone flag —
                    # market reversed after hard exit. Original pnl is correct.
                    logger.info(
                        "[0DTE] %s $%.0f: intrinsic=$0.00 — original pnl correct (OTM expiry).",
                        ticker, strike,
                    )
                    continue

                # Fetch the original row to get entry_premium and commission
                rows = await db.run_query(
                    "SELECT entry_premium, commission FROM zero_dte_log "
                    "WHERE trade_date = $1 AND ticker = $2 AND strike_price = $3 "
                    "AND status = 'ASSIGNED' AND pnl IS NOT NULL",
                    assignment_date, ticker, strike,
                )
                if not rows:
                    continue

                entry = float(rows[0]["entry_premium"]) if rows[0]["entry_premium"] else 0.0
                comm = float(rows[0]["commission"]) if rows[0]["commission"] else 0.0
                corrected_pnl, _ = self._compute_assignment_pnl(
                    strike, close, entry, qty, comm,
                )

                await db.execute(
                    "UPDATE zero_dte_log SET pnl = $1, notes = $2 "
                    "WHERE trade_date = $3 AND ticker = $4 AND strike_price = $5 "
                    "AND status = 'ASSIGNED'",
                    corrected_pnl,
                    f"Re-priced: intrinsic=${intrinsic:.2f} at close=${close:.2f} (was ${round(entry * 100 * qty - comm, 2):.2f})",
                    assignment_date, ticker, strike,
                )
                logger.info(
                    "[0DTE] %s $%.0f x%d ASSIGNED re-priced: entry=%.4f intrinsic=%.2f "
                    "comm=%.2f → pnl $%.2f (was $%.2f)",
                    ticker, strike, qty, entry, intrinsic, comm,
                    corrected_pnl, round(entry * 100 * qty - comm, 2),
                )

        except Exception as exc:
            logger.error(
                "[0DTE] Failed to re-price ASSIGNED pnl for %s on %s: %s",
                ticker, assignment_date, exc,
            )

    async def _log_eod_closed(self, ticker: str, pos: ZeroDTEPosition, exit_price: float) -> None:
        """Update log to EOD_CLOSED status (per-position)."""
        await self._log_status(
            ticker, "EOD_CLOSED", strike=pos.strike,
            entry_premium=pos.entry_premium, exit_premium=exit_price,
            commission=pos.commission, quantity=pos.quantity,
        )


# Singleton instance
zero_dte_engine = ZeroDTEEngine()
