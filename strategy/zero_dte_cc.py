"""
0DTE Covered Call Strategy Engine.

Sells 0DTE covered calls against shares acquired from 0DTE PUT assignments.
Runs as a parallel asyncio task alongside the PUT engine and wheel engine.

State machine:
    WAITING → ENTRY → MONITORING → DONE_FOR_DAY
    WAITING → SKIPPED (no shares, no chain)
    WAITING → RESTRICTED_FOR_DAY (reserved, not currently used for CCs)

MONITORING exit paths:
    → DONE_FOR_DAY (profit target: BTC at 75% premium decay)
    → DONE_FOR_DAY (assignment zone: premium ≥ 2× entry, let shares get called away)
    → EXITING → DONE_FOR_DAY (hard exit at 15:45)

Key differences from PUT engine:
- Entry condition: shares_held >= 100 (from underlyings table)
- Scanner: find_zero_dte_call(ticker, cost_basis) — strikes >= cost basis
- Round-robin limiter: share count, not cash pool
- No gap check, no stop-loss band (assignment is always profitable for CCs since strike >= cost_basis)
- EXERCISED status for shares called away (via assignment zone)
- Assignment decrements underlyings.shares_held
"""

import asyncio
import json
import logging
from datetime import datetime, date, time, timedelta
import math
from enum import Enum

from ib_insync import LimitOrder

from config import settings
from ibkr.client import ibkr
from db.connection import db
from notifier import notify, AlertLevel
from strategy.market_hours import is_market_open, EASTERN
from strategy.zero_dte_cc_scanner import find_zero_dte_call
from strategy.zero_dte_scanner import get_option_current_price
from strategy.scanner import OptionCandidate
from strategy.utils import wait_for_fill, sandbox_sell_price, sandbox_buy_price, upsert_heartbeat
from strategy.zero_dte import _put_reconcile_complete

logger = logging.getLogger("zero_dte.cc")
trade_logger = logging.getLogger("trade")


class TickerState(Enum):
    WAITING = "WAITING"
    ENTRY = "ENTRY"
    MONITORING = "MONITORING"
    EXITING = "EXITING"
    DONE_FOR_DAY = "DONE_FOR_DAY"
    RESTRICTED_FOR_DAY = "RESTRICTED_FOR_DAY"
    SKIPPED = "SKIPPED"


class ZeroDTECCPosition:
    """Tracks open 0DTE covered call positions intraday."""

    def __init__(self, ticker: str, contract, strike: float, entry_premium: float,
                 delta: float, cost_basis: float, quantity: int = 1):
        self.ticker = ticker
        self.contract = contract
        self.strike = strike
        self.entry_premium = entry_premium
        self.delta = delta
        self.cost_basis = cost_basis
        self.opened_at = datetime.now(EASTERN)
        self.commission = 0.0
        self.quantity = quantity


class ZeroDTECCEngine:
    """Independent 0DTE Covered Call strategy engine."""

    def __init__(self) -> None:
        self._running = False
        self._daily_state: dict[str, str] = {}
        self._positions: dict[str, list[ZeroDTECCPosition]] = {}
        self._share_inventory: dict[str, dict] = {}  # ticker → {shares, cost_basis}
        self._last_reset_date: date | None = None
        self._exit_tasks: dict[str, asyncio.Task] = {}
        self._assignment_zone_notified: set[str] = set()
        self._last_heartbeat: dict[str, float] = {}  # ticker → last heartbeat timestamp
        self._last_closed_log: float = 0.0  # Throttle market-closed log (once per hour)

    async def run(self) -> None:
        """Start the CC engine loop."""
        self._running = True
        # Reset on every (re)start so a restarted engine is not
        # instantly judged stalled by its predecessor's last stamp.
        self._last_loop_at = asyncio.get_event_loop().time()
        logger.info("[0DTE-CC] ENGINE STARTED — tickers: %s", settings.zero_dte_ticker_list)

        while self._running:
            await upsert_heartbeat("zero_dte_cc")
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
                    logger.info("[0DTE-CC] Market CLOSED (weekend/holiday). Sleeping 60 s ...")
                await asyncio.sleep(60)
                continue

            now = datetime.now(EASTERN)

            if self._last_reset_date != now.date():
                self._reset_daily_state()
                self._last_reset_date = now.date()
                # Wait for PUT engine reconciliation to complete before reading underlyings.
                # This ensures yesterday's 0DTE assigned shares are visible.
                try:
                    await asyncio.wait_for(_put_reconcile_complete.wait(), timeout=30.0)
                except asyncio.TimeoutError:
                    logger.warning("[0DTE-CC] PUT reconciliation event timed out — reconciling anyway.")
                try:
                    await self._reconcile_daily()
                except Exception as exc:
                    logger.critical("[0DTE-CC] Reconciliation CRASHED: %s", exc, exc_info=True)
                    await notify(f"\U0001f534 [0DTE-CC] Reconciliation CRASHED: {exc}", AlertLevel.CRITICAL)
                # Sweep: close any OPEN rows from expired trade_dates. The PUT
                # engine has had this for longer; without it a CC row that
                # misses its close detection stays OPEN forever.
                try:
                    await self._sweep_expired_rows()
                except Exception as exc:
                    logger.critical("[0DTE-CC] Sweep CRASHED: %s", exc, exc_info=True)

            try:
                await self._run_cycle(now)
            except Exception as exc:
                logger.error("[0DTE-CC] Cycle error: %s", exc, exc_info=True)

            if self._running:
                await asyncio.sleep(settings.zero_dte_loop_interval_seconds)

    async def stop(self) -> None:
        self._running = False

    def _reset_daily_state(self) -> None:
        self._daily_state = {t: TickerState.WAITING for t in settings.zero_dte_ticker_list}
        self._positions = {}
        self._share_inventory = {}
        self._exit_tasks = {}
        self._assignment_zone_notified = set()
        logger.info("[0DTE-CC] Daily state reset for %s.", date.today())

    async def _reconcile_daily(self) -> None:
        """Load share inventory from underlyings and recover open positions from DB."""
        from ib_insync import Option as _Option

        today = date.today()

        # Load share inventory from underlyings table
        rows = await db.run_query(
            "SELECT ticker, shares_held, avg_cost_basis FROM underlyings WHERE shares_held >= 100"
        )
        db_tickers = set()
        for row in rows:
            ticker = row["ticker"]
            db_tickers.add(ticker)
            if ticker in settings.zero_dte_ticker_list:
                self._share_inventory[ticker] = {
                    "shares": row["shares_held"],
                    "cost_basis": float(row["avg_cost_basis"]),
                    "committed": 0,
                }
                logger.info("[0DTE-CC] Share inventory: %s x%d @ $%.2f", ticker, row["shares_held"], float(row["avg_cost_basis"]))

        # Fallback: sync stock positions from IBKR portfolio for tickers missing from underlyings
        ibkr_seen = set()
        try:
            portfolio_items = ibkr.ib.portfolio()
            for item in portfolio_items:
                c = item.contract
                if c.secType != "STK":
                    continue
                if item.position <= 0:
                    continue
                ticker = c.symbol
                if ticker not in settings.zero_dte_ticker_list:
                    continue
                ibkr_seen.add(ticker)
                if ticker in db_tickers:
                    # Ticker already in underlyings — cross-check against IBKR
                    ibkr_shares = int(item.position)
                    db_shares = self._share_inventory.get(ticker, {}).get("shares", 0)
                    if ibkr_shares != db_shares:
                        cost_basis = float(item.averageCost) if item.averageCost else 0.0
                        logger.warning(
                            "[0DTE-CC] %s share mismatch: DB=%d, IBKR=%d. Updating.",
                            ticker, db_shares, ibkr_shares,
                        )
                        if ibkr_shares > 0:
                            await db.execute(
                                "UPDATE underlyings SET shares_held = $1, avg_cost_basis = $2, last_updated = NOW() WHERE ticker = $3",
                                ibkr_shares, cost_basis, ticker,
                            )
                            self._share_inventory[ticker]["shares"] = ibkr_shares
                            self._share_inventory[ticker]["cost_basis"] = cost_basis
                            await notify(
                                f"\u26a0\ufe0f [0DTE-CC] {ticker} shares updated DB={db_shares}\u2192IBKR={ibkr_shares}.",
                                AlertLevel.WARNING,
                            )
                        else:
                            # Shares gone from IBKR — check for active CCs
                            cc_rows = await db.run_query(
                                "SELECT COALESCE(SUM(contracts), 0) AS committed "
                                "FROM positions WHERE ticker = $1 AND status = 'OPEN' AND option_type = 'CALL'",
                                ticker,
                            )
                            committed = int(cc_rows[0]["committed"]) * 100 if cc_rows else 0
                            if committed > 0:
                                await db.execute(
                                    "UPDATE underlyings SET shares_held = $1, last_updated = NOW() WHERE ticker = $2",
                                    committed, ticker,
                                )
                                self._share_inventory[ticker]["shares"] = committed
                                logger.warning(
                                    "[0DTE-CC] %s shares gone from IBKR but %d committed to active CC — kept %d.",
                                    ticker, committed, committed,
                                )
                            else:
                                await db.execute("DELETE FROM underlyings WHERE ticker = $1", ticker)
                                del self._share_inventory[ticker]
                                logger.critical(
                                    "[0DTE-CC] %s %d shares GONE from IBKR with no open CC — deleted.",
                                    ticker, db_shares,
                                )
                                await notify(
                                    f"\U0001f534 [0DTE-CC] {ticker} {db_shares} shares vanished from "
                                    f"IBKR with no open CC — DELETED from underlyings.",
                                    AlertLevel.CRITICAL,
                                )
                    continue  # Already processed

                shares = int(item.position)
                cost_basis = float(item.averageCost) if item.averageCost else 0.0
                if shares < 100 or cost_basis <= 0:
                    continue

                # Upsert into underlyings so future cycles pick it up
                await db.execute(
                    """
                    INSERT INTO underlyings (ticker, shares_held, avg_cost_basis, last_updated)
                    VALUES ($1, $2, $3, NOW())
                    ON CONFLICT (ticker) DO UPDATE SET
                        shares_held = EXCLUDED.shares_held,
                        avg_cost_basis = EXCLUDED.avg_cost_basis,
                        last_updated = NOW()
                    """,
                    ticker, shares, cost_basis,
                )
                self._share_inventory[ticker] = {
                    "shares": shares,
                    "cost_basis": cost_basis,
                    "committed": 0,
                }
                logger.info(
                    "[0DTE-CC] Share inventory (IBKR sync): %s x%d @ $%.2f",
                    ticker, shares, cost_basis,
                )

            # Post-loop: check tickers in underlyings but NOT in IBKR portfolio
            for ticker in list(db_tickers):
                if ticker in ibkr_seen:
                    continue
                if ticker not in self._share_inventory:
                    continue
                db_shares = self._share_inventory[ticker]["shares"]
                cc_rows = await db.run_query(
                    "SELECT COALESCE(SUM(contracts), 0) AS committed "
                    "FROM positions WHERE ticker = $1 AND status = 'OPEN' AND option_type = 'CALL'",
                    ticker,
                )
                committed = int(cc_rows[0]["committed"]) * 100 if cc_rows else 0
                if committed > 0:
                    await db.execute(
                        "UPDATE underlyings SET shares_held = $1, last_updated = NOW() WHERE ticker = $2",
                        committed, ticker,
                    )
                    self._share_inventory[ticker]["shares"] = committed
                    logger.warning(
                        "[0DTE-CC] %s shares not in IBKR portfolio, %d committed to active CC — keeping %d.",
                        ticker, committed, committed,
                    )
                else:
                    await db.execute("DELETE FROM underlyings WHERE ticker = $1", ticker)
                    del self._share_inventory[ticker]
                    logger.critical(
                        "[0DTE-CC] %s %d shares GONE from IBKR with no open CC — deleted.",
                        ticker, db_shares,
                    )
                    await notify(
                        f"\U0001f534 [0DTE-CC] {ticker} {db_shares} shares vanished from "
                        f"IBKR with no open CC — DELETED from underlyings.",
                        AlertLevel.CRITICAL,
                    )
        except Exception as exc:
            logger.warning("[0DTE-CC] IBKR portfolio query for shares failed: %s", exc)

        # Deduct shares already committed to open wheel-sold CCs
        try:
            wheel_cc_rows = await db.run_query(
                "SELECT ticker, SUM(contracts) AS committed_contracts "
                "FROM positions WHERE status = 'OPEN' AND option_type = 'CALL' "
                "AND ticker = ANY($1) GROUP BY ticker",
                settings.zero_dte_ticker_list,
            )
            for row in wheel_cc_rows:
                ticker = row["ticker"]
                contracts = int(row["committed_contracts"])
                if ticker in self._share_inventory:
                    committed_shares = contracts * 100
                    self._share_inventory[ticker]["committed"] = committed_shares
                    avail = self._share_inventory[ticker]["shares"] - committed_shares
                    logger.info(
                        "[0DTE-CC] %s: %d shares committed to existing CC(s), %d available for 0DTE.",
                        ticker, committed_shares, avail,
                    )
                    if avail < 100:
                        self._daily_state[ticker] = TickerState.SKIPPED
                        await self._log_status(ticker, "SKIPPED", notes="shares_committed_to_wheel_cc")
                        logger.info("[0DTE-CC] %s SKIPPED — all shares committed to existing CCs.", ticker)
        except Exception as exc:
            logger.warning("[0DTE-CC] Failed to check wheel CC commitments: %s", exc)

        # Restore terminal states
        terminal_rows = await db.run_query(
            "SELECT ticker, status FROM zero_dte_cc_log WHERE trade_date = $1 AND status IN "
            "('PROFIT_TAKEN', 'EOD_CLOSED', 'STOP_LOSS', 'ASSIGNED', 'EXERCISED', 'SKIPPED', 'RESTRICTED', 'FAILED', 'FROZEN')",
            today,
        )
        open_rows = await db.run_query(
            "SELECT DISTINCT ticker FROM zero_dte_cc_log WHERE trade_date = $1 AND status = 'OPEN'",
            today,
        )
        open_tickers = {r["ticker"] for r in open_rows} if open_rows else set()

        if terminal_rows:
            for row in terminal_rows:
                ticker = row["ticker"]
                if ticker in self._daily_state and ticker not in open_tickers:
                    db_status = row["status"]
                    # If previously SKIPPED due to no shares but now shares exist, reset to WAITING
                    # But only if shares are not already committed to existing wheel CCs
                    if db_status == "SKIPPED" and ticker in self._share_inventory:
                        inv = self._share_inventory[ticker]
                        avail = inv.get("shares", 0) - inv.get("committed", 0)
                        if avail >= 100:
                            self._daily_state[ticker] = TickerState.WAITING
                            logger.info("[0DTE-CC] %s was SKIPPED but now has %d shares available — reset to WAITING.", ticker, avail)
                        else:
                            self._daily_state[ticker] = TickerState.SKIPPED
                            logger.info("[0DTE-CC] %s was SKIPPED, shares committed to existing CCs — stays SKIPPED.", ticker)
                        continue
                    if db_status == "RESTRICTED":
                        self._daily_state[ticker] = TickerState.RESTRICTED_FOR_DAY
                    elif db_status in ("SKIPPED", "FAILED"):
                        self._daily_state[ticker] = TickerState.SKIPPED
                    else:
                        self._daily_state[ticker] = TickerState.DONE_FOR_DAY
                    logger.info("[0DTE-CC] %s already %s — marked %s.", ticker, db_status, self._daily_state[ticker])

        # Recover OPEN positions
        open_rows = await db.run_query(
            "SELECT ticker, strike_price, entry_premium, delta_at_entry, cost_basis, quantity "
            "FROM zero_dte_cc_log WHERE trade_date = $1 AND status = 'OPEN'",
            today,
        )
        if open_rows:
            portfolio_items = ibkr.ib.portfolio()
            ibkr_positions: set[tuple[str, float, str]] = set()
            for item in portfolio_items:
                c = item.contract
                if c.secType != "OPT" or item.position >= 0:
                    continue
                ibkr_positions.add((c.symbol, c.strike, c.right))

            for row in open_rows:
                ticker = row["ticker"]
                strike = float(row["strike_price"])
                entry_premium = float(row["entry_premium"])
                delta = float(row["delta_at_entry"]) if row["delta_at_entry"] else 0.0
                cost_basis = float(row["cost_basis"]) if row["cost_basis"] else 0.0
                qty = int(row["quantity"]) if row["quantity"] else 1

                if (ticker, strike, "C") not in ibkr_positions:
                    logger.warning("[0DTE-CC] %s $%.0fC OPEN in DB but not in IBKR — marking EOD_CLOSED.", ticker, strike)
                    await self._log_status(ticker, "EOD_CLOSED", strike=strike, entry_premium=entry_premium,
                                           exit_premium=0, cost_basis=cost_basis, quantity=qty)
                    continue

                today_str = today.strftime("%Y%m%d")
                contract = _Option(ticker, today_str, strike, "C", "SMART")
                try:
                    qualified = await ibkr.ib.qualifyContractsAsync(contract)
                    if qualified and qualified[0].conId > 0:
                        contract = qualified[0]
                    else:
                        continue
                except Exception:
                    continue

                pos = ZeroDTECCPosition(ticker, contract, strike, entry_premium, delta, cost_basis, qty)
                if ticker not in self._positions:
                    self._positions[ticker] = []
                self._positions[ticker].append(pos)
                self._daily_state[ticker] = TickerState.MONITORING
                logger.info("[0DTE-CC] RECONCILED: %s $%.0fC — monitoring resumed.", ticker, strike)

    async def _run_cycle(self, now: datetime) -> None:
        now_time = now.time()

        # ── VIX Gate (self-improving) ──
        try:
            from self_improving.risk_gate import check_vix_gate
            vix_ok, vix_reason = check_vix_gate()
            if not vix_ok:
                if not getattr(self, '_vix_blocked_logged', False):
                    self._vix_blocked_logged = True
                    logger.warning("[0DTE-CC] VIX GATE: %s — skipping all entries this cycle.", vix_reason)
                # Still allow monitoring/hard-exit of existing positions
        except ImportError:
            pass
        entry_minutes = 30 + settings.zero_dte_entry_delay_minutes
        entry_time = time(9 + entry_minutes // 60, entry_minutes % 60)
        hard_exit_parts = settings.zero_dte_hard_exit_time.split(":")
        hard_exit_time = time(int(hard_exit_parts[0]), int(hard_exit_parts[1]))
        cutoff_parts = settings.zero_dte_latest_entry_time.split(":")
        latest_entry_time = time(int(cutoff_parts[0]), int(cutoff_parts[1]))

        # Phase 1: Entry gate
        for ticker in settings.zero_dte_ticker_list:
            self._mark_progress()
            state = self._daily_state.get(ticker, TickerState.WAITING)
            if state != TickerState.WAITING:
                continue

            inv = self._share_inventory.get(ticker, {})
            total_shares = inv.get("shares", 0)
            committed = inv.get("committed", 0)
            available = total_shares - committed
            if available < 100:
                self._daily_state[ticker] = TickerState.SKIPPED
                notes = "committed_to_wheel_cc" if committed > 0 else "no_shares"
                await self._log_status(ticker, "SKIPPED", notes=notes)
                logger.info("[0DTE-CC] %s SKIPPED — %s (%d shares, %d committed).",
                            ticker, notes, total_shares, committed)
                continue

            if now_time > latest_entry_time:
                self._daily_state[ticker] = TickerState.SKIPPED
                await self._log_status(ticker, "SKIPPED", notes=f"late_start: {now_time}")
                continue

            if now_time < entry_time:
                continue

            self._daily_state[ticker] = TickerState.ENTRY

        # Phase 2: Round-robin allocation
        entry_ready = [t for t in settings.zero_dte_ticker_list if self._daily_state.get(t) == TickerState.ENTRY]
        if entry_ready:
            await self._allocate_round_robin(entry_ready)

        # Phase 3: Monitoring
        for ticker in settings.zero_dte_ticker_list:
            self._mark_progress()
            state = self._daily_state.get(ticker, TickerState.WAITING)
            if state in (TickerState.DONE_FOR_DAY, TickerState.RESTRICTED_FOR_DAY,
                         TickerState.SKIPPED, TickerState.EXITING,
                         TickerState.WAITING, TickerState.ENTRY):
                continue

            # Heartbeat: periodic status log during silent monitoring.
            # Log once per 5 minutes per ticker to avoid log spam while keeping engine traceable.
            now_ts = now.timestamp()
            last_beat = self._last_heartbeat.get(ticker, 0)
            if now_ts - last_beat >= 300:
                self._last_heartbeat[ticker] = now_ts
                logger.info("[0DTE-CC] %s heartbeat — monitoring %d position(s), state=%s.",
                            ticker, len(self._positions.get(ticker, [])), str(state))

            closed = await self._check_profit_target(ticker)
            if closed:
                self._daily_state[ticker] = TickerState.DONE_FOR_DAY
                continue

            done = await self._check_stop_loss(ticker)
            if done:
                self._daily_state[ticker] = TickerState.DONE_FOR_DAY
                continue

            if now_time >= hard_exit_time:
                if ticker not in self._exit_tasks:
                    task = asyncio.create_task(self._hard_exit_task(ticker), name=f"cc_hard_exit_{ticker}")
                    self._exit_tasks[ticker] = task
                self._daily_state[ticker] = TickerState.EXITING
                continue

        # Reap hard exit tasks
        done_tasks = [t for t, task in self._exit_tasks.items() if task.done()]
        for t in done_tasks:
            task = self._exit_tasks.pop(t)
            if task.exception():
                logger.error("[0DTE-CC] Hard exit task for %s raised: %s", t, task.exception())
            if t in self._positions:
                self._daily_state[t] = TickerState.MONITORING
                logger.warning("[0DTE-CC] %s hard exit FAILED, retrying next cycle.", t)
            else:
                if not await self._verify_no_ibkr_positions(t):
                    logger.critical("[0DTE-CC] %s hard exit: IBKR still shows positions!", t)
                    self._daily_state[t] = TickerState.MONITORING
                else:
                    self._daily_state[t] = TickerState.DONE_FOR_DAY
                    logger.info("[0DTE-CC] %s hard exit complete.", t)

    async def _allocate_round_robin(self, tickers: list[str]) -> None:
        """Round-robin CC allocation capped by share inventory."""
        contracts: dict[str, int] = {t: 0 for t in tickers}
        any_traded = True

        while any_traded:
            any_traded = False
            for ticker in tickers:
                state = self._daily_state.get(ticker)
                if state not in (TickerState.ENTRY, TickerState.MONITORING):
                    continue

                inv = self._share_inventory.get(ticker, {})
                total_shares = inv.get("shares", 0)
                committed = inv.get("committed", 0)
                available = total_shares - committed

                if available < 100:
                    if contracts[ticker] == 0:
                        self._daily_state[ticker] = TickerState.SKIPPED
                        await self._log_status(ticker, "SKIPPED", notes="shares_exhausted")
                    continue

                cost_basis = inv.get("cost_basis", 0)
                candidate = await find_zero_dte_call(ticker, cost_basis)
                if candidate is None:
                    if contracts[ticker] == 0:
                        self._daily_state[ticker] = TickerState.SKIPPED
                        await self._log_status(ticker, "SKIPPED", notes="no_candidate")
                    continue

                round_num = contracts[ticker] + 1

                # ── Contract Cap Gate (self-improving) ──
                try:
                    from self_improving.risk_gate import check_contract_cap
                    current_ct = sum(p.quantity for p in self._positions.get(ticker, []))
                    cap_ok, cap_reason = check_contract_cap(ticker, current_ct)
                    if not cap_ok:
                        logger.info("[0DTE-CC] CONTRACT CAP: %s", cap_reason)
                        if contracts[ticker] == 0:
                            self._daily_state[ticker] = TickerState.SKIPPED
                            await self._log_status(ticker, "SKIPPED", notes=f"contract_cap: {cap_reason}")
                        continue
                except ImportError:
                    pass

                # ── Spread Gate (self-improving) ──
                try:
                    from self_improving.risk_gate import check_spread
                    spread_ok, spread_reason = check_spread(candidate)
                    if not spread_ok:
                        logger.info("[0DTE-CC] SPREAD GATE: %s — skipping candidate.", spread_reason)
                        if contracts[ticker] == 0:
                            self._daily_state[ticker] = TickerState.SKIPPED
                            await self._log_status(ticker, "SKIPPED", notes=f"spread_rejected: {spread_reason}")
                        continue
                except ImportError:
                    pass

                logger.info("[0DTE-CC] Round-robin: %s contract #%d (strike=$%.0f, shares_avail=%d)",
                            ticker, round_num, candidate.strike, available)
                success = await self._execute_entry(ticker, candidate, cost_basis)
                if success:
                    contracts[ticker] = round_num
                    self._share_inventory[ticker]["committed"] = committed + 100
                    any_traded = True
                else:
                    if contracts[ticker] == 0:
                        logger.info("[0DTE-CC] %s entry failed, will retry next cycle.", ticker)

        for ticker in tickers:
            if self._daily_state.get(ticker) == TickerState.ENTRY:
                if contracts[ticker] > 0:
                    self._daily_state[ticker] = TickerState.MONITORING
                else:
                    self._daily_state[ticker] = TickerState.WAITING
                    logger.info("[0DTE-CC] %s no contracts sold, reset to WAITING for retry.", ticker)
            if contracts[ticker] > 0:
                pos_list = self._positions.get(ticker, [])
                agg_qty = sum(p.quantity for p in pos_list)
                logger.info("[0DTE-CC] %s ALLOCATED: %d contracts", ticker, agg_qty)

        total_committed = sum(inv.get("committed", 0) for inv in self._share_inventory.values())
        logger.info("[0DTE-CC] Round-robin DONE: contracts=%s, committed_shares=%d", {t: contracts[t] for t in tickers}, total_committed)

    async def _execute_entry(self, ticker: str, candidate: OptionCandidate, cost_basis: float) -> bool:
        """Execute 0DTE CC entry with retry loop."""
        max_attempts = settings.zero_dte_entry_max_attempts
        slippage_step = settings.zero_dte_entry_slippage_step
        base_price = sandbox_sell_price(candidate.bid, candidate.mid, settings.sandbox_mode)

        for attempt in range(max_attempts):
            price_adjustment = attempt * slippage_step
            limit_price = round(base_price - price_adjustment, 2)

            if limit_price < settings.zero_dte_min_premium:
                break

            order = LimitOrder(action="SELL", totalQuantity=1, lmtPrice=limit_price, tif="DAY", outsideRth=False)
            trade = ibkr.ib.placeOrder(candidate.contract, order)
            await asyncio.sleep(1)

            if trade.orderStatus.status in ("Inactive", "Cancelled", "ApiCancelled", "SystemCancelled"):
                reason = trade.orderStatus.whyHeld or trade.orderStatus.status or "unknown"
                logger.error("[0DTE-CC] Order REJECTED for %s: %s", ticker, reason)
                await self._log_status(ticker, "FAILED", strike=candidate.strike, notes=f"order_rejected: {reason}")
                return False

            filled = await self._wait_for_fill(trade, timeout=60)
            if filled:
                fill_price = trade.orderStatus.avgFillPrice
                exec_id = trade.fills[-1].execution.execId if trade.fills else ""
                st_commission = await ibkr.get_commission(exec_id) if exec_id else 0.0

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
                    matched = ZeroDTECCPosition(ticker, candidate.contract, candidate.strike,
                                                fill_price, candidate.delta, cost_basis, 1)
                    matched.commission = st_commission
                    pos_list.append(matched)

                await self._log_status(ticker, "OPEN", strike=candidate.strike, delta=abs(candidate.delta),
                                       entry_premium=fill_price, cost_basis=cost_basis,
                                       commission=st_commission, quantity=matched.quantity)
                self._log_trade_event("STO", ticker, candidate.strike, 1, fill_price, exec_id)

                await notify(f"[0DTE-CC] STO {matched.quantity}x {ticker} ${candidate.strike:.0f}C "
                             f"filled at ${fill_price:.2f} (Δ={candidate.delta:.3f})", AlertLevel.TRADE)
                return True

            ibkr.ib.cancelOrder(trade.order)
            await asyncio.sleep(2)

        logger.warning("[0DTE-CC] All %d entry attempts failed for %s.", max_attempts, ticker)
        return False

    def _get_aggregate(self, ticker: str):
        pos_list = self._positions.get(ticker, [])
        if not pos_list:
            return [], 0, 0.0, 0.0
        total_qty = sum(p.quantity for p in pos_list)
        weighted_entry = sum(p.entry_premium * p.quantity for p in pos_list) / total_qty if total_qty > 0 else 0.0
        total_comm = sum(p.commission for p in pos_list)
        return pos_list, total_qty, weighted_entry, total_comm

    async def _check_profit_target(self, ticker: str) -> bool:
        pos_list, total_qty, avg_entry, total_comm = self._get_aggregate(ticker)
        if not pos_list:
            return False
        current_price = await get_option_current_price(pos_list[0].contract)
        if current_price is None:
            return False
        profit_threshold = avg_entry * (1 - settings.zero_dte_profit_target_pct)
        if current_price <= profit_threshold:
            logger.info("[0DTE-CC] %s profit target: avg=$%.2f, cur=$%.2f, %d contracts", ticker, avg_entry, current_price, total_qty)
            positions_data = [(p.strike, p.entry_premium, p.quantity, p.commission, p.cost_basis) for p in pos_list]
            all_closed = True
            for pos in pos_list:
                if not await self._buy_to_close(ticker, pos, current_price):
                    all_closed = False
            if all_closed:
                # Log DB first — always record the trade
                for strike, entry, qty, comm, cost_basis in positions_data:
                    await self._log_status(ticker, "PROFIT_TAKEN", strike=strike, entry_premium=entry,
                                           exit_premium=current_price, cost_basis=cost_basis,
                                           commission=comm, quantity=qty)
                pnl = (avg_entry - current_price) * 100 * total_qty - total_comm
                await notify(f"[0DTE-CC] BTC {ticker} x{total_qty} — PROFIT TAKEN (P&L=${pnl:.2f})", AlertLevel.TRADE)
                # Verify IBKR for state transition (DB already updated)
                if not await self._verify_no_ibkr_positions(ticker):
                    logger.critical("[0DTE-CC] %s profit-take: IBKR still shows positions! Keeping MONITORING (DB updated).", ticker)
                    return False
                return True
        return False

    async def _check_stop_loss(self, ticker: str) -> bool:
        """
        Assignment zone check: if premium ≥ 2× entry, the call is deep ITM.
        Let shares get called away — guaranteed profit since strike ≥ cost_basis.
        No stop-loss band — for CCs, rising premium means the underlying gained value,
        and assignment is always profitable.
        """
        pos_list, total_qty, avg_entry, total_comm = self._get_aggregate(ticker)
        if not pos_list:
            return False
        current_price = await get_option_current_price(pos_list[0].contract)
        if current_price is None:
            return False
        assign_threshold = avg_entry * 2.0
        if current_price >= assign_threshold:
            if ticker not in self._assignment_zone_notified:
                self._assignment_zone_notified.add(ticker)
                logger.warning(
                    "[0DTE-CC] %s ASSIGNMENT ZONE: avg=$%.2f, cur=$%.2f, %d contracts. "
                    "Keeping alive — may exit zone if market reverses.",
                    ticker, avg_entry, current_price, total_qty,
                )
                await notify(
                    f"[0DTE-CC] {ticker} x{total_qty} — ASSIGNMENT ZONE "
                    f"(avg=${avg_entry:.2f}, cur=${current_price:.2f}). "
                    f"Monitoring continues — will finalize at hard exit if still ITM.",
                    AlertLevel.WARNING,
                )
            return False  # Keep alive — market may reverse

        # Exiting assignment zone — keep the notification flag set
        # to avoid re-warning on subsequent bounces in the same day
        return False

    async def _buy_to_close(self, ticker: str, pos: ZeroDTECCPosition, target_price: float) -> bool:
        """
        Place a BTC limit order for a specific CC position.
        Uses escalating price loop (ask → ask + slippage × N) with aggressive fallback.
        Returns True if filled. On success, removes the position from self._positions.
        """
        slippage_step = settings.zero_dte_exit_slippage_step
        max_attempts = 5

        # Fetch current ask to start from a realistic price
        try:
            ticks = await ibkr.ib.reqTickersAsync(pos.contract)
            await asyncio.sleep(0.3)
            ask = ticks[0].ask if ticks and ticks[0].ask and ticks[0].ask > 0 else None
        except Exception:
            ask = None

        base_price = ask if ask else round(target_price + slippage_step, 2)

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

            logger.info("[0DTE-CC] BTC attempt %d/%d: %s $%.2f x%d at $%.2f (+$%.2f escalation)",
                        attempt + 1, max_attempts, ticker, pos.strike, pos.quantity, buy_limit, escalation)

            filled = await self._wait_for_fill(trade, timeout=30)
            if filled:
                fill_price = trade.orderStatus.avgFillPrice
                logger.info("[0DTE-CC] BTC FILLED: %s $%.2f x%d at $%.2f (attempt %d)",
                            ticker, pos.strike, pos.quantity, fill_price, attempt + 1)
                if trade.fills:
                    exec_id = trade.fills[-1].execution.execId
                    btc_comm = await ibkr.get_commission(exec_id) if exec_id else 0.0
                    pos.commission += btc_comm
                else:
                    exec_id = ""
                self._log_trade_event("BTC", ticker, pos.strike, pos.quantity, fill_price, exec_id)
                if ticker in self._positions:
                    pos_list = self._positions[ticker]
                    try:
                        pos_list.remove(pos)
                    except ValueError:
                        pass
                    if not pos_list:
                        del self._positions[ticker]
                return True

            ibkr.ib.cancelOrder(trade.order)
            await asyncio.sleep(1)

        # Aggressive fallback: 1.5× current price
        logger.warning("[0DTE-CC] BTC escalation failed for %s $%.2f. Trying aggressive price.", ticker, pos.strike)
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
            logger.info("[0DTE-CC] BTC FILLED (aggressive): %s $%.2f x%d at $%.2f",
                        ticker, pos.strike, pos.quantity, fill_price)
            if trade.fills:
                exec_id = trade.fills[-1].execution.execId
                btc_comm = await ibkr.get_commission(exec_id) if exec_id else 0.0
                pos.commission += btc_comm
            else:
                exec_id = ""
            self._log_trade_event("BTC", ticker, pos.strike, pos.quantity, fill_price, exec_id)
            if ticker in self._positions:
                pos_list = self._positions[ticker]
                try:
                    pos_list.remove(pos)
                except ValueError:
                    pass
                if not pos_list:
                    del self._positions[ticker]
            return True

        ibkr.ib.cancelOrder(trade.order)
        logger.warning("[0DTE-CC] BTC FAILED: %s $%.2f x%d not filled after all attempts. Will retry next cycle.",
                       ticker, pos.strike, pos.quantity)
        return False

    async def _hard_exit(self, ticker: str) -> None:
        """
        Force-close all 0DTE CC positions at hard exit time.
        Exception: positions in assignment zone (premium ≥ 2× entry)
        are NOT bought back — logged as ASSIGNED, underlyings decremented.
        """
        pos_list = self._positions.get(ticker, [])
        if not pos_list:
            return

        # Check if positions are in assignment zone
        _, total_qty, avg_entry, total_comm = self._get_aggregate(ticker)
        current_price = await get_option_current_price(pos_list[0].contract)
        assign_threshold = avg_entry * 2.0

        if current_price is not None and current_price >= assign_threshold:
            logger.warning(
                "[0DTE-CC] %s HARD EXIT: still in ASSIGNMENT ZONE (avg=$%.2f, cur=$%.2f). "
                "Logging as ASSIGNED — no BTC attempted.",
                ticker, avg_entry, current_price,
            )
            for pos in pos_list:
                cap_gain = (pos.strike - pos.cost_basis) * 100 * pos.quantity
                await self._log_status(
                    ticker, "ASSIGNED", strike=pos.strike,
                    entry_premium=pos.entry_premium, exit_premium=0,
                    cost_basis=pos.cost_basis, commission=pos.commission,
                    quantity=pos.quantity,
                    notes=f"Hard exit assignment zone. Cap gain: ${cap_gain:.2f}",
                )
                try:
                    await db.execute(
                        "UPDATE underlyings SET shares_held = shares_held - $1 WHERE ticker = $2",
                        pos.quantity * 100, ticker,
                    )
                except Exception:
                    pass
            del self._positions[ticker]
            return

        # Not in assignment zone — proceed with normal BTC escalation
        all_closed = True
        for pos in list(pos_list):
            if not await self._hard_exit_position(ticker, pos):
                all_closed = False
        if all_closed and ticker in self._positions:
            del self._positions[ticker]

    async def _hard_exit_position(self, ticker: str, pos: ZeroDTECCPosition) -> bool:
        slippage_step = settings.zero_dte_exit_slippage_step
        wait_seconds = settings.zero_dte_exit_wait_seconds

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

        for attempt in range(8):
            if attempt == 0 and real_ask and settings.sandbox_mode:
                current_price = real_ask
            elif attempt == 0:
                current_price = current_mid
            else:
                # Refresh price for later attempts
                fresh = await get_option_current_price(pos.contract)
                current_price = fresh if fresh else current_mid
            if current_price is None:
                current_price = pos.entry_premium
            escalation = attempt * slippage_step
            buy_price = round(current_price + escalation, 2)
            order = LimitOrder(action="BUY", totalQuantity=pos.quantity, lmtPrice=buy_price, tif="DAY", outsideRth=False)
            trade = ibkr.ib.placeOrder(pos.contract, order)
            await asyncio.sleep(1)
            filled = await self._wait_for_fill(trade, timeout=wait_seconds)
            if filled:
                exit_price = trade.orderStatus.avgFillPrice
                await self._log_status(ticker, "EOD_CLOSED", strike=pos.strike, entry_premium=pos.entry_premium,
                                       exit_premium=exit_price, cost_basis=pos.cost_basis,
                                       commission=pos.commission, quantity=pos.quantity)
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

        # Aggressive fallback
        current_price = await get_option_current_price(pos.contract)
        base_price = max(current_price or pos.entry_premium, 0.01)
        aggressive_price = round(base_price * 1.5, 2)
        order = LimitOrder(action="BUY", totalQuantity=pos.quantity, lmtPrice=aggressive_price, tif="DAY", outsideRth=False)
        trade = ibkr.ib.placeOrder(pos.contract, order)
        filled = await self._wait_for_fill(trade, timeout=30)
        if filled:
            exit_price = trade.orderStatus.avgFillPrice
            await self._log_status(ticker, "EOD_CLOSED", strike=pos.strike, entry_premium=pos.entry_premium,
                                   exit_premium=exit_price, cost_basis=pos.cost_basis,
                                   commission=pos.commission, quantity=pos.quantity)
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
            # If the call is essentially worthless (OTM, no bid), treat as EOD_CLOSED — will expire worthless
            last_price = await get_option_current_price(pos.contract)
            if last_price is not None and last_price <= 0.02:
                logger.warning(
                    "[0DTE-CC] %s $%.0f x%d: call worthless ($%.2f), logging EOD_CLOSED (expired OTM).",
                    ticker, pos.strike, pos.quantity, last_price,
                )
                await self._log_status(
                    ticker, "EOD_CLOSED", strike=pos.strike,
                    entry_premium=pos.entry_premium, exit_premium=0,
                    cost_basis=pos.cost_basis, commission=pos.commission,
                    quantity=pos.quantity,
                    notes=f"Hard exit: uncloseable OTM call (last_price=${last_price:.2f}), expired worthless.",
                )
                if ticker in self._positions:
                    try:
                        self._positions[ticker].remove(pos)
                    except ValueError:
                        pass
                    if not self._positions[ticker]:
                        del self._positions[ticker]
                return True
            else:
                logger.critical("[0DTE-CC] FAILED to close %s $%.0f x%d!", ticker, pos.strike, pos.quantity)
                await self._log_status(ticker, "FROZEN", strike=pos.strike, entry_premium=pos.entry_premium, exit_premium=0,
                                       cost_basis=pos.cost_basis, commission=pos.commission, quantity=pos.quantity,
                                       notes=f"Hard exit failed for ${pos.strike:.0f}. Manual intervention required.")
                return False

    async def _hard_exit_task(self, ticker: str) -> None:
        try:
            await self._hard_exit(ticker)
        except Exception as exc:
            logger.critical("[0DTE-CC] Hard exit CRASHED for %s: %s", ticker, exc, exc_info=True)

    async def _verify_no_ibkr_positions(self, ticker: str) -> bool:
        try:
            today_str = datetime.now(EASTERN).strftime("%Y%m%d")
            portfolio_items = ibkr.ib.portfolio()
            for item in portfolio_items:
                c = item.contract
                if c.secType != "OPT" or item.position >= 0:
                    continue
                if c.symbol != ticker or c.right != "C":
                    continue
                if c.lastTradeDateOrContractMonth != today_str:
                    continue
                logger.critical("[0DTE-CC] VERIFICATION FAILED: %s still has %d short %s $%.0fC in IBKR!",
                                ticker, abs(item.position), today_str, c.strike)
                return False
            return True
        except Exception as exc:
            logger.warning("[0DTE-CC] Portfolio verification failed for %s: %s", ticker, exc)
            return True

    def _log_trade_event(self, side: str, ticker: str, strike: float, quantity: int, fill_price: float, exec_id: str = "") -> None:
        try:
            trade_logger.info(json.dumps({"event": "zero_dte_cc.fill", "side": side, "ticker": ticker,
                                          "strike": strike, "quantity": quantity, "fill_price": fill_price, "exec_id": exec_id}))
        except Exception:
            pass

    async def _sweep_expired_rows(self) -> None:
        """
        Daily-reset sweep: close every OPEN row in zero_dte_cc_log whose
        trade_date has passed, booking the true P&L.

        Mirrors ``ZeroDTEEngine._sweep_expired_rows`` with the moneyness test
        inverted — a short CALL is ITM when the close is *above* the strike:

          - close <= strike → EOD_CLOSED (OTM, keep the full premium)
          - close  > strike → EXERCISED (shares called away at the strike)

        Runs once per day at the daily reset. A today-dated OPEN row is left
        alone, since its close is not final yet.

        Share counts are deliberately not touched here. ``_reconcile_underlyings``
        in strategy/monitor.py syncs ``underlyings`` against IBKR every wheel
        cycle and is authoritative; decrementing from a historical sweep as well
        would double-count whenever the two run over the same call-away.
        """
        today = date.today()
        rows = await db.run_query(
            """
            SELECT id, ticker, trade_date, strike_price, entry_premium,
                   cost_basis, quantity, commission
            FROM zero_dte_cc_log
            WHERE status = 'OPEN' AND trade_date < $1
            ORDER BY trade_date, ticker
            """,
            today,
        )

        if not rows:
            logger.info("[0DTE-CC] Sweep: no expired OPEN rows to close.")
            return

        logger.info("[0DTE-CC] Sweep: %d expired OPEN row(s) found — closing.", len(rows))

        import pandas as pd
        import yfinance as yf

        by_date: dict[date, list[dict]] = {}
        for row in rows:
            td = row["trade_date"]
            if isinstance(td, str):
                td = date.fromisoformat(td)
            by_date.setdefault(td, []).append(row)

        closed_exercised = 0
        closed_otm = 0
        skipped = 0

        for trade_date, date_rows in by_date.items():
            tickers = sorted({r["ticker"] for r in date_rows})
            try:
                data = await asyncio.to_thread(
                    lambda: yf.download(
                        " ".join(tickers),
                        start=trade_date.isoformat(),
                        end=(trade_date + timedelta(days=1)).isoformat(),
                        interval="1d", progress=False,
                    )
                )
            except Exception as exc:
                logger.warning(
                    "[0DTE-CC] Sweep: yfinance failed for %s — skipping %d row(s). %s",
                    trade_date, len(date_rows), exc,
                )
                skipped += len(date_rows)
                continue

            if data is None or len(data) == 0:
                logger.warning(
                    "[0DTE-CC] Sweep: yfinance returned no data for %s — skipping %d row(s).",
                    trade_date, len(date_rows),
                )
                skipped += len(date_rows)
                continue

            closes: dict[str, float] = {}
            if isinstance(data.columns, pd.MultiIndex):
                for t in tickers:
                    try:
                        if ("Close", t) in data.columns:
                            closes[t] = float(data[("Close", t)].iloc[-1])
                    except Exception:
                        pass
            else:
                try:
                    close_val = float(data["Close"].iloc[-1])
                    for t in tickers:
                        closes[t] = close_val
                except Exception:
                    pass

            if not closes:
                logger.warning("[0DTE-CC] Sweep: no close prices extracted for %s.", trade_date)
                skipped += len(date_rows)
                continue

            for row in date_rows:
                ticker = row["ticker"]
                close = closes.get(ticker)
                if close is None or math.isnan(close) or close <= 0:
                    logger.warning(
                        "[0DTE-CC] Sweep: no valid close for %s on %s — skipping row id=%s.",
                        ticker, trade_date, row["id"],
                    )
                    skipped += 1
                    continue

                strike = float(row["strike_price"])
                qty = int(row["quantity"] or 1)
                entry_prem = float(row["entry_premium"] or 0)
                comm = float(row["commission"] or 0)
                premium = entry_prem * 100 * qty

                if close > strike:
                    # ITM → shares called away at the strike. The option leg
                    # loses its intrinsic, but the share leg gains
                    # (strike - cost_basis), and the scanner only ever writes
                    # calls with strike >= cost_basis — so a call-away is a
                    # win, and booking the intrinsic alone would record a
                    # phantom loss. Both legs belong to this engine
                    # (see "P&L attribution" in STRATEGY.md).
                    cost_basis = float(row["cost_basis"] or 0)
                    intrinsic = (close - strike) * 100 * qty
                    share_gain = (strike - cost_basis) * 100 * qty if cost_basis else 0.0
                    pnl = round(premium + share_gain - comm, 2)
                    notes = (
                        f"EXERCISED by sweep: close=${close:.2f} > strike=${strike:.2f}, "
                        f"shares called away. premium=${premium:.2f} "
                        f"share_gain=${share_gain:.2f} (option intrinsic ${intrinsic:.2f})"
                    )
                    await db.execute(
                        "UPDATE zero_dte_cc_log SET status = 'EXERCISED', "
                        "exit_premium = $1, pnl = $2, closed_at = $3, notes = $4 WHERE id = $5",
                        round(close - strike, 4), pnl, self._sweep_close_ts(trade_date),
                        notes, row["id"],
                    )
                    logger.info(
                        "[0DTE-CC] Sweep: %s $%.0f x%d EXERCISED close=$%.2f → pnl=$%.2f",
                        ticker, strike, qty, close, pnl,
                    )
                    closed_exercised += 1
                else:
                    # OTM → expired worthless, keep the full premium.
                    pnl = round(premium - comm, 2)
                    await db.execute(
                        "UPDATE zero_dte_cc_log SET status = 'EOD_CLOSED', "
                        "exit_premium = 0, pnl = $1, closed_at = $2, "
                        "notes = $3 WHERE id = $4",
                        pnl, self._sweep_close_ts(trade_date),
                        f"OTM expiry (sweep): close=${close:.2f} <= strike=${strike:.2f}",
                        row["id"],
                    )
                    logger.info(
                        "[0DTE-CC] Sweep: %s $%.0f x%d OTM close=$%.2f → EOD_CLOSED pnl=$%.2f",
                        ticker, strike, qty, close, pnl,
                    )
                    closed_otm += 1

        logger.info(
            "[0DTE-CC] Sweep complete: %d EXERCISED, %d OTM, %d skipped (total %d).",
            closed_exercised, closed_otm, skipped, len(rows),
        )

    @staticmethod
    def _sweep_close_ts(trade_date: date) -> datetime:
        """Close timestamp for a swept row: that day's 16:00 ET, not now().

        A 0DTE contract settled on its trade_date. Stamping closed_at with the
        sweep's own wall clock would land the row in whatever window the
        reporting queries are slicing on today.
        """
        return datetime.combine(trade_date, time(16, 0), tzinfo=EASTERN)

    def _mark_progress(self) -> None:
        """
        Re-stamp the watchdog liveness clock mid-cycle. See the twin in
        zero_dte.py — the CC engine shares the same watchdog and the same
        exposure to false positives on slow cycles.
        """
        self._last_loop_at = asyncio.get_event_loop().time()

    async def _wait_for_fill(self, trade, timeout: float = 60) -> bool:
        self._mark_progress()
        try:
            return await wait_for_fill(trade, timeout)
        finally:
            self._mark_progress()

    async def _log_status(self, ticker: str, status: str, strike: float | None = None,
                          delta: float | None = None, entry_premium: float | None = None,
                          exit_premium: float | None = None, cost_basis: float | None = None,
                          notes: str | None = None, commission: float = 0.0, quantity: int = 1) -> None:
        today = date.today()
        try:
            if status in ("SKIPPED", "RESTRICTED", "FAILED", "OPEN"):
                await db.execute("""
                    INSERT INTO zero_dte_cc_log (trade_date, ticker, strike_price, delta_at_entry,
                        entry_premium, cost_basis, status, notes, opened_at, commission, quantity)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
                    ON CONFLICT (trade_date, ticker, strike_price) DO UPDATE SET
                        delta_at_entry = COALESCE(EXCLUDED.delta_at_entry, zero_dte_cc_log.delta_at_entry),
                        entry_premium = CASE 
                            WHEN zero_dte_cc_log.entry_premium IS NOT NULL AND EXCLUDED.entry_premium IS NOT NULL
                            THEN (zero_dte_cc_log.entry_premium * zero_dte_cc_log.quantity 
                                  + EXCLUDED.entry_premium * EXCLUDED.quantity) 
                                 / NULLIF(zero_dte_cc_log.quantity + EXCLUDED.quantity, 0)
                            ELSE COALESCE(EXCLUDED.entry_premium, zero_dte_cc_log.entry_premium)
                        END,
                        status = EXCLUDED.status, notes = EXCLUDED.notes,
                        opened_at = COALESCE(EXCLUDED.opened_at, zero_dte_cc_log.opened_at),
                        commission = zero_dte_cc_log.commission + COALESCE(EXCLUDED.commission, 0),
                        quantity = zero_dte_cc_log.quantity + COALESCE(EXCLUDED.quantity, 1)
                """, today, ticker, strike, delta, entry_premium, cost_basis, status, notes or "", datetime.now(EASTERN), commission, quantity)
            else:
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
                    await db.execute(
                        f"UPDATE zero_dte_cc_log SET {placeholders} WHERE trade_date = ${len(params) - 1} AND ticker = ${len(params)} AND strike_price = ${len(params) + 1}",
                        *params, strike,
                    )
                else:
                    await db.execute(
                        f"UPDATE zero_dte_cc_log SET {placeholders} WHERE trade_date = ${len(params) - 1} AND ticker = ${len(params)}",
                        *params,
                    )
        except Exception as exc:
            logger.error("[0DTE-CC] DB log (%s) failed for %s: %s", status, ticker, exc)


# Singleton
zero_dte_cc_engine = ZeroDTECCEngine()
