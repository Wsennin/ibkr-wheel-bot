"""
Wheel Strategy Orchestrator.

Coordinates all components of the wheel strategy:
1. Check earnings blacklist
2. Monitor existing positions
3. Sell Covered Calls on assigned shares
4. Sell Cash-Secured Puts on available cash
5. Record portfolio snapshots
"""

import asyncio
import logging
from datetime import date, timedelta

from config import settings
from ibkr.client import ibkr
from strategy.earnings import refresh_earnings_blacklist, get_blacklisted_tickers
from strategy.market_hours import is_market_open, time_until_market_open, is_weekend_or_holiday
from strategy.roll import check_rolls_and_profit_takes
from strategy.scanner import find_csp_candidate, find_cc_candidate, CandidateRejected
from strategy.orders import sell_option, OrderRejectedException
from strategy.wheel_capital import (
    check_affordable,
    fenced_zero_dte_tickers,
    get_wheel_capital,
    get_zero_dte_committed_today,
    max_affordable_spot,
    max_affordable_strike,
)
from strategy.monitor import (
    check_positions,
    check_ex_dividend_risk,
    get_tickers_with_shares,
    get_tickers_with_any_shares,
    get_open_position_tickers,
    record_portfolio_snapshot,
)
from strategy.utils import upsert_heartbeat
from strategy.wheel_rejections import PORTFOLIO_WIDE, record_wheel_rejections

logger = logging.getLogger("wheel")


def _annualized_roc(candidate) -> float:
    """Premium as an annualised return on the collateral it ties up.

    `mid * 100` premium against `strike * 100` collateral, scaled from DTE to a
    year. The 100s cancel; kept explicit because the reader is thinking in
    dollars, not per-share prices.

    This is the ranking key for CSP selection. Sorting by it rather than by
    screener order is what stops a slot going to a low-yield mega-cap
    when a far better-paid name was available in the same cycle.
    """
    collateral = candidate.strike * 100
    if collateral <= 0:
        return 0.0
    return (candidate.mid * 100) / collateral / max(candidate.dte, 1) * 365


class WheelEngine:
    """Main wheel strategy engine."""

    def __init__(self) -> None:
        self._running = False
        self._cycle_count = 0
        self._consecutive_failures = 0
        self._circuit_broken = False
        self._circuit_break_threshold = 5  # consecutive failures before entering degraded mode
        # Skip accounting, tallied in memory and flushed once per cycle.
        # Keyed (ticker, engine, category) -> {"count", "last_reason"}.
        self._rejections: dict[tuple[str, str, str], dict] = {}
        # Over-budget alerting runs at 5-minute cadence, ~78 cycles a day. Track
        # the last overage bucket ($10k granularity) so a book that sits far over
        # budget for weeks produces a handful of messages, not thousands.
        # None = not currently over budget.
        self._over_budget_bucket: int | None = None

    async def run(self) -> None:
        """
        Start the wheel strategy loop.
        Runs continuously until stopped.
        """
        self._running = True
        logger.info("=" * 60)
        logger.info("WHEEL ENGINE STARTED")
        logger.info("  Watchlist:       %s", settings.wheel_tickers)
        logger.info("  DTE range:       %d-%d days", settings.target_dte_min, settings.target_dte_max)
        logger.info("  Target delta:    CSP=%.2f, CC=%.2f", settings.target_delta_csp, settings.target_delta_cc)
        logger.info("  Min premium:     $%.2f", settings.min_premium)
        logger.info("  Max positions:   %d", settings.max_positions)
        logger.info("  Loop interval:   %d seconds", settings.loop_interval_seconds)
        if settings.wheel_budget_enforced:
            cap = settings.wheel_max_capital * settings.wheel_max_position_pct
            logger.info(
                "  Capital budget:  $%s (max $%s/position, %.0f%%)",
                f"{settings.wheel_max_capital:,.0f}", f"{cap:,.0f}",
                settings.wheel_max_position_pct * 100,
            )
            logger.info(
                "  Derived limits:  max strike $%.0f, max spot $%.0f, ~%d slots",
                max_affordable_strike(cap), max_affordable_spot(cap),
                int(settings.wheel_max_capital // cap) if cap else 0,
            )
        else:
            logger.warning("  Capital budget:  DISABLED (wheel_budget_enforced=false)")
        logger.info("=" * 60)

        # Initial earnings check
        await self._refresh_earnings()

        while self._running:
            await upsert_heartbeat("wheel")

            # Gate on market hours
            if not is_market_open():
                wait_secs = time_until_market_open()
                if is_weekend_or_holiday():
                    # Weekend/holiday: sleep up to 1 hour between checks
                    sleep_time = min(wait_secs, 3600)
                    logger.info("Market CLOSED (weekend/holiday). Next open in %.1f hours. Sleeping %d s ...",
                                wait_secs / 3600, sleep_time)
                elif wait_secs > 3600:
                    # Weekday pre-market (early AM): sleep up to 1 hour
                    sleep_time = min(wait_secs, 3600)
                    logger.info("Market CLOSED (pre-market). Next open in %.1f hours. Sleeping %d s ...",
                                wait_secs / 3600, sleep_time)
                else:
                    # Weekday after-hours: check every 10 minutes
                    sleep_time = min(wait_secs, 600)
                    logger.info("Market CLOSED. Next open in %d min. Sleeping %d s ...",
                                wait_secs // 60, sleep_time)
                await asyncio.sleep(sleep_time)
                continue

            self._cycle_count += 1
            logger.info("─" * 60)
            logger.info("CYCLE %d starting ...", self._cycle_count)

            try:
                await self._run_cycle()
                self._consecutive_failures = 0
                self._circuit_broken = False
            except Exception as exc:
                self._consecutive_failures += 1
                logger.error(
                    "Cycle %d FAILED with error: %s (consecutive failures: %d)",
                    self._cycle_count, exc, self._consecutive_failures,
                )

                if self._consecutive_failures >= self._circuit_break_threshold and not self._circuit_broken:
                    self._circuit_broken = True
                    logger.critical(
                        "CIRCUIT BREAKER TRIPPED after %d consecutive failures. "
                        "Entering degraded mode — will sleep 10 minutes between retries.",
                        self._consecutive_failures,
                    )
                    try:
                        from notifier import notify, AlertLevel
                        asyncio.create_task(notify(
                            "\U0001f6ab CIRCUIT BREAKER: "
                            f"{self._consecutive_failures} consecutive engine failures. "
                            "Entering degraded mode with 10-min retry interval.",
                            AlertLevel.CRITICAL,
                        ))
                    except Exception:
                        pass

            if self._running:
                sleep_time = settings.loop_interval_seconds
                if self._circuit_broken:
                    sleep_time = 600  # 10 minutes in degraded mode
                    logger.warning(
                        "Degraded mode: sleeping %d seconds instead of %d.",
                        sleep_time, settings.loop_interval_seconds,
                    )
                logger.info("Cycle %d complete. Sleeping %d seconds ...",
                            self._cycle_count, sleep_time)
                await asyncio.sleep(sleep_time)

    async def stop(self) -> None:
        """Signal the engine to stop."""
        self._running = False
        logger.info("Wheel engine stop requested.")

    async def _run_cycle(self) -> None:
        """Execute one full cycle of the wheel strategy."""

        # Step 1: Monitor existing positions (expirations, assignments)
        logger.info("STEP 1: Checking existing positions ...")
        await check_positions()

        # Step 1b: Check ex-dividend risk on open CCs
        at_risk = await check_ex_dividend_risk()
        if at_risk:
            await self._handle_ex_dividend_risk(at_risk)

        # Step 2: Rolls and profit takes
        logger.info("STEP 2: Checking for rolls and profit takes ...")
        await check_rolls_and_profit_takes()

        # Step 3: Record portfolio snapshot
        logger.info("STEP 3: Recording portfolio snapshot ...")
        await record_portfolio_snapshot()

        # Step 4: Get available cash and determine capacity
        available_cash = await self._get_available_cash()
        open_tickers = await get_open_position_tickers()
        current_position_count = len(open_tickers)
        capital = await self._get_capital()

        logger.info(
            "Account state: cash=$%.2f, open_positions=%d/%d | %s",
            available_cash, current_position_count, settings.max_positions, capital,
        )
        await self._report_over_budget(capital)

        # Step 5: Sell Covered Calls on assigned shares.
        # Not subject to max_positions OR the capital budget — a CC on shares we
        # already own consumes no cash and reduces risk; capping it leaves
        # assigned shares uncovered. This ordering is load-bearing while the book
        # is over budget: covered calls are then the only thing still earning.
        logger.info("STEP 4: Checking for Covered Call opportunities ...")
        await self._sell_covered_calls(open_tickers)

        # Step 6: Sell Cash-Secured Puts (recount — CC fills mutate open_tickers)
        #
        # Budget first, position count second. The budget is the real constraint
        # at $50k and short-circuits before any IBKR chain request; max_positions
        # is now only a backstop against many small positions.
        min_viable = settings.wheel_min_stock_price * 100  # cheapest CSP the screener can yield
        if capital.remaining < min_viable:
            logger.info(
                "Wheel budget committed ($%.0f of $%.0f). No new CSPs this cycle.",
                capital.total, capital.budget,
            )
            self._tally_skip(
                PORTFOLIO_WIDE, "csp", "budget_exhausted",
                f"${capital.total:,.0f} of ${capital.budget:,.0f} committed — CSP step skipped",
            )
        elif len(open_tickers) >= settings.max_positions:
            logger.info("Max positions reached (%d). No new CSPs this cycle.", settings.max_positions)
            # Portfolio-wide, not per-ticker: this short-circuits the whole CSP
            # step before any ticker is evaluated, so without recording it here
            # the panel would show nothing at all for CSPs and read as "the
            # engine never looked" rather than "the portfolio is full".
            self._tally_skip(
                PORTFOLIO_WIDE, "csp", "max_positions",
                f"at max_positions ({settings.max_positions}) — CSP step skipped",
            )
        else:
            logger.info("STEP 5: Checking for Cash-Secured Put opportunities ...")
            await self._sell_cash_secured_puts(available_cash, open_tickers, capital)

        # Persist why nothing happened, before the next cycle overwrites the
        # reasoning. Runs after both the CC and CSP steps so one flush covers
        # the whole cycle.
        await self._flush_skips()

        # Refresh earnings every 10 cycles
        if self._cycle_count % 10 == 0:
            await self._refresh_earnings()

    async def _get_open_cc_tickers(self) -> set[str]:
        """Get tickers that have an OPEN wheel CC (CALL) position — NOT CSPs."""
        try:
            from db.connection import db
            rows = await db.run_query(
                "SELECT DISTINCT ticker FROM positions WHERE status = 'OPEN' AND option_type = 'CALL'"
            )
            return {row["ticker"] for row in rows} if rows else set()
        except Exception:
            return set()

    async def _get_zero_dte_cc_open_tickers(self) -> set[str]:
        """Get tickers that have an OPEN 0DTE CC position today."""
        try:
            from db.connection import db
            today = date.today()
            rows = await db.run_query(
                "SELECT DISTINCT ticker FROM zero_dte_cc_log WHERE trade_date = $1 AND status = 'OPEN'",
                today,
            )
            return {row["ticker"] for row in rows} if rows else set()
        except Exception:
            return set()

    async def _sell_covered_calls(self, open_tickers: set[str]) -> None:
        """Sell covered calls on any shares we hold from assignment."""
        from db.connection import db

        shares_held = await get_tickers_with_shares()

        # Cover any shares we hold, regardless of today's screener output — but never
        # touch the 0DTE ETFs. The fence is unconditional: with 0DTE parked those
        # shares belong to nobody, which is not the same as belonging to the wheel.
        zero_dte_set = fenced_zero_dte_tickers()
        shares_held = {
            t: info for t, info in shares_held.items()
            if t not in zero_dte_set
        }

        if not shares_held:
            logger.info("No shares held — no CC opportunities.")
            return

        # Only skip CC selling if a wheel CC (CALL) is already open.
        # Open PUT (CSP) positions on the same ticker are fine — a CSP and CC
        # can coexist; they're separate strategies on separate share lots.
        wheel_cc_open = await self._get_open_cc_tickers()
        zero_dte_cc_open = await self._get_zero_dte_cc_open_tickers()
        cc_tickers = wheel_cc_open | zero_dte_cc_open

        blacklisted = await get_blacklisted_tickers()
        today = date.today()

        for ticker, info in shares_held.items():
            if ticker in cc_tickers:
                logger.info("  %s — already has open position, skipping CC.", ticker)
                self._tally_skip(ticker, "cc", "cc_open", "covered call already open")
                continue

            if ticker in blacklisted:
                logger.info("  %s — blacklisted (earnings), skipping CC.", ticker)
                self._tally_skip(ticker, "cc", "earnings", "earnings blackout window")
                continue

            # Ex-dividend lockout: don't re-sell CC until after ex-date passes
            lockout = info.get("ex_div_lockout")
            if lockout and lockout >= today:
                logger.info("  %s — ex-dividend lockout until %s, skipping CC.", ticker, lockout)
                self._tally_skip(ticker, "cc", "ex_div_lockout",
                                 f"ex-dividend lockout until {lockout}")
                continue

            lots = info["shares"] // 100
            if lots < 1:
                # Was a bare `continue` with no log at all — the one skip that
                # left no trace anywhere.
                logger.info("  %s — only %d shares (<1 lot), skipping CC.",
                            ticker, info["shares"])
                self._tally_skip(ticker, "cc", "below_one_lot",
                                 f"{info['shares']} shares — under one 100-share lot")
                continue

            logger.info("  %s — %d shares held (cost basis $%.2f), scanning for CC ...",
                        ticker, info["shares"], info["cost_basis"])

            from strategy.roll import _get_cost_basis
            campaign_cost_basis = await _get_cost_basis(ticker)

            # ── Recovery CC Delta (self-improving) ──
            # Use a potentially more aggressive delta for CCs on assigned shares
            # to accelerate cost-basis reduction.
            _original_cc_delta = settings.target_delta_cc
            try:
                recovery_delta = getattr(settings, 'wheel_assignment_recovery_delta', None)
                if recovery_delta is not None:
                    settings.target_delta_cc = recovery_delta
                    logger.debug("  %s — using recovery CC delta %.2f (vs normal %.2f)",
                                 ticker, recovery_delta, _original_cc_delta)
            except Exception:
                pass

            try:
                candidate = await find_cc_candidate(ticker, campaign_cost_basis)
            finally:
                # Always restore the original delta
                settings.target_delta_cc = _original_cc_delta
            if candidate:
                try:
                    trade = await sell_option(candidate)
                    if trade:
                        open_tickers.add(ticker)
                        logger.info("  %s — CC SOLD successfully.", ticker)
                    else:
                        logger.warning("  %s — CC order not filled.", ticker)
                        self._tally_skip(ticker, "cc", "not_filled",
                                         "order placed but never filled")
                except OrderRejectedException:
                    logger.warning("  %s — CC order REJECTED by IBKR.", ticker)
                    from strategy.market_hours import next_trading_day
                    cooldown_date = next_trading_day()
                    await db.execute(
                        "UPDATE campaigns SET cooldown_until = $1 WHERE ticker = $2 AND status = 'ACTIVE'",
                        cooldown_date, ticker,
                    )
                    logger.info("  %s — cooldown set until %s.", ticker, cooldown_date)
                    self._tally_skip(ticker, "cc", "order_rejected",
                                     f"IBKR rejected the order; cooldown until {cooldown_date}")
            else:
                logger.info("  %s — no suitable CC found.", ticker)
                self._tally_skip(ticker, "cc", "no_candidate",
                                 "no strike met the delta/premium rules")

    async def _sell_cash_secured_puts(self, available_cash: float, open_tickers: set[str],
                                      capital) -> None:
        """Sell cash-secured puts on watchlist tickers, best use of capital first.

        Two passes rather than one greedy loop. The old version scanned tickers
        in screener order and sold the first one it could afford, which made
        *iteration order the allocator*: with four slots and a binding budget,
        whichever name the screener happened to rank first took the capital
        regardless of what it paid.

        Pass 1 prices every eligible candidate (bounded by
        `wheel_max_scans_per_cycle`); pass 2 ranks by annualised ROC and fills
        best-first.
        """
        from db.connection import db

        blacklisted = await get_blacklisted_tickers()
        current_count = len(open_tickers)

        # Get tickers under T+1 settlement cooldown
        today = date.today()
        cooldown_rows = await db.run_query(
            "SELECT ticker FROM campaigns WHERE status = 'ACTIVE' AND cooldown_until >= $1",
            today,
        )
        cooldown_tickers = {row["ticker"] for row in cooldown_rows} if cooldown_rows else set()
        if cooldown_tickers:
            logger.info("Tickers under T+1 cooldown (skipping CSP): %s", cooldown_tickers)

        # Tickers holding assigned shares belong to the CC step — never double up on them
        share_tickers = await get_tickers_with_any_shares()

        zero_dte_set = fenced_zero_dte_tickers()

        # Cheap price pre-filter, so a name that provably cannot fit the cap
        # never costs an option-chain fetch. Advisory: these are yesterday's
        # yfinance prices and have been seen to disagree sharply with IBKR, so a
        # ticker absent from the map is NOT excluded — including the whole
        # fallback-watchlist path. The authoritative check is on the real strike.
        max_strike = max_affordable_strike(capital.per_position_cap)
        max_spot = max_affordable_spot(capital.per_position_cap)
        prices = settings.wheel_ticker_prices
        too_expensive = frozenset(
            t for t, p in prices.items() if max_spot and p > max_spot
        )

        eligible = self._csp_eligibility(
            settings.wheel_tickers, open_tickers, blacklisted,
            zero_dte_set, cooldown_tickers, share_tickers, too_expensive,
        )

        held_skipped = share_tickers & set(settings.wheel_tickers)
        if held_skipped:
            logger.info("Tickers holding shares (CC territory, skipping CSP): %s", held_skipped)

        if not eligible:
            logger.info("No eligible tickers for CSP (all have positions, are blacklisted, or cooling down).")
            return

        logger.info("Eligible tickers for CSP: %s", eligible)

        # Cash ceiling: the cash-account limit, separate from the wheel budget.
        # A position must clear BOTH — the budget can have room while settled
        # cash has not caught up from a T+1 close. The reserve applies to the
        # original settled balance, not a shrinking loop variable.
        #
        # Subtracting 0DTE's committed collateral makes this honest: the wheel
        # takes SettledCash * 0.90 and 0DTE takes (SettledCash - buffer) * 0.75
        # off the same balance, neither seeing the other, together claiming
        # more than the whole account.
        usable_cash = available_cash * (1 - settings.cash_reserve_pct)
        try:
            usable_cash -= await get_zero_dte_committed_today()
        except Exception as exc:
            logger.error("Could not read 0DTE committed cash (proceeding without): %s", exc)
        committed = 0.0

        # ── Pass 1: price every eligible candidate, bounded ────────────────
        evaluated = []
        scans = 0
        for ticker in eligible:
            if scans >= settings.wheel_max_scans_per_cycle:
                self._tally_skip(
                    ticker, "csp", "scan_budget",
                    f"per-cycle scan limit ({settings.wheel_max_scans_per_cycle}) reached",
                )
                continue

            try:
                candidate = await asyncio.wait_for(
                    find_csp_candidate(ticker, max_strike),
                    timeout=settings.wheel_scan_timeout,
                )
            except CandidateRejected as rej:
                # Rejected before any chain request — costs nothing, so it does
                # not count against the scan budget.
                self._tally_skip(ticker, "csp", rej.category, rej.reason)
                continue
            except asyncio.TimeoutError:
                # A hung IBKR chain request must not stall the 5-minute cycle.
                # The awaits have no timeout of their own.
                logger.warning("  %s — chain scan exceeded %.0fs, skipping.",
                               ticker, settings.wheel_scan_timeout)
                self._tally_skip(
                    ticker, "csp", "scan_timeout",
                    f"chain scan exceeded {settings.wheel_scan_timeout:.0f}s",
                )
                scans += 1
                continue

            scans += 1
            if candidate is None:
                self._tally_skip(ticker, "csp", "no_candidate",
                                 "no strike met the delta/premium rules")
                continue

            # Authoritative per-position check, on the real strike rather than a
            # stale screener price.
            cash_needed = candidate.strike * 100
            if cash_needed > capital.per_position_cap:
                self._tally_skip(
                    ticker, "csp", "position_cap",
                    f"${cash_needed:,.0f} collateral exceeds the "
                    f"${capital.per_position_cap:,.0f} per-position cap",
                )
                continue

            evaluated.append(candidate)

        if not evaluated:
            logger.info("No affordable CSP candidates this cycle.")
            return

        # ── Pass 2: rank by capital efficiency, fill best-first ────────────
        # Primary: annualised return on collateral. Tie-break on lower
        # collateral, which leaves headroom for another of only ~4 slots; then
        # on ticker, so the ordering is deterministic under test.
        evaluated.sort(key=lambda c: (-_annualized_roc(c), c.strike, c.ticker))
        logger.info(
            "CSP candidates by annualised ROC: %s",
            ", ".join(f"{c.ticker} {_annualized_roc(c):.1%} (${c.strike * 100:,.0f})"
                      for c in evaluated),
        )

        for candidate in evaluated:
            ticker = candidate.ticker
            if current_count >= settings.max_positions:
                logger.info("Max positions reached. Stopping CSP fills.")
                self._tally_skip(
                    PORTFOLIO_WIDE, "csp", "max_positions",
                    f"at max_positions ({settings.max_positions}) — remaining candidates skipped",
                )
                break

            cash_needed = candidate.strike * 100
            ok, category, reason = check_affordable(
                capital, candidate.strike, 1, usable_cash - committed,
            )
            if not ok:
                logger.info("  %s — %s", ticker, reason)
                self._tally_skip(ticker, "csp", category, reason)
                # `continue`, not `break`: a cheaper candidate further down the
                # ranking may still fit what is left.
                continue

            try:
                trade = await sell_option(candidate)
                if trade:
                    available_cash -= cash_needed
                    committed += cash_needed
                    capital.remaining = max(0.0, capital.remaining - cash_needed)
                    capital.total += cash_needed
                    capital.per_ticker[ticker] = capital.per_ticker.get(ticker, 0.0) + cash_needed
                    current_count += 1
                    open_tickers.add(ticker)
                    logger.info(
                        "  %s — CSP SOLD ($%.0f collateral, %.1f%% annualised). "
                        "Budget left: $%.0f",
                        ticker, cash_needed, _annualized_roc(candidate) * 100,
                        capital.remaining,
                    )
                else:
                    logger.warning("  %s — CSP order not filled.", ticker)
                    self._tally_skip(ticker, "csp", "not_filled",
                                     "order was placed but never filled")
            except OrderRejectedException:
                logger.warning("  %s — CSP order REJECTED by IBKR.", ticker)
                from strategy.market_hours import next_trading_day
                cooldown_date = next_trading_day()
                await db.execute(
                    "UPDATE campaigns SET cooldown_until = $1 WHERE ticker = $2 AND status = 'ACTIVE'",
                    cooldown_date, ticker,
                )
                logger.info("  %s — cooldown set until %s.", ticker, cooldown_date)
                self._tally_skip(ticker, "csp", "order_rejected",
                                 f"IBKR rejected the order; cooldown until {cooldown_date}")

    async def _handle_ex_dividend_risk(self, at_risk: list[dict]) -> None:
        """
        Defensively close ITM covered calls before ex-dividend dates
        to avoid unpredictable early assignment.
        Sets ex_div_lockout to block immediate CC re-selling on the same day.
        """
        from strategy.roll import _buy_to_close, _get_option_market_price

        logger.warning(
            "Ex-dividend risk: %d CC(s) are ITM with ex-date tomorrow. Closing defensively.",
            len(at_risk),
        )

        tomorrow = date.today() + timedelta(days=1)

        for pos in at_risk:
            ticker = pos["ticker"]
            strike = float(pos["strike_price"])

            try:
                price = await _get_option_market_price(
                    pos["ib_contract_id"], ticker, pos["expiration"], strike, "CALL"
                )
            except Exception as exc:
                logger.error("  Failed to get price for %s CC: %s", ticker, exc)
                continue

            if price is None:
                logger.warning("  Cannot price %s CC $%.2f — skipping defensive close.", ticker, strike)
                continue

            closed = await _buy_to_close(
                pos["id"], ticker, pos["ib_contract_id"],
                pos["expiration"], strike, "CALL", price
            )
            if closed:
                logger.info("  Defensively CLOSED %s CC $%.2f before ex-dividend.", ticker, strike)
                # Set ex-dividend lockout so _sell_covered_calls won't immediately re-sell
                from db.connection import db
                await db.execute(
                    "UPDATE underlyings SET ex_div_lockout = $1 WHERE ticker = $2",
                    tomorrow, ticker,
                )
                logger.info("  %s ex_div_lockout set until %s.", ticker, tomorrow)
            else:
                logger.warning("  Failed to close %s CC $%.2f — early assignment possible.", ticker, strike)

    async def _get_available_cash(self) -> float:
        """
        Get SETTLED cash available for new trades (T+1 aware).
        In a cash account, unsettled funds cannot be used for new CSPs.
        """
        return await ibkr.get_settled_cash()

    async def _get_capital(self):
        """Current wheel capital against its budget.

        With `wheel_budget_enforced=False` the budget is reported as effectively
        infinite, so every downstream check passes and behaviour reverts to
        pre-budget. That is the kill switch — one env var and a restart, no code
        change — and it is why the checks are written as comparisons against
        `capital` rather than guarded by `if enforced` at each site.
        """
        zero_dte = fenced_zero_dte_tickers()
        budget = settings.wheel_max_capital if settings.wheel_budget_enforced else float("inf")
        return await get_wheel_capital(zero_dte, budget=budget)

    async def _report_over_budget(self, capital) -> None:
        """Alert when the book sits above budget — once per $10k of overage.

        This is the expected state for weeks after the budget is first applied
        to an existing book, at 78 cycles a day. Bucketing the overage means the
        operator gets a message when the situation materially changes and
        silence while it merely persists.
        """
        if not capital.over_budget:
            if self._over_budget_bucket is not None:
                logger.info("Wheel capital back within budget ($%.0f).", capital.total)
                self._over_budget_bucket = None
            return

        bucket = int(capital.overage // 10_000)
        if bucket == self._over_budget_bucket:
            return
        self._over_budget_bucket = bucket

        msg = (
            f"Wheel over capital budget: ${capital.total:,.0f} committed against "
            f"${capital.budget:,.0f} (over by ${capital.overage:,.0f}). "
            f"CSP entries are paused; covered calls, rolls and profit-takes continue. "
            f"Nothing will be force-closed — the book decays as positions expire."
        )
        logger.warning(msg)
        try:
            from notifier import notify, AlertLevel
            await notify(msg, AlertLevel.WARNING)
        except Exception as exc:  # never let an alert take down the cycle
            logger.error("Could not send over-budget notification: %s", exc)

    async def _refresh_earnings(self) -> None:
        """Refresh the earnings blacklist."""
        logger.info("Refreshing earnings blacklist ...")
        try:
            await refresh_earnings_blacklist()
        except Exception as exc:
            logger.error("Earnings refresh failed: %s", exc)

    # ── Skip accounting ───────────────────────────────────────────────────
    #
    # Every reason a CC or CSP did NOT happen is tallied and persisted. Tallied
    # in memory and flushed once per cycle so a 5-minute cadence over ~10
    # tickers becomes a handful of counter bumps rather than hundreds of rows.
    # See strategy/wheel_rejections.py for the category lists and the writer.

    def _tally_skip(self, ticker: str, engine: str, category: str, reason: str) -> None:
        entry = self._rejections.setdefault(
            (ticker, engine, category), {"count": 0, "last_reason": reason})
        entry["count"] += 1
        entry["last_reason"] = reason

    def _csp_eligibility(self, wheel_tickers, open_tickers, blacklisted,
                         zero_dte_set, cooldown_tickers, share_tickers,
                         too_expensive=frozenset()) -> list[str]:
        """Which watchlist tickers can take a CSP — and why the rest cannot.

        Was a list comprehension AND-ing five conditions, which discarded the
        reason by construction. A loop keeps it. Because the conditions are
        AND-ed, a ticker is excluded if ANY matches, so first-match-wins picks
        only which reason gets RECORDED — it cannot change the eligible set.
        `tests/unit/test_wheel_rejections.py` pins that against the original
        comprehension.

        Ordered most-structural to most-transient, so IWM reads as "belongs to
        the 0DTE engine" rather than the incidental "already has a position" it
        would otherwise hit first. `price_too_high` sits with the structural
        checks: a name too expensive for the per-position cap is not a passing
        condition, it is one that will hold all week.
        """
        checks = (
            ("zero_dte_ticker", zero_dte_set, "0DTE ETF — fenced out of the wheel"),
            ("holds_shares", share_tickers, "holding assigned shares — covered-call territory"),
            ("price_too_high", too_expensive, "share price too high for the per-position cap"),
            ("earnings", blacklisted, "earnings blackout window"),
            ("cooldown", cooldown_tickers, "T+1 settlement cooldown"),
            ("open_position", open_tickers, "an option position is already open"),
        )

        eligible = []
        for t in wheel_tickers:
            for category, excluded, reason in checks:
                if t in excluded:
                    self._tally_skip(t, "csp", category, reason)
                    break
            else:
                eligible.append(t)
        return eligible

    @staticmethod
    def _skip_digest(counts: dict) -> str:
        """Compact 'category=count' summary of a batch, for the log."""
        totals: dict[str, int] = {}
        for (_, _, category), data in counts.items():
            totals[category] = totals.get(category, 0) + data["count"]
        return ", ".join(f"{c}={n}" for c, n in
                         sorted(totals.items(), key=lambda kv: -kv[1])) or "none"

    async def _flush_skips(self) -> None:
        """Persist and clear the pending tallies. Never raises into the loop."""
        if not self._rejections:
            return
        # Swap first: a slow or failing write must not lose the next cycle's
        # tallies, and must not double-count these if it partially succeeded.
        pending, self._rejections = self._rejections, {}
        try:
            await record_wheel_rejections(date.today(), pending)
            logger.info("Wheel skips this cycle: %s", self._skip_digest(pending))
        except Exception as exc:
            logger.error("Could not flush wheel skip tallies: %s", exc)


# Singleton instance
engine = WheelEngine()
