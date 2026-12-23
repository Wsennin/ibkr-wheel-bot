"""
Position monitoring module.

Monitors open positions for:
- Expiration (worthless expiry = profit)
- Assignment (CSP assigned = shares acquired)
- Exercise (CC exercised = shares called away)
- Ex-dividend early assignment risk on CCs
"""

import logging
import json
from datetime import date, datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor

import yfinance as yf
from ib_insync import Stock

from config import settings
from db.connection import db
from ibkr.client import ibkr
from notifier import notify, AlertLevel

logger = logging.getLogger("wheel.monitor")
trade_logger = logging.getLogger("trade")

_executor = ThreadPoolExecutor(max_workers=2)


async def check_positions() -> None:
    """
    Main monitoring loop entry point.
    Checks all OPEN positions and updates their status based on
    current portfolio state from IBKR.
    """
    logger.info("Checking open positions ...")

    # Get current portfolio from IBKR (one API call — reused for reconciliation)
    portfolio = await ibkr.ib.reqPositionsAsync()
    portfolio_items = ibkr.ib.portfolio()
    portfolio_by_conid = {item.contract.conId: item for item in portfolio_items}
    portfolio_con_ids = set(portfolio_by_conid)

    # Get current stock positions (must be before reconciliation — used by _reconcile_underlyings)
    stock_positions = {
        pos.contract.symbol: pos.position
        for pos in ibkr.ib.positions()
        if pos.contract.secType == "STK"
    }

    # Reconcile: import any IBKR positions missing from the DB
    await _reconcile_positions(portfolio_items)

    # Reconcile: cross-check underlyings (shares held) against IBKR stock portfolio
    await _reconcile_underlyings(stock_positions)

    open_positions = await _get_open_positions()
    if not open_positions:
        logger.info("No open positions to monitor.")
        return

    logger.info("Found %d open position(s) to check.", len(open_positions))

    for pos in open_positions:
        await _check_single_position(pos, portfolio_by_conid, stock_positions)


def quantity_drift(db_contracts: int, ibkr_position: float | None) -> int | None:
    """Contracts IBKR holds beyond the DB. None when they agree.

    Positive = IBKR is short MORE contracts than the row records (understated
    collateral — the dangerous direction). Negative = IBKR holds fewer (the row
    overstates collateral; usually a partial close or a manual buy-to-close).

    Kept pure so the decision is testable without a DB or an IB connection.
    """
    if ibkr_position is None:
        return None
    ibkr_contracts = int(round(abs(float(ibkr_position))))
    if ibkr_contracts == db_contracts:
        return None
    return ibkr_contracts - db_contracts


async def _reconcile_contract_quantity(pos: dict, item) -> int:
    """Compare the DB contract count with IBKR's live position size.

    `_reconcile_positions()` only imports conIds that are *entirely* missing
    from the DB. A contract that is tracked with the wrong quantity is invisible
    to it. This happens when IBKR fills a retry the bot had already written off:
    the row says 1, IBKR holds 2, every other check passes, and the wheel
    under-reports its collateral.

    Returns the contract count to use for this cycle's expiry/assignment
    decisions (DB count, corrected in place when IBKR holds more).
    """
    position_id = pos["id"]
    ticker = pos["ticker"]
    option_type = pos["option_type"]
    strike = float(pos["strike_price"])
    expiration = pos["expiration"]
    db_contracts = int(pos.get("contracts", 1) or 1)

    drift = quantity_drift(db_contracts, item.position)
    if not drift:
        return db_contracts

    ibkr_contracts = db_contracts + drift

    if drift > 0:
        # Understated collateral. Auto-heal: the broker is the source of truth
        # and the extra contract is a real short obligation with real premium.
        premium_per_contract = abs(float(item.averageCost or 0.0))
        new_premium = round(premium_per_contract * ibkr_contracts, 2)

        logger.warning(
            "CONTRACT QUANTITY MISMATCH: position %d (%s %s $%.2f exp %s) — "
            "DB says %d contract(s), IBKR holds %d. Updating DB to %d "
            "(collateral $%.0f -> $%.0f).",
            position_id, ticker, option_type, strike, expiration,
            db_contracts, ibkr_contracts, ibkr_contracts,
            strike * 100 * db_contracts, strike * 100 * ibkr_contracts,
        )

        await db.execute(
            "UPDATE positions SET contracts = $1, premium_received = $2, "
            "notes = COALESCE(notes, '') || $3, updated_at = NOW() WHERE id = $4",
            ibkr_contracts, new_premium,
            f" | contracts reconciled {db_contracts}->{ibkr_contracts} from IBKR "
            f"@ {datetime.now(timezone.utc).isoformat(timespec='minutes')}",
            position_id,
        )

        campaign_rows = await db.run_query(
            "SELECT campaign_id FROM positions WHERE id = $1", position_id
        )
        if campaign_rows and campaign_rows[0]["campaign_id"]:
            await db.execute(
                "UPDATE campaigns SET total_premium_received = "
                "total_premium_received + $1 WHERE id = $2",
                round(premium_per_contract * drift, 2),
                campaign_rows[0]["campaign_id"],
            )

        await db.execute(
            "INSERT INTO trade_log (position_id, ticker, event_type, details) "
            "VALUES ($1, $2, $3, $4)",
            position_id, ticker, "INFO",
            json.dumps({
                "event": "reconcile_contract_quantity",
                "db_contracts": db_contracts,
                "ibkr_contracts": ibkr_contracts,
                "premium_per_contract": premium_per_contract,
                "strike": strike,
                "expiration": str(expiration),
                "collateral_delta": strike * 100 * drift,
            }),
        )

        await notify(
            f"\u26a0\ufe0f CONTRACT MISMATCH: {ticker} {option_type} ${strike:.0f} "
            f"exp {expiration} — DB had {db_contracts}, IBKR holds {ibkr_contracts}. "
            f"DB corrected; ${strike * 100 * drift:,.0f} of collateral was unaccounted for.",
            AlertLevel.WARNING,
        )
        return ibkr_contracts

    # IBKR holds fewer than the row claims. Do NOT shrink it automatically:
    # that silently rewrites P&L for a close the bot never placed. Flag once
    # and leave the row for manual review — same philosophy as a position that
    # vanishes from the portfolio before expiration.
    already_flagged = await db.run_query(
        "SELECT 1 FROM trade_log WHERE position_id = $1 "
        "AND details->>'event' = 'contract_shortfall' LIMIT 1",
        position_id,
    )
    log = logger.debug if already_flagged else logger.error
    log(
        "CONTRACT QUANTITY MISMATCH: position %d (%s %s $%.2f exp %s) — DB says "
        "%d contract(s), IBKR holds %d. Row left OPEN for manual review.",
        position_id, ticker, option_type, strike, expiration,
        db_contracts, ibkr_contracts,
    )
    if not already_flagged:
        await db.execute(
            "INSERT INTO trade_log (position_id, ticker, event_type, details) "
            "VALUES ($1, $2, $3, $4)",
            position_id, ticker, "ERROR",
            json.dumps({
                "event": "contract_shortfall",
                "db_contracts": db_contracts,
                "ibkr_contracts": ibkr_contracts,
                "strike": strike,
                "expiration": str(expiration),
            }),
        )
        await notify(
            f"\U0001f534 CONTRACT SHORTFALL: {ticker} {option_type} ${strike:.0f} "
            f"exp {expiration} — DB says {db_contracts} contract(s), IBKR holds "
            f"{ibkr_contracts}. Most likely closed manually outside the bot. "
            f"Row stays OPEN and still counts against the wheel capital budget "
            f"until reconciled.",
            AlertLevel.CRITICAL,
        )
    return db_contracts


async def _check_single_position(pos: dict, portfolio_by_conid: dict, stock_positions: dict) -> None:
    """Check a single position for status changes."""
    ticker = pos["ticker"]
    option_type = pos["option_type"]
    con_id = pos["ib_contract_id"]
    expiration = pos["expiration"]
    strike = float(pos["strike_price"])
    position_id = pos["id"]
    contracts = int(pos.get("contracts", 1) or 1)

    today = date.today()
    expired = expiration < today
    in_portfolio = con_id is not None and con_id in portfolio_by_conid

    # Quantity drift must be resolved BEFORE the expiry/assignment branch:
    # expected_shares below decides whether a PUT counts as assigned or expired,
    # and a row that under-records its size gets that call wrong (it would book
    # 100 shares for a 2-contract assignment).
    if in_portfolio:
        contracts = await _reconcile_contract_quantity(pos, portfolio_by_conid[con_id])

    expected_shares = contracts * 100

    # Check if expired
    if expired:
        if con_id is None:
            # Position without contract ID and past expiration — mark expired
            await _mark_expired(position_id, ticker, option_type)
        elif not in_portfolio:
            # No longer in portfolio — check if assigned/exercised
            if option_type == "PUT":
                shares = stock_positions.get(ticker, 0)
                if shares >= expected_shares:
                    await _mark_assigned(position_id, ticker, strike, contracts)
                else:
                    await _mark_expired(position_id, ticker, option_type)
            elif option_type == "CALL":
                shares = stock_positions.get(ticker, 0)
                if shares < expected_shares:
                    await _mark_exercised(position_id, ticker, contracts)
                else:
                    await _mark_expired(position_id, ticker, option_type)
        else:
            # Expired but still in IBKR portfolio — stale cache, check shares
            logger.warning(
                "Position %d (%s %s) expired %s but still in IBKR portfolio. "
                "Checking stock positions to determine outcome.",
                position_id, ticker, option_type, expiration,
            )
            if option_type == "PUT":
                shares = stock_positions.get(ticker, 0)
                if shares >= expected_shares:
                    await _mark_assigned(position_id, ticker, strike, contracts)
                else:
                    await _mark_expired(position_id, ticker, option_type)
            elif option_type == "CALL":
                shares = stock_positions.get(ticker, 0)
                if shares < expected_shares:
                    await _mark_exercised(position_id, ticker, contracts)
                else:
                    await _mark_expired(position_id, ticker, option_type)
    elif not in_portfolio:
        # Position disappeared before expiration — possible early assignment
        if option_type == "PUT":
            shares = stock_positions.get(ticker, 0)
            if shares >= expected_shares:
                await _mark_assigned(position_id, ticker, strike, contracts)
                return
        elif option_type == "CALL":
            shares = stock_positions.get(ticker, 0)
            if shares < expected_shares:
                await _mark_exercised(position_id, ticker, contracts)
                return

        # Not expired, not in IBKR portfolio, but no assignment/exercise evidence.
        # Leaving the row OPEN is the right call — closing it would invent a
        # P&L — but only alert on the FIRST detection. This fires every cycle
        # for as long as the drift lasts, and an ERROR that repeats 280×/day
        # is one nobody reads, while the OPEN rows left behind quietly exhaust
        # the wheel's capital budget.
        already_flagged = await db.run_query(
            "SELECT 1 FROM trade_log WHERE position_id = $1 "
            "AND details->>'event' = 'position_disappeared' LIMIT 1",
            position_id,
        )
        log = logger.debug if already_flagged else logger.error
        log(
            "Position %d (%s %s $%.2f exp %s) DISAPPEARED from IBKR portfolio "
            "before expiration with no assignment/exercise evidence. "
            "Leaving OPEN for manual review.",
            position_id, ticker, option_type, strike, expiration,
        )
        if not already_flagged:
            await db.execute(
                "INSERT INTO trade_log (position_id, ticker, event_type, details) VALUES ($1, $2, $3, $4)",
                position_id, ticker, "ERROR",
                json.dumps({
                    "event": "position_disappeared",
                    "reason": "Not in IBKR portfolio, not expired, no assignment/exercise evidence",
                    "strike": strike,
                    "expiration": str(expiration),
                    "option_type": option_type,
                }),
            )
            await notify(
                f"\U0001f534 {ticker} {option_type} ${strike:.2f} exp {expiration} "
                f"(position {position_id}) vanished from IBKR with no assignment or "
                f"exercise evidence — most likely closed manually outside the bot.\n\n"
                f"The row stays OPEN and still counts against the wheel capital budget "
                f"until it is reconciled: "
                f"`python3 scripts/reconcile_campaign.py --campaign-id <id>`",
                AlertLevel.CRITICAL,
            )
    else:
        logger.info("Position %d (%s %s) still in IBKR portfolio, monitoring.", position_id, ticker, option_type)


async def _mark_expired(position_id: int, ticker: str, option_type: str) -> None:
    """Mark a position as expired worthless (profit!)."""
    logger.info("Position %d (%s %s) EXPIRED WORTHLESS.", position_id, ticker, option_type)

    await db.execute(
        "UPDATE positions SET status = 'EXPIRED', closed_at = NOW() WHERE id = $1",
        position_id,
    )

    event_type = "CSP_EXPIRED" if option_type == "PUT" else "CC_EXPIRED"
    await db.execute(
        "INSERT INTO trade_log (position_id, ticker, event_type, details) VALUES ($1, $2, $3, $4)",
        position_id, ticker, event_type,
        json.dumps({"outcome": "expired_worthless", "profit": "full_premium"}),
    )

    trade_logger.info(json.dumps({
        "event": "position.expired",
        "ticker": ticker,
        "option_type": option_type,
        "position_id": position_id,
        "outcome": "expired_worthless",
    }))

    # Complete the campaign if this was the last open position in it
    await _complete_campaign_if_done(position_id, ticker, option_type)


async def _complete_campaign_if_done(position_id: int, ticker: str, option_type: str) -> None:
    """
    Complete the campaign if all positions in it are now closed.

    PUT expiry: the CSP expired worthless — full premium captured, cycle done.
    CALL expiry: only complete if no shares remain (CC expired after shares
    were already called away or the wheel cycle otherwise ended).
    """
    campaign_rows = await db.run_query(
        "SELECT campaign_id FROM positions WHERE id = $1", position_id
    )
    if not campaign_rows or not campaign_rows[0]["campaign_id"]:
        return

    campaign_id = campaign_rows[0]["campaign_id"]

    if option_type == "CALL":
        # Shares may still be held — don't complete if underlyings still has shares
        shares_rows = await db.run_query(
            "SELECT shares_held FROM underlyings WHERE ticker = $1", ticker
        )
        if shares_rows and float(shares_rows[0]["shares_held"]) >= 100:
            logger.info(
                "Campaign %d: CALL expired but %s still holds %d shares — campaign remains ACTIVE.",
                campaign_id, ticker, float(shares_rows[0]["shares_held"]),
            )
            return

    # Check if any OPEN positions remain in this campaign
    open_rows = await db.run_query(
        "SELECT COUNT(*) as cnt FROM positions WHERE campaign_id = $1 AND status = 'OPEN'",
        campaign_id,
    )
    if open_rows and open_rows[0]["cnt"] > 0:
        logger.info(
            "Campaign %d: still has %d open position(s) — not completing.",
            campaign_id, open_rows[0]["cnt"],
        )
        return

    await db.execute(
        "UPDATE campaigns SET status = 'COMPLETED', completed_at = NOW() WHERE id = $1",
        campaign_id,
    )
    logger.info("Campaign %d (%s) COMPLETED — all positions closed.", campaign_id, ticker)


async def _mark_assigned(position_id: int, ticker: str, strike: float, contracts: int = 1) -> None:
    """Mark a CSP as assigned — we now own contracts×100 shares."""
    shares_acquired = contracts * 100
    logger.info("Position %d (%s PUT x%d) ASSIGNED at $%.2f — %d shares.", position_id, ticker, contracts, strike, shares_acquired)

    await db.execute(
        "UPDATE positions SET status = 'ASSIGNED', closed_at = NOW() WHERE id = $1",
        position_id,
    )

    # Record assigned strike in the campaign for cost basis calculation
    campaign_rows = await db.run_query(
        "SELECT campaign_id FROM positions WHERE id = $1", position_id
    )
    if campaign_rows and campaign_rows[0]["campaign_id"]:
        await db.execute(
            "UPDATE campaigns SET assigned_strike = $1 WHERE id = $2",
            strike, campaign_rows[0]["campaign_id"],
        )

    # Upsert underlying holdings
    await db.execute(
        """
        INSERT INTO underlyings (ticker, shares_held, avg_cost_basis, last_updated)
        VALUES ($1, $2, $3, NOW())
        ON CONFLICT (ticker) DO UPDATE SET
            shares_held = underlyings.shares_held + $2,
            avg_cost_basis = (
                (underlyings.avg_cost_basis * underlyings.shares_held + $3 * $2)
                / (underlyings.shares_held + $2)
            ),
            last_updated = NOW()
        """,
        ticker, shares_acquired, strike,
    )

    await db.execute(
        "INSERT INTO trade_log (position_id, ticker, event_type, details) VALUES ($1, $2, $3, $4)",
        position_id, ticker, "CSP_ASSIGNED",
        json.dumps({"strike": float(strike), "shares_acquired": shares_acquired, "cost_basis": float(strike), "contracts": contracts}),
    )

    await notify(
        f"\U0001f4cb ASSIGNED: {ticker} PUT ${strike:.0f} x{contracts} \u2014 {shares_acquired} shares acquired at ${strike:.2f}",
        AlertLevel.TRADE,
    )

    trade_logger.info(json.dumps({
        "event": "position.assigned",
        "ticker": ticker,
        "strike": strike,
        "position_id": position_id,
        "shares_acquired": shares_acquired,
        "contracts": contracts,
    }))


async def _mark_exercised(position_id: int, ticker: str, contracts: int = 1) -> None:
    """Mark a CC as exercised — shares called away. Complete the campaign."""
    shares_removed = contracts * 100
    logger.info("Position %d (%s CALL x%d) EXERCISED — %d shares called away.", position_id, ticker, contracts, shares_removed)

    await db.execute(
        "UPDATE positions SET status = 'EXERCISED', closed_at = NOW() WHERE id = $1",
        position_id,
    )

    # Complete the campaign — wheel cycle finished
    campaign_rows = await db.run_query(
        "SELECT campaign_id FROM positions WHERE id = $1", position_id
    )
    if campaign_rows and campaign_rows[0]["campaign_id"]:
        await db.execute(
            "UPDATE campaigns SET status = 'COMPLETED', completed_at = NOW() WHERE id = $1",
            campaign_rows[0]["campaign_id"],
        )

    # Remove from underlyings
    await db.execute(
        """
        UPDATE underlyings SET
            shares_held = GREATEST(shares_held - $1, 0),
            last_updated = NOW()
        WHERE ticker = $2
        """,
        shares_removed, ticker,
    )

    # Clean up if no shares left
    await db.execute(
        "DELETE FROM underlyings WHERE ticker = $1 AND shares_held <= 0",
        ticker,
    )

    await db.execute(
        "INSERT INTO trade_log (position_id, ticker, event_type, details) VALUES ($1, $2, $3, $4)",
        position_id, ticker, "CC_EXERCISED",
        json.dumps({"outcome": "shares_called_away", "campaign_completed": True}),
    )

    await notify(
        f"\U0001f4cb EXERCISED: {ticker} CALL \u2014 shares called away, campaign completed",
        AlertLevel.TRADE,
    )

    trade_logger.info(json.dumps({
        "event": "position.exercised",
        "ticker": ticker,
        "position_id": position_id,
        "outcome": "shares_called_away",
        "campaign_completed": True,
    }))


async def check_ex_dividend_risk() -> list[dict]:
    """
    Check open Covered Calls for early assignment risk due to ex-dividend dates.
    If a CC is ITM and tomorrow is the ex-dividend date, flag it for defensive action.

    Returns list of at-risk positions.
    """
    import asyncio

    open_ccs = await db.run_query(
        """
        SELECT id, ticker, option_type, strike_price, expiration, ib_contract_id
        FROM positions
        WHERE status = 'OPEN' AND option_type = 'CALL'
        """
    )
    if not open_ccs:
        return []

    at_risk = []
    today = date.today()
    tomorrow = today + timedelta(days=1)

    for pos in open_ccs:
        ticker = pos["ticker"]
        strike = float(pos["strike_price"])

        # Skip ETFs — no dividend risk in the same way
        if ticker in settings.etf_tickers:
            continue

        # Get ex-dividend date from yfinance (run in executor to avoid blocking)
        ex_date = await asyncio.get_event_loop().run_in_executor(
            _executor, _get_ex_dividend_date, ticker
        )

        if ex_date is None or ex_date != tomorrow:
            continue

        # Check if CC is ITM (stock price > strike would make call ITM)
        # Get current stock price
        stock = Stock(ticker, "SMART", "USD")
        await ibkr.ib.qualifyContractsAsync(stock)
        try:
            [tick] = await ibkr.ib.reqTickersAsync(stock)
        except (ValueError, Exception) as exc:
            logger.warning("Cannot get stock price for ex-div check %s: %s", ticker, exc)
            continue
        await asyncio.sleep(0.3)

        stock_price = tick.marketPrice()
        if stock_price and stock_price > strike:
            logger.warning(
                "EX-DIVIDEND RISK: %s CC $%.2f is ITM (stock=$%.2f). "
                "Ex-date tomorrow (%s). Early assignment likely!",
                ticker, strike, stock_price, ex_date,
            )
            at_risk.append(dict(pos))

    return at_risk


def _get_ex_dividend_date(ticker: str) -> date | None:
    """Get the next ex-dividend date for a ticker using yfinance."""
    try:
        stock = yf.Ticker(ticker)
        cal = stock.calendar
        if cal is not None and "Ex-Dividend Date" in cal:
            ex_date = cal["Ex-Dividend Date"]
            if hasattr(ex_date, "date"):
                return ex_date.date()
            return ex_date
    except Exception:
        pass
    return None


async def _reconcile_positions(portfolio_items) -> None:
    """
    Compare IBKR portfolio with DB and import any missing option positions.
    Handles manual trades and DB write failures gracefully.
    Only imports SHORT option positions (the bot sells options, not buys).
    """
    # Get all conIds currently tracked as OPEN in the DB
    rows = await db.run_query(
        "SELECT ib_contract_id FROM positions WHERE status = 'OPEN' AND ib_contract_id IS NOT NULL"
    )
    db_con_ids = {row["ib_contract_id"] for row in rows}

    for item in portfolio_items:
        c = item.contract
        if c.secType != "OPT":
            continue
        if item.position >= 0:
            continue  # Only reconcile short option positions
        if c.conId in db_con_ids:
            continue  # Already tracked

        # Skip 0DTE tickers — managed by ZeroDTEEngine separately
        if settings.zero_dte_enabled and c.symbol in settings.zero_dte_ticker_list:
            continue

        # This position exists in IBKR but not in our DB — import it
        ticker = c.symbol
        option_type = "PUT" if c.right == "P" else "CALL"
        strike = c.strike
        exp_str = c.lastTradeDateOrContractMonth
        try:
            expiration = date(int(exp_str[:4]), int(exp_str[4:6]), int(exp_str[6:8]))
        except (ValueError, IndexError):
            logger.warning("Cannot parse expiration '%s' for %s — skipping reconcile.", exp_str, ticker)
            continue

        # Estimate premium from IBKR averageCost (per contract, includes commission)
        premium = abs(item.averageCost) if item.averageCost else 0.0
        contracts = int(abs(item.position))

        action = "SELL_TO_OPEN"

        logger.warning(
            "RECONCILE: Found %s %s $%.2f exp %s (conId=%d) in IBKR but NOT in DB. Importing.",
            ticker, option_type, strike, expiration, c.conId,
        )

        # Get or create a campaign for this ticker
        campaign_rows = await db.run_query(
            "SELECT id FROM campaigns WHERE ticker = $1 AND status = 'ACTIVE' ORDER BY started_at DESC LIMIT 1",
            ticker,
        )
        if campaign_rows:
            campaign_id = campaign_rows[0]["id"]
        else:
            await db.execute(
                "INSERT INTO campaigns (ticker, status) VALUES ($1, 'ACTIVE')",
                ticker,
            )
            new_rows = await db.run_query(
                "SELECT id FROM campaigns WHERE ticker = $1 AND status = 'ACTIVE' ORDER BY started_at DESC LIMIT 1",
                ticker,
            )
            campaign_id = new_rows[0]["id"]

        await db.execute(
            """
            INSERT INTO positions (
                ticker, option_type, action, strike_price, expiration,
                contracts, premium_received, status, ib_contract_id, campaign_id,
                notes
            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
            """,
            ticker, option_type, action, strike, expiration,
            contracts, premium, "OPEN", c.conId, campaign_id,
            "Auto-imported via IBKR reconciliation",
        )

        await db.execute(
            "UPDATE campaigns SET total_premium_received = total_premium_received + $1 WHERE id = $2",
            premium, campaign_id,
        )

        await db.execute(
            """
            INSERT INTO trade_log (ticker, event_type, details)
            VALUES ($1, $2, $3)
            """,
            ticker, "INFO",
            json.dumps({
                "event": "reconcile_import",
                "con_id": c.conId,
                "strike": strike,
                "expiration": str(expiration),
                "option_type": option_type,
                "premium_estimate": premium,
            }),
        )

        await notify(
            f"\U0001f504 RECONCILE: Imported {ticker} {option_type} ${strike:.0f} "
            f"exp {expiration} from IBKR (not found in DB)",
            AlertLevel.WARNING,
        )


async def _get_open_positions() -> list[dict]:
    """Fetch all OPEN positions from the database."""
    rows = await db.run_query(
        "SELECT id, ticker, option_type, strike_price, expiration, ib_contract_id, contracts FROM positions WHERE status = 'OPEN'"
    )
    return [dict(row) for row in rows]


async def get_tickers_with_shares() -> dict[str, dict]:
    """Get all tickers where we hold shares (for covered call selling)."""
    rows = await db.run_query(
        "SELECT ticker, shares_held, avg_cost_basis, ex_div_lockout FROM underlyings WHERE shares_held >= 100"
    )
    return {
        row["ticker"]: {
            "shares": row["shares_held"],
            "cost_basis": float(row["avg_cost_basis"]),
            "ex_div_lockout": row["ex_div_lockout"],
        }
        for row in rows
    }


async def get_tickers_with_any_shares() -> set[str]:
    """Tickers where we hold any shares — these are CC territory, not CSP."""
    rows = await db.run_query(
        "SELECT ticker FROM underlyings WHERE shares_held > 0"
    )
    return {row["ticker"] for row in rows}


async def get_open_position_tickers() -> set[str]:
    """Get tickers that already have an OPEN position (avoid doubling up)."""
    rows = await db.run_query(
        "SELECT DISTINCT ticker FROM positions WHERE status = 'OPEN'"
    )
    return {row["ticker"] for row in rows}


def _find_account_value(account_values, tag: str, currencies=("USD", "BASE")) -> float:
    """Find the first non-zero account value for a given tag across currencies."""
    for currency in currencies:
        for av in account_values:
            if av.tag == tag and av.currency == currency:
                value = float(av.value)
                if value:
                    return value
    return 0.0


async def record_portfolio_snapshot() -> None:
    """Record a snapshot of the current account values."""
    account_values = await ibkr.ib.accountSummaryAsync()

    nlv = _find_account_value(account_values, "NetLiquidation")
    cash = _find_account_value(account_values, "CashBalance")
    bp = _find_account_value(account_values, "BuyingPower")

    # accountValues() is a live subscription — it reflects actual market
    # movements. On paper accounts, accountSummaryAsync() often returns a
    # static initial balance that never updates. Always cross-check with
    # accountValues() and prefer its values when they differ.
    acct_vals = ibkr.ib.accountValues()
    for av in acct_vals:
        if av.currency not in ("USD", "BASE", ""):
            continue
        if av.tag == "NetLiquidation":
            live_nlv = float(av.value)
            if live_nlv and (not nlv or abs(live_nlv - nlv) > 0.01):
                logger.info(
                    "accountValues NLV ($%.2f) differs from accountSummary NLV ($%.2f) — using live value.",
                    live_nlv, nlv,
                )
                nlv = live_nlv
        elif av.tag == "CashBalance":
            live_cash = float(av.value)
            if live_cash and (not cash or abs(live_cash - cash) > 0.01):
                cash = live_cash
        elif av.tag == "BuyingPower":
            live_bp = float(av.value)
            if live_bp and (not bp or abs(live_bp - bp) > 0.01):
                bp = live_bp

    if not nlv:
        logger.warning("NLV still zero after all fallbacks — snapshot will record $0.")

    # Get total premium collected
    rows = await db.run_query(
        "SELECT COALESCE(SUM(premium_received), 0) as total FROM positions"
    )
    total_premium = float(rows[0]["total"]) if rows else 0.0

    await db.execute(
        """
        INSERT INTO portfolio_snapshots (cash_balance, net_liquidation, buying_power, total_premium_collected)
        VALUES ($1, $2, $3, $4)
        """,
        cash, nlv, bp, total_premium,
    )

    logger.info(
        "Portfolio snapshot: cash=$%.2f, NLV=$%.2f, BP=$%.2f, total_premium=$%.2f",
        cash, nlv, bp, total_premium,
    )


async def _verify_0dte_assignment_cover(ticker: str, new_shares: int) -> None:
    """
    Backstop: verify that newly-appeared 0DTE ETF shares are explained by
    ASSIGNED rows in zero_dte_log.

    Fires a CRITICAL alert if no recent ASSIGNED row covers the shares.
    This prevents the silent absorption of unexplained shares.

    No-ops while 0DTE is parked. The check asks "does an ASSIGNED row in the
    last 14 days explain these shares?", and with the engines off the answer is
    permanently no — so every ETF share-count change `_reconcile_underlyings()`
    picks up (including a manual trade in the same account) would raise
    a CRITICAL that cannot be true. The caller's RECONCILE warning still fires,
    so the share movement is still reported.
    """
    from datetime import date as date_type, timedelta

    from config import settings

    if not settings.zero_dte_enabled:
        logger.debug(
            "0DTE parked — skipping assignment-cover backstop for %s (%d shares).",
            ticker, new_shares,
        )
        return

    today = date_type.today()
    lookback = today - timedelta(days=14)

    # Count ASSIGNED rows with known pnl (already priced)
    rows = await db.run_query(
        """
        SELECT COALESCE(SUM(quantity), 0) AS assigned_contracts
        FROM zero_dte_log
        WHERE ticker = $1 AND trade_date >= $2
          AND status = 'ASSIGNED' AND pnl IS NOT NULL
        """,
        ticker, lookback,
    )
    assigned_contracts = int(rows[0]["assigned_contracts"]) if rows else 0
    assigned_shares = assigned_contracts * 100

    # Also count ASSIGNED rows that haven't been priced yet (NULL pnl)
    # — these were created by the engine but the sweep hasn't run yet.
    rows = await db.run_query(
        """
        SELECT COALESCE(SUM(quantity), 0) AS pending_contracts
        FROM zero_dte_log
        WHERE ticker = $1 AND trade_date >= $2
          AND status = 'ASSIGNED' AND pnl IS NULL
        """,
        ticker, lookback,
    )
    pending_contracts = int(rows[0]["pending_contracts"]) if rows else 0
    pending_shares = pending_contracts * 100

    total_explained = assigned_shares + pending_shares

    if total_explained >= new_shares:
        logger.info(
            "UNDERLYINGS BACKSTOP: %s +%d shares OK — %d ASSIGNED contracts "
            "(%d priced, %d pending) cover %d shares.",
            ticker, new_shares, assigned_contracts + pending_contracts,
            assigned_contracts, pending_contracts, new_shares,
        )
        return

    # Shares not explained → CRITICAL
    unexplained = new_shares - total_explained
    logger.critical(
        "UNDERLYINGS BACKSTOP: %s +%d shares have NO matching ASSIGNED row "
        "in zero_dte_log! %d contracts (%d shares) explained, %d shares "
        "unexplained. These shares were absorbed silently — the 0DTE sweep "
        "did not catch the assignment.",
        ticker, new_shares, assigned_contracts + pending_contracts,
        total_explained, unexplained,
    )
    await notify(
        f"🚨 <b>BACKSTOP: {ticker} +{new_shares} shares unexplained!</b>\n"
        f"Only {assigned_contracts + pending_contracts} ASSIGNED contracts "
        f"({total_explained} shares) found in zero_dte_log.\n"
        f"{unexplained} shares absorbed with no assignment record.\n"
        f"0DTE sweep missed this — investigate immediately.",
        AlertLevel.CRITICAL,
    )


async def _reconcile_underlyings(stock_positions: dict[str, float]) -> None:
    """
    Cross-check underlyings table against IBKR portfolio stock positions.

    Fixes stale share counts when _mark_exercised() or _mark_assigned()
    missed a detection (crash, restart, IBKR callback race condition).

    For each ticker in underlyings with shares_held > 0:
      - If IBKR shows matching shares → no-op
      - If IBKR shows fewer shares (or zero):
          * With open CC covering shares → keep committed count
          * Without open CC → delete/zero out
      - If IBKR shows more shares → update to match

    For tickers in IBKR stock positions but NOT in underlyings:
      - Import as new entry (manual buy detection)
    """
    rows = await db.run_query(
        "SELECT ticker, shares_held FROM underlyings WHERE shares_held > 0"
    )
    db_tickers = {row["ticker"]: row["shares_held"] for row in rows}

    for ticker, db_shares in db_tickers.items():
        ibkr_shares = int(stock_positions.get(ticker, 0))

        if ibkr_shares == db_shares:
            continue  # Match — no action

        if ibkr_shares <= 0:
            # Shares gone from IBKR — check for open CCs covering some
            cc_rows = await db.run_query(
                "SELECT COALESCE(SUM(contracts), 0) AS committed "
                "FROM positions WHERE ticker = $1 AND status = 'OPEN' AND option_type = 'CALL'",
                ticker,
            )
            committed = int(cc_rows[0]["committed"]) * 100 if cc_rows else 0

            # The 0DTE CC engine books its calls in zero_dte_cc_log, not in
            # positions, so the query above is blind to them. Without this the
            # share lots the CC engine holds can be deleted out from
            # under live short calls on a single truncated portfolio read.
            zdte_rows = await db.run_query(
                "SELECT COALESCE(SUM(quantity), 0) AS committed "
                "FROM zero_dte_cc_log WHERE ticker = $1 AND status IN ('OPEN', 'FROZEN')",
                ticker,
            )
            committed += int(zdte_rows[0]["committed"]) * 100 if zdte_rows else 0

            if committed > 0:
                # Shares vanished but CC still covers some
                if db_shares != committed:
                    await db.execute(
                        "UPDATE underlyings SET shares_held = $1, last_updated = NOW() WHERE ticker = $2",
                        committed, ticker,
                    )
                    logger.warning(
                        "RECONCILE UNDERLYINGS: %s shares gone from IBKR (%d→0) but %d "
                        "committed to active CC — keeping %d.",
                        ticker, db_shares, committed, committed,
                    )
                await notify(
                    f"\u26a0\ufe0f RECONCILE: {ticker} shares missing in IBKR but {committed} "
                    f"committed to active CC — kept at {committed}.",
                    AlertLevel.WARNING,
                )
            else:
                # Shares gone, no open CC — delete entirely
                await db.execute("DELETE FROM underlyings WHERE ticker = $1", ticker)
                logger.critical(
                    "RECONCILE UNDERLYINGS: %s %d shares GONE from IBKR with no open CC. "
                    "Exercise likely missed — deleting from underlyings.",
                    ticker, db_shares,
                )
                await notify(
                    f"\U0001f534 RECONCILE: {ticker} {db_shares} shares vanished from "
                    f"IBKR with no open CC — DELETED from underlyings.",
                    AlertLevel.CRITICAL,
                )
        else:
            # Partial mismatch or IBKR shows more
            new_shares = ibkr_shares - db_shares
            logger.warning(
                "RECONCILE UNDERLYINGS: %s share mismatch — DB=%d, IBKR=%d. Updating to IBKR.",
                ticker, db_shares, ibkr_shares,
            )
            await db.execute(
                "UPDATE underlyings SET shares_held = $1, last_updated = NOW() WHERE ticker = $2",
                ibkr_shares, ticker,
            )

            # ── Backstop: if 0DTE ETF shares appeared with no assignment
            #    record, fire CRITICAL — the 0DTE sweep should have caught
            #    these.  Never absorb them silently.
            if ticker in {"SPY", "QQQ", "IWM"} and new_shares > 0:
                await _verify_0dte_assignment_cover(ticker, new_shares)

            await notify(
                f"\u26a0\ufe0f RECONCILE: {ticker} shares updated DB={db_shares}\u2192IBKR={ibkr_shares}.",
                AlertLevel.WARNING,
            )

    # Import new tickers from IBKR that are missing from underlyings
    try:
        portfolio_items = ibkr.ib.portfolio()
        for item in portfolio_items:
            c = item.contract
            if c.secType != "STK":
                continue
            if item.position <= 0:
                continue
            ticker = c.symbol
            if ticker in db_tickers:
                continue
            shares = int(item.position)
            cost_basis = float(item.averageCost) if item.averageCost else 0.0
            if shares < 100:
                continue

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
            logger.warning(
                "RECONCILE UNDERLYINGS: %s %d shares found in IBKR but not in DB — imported.",
                ticker, shares,
            )

            # ── Backstop: same check for new 0DTE ETF tickers ──
            if ticker in {"SPY", "QQQ", "IWM"}:
                await _verify_0dte_assignment_cover(ticker, shares)

            await notify(
                f"\u26a0\ufe0f RECONCILE: {ticker} {shares} shares imported from IBKR (not in DB).",
                AlertLevel.WARNING,
            )
    except Exception as exc:
        logger.warning("RECONCILE UNDERLYINGS: IBKR portfolio query failed: %s", exc)

    # ── Short stock ────────────────────────────────────────────────────────
    # The wheel never shorts shares, so a negative STK position is always either
    # a call assignment on shares we did not own or a manual trade. Either way it
    # is invisible to every other check: it is not in `underlyings` (which only
    # tracks longs), `_reconcile_positions()` skips positives-only stock, and no
    # strategy step looks at it.
    # Alert only — covering a short is a trading decision, never automatic.
    for ticker, shares in stock_positions.items():
        if shares >= 0:
            continue
        already_flagged = await db.run_query(
            "SELECT 1 FROM trade_log WHERE ticker = $1 "
            "AND details->>'event' = 'untracked_short_stock' "
            "AND created_at >= NOW() - INTERVAL '7 days' LIMIT 1",
            ticker,
        )
        if already_flagged:
            logger.debug("Short stock %s %d shares — already flagged this week.", ticker, shares)
            continue

        logger.critical(
            "UNTRACKED SHORT STOCK: %s %d shares. Nothing in the wheel shorts "
            "stock — this is an uncovered assignment or a manual trade, and no "
            "code path manages it.",
            ticker, shares,
        )
        await db.execute(
            "INSERT INTO trade_log (ticker, event_type, details) VALUES ($1, $2, $3)",
            ticker, "ERROR",
            json.dumps({
                "event": "untracked_short_stock",
                "shares": int(shares),
                "note": "Naked short — not wheel capital, not managed by any strategy step",
            }),
        )
        await notify(
            f"\U0001f534 UNTRACKED SHORT STOCK: {ticker} {abs(int(shares))} shares short.\n"
            f"The wheel never shorts stock, so this is an uncovered call assignment "
            f"or a manual trade. Nothing manages it and it is not counted as wheel "
            f"capital. Cover it in TWS or decide to keep it deliberately.",
            AlertLevel.CRITICAL,
        )
