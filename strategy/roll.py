"""
Position rolling and profit-taking module.

Two rules:
1. PROFIT CLOSE: If an open position has captured >= 50% of premium,
   buy to close and immediately open a new position.
2. DTE ROLL: If DTE < 7 and we can roll for a net credit,
   buy to close and sell a new contract further out.
"""

import asyncio
import json
import logging
from datetime import date

from ib_insync import Option, LimitOrder

from config import settings
from db.connection import db
from ibkr.client import ibkr
from notifier import notify, AlertLevel
from strategy.scanner import find_csp_candidate, find_cc_candidate, OptionCandidate
from strategy.orders import sell_option, OrderRejectedException
from strategy.utils import wait_for_fill, ORDER_FILL_TIMEOUT

logger = logging.getLogger("wheel.roll")
trade_logger = logging.getLogger("trade")


async def check_rolls_and_profit_takes() -> set[str]:
    """
    Check all open positions for:
    0. Resume any interrupted rolls (ROLL_IN_PROGRESS campaigns)
    1. 50% profit → close and open new
    2. DTE < 7 → roll if net credit available

    Returns the set of tickers that were rolled/closed (freed up for new trades).
    """
    # Priority: finish any interrupted rolls from previous cycle
    await _resume_pending_rolls()

    open_positions = await _get_open_positions_with_premium()
    if not open_positions:
        return set()

    freed_tickers: set[str] = set()
    today = date.today()

    for pos in open_positions:
        ticker = pos["ticker"]
        option_type = pos["option_type"]
        strike = float(pos["strike_price"])
        expiration = pos["expiration"]
        premium_received = float(pos["premium_received"])  # Total premium (per contract, already *100)
        con_id = pos["ib_contract_id"]
        position_id = pos["id"]

        dte = (expiration - today).days

        # Get current market price of the option
        current_price = await _get_option_market_price(con_id, ticker, expiration, strike, option_type)
        if current_price is None:
            logger.debug("Cannot get price for position %d (%s), skipping.", position_id, ticker)
            continue

        # Cost to close = current mid * 100
        cost_to_close = current_price * 100

        # Profit calculation is PER-LEG only (not campaign-level).
        # premium_received here is the opening premium of THIS specific contract.
        # Campaign P&L (including roll debits) is tracked separately in campaigns table.
        profit = premium_received - cost_to_close
        profit_pct = profit / premium_received if premium_received > 0 else 0

        logger.info(
            "  Position %d: %s %s $%.2f exp %s | DTE=%d | premium=$%.2f | close_cost=$%.2f | profit=%.0f%%",
            position_id, ticker, option_type, strike, expiration,
            dte, premium_received, cost_to_close, profit_pct * 100,
        )

        # Rule 1: 50% profit → close and open new campaign
        if profit_pct >= settings.profit_close_pct:
            logger.info(
                "  >> PROFIT TAKE: %s %s — %.0f%% profit captured. Closing campaign and opening new.",
                ticker, option_type, profit_pct * 100,
            )
            closed = await _buy_to_close(position_id, ticker, con_id, expiration, strike, option_type, current_price, is_profit_take=True)
            if closed:
                freed_tickers.add(ticker)
                # Complete the old campaign — profit crystallized
                campaign_rows = await db.run_query(
                    "SELECT campaign_id FROM positions WHERE id = $1", position_id
                )
                if campaign_rows and campaign_rows[0]["campaign_id"]:
                    await db.execute(
                        "UPDATE campaigns SET status = 'COMPLETED', completed_at = NOW() WHERE id = $1",
                        campaign_rows[0]["campaign_id"],
                    )
                    logger.info("  Campaign %d COMPLETED (profit take).", campaign_rows[0]["campaign_id"])
                await notify(
                    f"\u2705 PROFIT TAKE: {ticker} {option_type} ${strike:.0f} exp {expiration} — "
                    f"{profit_pct*100:.0f}%% profit (${profit:.2f})",
                    AlertLevel.TRADE,
                )
                # Open new position with fresh campaign
                await _open_replacement(ticker, option_type, pos)
            continue

        # Rule 2: DTE < 7 → roll if net credit
        if dte < settings.roll_dte_threshold:
            logger.info(
                "  >> DTE ROLL CHECK: %s %s — %d DTE remaining. Checking for net credit roll.",
                ticker, option_type, dte,
            )
            rolled = await _attempt_roll(position_id, ticker, con_id, expiration, strike, option_type, current_price, pos)
            if rolled:
                freed_tickers.add(ticker)

    return freed_tickers


async def _resume_pending_rolls() -> None:
    """
    Resume any interrupted rolls from previous cycles.
    When a campaign is in ROLL_IN_PROGRESS, the BTC leg filled but STO failed.
    We must prioritize completing the STO leg before any new trades.
    """
    pending = await db.run_query(
        "SELECT id, ticker, pending_roll_type FROM campaigns WHERE status = 'ROLL_IN_PROGRESS'"
    )
    if not pending:
        return

    for row in pending:
        campaign_id = row["id"]
        ticker = row["ticker"]
        roll_type = row["pending_roll_type"]  # 'P' or 'C'

        logger.info(
            "RESUMING interrupted roll for %s (campaign %d, type=%s) ...",
            ticker, campaign_id, roll_type,
        )

        if roll_type == "P":
            candidate = await find_csp_candidate(ticker)
        else:
            cost_basis = await _get_cost_basis(ticker)
            candidate = await find_cc_candidate(ticker, cost_basis)

        if candidate is None:
            logger.warning(
                "  No candidate found for pending roll %s. Will retry next cycle.", ticker
            )
            continue

        trade = await sell_option(candidate, campaign_id)
        if trade:
            # Roll complete — clear pending state
            await db.execute(
                "UPDATE campaigns SET status = 'ACTIVE', pending_roll_type = NULL, pending_roll_ticker = NULL WHERE id = $1",
                campaign_id,
            )
            logger.info("  Pending roll COMPLETED for %s (campaign %d).", ticker, campaign_id)
        else:
            logger.warning(
                "  Pending roll STO still failing for %s. Will retry next cycle.", ticker
            )


async def _buy_to_close(
    position_id: int, ticker: str, con_id: int,
    expiration: date, strike: float, option_type: str,
    current_price: float, is_profit_take: bool = False,
) -> bool:
    """
    Buy to close an existing position with retry and price improvement.
    For BTC orders, slippage means RAISING the limit price toward the Ask.
    """
    opt_right = "P" if option_type == "PUT" else "C"
    exp_str = expiration.strftime("%Y%m%d")

    contract = Option(ticker, exp_str, strike, opt_right, "SMART")
    qualified = await ibkr.ib.qualifyContractsAsync(contract)
    if not qualified or qualified[0].conId == 0:
        logger.error("Failed to qualify contract for BTC: %s %s $%.2f", ticker, option_type, strike)
        return False

    contract = qualified[0]
    max_retries = settings.order_max_retries
    slippage_step_pct = settings.order_slippage_pct

    for attempt in range(max_retries):
        # Refresh market data each attempt
        try:
            [tick] = await ibkr.ib.reqTickersAsync(contract)
        except (ValueError, Exception) as exc:
            logger.warning("  Cannot get market data for BTC %s (attempt %d): %s — skipping.",
                           ticker, attempt, exc)
            break
        await asyncio.sleep(0.5)

        bid = tick.bid if tick.bid and tick.bid > 0 else 0
        ask = tick.ask if tick.ask and tick.ask > 0 else current_price
        base_price = round((bid + ask) / 2, 2) if bid > 0 else current_price

        # Effective step: max of absolute floor ($0.01) and percentage of mid (0.5%)
        slippage_step = max(settings.order_slippage_step, round(base_price * slippage_step_pct, 2))

        # BTC slippage: RAISE limit toward Ask (giving up more to buy back)
        limit_price = round(base_price + (attempt * slippage_step), 2)

        order = LimitOrder(
            action="BUY",
            totalQuantity=1,
            lmtPrice=limit_price,
            tif="DAY",
        )

        if attempt == 0:
            logger.info("  Placing BUY-TO-CLOSE: %s %s $%.2f at $%.2f", ticker, option_type, strike, limit_price)
        else:
            logger.info("  BTC retry %d: raising limit to $%.2f (+$%.2f slippage)",
                        attempt, limit_price, attempt * slippage_step)

        trade = ibkr.ib.placeOrder(contract, order)

        filled = await _wait_for_fill(trade)
        if filled:
            break

        # Not filled — cancel and retry with higher price
        ibkr.ib.cancelOrder(trade.order)
        await asyncio.sleep(1)
    else:
        logger.warning("  BTC order not filled after %d attempts. Giving up.", max_retries)
        return False

    fill_price = trade.orderStatus.avgFillPrice
    logger.info("  BTC FILLED at $%.2f", fill_price)

    # Capture IBKR commission
    exec_id = trade.fills[-1].execution.execId if trade.fills else None
    commission = await ibkr.get_commission(exec_id) if exec_id else 0.0

    trade_logger.info(json.dumps({
        "event": "order.btc_filled",
        "ticker": ticker,
        "strike": strike,
        "option_type": option_type,
        "expiration": str(expiration),
        "fill_price": fill_price,
        "position_id": position_id,
    }))

    opt_label = "Put" if option_type == "PUT" else "Call"
    await notify(
        f"BTC 1x {ticker} ${strike:.0f} {opt_label} exp {expiration} at ${fill_price:.2f}",
        AlertLevel.TRADE,
    )

    # Update database
    close_cost = round(fill_price * 100, 2)
    await db.execute(
        "UPDATE positions SET status = 'CLOSED', closed_at = NOW(), premium_paid = $1 WHERE id = $2",
        close_cost, position_id,
    )

    # Record close cost in campaign
    campaign_rows = await db.run_query(
        "SELECT campaign_id FROM positions WHERE id = $1", position_id
    )
    if campaign_rows and campaign_rows[0]["campaign_id"]:
        if is_profit_take:
            await db.execute(
                "UPDATE campaigns SET close_cost = close_cost + $1 WHERE id = $2",
                close_cost, campaign_rows[0]["campaign_id"],
            )
        else:
            await db.execute(
                "UPDATE campaigns SET total_roll_debits = total_roll_debits + $1 WHERE id = $2",
                close_cost, campaign_rows[0]["campaign_id"],
            )
        if commission > 0:
            await db.execute(
                "UPDATE campaigns SET total_commissions = total_commissions + $1 WHERE id = $2",
                commission, campaign_rows[0]["campaign_id"],
            )

    event_type = "CSP_CLOSED" if option_type == "PUT" else "CC_CLOSED"
    await db.execute(
        "INSERT INTO trade_log (position_id, ticker, event_type, details) VALUES ($1, $2, $3, $4)",
        position_id, ticker, event_type,
        json.dumps({"close_price": fill_price, "close_cost_total": close_cost}),
    )

    return True


async def _attempt_roll(
    position_id: int, ticker: str, con_id: int,
    expiration: date, strike: float, option_type: str,
    current_close_price: float, pos: dict,
) -> bool:
    """
    Attempt to roll a position: buy to close current, sell to open new.
    Only proceed if the roll results in a net credit.
    """
    # Find the new candidate
    if option_type == "PUT":
        new_candidate = await find_csp_candidate(ticker)
    else:
        cost_basis = await _get_cost_basis(ticker)
        new_candidate = await find_cc_candidate(ticker, cost_basis)

    if new_candidate is None:
        logger.info("  No suitable roll candidate found for %s. Skipping roll.", ticker)
        return False

    # Net credit check: new premium - cost to close > min threshold
    cost_to_close = current_close_price  # per share
    new_premium = new_candidate.mid  # per share
    net_credit = new_premium - cost_to_close

    # ── Min Roll Credit (self-improving) ──
    try:
        min_credit = getattr(settings, 'wheel_min_roll_credit', 0.0)
    except Exception:
        min_credit = 0.0

    if net_credit < min_credit:
        logger.info(
            "  Roll NOT profitable: close cost=$%.2f, new premium=$%.2f, net=$%.2f. Skipping.",
            cost_to_close, new_premium, net_credit,
        )
        return False

    logger.info(
        "  Roll IS profitable: close=$%.2f, new=$%.2f, NET CREDIT=$%.2f. Executing roll.",
        cost_to_close, new_premium, net_credit,
    )

    # Get campaign_id for state tracking
    campaign_rows = await db.run_query(
        "SELECT campaign_id FROM positions WHERE id = $1", position_id
    )
    campaign_id = campaign_rows[0]["campaign_id"] if campaign_rows and campaign_rows[0]["campaign_id"] else None

    # Execute: buy to close
    closed = await _buy_to_close(
        position_id, ticker, con_id, expiration, strike, option_type, current_close_price
    )
    if not closed:
        return False

    # Mark campaign as ROLL_IN_PROGRESS so next cycle can resume if STO fails
    if campaign_id:
        roll_type = "P" if option_type == "PUT" else "C"
        await db.execute(
            "UPDATE campaigns SET status = 'ROLL_IN_PROGRESS', pending_roll_type = $1, pending_roll_ticker = $2 WHERE id = $3",
            roll_type, ticker, campaign_id,
        )

    # Execute: sell to open new (sequential leg — BTC is already confirmed filled)
    # Note: In a cash account, the premium from the BTC leg may not settle
    # immediately. IBKR typically allows the STO if the roll is for a net credit
    # (since new position premium > close cost), but we handle rejection gracefully.
    try:
        trade = await sell_option(new_candidate, campaign_id)
    except OrderRejectedException:
        logger.warning(
            "  Roll STO leg REJECTED for %s (possible T+1 settlement). "
            "Campaign stays ROLL_IN_PROGRESS — will retry next cycle.",
            ticker,
        )
        return True  # Still freed the ticker, campaign stays ROLL_IN_PROGRESS
    if trade:
        # Roll complete — clear the pending state
        if campaign_id:
            await db.execute(
                "UPDATE campaigns SET status = 'ACTIVE', pending_roll_type = NULL, pending_roll_ticker = NULL WHERE id = $1",
                campaign_id,
            )
        logger.info("  ROLL COMPLETE: %s %s rolled to $%.2f exp %s. Net credit=$%.2f",
                    ticker, option_type, new_candidate.strike,
                    new_candidate.expiration, net_credit)
        trade_logger.info(json.dumps({
            "event": "order.roll_complete",
            "ticker": ticker,
            "option_type": option_type,
            "old_strike": strike,
            "new_strike": new_candidate.strike,
            "new_expiration": new_candidate.expiration,
            "net_credit": net_credit,
        }))
        await notify(
            f"\U0001f504 ROLLED: {ticker} {option_type} ${strike:.0f} \u2192 "
            f"${new_candidate.strike:.0f} exp {new_candidate.expiration}, "
            f"net credit ${net_credit:.2f}",
            AlertLevel.TRADE,
        )
        return True
    else:
        # STO failed — campaign stays in ROLL_IN_PROGRESS, next cycle will resume
        logger.warning(
            "  Roll STO leg failed for %s (possible T+1 settlement). "
            "Campaign marked ROLL_IN_PROGRESS — will retry next cycle.",
            ticker,
        )
        return True  # Still freed the ticker


async def _open_replacement(ticker: str, option_type: str, old_pos: dict) -> None:
    """
    Open a new position after a profit take.
    Attempts the order directly — cooldown is only set if IBKR actually
    rejects the order (e.g., insufficient settled funds), not preemptively.
    """
    from strategy.market_hours import next_trading_day
    from strategy.orders import OrderRejectedException

    logger.info("  Opening replacement position for %s %s ...", ticker, option_type)

    if option_type == "PUT":
        candidate = await find_csp_candidate(ticker)
    else:
        cost_basis = await _get_cost_basis(ticker)
        candidate = await find_cc_candidate(ticker, cost_basis)

    if candidate is None:
        logger.info("  No replacement candidate found for %s.", ticker)
        return

    try:
        trade = await sell_option(candidate)
        if trade:
            logger.info("  Replacement opened: %s %s $%.2f exp %s",
                        ticker, option_type, candidate.strike, candidate.expiration)
        else:
            logger.info(
                "  Replacement order not filled for %s (price issue, no cooldown set).",
                ticker,
            )
    except OrderRejectedException as exc:
        cooldown_date = next_trading_day()
        logger.warning(
            "  IBKR REJECTED replacement for %s (%s). "
            "Setting cooldown until %s (T+1 settlement).",
            ticker, exc.reason, cooldown_date,
        )
        await _set_cooldown(ticker, cooldown_date)


async def _set_cooldown(ticker: str, cooldown_date: date) -> None:
    """Set cooldown_until on the active campaign for a ticker."""
    await db.execute(
        """
        UPDATE campaigns SET cooldown_until = $1
        WHERE ticker = $2 AND status = 'ACTIVE'
        """,
        cooldown_date, ticker,
    )


async def _get_option_market_price(
    con_id: int, ticker: str, expiration: date, strike: float, option_type: str
) -> float | None:
    """Get the current ask price (cost to buy back) for an option."""
    opt_right = "P" if option_type == "PUT" else "C"
    exp_str = expiration.strftime("%Y%m%d")

    contract = Option(ticker, exp_str, strike, opt_right, "SMART")
    qualified = await ibkr.ib.qualifyContractsAsync(contract)
    if not qualified or qualified[0].conId == 0:
        return None

    try:
        [tick] = await ibkr.ib.reqTickersAsync(qualified[0])
    except (ValueError, Exception) as exc:
        logger.warning("  Cannot get market data for %s $%.2f: %s", ticker, strike, exc)
        return None
    await asyncio.sleep(0.5)

    # Use the midpoint as representative price
    bid = tick.bid if tick.bid and tick.bid > 0 else 0
    ask = tick.ask if tick.ask and tick.ask > 0 else 0

    if ask > 0 and bid > 0:
        return round((bid + ask) / 2, 2)
    elif ask > 0:
        return ask
    elif tick.last and tick.last > 0:
        return tick.last

    return None


async def _get_cost_basis(ticker: str) -> float:
    """
    Get campaign-adjusted cost basis for a ticker.
    True cost = strike - (total_premium_received - total_roll_debits) / 100
    This ensures CC strikes account for any losses from rolling.
    """
    # Get the assigned strike from the active campaign
    campaign_rows = await db.run_query(
        """
        SELECT assigned_strike, total_premium_received, total_roll_debits
        FROM campaigns
        WHERE ticker = $1 AND status = 'ACTIVE'
        ORDER BY started_at DESC LIMIT 1
        """,
        ticker,
    )
    if campaign_rows:
        row = campaign_rows[0]
        strike = float(row["assigned_strike"]) if row["assigned_strike"] else 0.0
        net_premium = float(row["total_premium_received"]) - float(row["total_roll_debits"])
        # Effective cost basis = strike - net premium per share
        if strike > 0:
            adjusted = strike - (net_premium / 100)
            logger.info(
                "  %s campaign cost basis: strike=$%.2f - net_premium=$%.2f/share = $%.2f",
                ticker, strike, net_premium / 100, adjusted,
            )
            return adjusted

    # Fallback to raw DB cost basis
    rows = await db.run_query(
        "SELECT avg_cost_basis FROM underlyings WHERE ticker = $1", ticker
    )
    return float(rows[0]["avg_cost_basis"]) if rows else 0.0


async def _get_open_positions_with_premium() -> list[dict]:
    """Get open positions with premium data for roll/profit checks."""
    rows = await db.run_query(
        """
        SELECT id, ticker, option_type, strike_price, expiration,
               premium_received, ib_contract_id
        FROM positions
        WHERE status = 'OPEN'
        ORDER BY expiration ASC
        """
    )
    return [dict(row) for row in rows]


async def _wait_for_fill(trade, timeout: float = ORDER_FILL_TIMEOUT) -> bool:
    """Wait for a trade to fill. Delegates to shared utility."""
    return await wait_for_fill(trade, timeout)
