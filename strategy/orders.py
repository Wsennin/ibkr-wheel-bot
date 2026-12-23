"""
Order placement module.

Places strict limit orders at the bid-ask midpoint for
selling options (CSPs and CCs). Retries with price improvement
if not filled within timeout.
"""

import logging
import json
import asyncio
from datetime import datetime, timezone

from ib_insync import LimitOrder, Trade

from config import settings
from ibkr.client import ibkr
from db.connection import db
from notifier import notify, AlertLevel
from strategy.scanner import OptionCandidate
from strategy.utils import wait_for_fill, ORDER_FILL_TIMEOUT, sandbox_sell_price

logger = logging.getLogger("wheel.orders")
trade_logger = logging.getLogger("trade")


class OrderRejectedException(Exception):
    """Raised when IBKR rejects an order (Inactive status / insufficient funds)."""
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


def slippage_ladder(base_price: float) -> tuple[float, float]:
    """Return `(step, cap)` for the retry ladder on an order starting at `base_price`.

    Both scale with the premium, and they MUST stay in the same units. They did
    not: the step was `0.5% of base` while the cap was a flat $0.10, so above a
    ~$20 premium the first retry's cumulative adjustment already exceeded the
    cap and the loop broke before placing a single retry. A $100 premium stepped
    $0.50 against a $0.10 cap — one attempt at the bid, then "all retries
    exhausted" with `max_retries=3` in the log, which reads as illiquidity.

    Each arm keeps an absolute floor so cheap contracts (where a percentage
    rounds to nothing) still get a usable ladder.
    """
    step = max(
        settings.order_slippage_step,
        round(base_price * settings.order_slippage_pct, 2),
    )
    cap = max(
        settings.order_max_slippage,
        round(base_price * settings.order_max_slippage_pct, 2),
    )
    return step, cap


async def sell_option(candidate: OptionCandidate, campaign_id: int | None = None) -> Trade | None:
    """
    Place a SELL limit order at the bid-ask midpoint.
    If not filled, retry with incremental price improvement up to max slippage.

    Returns the Trade object if filled, or None if all attempts fail.
    """
    contract = candidate.contract
    base_price = sandbox_sell_price(candidate.bid, candidate.mid, settings.sandbox_mode)
    max_retries = settings.order_max_retries
    slippage_step, max_slippage = slippage_ladder(base_price)

    attempts_made = 0
    for attempt in range(max_retries):
        price_adjustment = attempt * slippage_step
        if price_adjustment > max_slippage:
            logger.warning(
                "Max slippage ($%.2f) reached for %s after %d attempt(s). Giving up.",
                max_slippage, candidate.ticker, attempts_made,
            )
            break

        limit_price = round(base_price - price_adjustment, 2)
        if limit_price < settings.min_premium:
            logger.warning(
                "Adjusted price $%.2f below min premium $%.2f for %s after %d "
                "attempt(s). Giving up.",
                limit_price, settings.min_premium, candidate.ticker, attempts_made,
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
                "Placing SELL %s order: %s $%.2f strike, exp %s, limit $%.2f",
                candidate.option_type, candidate.ticker, candidate.strike,
                candidate.expiration, limit_price,
            )
        else:
            logger.info(
                "  Retry %d: adjusting limit to $%.2f (-$%.2f slippage)",
                attempt, limit_price, price_adjustment,
            )

        trade = ibkr.ib.placeOrder(contract, order)
        attempts_made += 1
        await asyncio.sleep(1)

        # Check for immediate rejection
        if trade.orderStatus.status == "Inactive":
            # `whyHeld` is populated for HELD orders and is empty on an outright
            # rejection, which is why every rejection used to read "unknown
            # reason". IBKR's actual explanation arrives on errorEvent keyed by
            # orderId; ask the client for it before falling back.
            ibkr_reason = ibkr.describe_error(trade.order.orderId)
            reason = ibkr_reason or trade.orderStatus.whyHeld or "unknown reason"
            logger.error(
                "Order REJECTED for %s $%.2f %s: %s",
                candidate.ticker, candidate.strike, candidate.option_type,
                reason,
            )
            await _log_trade_event(candidate, "ORDER_REJECTED", {
                "status": trade.orderStatus.status,
                "reason": reason,
                "ibkr_reason": ibkr_reason,
                "attempt": attempt,
            })
            trade_logger.info(json.dumps({
                "event": "order.rejected",
                "ticker": candidate.ticker,
                "strike": candidate.strike,
                "option_type": candidate.option_type,
                "expiration": candidate.expiration,
                "limit_price": limit_price,
                "reason": reason,
                "ibkr_reason": ibkr_reason,
                "attempt": attempt,
            }))
            await notify(
                f"\u26a0\ufe0f ORDER REJECTED: {candidate.ticker} "
                f"${candidate.strike:.0f} {candidate.option_type} — {reason}",
                AlertLevel.WARNING,
            )
            raise OrderRejectedException(reason)

        logger.info(
            "Order placed: orderId=%d, status=%s",
            trade.order.orderId, trade.orderStatus.status,
        )

        # Wait for fill
        filled = await _wait_for_fill(trade)

        if filled:
            fill_price = trade.orderStatus.avgFillPrice
            logger.info(
                "ORDER FILLED: %s %s $%.2f strike at $%.2f premium (attempt %d).",
                candidate.ticker, candidate.option_type,
                candidate.strike, fill_price, attempt + 1,
            )
            # Capture IBKR commission
            exec_id = trade.fills[-1].execution.execId if trade.fills else None
            commission = await ibkr.get_commission(exec_id) if exec_id else 0.0
            await _record_position(candidate, fill_price, campaign_id, commission)
            opt_label = "Put" if candidate.option_type == "P" else "Call"
            trade_logger.info(json.dumps({
                "event": "order.filled",
                "ticker": candidate.ticker,
                "strike": candidate.strike,
                "option_type": candidate.option_type,
                "expiration": candidate.expiration,
                "fill_price": fill_price,
                "limit_price": limit_price,
                "attempt": attempt + 1,
                "delta": candidate.delta,
            }))
            await notify(
                f"STO 1x {candidate.ticker} ${candidate.strike:.0f} {opt_label} "
                f"filled at ${fill_price:.2f}",
                AlertLevel.TRADE,
            )
            return trade

        # Check for partial fill before cancelling
        filled_qty = trade.orderStatus.filled
        if filled_qty > 0:
            # Partial fill — record what we got, treat as success
            fill_price = trade.orderStatus.avgFillPrice
            logger.info(
                "PARTIAL FILL: %s %s $%.2f — %d of %d contracts at $%.2f. Recording as filled.",
                candidate.ticker, candidate.option_type, candidate.strike,
                int(filled_qty), 1, fill_price,
            )
            ibkr.ib.cancelOrder(trade.order)
            await asyncio.sleep(1)
            await _record_position(candidate, fill_price, campaign_id)
            trade_logger.info(json.dumps({
                "event": "order.partial_fill",
                "ticker": candidate.ticker,
                "strike": candidate.strike,
                "option_type": candidate.option_type,
                "expiration": candidate.expiration,
                "fill_price": fill_price,
                "filled_qty": int(filled_qty),
                "attempt": attempt + 1,
            }))
            return trade

        # Not filled at all — cancel and retry with better price
        logger.info(
            "Order NOT filled within %ds (attempt %d/%d). Cancelling.",
            ORDER_FILL_TIMEOUT, attempt + 1, max_retries,
        )
        ibkr.ib.cancelOrder(trade.order)
        await asyncio.sleep(2)

    # No fill. `attempts_made` is what was actually placed, which is NOT
    # `max_retries` whenever the ladder broke early on slippage or min premium —
    # logging the setting instead of the count is what disguised the slippage
    # unit mismatch above as a liquidity problem.
    ladder_exhausted = attempts_made >= max_retries
    reason = "all_retries_exhausted" if ladder_exhausted else "slippage_ladder_truncated"
    await _log_trade_event(candidate, "ORDER_CANCELLED", {
        "reason": reason,
        "attempts_made": attempts_made,
        "max_retries": max_retries,
        "base_price": base_price,
        "slippage_step": slippage_step,
        "max_slippage": max_slippage,
    })
    trade_logger.info(json.dumps({
        "event": "order.cancelled",
        "ticker": candidate.ticker,
        "strike": candidate.strike,
        "option_type": candidate.option_type,
        "expiration": candidate.expiration,
        "base_price": base_price,
        "reason": reason,
        "attempts_made": attempts_made,
        "max_retries": max_retries,
        "slippage_step": slippage_step,
        "max_slippage": max_slippage,
    }))
    logger.warning(
        "%d of %d order attempts placed for %s %s $%.2f — none filled "
        "(step $%.2f, ladder cap $%.2f).",
        attempts_made, max_retries, candidate.ticker, candidate.option_type,
        candidate.strike, slippage_step, max_slippage,
    )
    return None


async def _wait_for_fill(trade) -> bool:
    """Wait for an order to fill, with timeout. Delegates to shared utility."""
    return await wait_for_fill(trade, ORDER_FILL_TIMEOUT)


async def _record_position(candidate: OptionCandidate, fill_price: float, campaign_id: int | None = None, commission: float = 0.0) -> None:
    """Record the filled position in the database, linked to a campaign."""
    option_type = "PUT" if candidate.option_type == "P" else "CALL"
    event_type = "CSP_SOLD" if option_type == "PUT" else "CC_SOLD"
    premium_total = round(fill_price * 100, 2)

    # Create or get campaign
    if campaign_id is None:
        campaign_id = await _get_or_create_campaign(candidate.ticker)

    # Insert position with campaign link
    await db.execute(
        """
        INSERT INTO positions (
            ticker, option_type, action, strike_price, expiration,
            contracts, premium_received, status, ib_contract_id, campaign_id
        ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
        """,
        candidate.ticker,
        option_type,
        "SELL_TO_OPEN",
        candidate.strike,
        _parse_expiration(candidate.expiration),
        1,
        premium_total,
        "OPEN",
        candidate.contract.conId,
        campaign_id,
    )

    # Update campaign totals
    await db.execute(
        "UPDATE campaigns SET total_premium_received = total_premium_received + $1 WHERE id = $2",
        premium_total, campaign_id,
    )
    if commission > 0:
        await db.execute(
            "UPDATE campaigns SET total_commissions = total_commissions + $1 WHERE id = $2",
            commission, campaign_id,
        )

    # Get the position ID for the trade log
    rows = await db.run_query(
        "SELECT id FROM positions WHERE ib_contract_id = $1 AND status = 'OPEN' ORDER BY opened_at DESC LIMIT 1",
        candidate.contract.conId,
    )
    position_id = rows[0]["id"] if rows else None

    # Log the trade event
    await db.execute(
        """
        INSERT INTO trade_log (position_id, ticker, event_type, details)
        VALUES ($1, $2, $3, $4)
        """,
        position_id,
        candidate.ticker,
        event_type,
        _build_details_json(candidate, fill_price),
    )

    logger.info("Position recorded in database (id=%s, campaign=%s).", position_id, campaign_id)


async def _get_or_create_campaign(ticker: str) -> int:
    """Get an active campaign for this ticker, or create a new one."""
    rows = await db.run_query(
        "SELECT id FROM campaigns WHERE ticker = $1 AND status IN ('ACTIVE', 'ROLL_IN_PROGRESS') ORDER BY started_at DESC LIMIT 1",
        ticker,
    )
    if rows:
        return rows[0]["id"]

    # Create new campaign
    await db.execute(
        "INSERT INTO campaigns (ticker, status) VALUES ($1, 'ACTIVE')",
        ticker,
    )
    rows = await db.run_query(
        "SELECT id FROM campaigns WHERE ticker = $1 AND status = 'ACTIVE' ORDER BY started_at DESC LIMIT 1",
        ticker,
    )
    return rows[0]["id"]


async def _log_trade_event(candidate: OptionCandidate, event_type: str, details: dict) -> None:
    """Log a trade event to the database."""
    import json
    await db.execute(
        """
        INSERT INTO trade_log (ticker, event_type, details)
        VALUES ($1, $2, $3)
        """,
        candidate.ticker,
        event_type,
        json.dumps(details),
    )


def _build_details_json(candidate: OptionCandidate, fill_price: float) -> str:
    """Build a JSON string with trade details."""
    import json
    return json.dumps({
        "strike": candidate.strike,
        "expiration": candidate.expiration,
        "option_type": candidate.option_type,
        "delta": candidate.delta,
        "bid": candidate.bid,
        "ask": candidate.ask,
        "mid": candidate.mid,
        "fill_price": fill_price,
        "premium_total": round(fill_price * 100, 2),
        "dte": candidate.dte,
        "con_id": candidate.contract.conId,
    })


def _parse_expiration(expiration_str: str):
    """Parse expiration string to date object."""
    from datetime import date as dt_date
    if len(expiration_str) == 8:
        return dt_date(int(expiration_str[:4]), int(expiration_str[4:6]), int(expiration_str[6:8]))
    return dt_date.fromisoformat(expiration_str[:10])
