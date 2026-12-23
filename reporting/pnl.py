"""
P&L calculation and reporting queries.

Provides methods for:
- Realized P&L from completed campaigns
- Active position summaries
- Daily NLV change
- Cash utilization
"""

import logging
from datetime import date, timedelta

from db.connection import db

logger = logging.getLogger("reporting")


async def _calculate_campaign_pnl(row) -> dict:
    """
    Calculate P&L for a single campaign row.

    Formula:
      net_premium = total_premium_received - close_cost - total_roll_debits - total_commissions
      capital_gain = (call_strike - put_strike) * 100  [if assigned and called away]
      realized_pnl = net_premium + capital_gain

    close_cost captures BTC costs from profit-taking;
    total_roll_debits captures net debits from defensive DTE rolls;
    total_commissions captures all IBKR fees (STO + BTC + assignment/exercise).
    For campaigns where CSP expired worthless (no assignment), capital_gain = 0.
    """
    campaign_id = row["id"]
    premium = float(row["total_premium_received"])
    close_cost = float(row["close_cost"])
    debits = float(row["total_roll_debits"])
    commissions = float(row["total_commissions"])
    net_premium = premium - close_cost - debits - commissions

    capital_gain = 0.0
    if row.get("assigned_strike"):
        # Find the CC that got exercised to get call strike
        cc_rows = await db.run_query(
            """
            SELECT strike_price FROM positions
            WHERE campaign_id = $1 AND option_type = 'CALL' AND status = 'EXERCISED'
            ORDER BY closed_at DESC LIMIT 1
            """,
            campaign_id,
        )
        if cc_rows:
            call_strike = float(cc_rows[0]["strike_price"])
            put_strike = float(row["assigned_strike"])
            capital_gain = (call_strike - put_strike) * 100

    realized_pnl = net_premium + capital_gain

    return {
        "id": campaign_id,
        "ticker": row["ticker"],
        "net_premium": net_premium,
        "capital_gain": capital_gain,
        "realized_pnl": realized_pnl,
    }


async def get_realized_pnl() -> dict:
    """
    Calculate total realized P&L from all COMPLETED campaigns.
    """
    rows = await db.run_query(
        """
        SELECT
            id, ticker, total_premium_received, total_roll_debits, close_cost,
            total_commissions, assigned_strike, started_at, completed_at
        FROM campaigns
        WHERE status = 'COMPLETED'
        ORDER BY completed_at DESC
        """
    )

    total_pnl = 0.0
    campaigns = []

    for row in rows:
        result = await _calculate_campaign_pnl(row)
        total_pnl += result["realized_pnl"]
        result["completed_at"] = row["completed_at"]
        campaigns.append(result)

    return {
        "total_realized_pnl": total_pnl,
        "campaigns": campaigns,
    }


async def get_campaigns_completed_today() -> list[dict]:
    """Get campaigns that completed today."""
    rows = await db.run_query(
        """
        SELECT id, ticker, total_premium_received, total_roll_debits, close_cost, total_commissions, assigned_strike
        FROM campaigns
        WHERE status = 'COMPLETED' AND completed_at::date = CURRENT_DATE
        """
    )

    results = []
    for row in rows:
        result = await _calculate_campaign_pnl(row)
        results.append({
            "id": result["id"],
            "ticker": result["ticker"],
            "realized_pnl": result["realized_pnl"],
        })

    return results


async def get_active_positions_summary() -> list[dict]:
    """
    Get summary of all open positions with current profit % and DTE.
    """
    rows = await db.run_query(
        """
        SELECT id, ticker, option_type, strike_price, expiration,
               premium_received, ib_contract_id
        FROM positions
        WHERE status = 'OPEN'
        ORDER BY expiration ASC
        """
    )

    today = date.today()
    positions = []

    for row in rows:
        expiration = row["expiration"]
        dte = (expiration - today).days
        premium = float(row["premium_received"])

        positions.append({
            "id": row["id"],
            "ticker": row["ticker"],
            "option_type": row["option_type"],
            "strike": float(row["strike_price"]),
            "expiration": expiration,
            "dte": dte,
            "premium_received": premium,
            "con_id": row["ib_contract_id"],
        })

    return positions


async def get_zero_dte_positions_summary() -> list[dict]:
    """Get summary of today's open 0DTE positions from zero_dte_log."""
    rows = await db.run_query(
        """
        SELECT ticker, strike_price, entry_premium, delta_at_entry, opened_at, quantity
        FROM zero_dte_log
        WHERE status = 'OPEN' AND trade_date = CURRENT_DATE
        ORDER BY opened_at ASC
        """
    )

    positions = []
    for row in rows:
        positions.append({
            "ticker": row["ticker"],
            "strike": float(row["strike_price"]),
            "entry_premium": float(row["entry_premium"]),
            "delta": float(row["delta_at_entry"]) if row["delta_at_entry"] else 0.0,
            "opened_at": row["opened_at"],
            "quantity": int(row["quantity"]) if row["quantity"] else 1,
        })
    return positions


async def get_zero_dte_cc_positions_summary() -> list[dict]:
    """Get summary of today's open 0DTE CC positions from zero_dte_cc_log."""
    rows = await db.run_query(
        """
        SELECT ticker, strike_price, entry_premium, delta_at_entry, opened_at, quantity, cost_basis
        FROM zero_dte_cc_log
        WHERE status = 'OPEN' AND trade_date = CURRENT_DATE
        ORDER BY opened_at ASC
        """
    )
    positions = []
    for row in rows:
        positions.append({
            "ticker": row["ticker"],
            "strike": float(row["strike_price"]),
            "entry_premium": float(row["entry_premium"]),
            "delta": float(row["delta_at_entry"]) if row["delta_at_entry"] else 0.0,
            "opened_at": row["opened_at"],
            "quantity": int(row["quantity"]) if row["quantity"] else 1,
            "cost_basis": float(row["cost_basis"]) if row["cost_basis"] else 0.0,
        })
    return positions


async def get_daily_nlv_change() -> dict:
    """
    Compare today's latest portfolio snapshot with yesterday's latest.
    Returns NLV change (absolute and percentage).
    """
    today_row = await db.run_query(
        """
        SELECT net_liquidation, cash_balance, recorded_at
        FROM portfolio_snapshots
        WHERE recorded_at::date = CURRENT_DATE
        ORDER BY recorded_at DESC LIMIT 1
        """
    )

    yesterday_row = await db.run_query(
        """
        SELECT net_liquidation, cash_balance, recorded_at
        FROM portfolio_snapshots
        WHERE recorded_at::date = CURRENT_DATE - INTERVAL '1 day'
        ORDER BY recorded_at DESC LIMIT 1
        """
    )

    if not today_row:
        return {"today_nlv": 0, "yesterday_nlv": 0, "change": 0, "change_pct": 0}

    today_nlv = float(today_row[0]["net_liquidation"])
    today_cash = float(today_row[0]["cash_balance"])

    if yesterday_row:
        yesterday_nlv = float(yesterday_row[0]["net_liquidation"])
    else:
        yesterday_nlv = today_nlv  # First day, no change

    change = today_nlv - yesterday_nlv
    change_pct = (change / yesterday_nlv * 100) if yesterday_nlv > 0 else 0

    return {
        "today_nlv": today_nlv,
        "today_cash": today_cash,
        "yesterday_nlv": yesterday_nlv,
        "change": change,
        "change_pct": change_pct,
    }


async def get_cash_utilization() -> dict:
    """
    Calculate settled cash vs total collateral tied up in positions.

    Delegates the "what does the wheel consume" arithmetic to
    `strategy/wheel_capital.py` so there is one implementation of it, and adds
    the budget view on top. The first four keys are load-bearing for
    `telegram_commands.py` and `reporting/eod_report.py` — keep them.
    """
    from ibkr.client import ibkr
    from strategy.wheel_capital import get_wheel_capital

    settled_cash = await ibkr.get_settled_cash()
    capital = await get_wheel_capital()

    total_capital = settled_cash + capital.csp_collateral
    utilization_pct = (capital.csp_collateral / total_capital * 100) if total_capital > 0 else 0

    return {
        "settled_cash": settled_cash,
        "collateral_tied": capital.csp_collateral,
        "total_capital": total_capital,
        "utilization_pct": utilization_pct,
        # Budget view.
        "assigned_cost": capital.assigned_cost,
        "wheel_budget": capital.budget,
        "wheel_committed": capital.total,
        "budget_remaining": capital.remaining,
        "budget_used_pct": (capital.total / capital.budget * 100) if capital.budget else 0.0,
    }


async def get_active_premium() -> dict:
    """
    Premium COLLECTED on ACTIVE campaigns. NOT unrealized P&L.

    For each ACTIVE campaign: total_premium_received - total_roll_debits - total_commissions
    This represents premium captured so far after accounting for defensive rolls and IBKR fees.
    Does NOT include close_cost (only set at campaign completion).

    This number only goes up, and it says nothing about what the open short puts
    are now worth. Reported on its own it reads as profit: a put sold at a
    $400 strike on a stock now trading at $300 is counted purely as the premium
    it brought in. Pair it with `get_open_csp_mark()` wherever
    it is displayed.
    """
    rows = await db.run_query(
        """
        SELECT SUM(total_premium_received - total_roll_debits - total_commissions) AS active_premium,
               COUNT(*) AS campaign_count
        FROM campaigns
        WHERE status = 'ACTIVE'
        """
    )

    if not rows or rows[0]["active_premium"] is None:
        return {"active_premium": 0.0, "campaign_count": 0}

    return {
        "active_premium": float(rows[0]["active_premium"]),
        "campaign_count": rows[0]["campaign_count"],
    }


async def get_open_csp_mark() -> dict:
    """Mark open wheel CSPs to intrinsic value — what they are actually worth.

    `premium_received - max(0, strike - spot) * 100 * contracts` per position.

    Intrinsic only, so it is a CONSERVATIVE (optimistic) estimate: an ITM put
    also carries time value, and buying it back would cost more than intrinsic.
    Treat it as an upper bound on the open book, not a fill price.

    Existing to answer the question `get_active_premium()` is routinely mistaken
    for — "am I actually up on these?". Positions with no available price are counted at
    premium only and reported in `unpriced` so a stale-price day cannot silently
    look like a good one.
    """
    from reporting.exposure import fetch_spot_prices

    rows = await db.run_query(
        """
        SELECT ticker, strike_price, contracts, premium_received
        FROM positions
        WHERE status = 'OPEN' AND option_type = 'PUT'
        """
    )
    if not rows:
        return {"mark": 0.0, "premium": 0.0, "intrinsic": 0.0,
                "position_count": 0, "unpriced": [], "underwater": []}

    prices = await fetch_spot_prices({r["ticker"] for r in rows})

    premium = intrinsic = 0.0
    unpriced: list[str] = []
    underwater: list[dict] = []

    for row in rows:
        ticker = row["ticker"]
        strike = float(row["strike_price"])
        contracts = int(row["contracts"] or 1)
        prem = float(row["premium_received"] or 0.0)
        premium += prem

        spot = prices.get(ticker)
        if spot is None or spot <= 0:
            unpriced.append(ticker)
            continue

        itm = max(0.0, strike - spot) * 100 * contracts
        intrinsic += itm
        if itm > prem:
            underwater.append({
                "ticker": ticker, "strike": strike, "spot": spot,
                "premium": prem, "intrinsic": itm, "mark": prem - itm,
            })

    underwater.sort(key=lambda p: p["mark"])
    return {
        "mark": premium - intrinsic,
        "premium": premium,
        "intrinsic": intrinsic,
        "position_count": len(rows),
        "unpriced": unpriced,
        "underwater": underwater,
    }
