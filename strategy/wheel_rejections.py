"""
Wheel skip accounting — why a CC or CSP did not happen.

A day with no wheel trades used to read the same whether the market offered
nothing, every ticker was in earnings blackout, or a bug blocked the lot. Every
skip reason was a `logger.info(...)` and nothing more, so it died with the log
buffer and was never reported.

Skip sites each know exactly which case they are, so they pass a category
directly rather than having a free-text reason mapped by substring match. A
reworded log line cannot quietly change how a skip is counted.

Kept in its own module, with no heavy imports, so reporting code can read the
category lists without importing the trading engine.
"""

import logging

logger = logging.getLogger("wheel.rejections")

#: Why a covered call was not sold on shares we hold.
CC_CATEGORIES = {
    "cc_open":        "a wheel or 0DTE covered call is already open",
    "earnings":       "ticker is in the earnings blackout window",
    "ex_div_lockout": "ex-dividend date has not passed yet",
    "below_one_lot":  "fewer than 100 shares — no full contract",
    "no_candidate":   "scan found no strike meeting delta/premium rules",
    "order_rejected": "IBKR rejected the order; cooldown set",
    "not_filled":     "order was placed but never filled",
}

#: Why a cash-secured put was not sold on a watchlist ticker.
#:
#: The first six are eligibility outcomes. The rest were added with the
#: capital budget: four close long-standing gaps where the CSP path only logged
#: (its CC twin already had a category), and the remainder describe the budget
#: and the bounded scan. Before this, a CSP that found no candidate, went
#: unfilled, was rejected by IBKR, or could not be afforded all looked identical
#: from the outside — a silent `continue`.
CSP_CATEGORIES = {
    "open_position":     "an option position is already open on this ticker",
    "earnings":          "ticker is in the earnings blackout window",
    "zero_dte_ticker":   "0DTE ETF — fenced out of the wheel",
    "cooldown":          "T+1 settlement cooldown after a rejected order",
    "holds_shares":      "we hold assigned shares — covered-call territory",
    "max_positions":     "portfolio is at max_positions — no CSP step this cycle",
    # Previously silent outcomes, mirroring the CC categories above.
    "no_candidate":      "scan found no strike meeting delta/premium rules",
    "not_filled":        "order was placed but never filled",
    "order_rejected":    "IBKR rejected the order; cooldown set",
    "insufficient_cash": "not enough settled cash to secure the put",
    # Capital budget.
    "budget_exhausted":  "the wheel's capital budget is fully committed",
    "position_cap":      "strike would exceed the per-position collateral cap",
    "price_too_high":    "share price too high for any strike to fit the cap",
    # Contract quality and scan bounds.
    "delta_out_of_band": "nearest strike's delta is outside the target band",
    "illiquid_chain":    "every candidate strike failed the spread/OI gate",
    "scan_timeout":      "option chain scan exceeded its timeout",
    "scan_budget":       "per-cycle scan limit reached before this ticker",
}

#: Ticker placeholder for a constraint that is portfolio-wide rather than
#: per-ticker. `max_positions` short-circuits the whole CSP step before any
#: ticker is considered, so attributing it to individual tickers would invent
#: information we do not have.
PORTFOLIO_WIDE = "*"

ALL_CATEGORIES = set(CC_CATEGORIES) | set(CSP_CATEGORIES)

#: Categories an operator might actually want to act on, as opposed to routine
#: bookkeeping. Drives a warning banner. `cc_open`/`open_position`
#: and `holds_shares` are the system working as designed; earnings and cooldowns
#: are external constraints worth seeing; `order_rejected` is a real problem.
#:
#: The capital-budget categories are deliberately NOT here. On a small budget
#: `budget_exhausted`, `position_cap` and `price_too_high` are the expected
#: steady state — most cycles, most tickers — and banner-ing them would train the
#: operator to ignore the banner. Their daily counters are the diagnostic.
#: `scan_timeout` IS blocking: it is the hung-IBKR-request class that can
#: silently stall an engine, and it must reach a human.
BLOCKING_CATEGORIES = frozenset({
    "earnings", "ex_div_lockout", "cooldown", "order_rejected", "scan_timeout",
})


async def record_wheel_rejections(trade_date, counts: dict) -> int:
    """Persist a batch of tallies. Never raises into the trading loop.

    `counts` maps (ticker, engine, category) -> {"count": int, "last_reason": str}.
    Rows accumulate: re-running a cycle adds to the counter rather than
    replacing it, which is what makes the 5-minute cadence affordable.
    """
    if not counts:
        return 0

    from db.connection import db

    written = 0
    for (ticker, engine, category), data in counts.items():
        try:
            await db.execute(
                """
                INSERT INTO wheel_rejections
                    (trade_date, ticker, engine, category, count, last_reason, updated_at)
                VALUES ($1, $2, $3, $4, $5, $6, NOW())
                ON CONFLICT (trade_date, ticker, engine, category) DO UPDATE
                SET count       = wheel_rejections.count + EXCLUDED.count,
                    last_reason = EXCLUDED.last_reason,
                    updated_at  = NOW()
                """,
                trade_date, ticker, engine, category,
                int(data.get("count", 0)), data.get("last_reason"),
            )
            written += 1
        except Exception as exc:
            # Diagnostics must never take down the wheel. One bad row is worth
            # strictly less than the cycle it would otherwise abort.
            logger.error("Could not record wheel rejection %s/%s/%s: %s",
                         ticker, engine, category, exc)
    return written
