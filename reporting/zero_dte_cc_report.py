"""
0DTE Covered Call reporting queries.

Mirrors zero_dte_report.py but queries zero_dte_cc_log.
CC-specific: includes cost_basis, EXERCISED status, capital gain P&L.
"""

import logging
from datetime import date, timedelta

from db.connection import db

logger = logging.getLogger("reporting")


async def get_zero_dte_cc_summary_today() -> dict:
    """Get a summary of today's 0DTE CC activity."""
    rows = await db.run_query(
        """
        SELECT status, ticker, pnl, entry_premium, exit_premium, cost_basis, quantity
        FROM zero_dte_cc_log
        WHERE trade_date = CURRENT_DATE
        ORDER BY ticker
        """
    )
    if not rows:
        return {"trades_opened": 0, "trades_closed": 0, "total_pnl": 0.0, "skipped": [], "details": []}

    trades_opened = 0
    trades_closed = 0
    total_pnl = 0.0
    skipped = []
    details = []

    for row in rows:
        status = row["status"]
        ticker = row["ticker"]
        if status in ("PROFIT_TAKEN", "EOD_CLOSED", "ASSIGNED", "EXERCISED"):
            trades_opened += 1
            trades_closed += 1
            pnl = float(row["pnl"]) if row["pnl"] else 0.0
            total_pnl += pnl
            details.append({
                "ticker": ticker, "status": status, "pnl": pnl,
                "entry": float(row["entry_premium"]) if row["entry_premium"] else 0,
                "exit": float(row["exit_premium"]) if row["exit_premium"] else 0,
                "quantity": int(row["quantity"]) if row.get("quantity") is not None else 1,
            })
        elif status == "OPEN":
            trades_opened += 1
            details.append({
                "ticker": ticker, "status": "OPEN", "pnl": 0.0,
                "entry": float(row["entry_premium"]) if row["entry_premium"] else 0,
                "exit": 0,
                "quantity": int(row["quantity"]) if row.get("quantity") is not None else 1,
            })
        elif status in ("SKIPPED", "FAILED", "RESTRICTED", "FROZEN"):
            skipped.append({"ticker": ticker, "status": status})

    return {
        "trades_opened": trades_opened,
        "trades_closed": trades_closed,
        "total_pnl": total_pnl,
        "skipped": skipped,
        "details": details,
    }


async def get_zero_dte_cc_stats(days: int = 30) -> dict:
    """Aggregate 0DTE CC statistics over the last N days."""
    since = date.today() - timedelta(days=days)
    rows = await db.run_query(
        """
        SELECT trade_date, ticker, status, pnl, entry_premium, exit_premium, quantity
        FROM zero_dte_cc_log
        WHERE trade_date >= $1 AND status IN ('PROFIT_TAKEN', 'EOD_CLOSED', 'ASSIGNED', 'EXERCISED')
        ORDER BY trade_date DESC
        """,
        since,
    )
    if not rows:
        return {"period_days": days, "total_trades": 0, "winners": 0, "losers": 0,
                "win_rate": 0.0, "total_pnl": 0.0, "avg_pnl": 0.0, "best_trade": 0.0, "worst_trade": 0.0}

    total_trades = len(rows)
    pnls = [float(r["pnl"]) for r in rows if r["pnl"] is not None]
    winners = sum(1 for p in pnls if p > 0)
    losers = sum(1 for p in pnls if p <= 0)
    total_pnl = sum(pnls)
    avg_pnl = total_pnl / len(pnls) if pnls else 0

    return {
        "period_days": days,
        "total_trades": total_trades,
        "winners": winners,
        "losers": losers,
        "win_rate": (winners / total_trades * 100) if total_trades > 0 else 0,
        "total_pnl": total_pnl,
        "avg_pnl": avg_pnl,
        "best_trade": max(pnls) if pnls else 0,
        "worst_trade": min(pnls) if pnls else 0,
    }
