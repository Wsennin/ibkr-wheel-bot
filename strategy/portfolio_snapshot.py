"""
Daily IBKR portfolio snapshot — full account dump before trading starts.

Captures every position (stocks, options, futures) and account summary
from IBKR, writing a timestamped JSON record to logs/portfolio_snapshot.log.
Runs once per calendar day (guarded by _last_snapshot_date).
"""

import json
import logging
from datetime import date

from ibkr.client import ibkr

logger = logging.getLogger("system")
snapshot_logger = logging.getLogger("portfolio_snapshot")

_last_snapshot_date: date | None = None


async def take_portfolio_snapshot() -> None:
    """
    Dump the full IBKR portfolio and account summary to a JSON log line.
    Only runs once per calendar day — subsequent calls are no-ops.
    """
    global _last_snapshot_date

    today = date.today()
    if _last_snapshot_date == today:
        return

    try:
        portfolio_items = ibkr.ib.portfolio()
        positions_data = []
        for item in portfolio_items:
            c = item.contract
            positions_data.append({
                "symbol": c.symbol,
                "sec_type": c.secType,
                "strike": c.strike if c.secType == "OPT" else None,
                "right": c.right if c.secType == "OPT" else None,
                "expiry": c.lastTradeDateOrContractMonth if c.secType == "OPT" else None,
                "con_id": c.conId,
                "position": int(item.position),
                "avg_cost": float(item.averageCost) if item.averageCost else 0.0,
                "market_price": float(item.marketPrice) if item.marketPrice else 0.0,
                "market_value": float(item.marketValue) if item.marketValue else 0.0,
                "unrealized_pnl": float(item.unrealizedPNL) if item.unrealizedPNL else 0.0,
                "realized_pnl": float(item.realizedPNL) if item.realizedPNL else 0.0,
            })

        # Account summary
        account_values = {}
        try:
            summary = await ibkr.ib.accountSummaryAsync()
            for s in summary:
                account_values[s.tag] = s.value
        except Exception:
            summary = await ibkr.ib.accountSummaryAsync(currency="BASE")
            for s in summary:
                account_values[s.tag] = s.value

        snapshot = {
            "event": "portfolio_snapshot",
            "date": today.isoformat(),
            "timestamp": str(ibkr.ib.time) if hasattr(ibkr.ib, 'time') else None,
            "positions": positions_data,
            "position_count": len(positions_data),
            "account": account_values,
        }

        snapshot_logger.info(json.dumps(snapshot))
        _last_snapshot_date = today
        logger.info("Portfolio snapshot captured: %d positions.", len(positions_data))

    except Exception as exc:
        logger.warning("Portfolio snapshot failed: %s", exc)
