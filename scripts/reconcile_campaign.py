#!/usr/bin/env python3
"""
Reconcile a single stale wheel campaign against IBKR.

Manual trading in the same account is invisible to the bot: it closes short
puts and sells assigned shares without ever writing a terminal event, so
`campaigns.status` stays ACTIVE and `positions.status` stays OPEN forever.
Those ghost rows are not cosmetic — `get_wheel_capital()` sums OPEN put
collateral, so they can exhaust the capital budget and halt CSP entry
entirely.

Deliberately one campaign per invocation and dry-run by default. These
must be resolved individually and never bulk-closed:
each carries booked premium, so flipping them to COMPLETED would register the
premium as a clean win and bury whatever the real outcome was.

Campaigns are closed as ABANDONED, not COMPLETED, whenever the true P&L is
unrecoverable. Both `reporting/pnl.py::get_realized_pnl` and
`reporting/performance.py::get_wheel_performance` filter on
`status = 'COMPLETED'`, so ABANDONED removes the campaign from the exposure
and orphan views without injecting a fabricated win into the win rate.

Usage:
    python3 scripts/reconcile_campaign.py --campaign-id 41
    python3 scripts/reconcile_campaign.py --campaign-id 41 --apply
"""
import argparse
import asyncio
import json
import os
import sys

# Same bootstrap as the other scripts in this directory — they run as
# `python3 scripts/<name>.py` from the repo root, which does not put the
# repo on sys.path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from db.connection import db

DEFAULT_REASON = "closed manually outside the bot; true P&L unrecoverable"


async def _ibkr_tickers_held() -> set[str] | None:
    """
    Symbols with a live position at IBKR, or None if the broker can't be read.

    None and empty mean very different things here — an unreadable broker must
    never be mistaken for a flat one, or this tool would happily close live
    positions. The caller refuses to proceed on None.
    """
    try:
        from ib_insync import IB
    except ImportError:
        return None
    ib = IB()
    try:
        # clientId 96: distinct from the engine (0/1), exposure.py (98) and
        # other one-shot scripts (99), so this never evicts a running session.
        await ib.connectAsync("ib-gateway", 4004, clientId=96, timeout=10)
    except Exception as exc:
        print(f"  ! IBKR connect failed: {exc}")
        return None
    try:
        positions = await ib.reqPositionsAsync()
        return {p.contract.symbol for p in positions if int(p.position) != 0}
    except Exception as exc:
        print(f"  ! IBKR position fetch failed: {exc}")
        return None
    finally:
        ib.disconnect()


async def reconcile(campaign_id: int, apply: bool, reason: str) -> int:
    rows = await db.run_query(
        "SELECT id, ticker, status, total_premium_received, assigned_strike, notes "
        "FROM campaigns WHERE id = $1",
        campaign_id,
    )
    if not rows:
        print(f"Campaign {campaign_id} not found.")
        return 1
    c = rows[0]
    if c["status"] not in ("ACTIVE", "ROLL_IN_PROGRESS"):
        print(f"Campaign {campaign_id} ({c['ticker']}) is already {c['status']} — nothing to do.")
        return 0

    positions = await db.run_query(
        "SELECT id, option_type, strike_price, expiration, contracts, status "
        "FROM positions WHERE campaign_id = $1 ORDER BY id",
        campaign_id,
    )
    open_positions = [p for p in positions if p["status"] == "OPEN"]

    print(f"Campaign {campaign_id}: {c['ticker']} {c['status']} "
          f"premium=${float(c['total_premium_received']):,.2f}")
    for p in positions:
        flag = "  <- will close" if p["status"] == "OPEN" else ""
        print(f"  position {p['id']}: {p['option_type']} ${float(p['strike_price'])} "
              f"exp {p['expiration']} x{p['contracts']} [{p['status']}]{flag}")

    # Safety gate: never touch a campaign whose ticker is still live at IBKR.
    held = await _ibkr_tickers_held()
    if held is None:
        print("  ABORT: could not read IBKR positions. Refusing to act blind.")
        return 1
    if c["ticker"] in held:
        print(f"  ABORT: IBKR still holds a {c['ticker']} position. "
              f"This campaign is not stale — investigate before closing it.")
        return 1
    print(f"  IBKR: flat on {c['ticker']} — confirmed stale.")

    ul = await db.run_query(
        "SELECT shares_held FROM underlyings WHERE ticker = $1", c["ticker"]
    )
    if ul:
        print(f"  underlyings: {ul[0]['shares_held']} shares -> will be deleted")

    if not apply:
        print("  DRY RUN — no changes written. Re-run with --apply to commit.")
        return 0

    note = f"Reconciled {_today()}: {reason}"
    for p in open_positions:
        await db.execute(
            "UPDATE positions SET status = 'CLOSED', closed_at = NOW(), "
            "notes = TRIM(BOTH ' ' FROM COALESCE(notes, '') || ' ' || $2) WHERE id = $1",
            p["id"], note,
        )
        await db.execute(
            "INSERT INTO trade_log (position_id, ticker, event_type, details) "
            "VALUES ($1, $2, 'INFO', $3::jsonb)",
            p["id"], c["ticker"],
            json.dumps({
                "event": "manual_trade_reconcile",
                "campaign_id": campaign_id,
                "reason": reason,
                "pnl_booked": False,
            }),
        )
        print(f"  position {p['id']} -> CLOSED")

    if ul:
        await db.execute("DELETE FROM underlyings WHERE ticker = $1", c["ticker"])
        print(f"  underlyings row for {c['ticker']} deleted")

    await db.execute(
        "UPDATE campaigns SET status = 'ABANDONED', completed_at = NOW(), "
        "notes = TRIM(BOTH ' ' FROM COALESCE(notes, '') || ' ' || $2) WHERE id = $1",
        campaign_id, note,
    )
    print(f"  campaign {campaign_id} -> ABANDONED (excluded from realized P&L and win rate)")
    return 0


def _today() -> str:
    from datetime import date
    return date.today().isoformat()


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--campaign-id", type=int, required=True)
    ap.add_argument("--apply", action="store_true",
                    help="commit the changes (default is a dry run)")
    ap.add_argument("--reason", default=DEFAULT_REASON)
    args = ap.parse_args()

    await db.connect()
    try:
        return await reconcile(args.campaign_id, args.apply, args.reason)
    finally:
        await db.disconnect()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
