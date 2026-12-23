"""
Wheel Exposure Snapshot — live risk view for active campaigns.

Provides a single function get_wheel_exposure() that returns the current
state of all ACTIVE wheel campaigns versus what IBKR actually holds.

Design:
  - IBKR positions() is the source of truth for live holdings
  - DB campaigns provides premium context (what we collected)
  - DB underlyings provides cost basis history for assigned shares
  - 0DTE ETFs (SPY, QQQ, IWM) are EXCLUDED — they belong to the 0DTE CC
    engine, not the wheel strategy

The orphaned_campaigns count is NOT a cosmetic warning — it's a data
integrity signal. A non-zero orphan count means the DB's ACTIVE/COMPLETED
statuses are stale and realized P&L computed from campaigns may be wrong.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from db.connection import db

logger = logging.getLogger("reporting")

# Tickers that belong to 0DTE, not wheel — their shares/positions are
# managed by the 0DTE CC engine and should not appear in wheel exposure.
_0DTE_ETF_TICKERS = frozenset({"SPY", "QQQ", "IWM"})


# ── Data Structures ────────────────────────────────────────────────────────────


@dataclass
class TickerExposure:
    """Exposure for a single ticker with assigned shares."""
    ticker: str
    shares: int = 0
    avg_cost_basis: float = 0.0       # from underlyings (strike at assignment)
    net_cost_basis: float = 0.0        # after premium cushion applied
    current_price: float = 0.0         # live or yfinance
    market_value: float = 0.0
    unrealized_pnl: float = 0.0
    is_underwater: bool = False
    campaign_id: int | None = None


@dataclass
class ExposureSnapshot:
    """Complete wheel exposure at a point in time."""

    # ── Active campaigns (from DB) ──
    active_count: int = 0
    active_premium: float = 0.0        # net premium locked in (premium − rolls − comms)
    active_campaigns: list[dict] = field(default_factory=list)
    # Each: {id, ticker, status, net_premium, assigned_strike, started_at}

    # ── CSP exposure (IBKR short puts) ──
    csp_count: int = 0
    csp_notional: float = 0.0          # SUM(strike × 100)
    csp_unrealized: float = 0.0        # IBKR unrealized P&L on short puts
    # Per-ticker breakdown behind those totals. _fetch_ibkr_positions() already
    # returns this detail; it used to be summed and thrown away, which left consumers
    # with no short-put P&L to show at all — `per_ticker`
    # below covers only tickers we hold SHARES in.
    # Each: {ticker, count, notional, unrealized}
    per_csp: list[dict] = field(default_factory=list)

    # ── Assigned share exposure ──
    assigned_count: int = 0            # tickers with shares held
    assigned_value: float = 0.0        # total market value
    assigned_cost: float = 0.0         # total net cost basis
    assigned_unrealized: float = 0.0   # total unrealized P&L

    # ── Underwater positions ──
    underwater_count: int = 0
    underwater_amount: float = 0.0     # total unrealized loss on underwater positions
    per_ticker: list[TickerExposure] = field(default_factory=list)

    # ── Data integrity ──
    orphaned_campaigns: int = 0        # DB ACTIVE but no IBKR position
    orphaned_tickers: list[str] = field(default_factory=list)
    # Detailed list for investigation
    orphaned_details: list[dict] = field(default_factory=list)
    # Each: {campaign_id, ticker, status, net_premium, assigned_strike, started_at}
    ibkr_unavailable: bool = False     # IBKR connection failed — orphan detection skipped


# ── Public API ─────────────────────────────────────────────────────────────────


async def fetch_spot_prices(tickers: set[str] | list[str]) -> dict[str, float]:
    """Last close per ticker from one batched yfinance call.

    Best-effort: a ticker yfinance cannot resolve is simply absent from the
    result, so every caller must handle a missing key rather than assume
    coverage. Shared with `reporting/pnl.py::get_open_csp_mark` so the wheel's
    exposure view and its mark-to-market view cannot drift onto different
    prices and disagree about the same position.
    """
    prices: dict[str, float] = {}
    tickers = set(tickers)
    if not tickers:
        return prices

    try:
        import yfinance as yf
        ticker_str = " ".join(sorted(tickers))
        data = await asyncio.to_thread(
            lambda: yf.download(ticker_str, period="1d", interval="1d", progress=False)
        )
        if data is None or len(data) == 0:
            return prices

        # yfinance returns MultiIndex columns ('Close', 'AAPL') for multi-ticker
        # requests and flat columns for a single ticker.
        if isinstance(data.columns, pd.MultiIndex):
            for t in tickers:
                try:
                    if ("Close", t) in data.columns:
                        prices[t] = float(data[("Close", t)].iloc[-1])
                except Exception:
                    pass
        else:
            for t in tickers:
                try:
                    if "Close" in data.columns:
                        prices[t] = float(data["Close"].iloc[-1])
                except Exception:
                    pass
    except Exception as exc:
        logger.warning("yfinance batch price fetch failed: %s", exc)

    return prices


async def _fetch_ibkr_positions(
    host: str = "ib-gateway", port: int = 4004, client_id: int = 98
) -> tuple[dict[str, dict], dict[str, dict]] | None:
    """Fetch live positions and portfolio data from IBKR via a fresh one-shot
    connection.

    Returns (short_puts, stock_positions) dicts keyed by ticker, or ``None``
    if the gateway could not be reached at all. ``None`` and a pair of empty
    dicts mean different things and must not be conflated: an account that is
    genuinely flat returns empty dicts, and that is precisely the state an
    orphaned campaign produces. Inferring "IBKR is down" from emptiness would
    make a real orphan undetectable.

    The engine's ``ibkr.ib`` singleton may be disconnected or have stale
    cached positions, so we create a dedicated short-lived connection.

    Tries ``ib-gateway:4004`` (Docker internal), then falls back to
    ``localhost:4002`` (host-side socat bypass) so both the Docker engine
    and host-side cron jobs (EOD audit) can reach the gateway.

    short_puts[ticker] = {"notional", "count", "unrealized"}
    stock_positions[ticker] = {"shares", "market_price", "market_value",
                               "unrealized", "avg_cost"}
    """
    from ib_insync import IB

    short_puts: dict[str, dict] = {}
    stock_positions: dict[str, dict] = {}

    # Try Docker hostname first, then localhost socat bypass for host-side callers
    fallback_hosts = [("ib-gateway", 4004), ("localhost", 4002)]
    if (host, port) not in fallback_hosts:
        fallback_hosts.insert(0, (host, port))

    ib = IB()
    connected = False
    for try_host, try_port in fallback_hosts:
        try:
            await ib.connectAsync(try_host, try_port, clientId=client_id, timeout=10)
            connected = True
            break
        except Exception:
            continue

    if not connected:
        logger.warning("IBKR one-shot connect failed (tried %s)", fallback_hosts)
        return None

    try:
        # ── Positions (identifies what exists — contract + quantity) ──
        positions = await ib.reqPositionsAsync()
        for item in positions:
            c = item.contract
            pos = int(item.position)
            if c.secType == "OPT" and c.right == "P" and pos < 0:
                key = c.symbol
                abs_pos = abs(pos)
                if key in short_puts:
                    short_puts[key]["notional"] += abs_pos * c.strike * 100
                    short_puts[key]["count"] += 1
                else:
                    short_puts[key] = {
                        "notional": abs_pos * c.strike * 100,
                        "count": 1,
                        "unrealized": 0.0,
                    }
            elif c.secType == "STK" and pos > 0:
                key = c.symbol
                if key in _0DTE_ETF_TICKERS:
                    continue
                stock_positions[key] = {
                    "shares": pos,
                    "market_price": 0.0,
                    "market_value": 0.0,
                    "unrealized": 0.0,
                    "avg_cost": float(item.avgCost) if item.avgCost else 0.0,
                }

        # ── Portfolio (market values + unrealized P&L) ──
        for item in ib.portfolio():
            c = item.contract
            mkt = float(item.marketPrice or 0)
            val = float(item.marketValue or 0)
            unreal = float(item.unrealizedPNL or 0)
            if c.secType == "OPT" and c.right == "P" and c.symbol in short_puts:
                short_puts[c.symbol]["unrealized"] += unreal
            elif c.secType == "STK" and c.symbol in stock_positions:
                stock_positions[c.symbol].update({
                    "market_price": mkt,
                    "market_value": val,
                    "unrealized": unreal,
                    "avg_cost": stock_positions[c.symbol]["avg_cost"] or float(
                        item.averageCost or 0
                    ),
                })
    except Exception as exc:
        # Return None, not the half-built dicts. The caller only checks for
        # None to set `ibkr_unavailable`, so falling through here with empty
        # dicts is indistinguishable from "the account is flat" — and that
        # reads as *every* active campaign being orphaned at once. A failed
        # read must never masquerade as a broker verdict.
        logger.warning("IBKR position fetch failed: %s — reporting IBKR as unavailable.", exc)
        return None
    finally:
        ib.disconnect()

    return short_puts, stock_positions


async def get_wheel_exposure(client_id: int = 98) -> ExposureSnapshot:
    """
    Build a live exposure snapshot for all active wheel campaigns.

    Returns ExposureSnapshot with:
      - Active campaign count and premium (from DB)
      - Live CSP and share positions (from IBKR)
      - Underwater detection with net-cost-basis breakeven math
      - Orphan detection for DB/IBKR mismatches

    client_id: IBKR API client ID for the one-shot position-fetch connection.
    Callers that run alongside another caller of this function (e.g. the
    monitoring process running next to the EOD report's default 98) must
    pass a distinct ID — IBKR disconnects the older session on a clientId
    collision.
    """
    snap = ExposureSnapshot()

    try:
        # ── Step 1: Active campaigns from DB ──────────────────────────
        campaigns = await db.run_query(
            """
            SELECT id, ticker, status, total_premium_received,
                   total_roll_debits, total_commissions, assigned_strike, started_at
            FROM campaigns
            WHERE status IN ('ACTIVE', 'ROLL_IN_PROGRESS')
            ORDER BY started_at
            """
        )
        if not campaigns:
            return snap

        snap.active_count = len(campaigns)

        for row in campaigns:
            prem = float(row["total_premium_received"] or 0)
            debits = float(row["total_roll_debits"] or 0)
            comms = float(row["total_commissions"] or 0)
            net = round(prem - debits - comms, 2)
            snap.active_premium += net
            snap.active_campaigns.append({
                "id": row["id"],
                "ticker": row["ticker"],
                "status": row["status"],
                "net_premium": net,
                "assigned_strike": float(row["assigned_strike"]) if row["assigned_strike"] else None,
                "started_at": str(row["started_at"]) if row["started_at"] else None,
            })

        # ── Step 2: IBKR live positions ────────────────────────────────
        # Use a fresh one-shot connection instead of ibkr.ib (which may
        # be disconnected or have stale cached positions). client_id
        # avoids conflicts with the engine's primary connection (ID 1)
        # and with other one-shot callers of this function.
        fetched = await _fetch_ibkr_positions(client_id=client_id)

        # Guard: if IBKR is unreachable, skip orphan detection rather than
        # flagging every campaign as orphaned. The host-side venv can't reach
        # ib-gateway:4004; only the Docker engine can.
        #
        # Keyed on an explicit None — NOT on "both dicts came back empty". A
        # genuinely flat account also returns empty dicts, and that is exactly
        # what an orphaned campaign looks like, so inferring unavailability
        # from emptiness would trade a false positive for a false negative and
        # make real orphans undetectable.
        if fetched is None:
            logger.warning(
                "IBKR connection failed — %d active campaigns, cannot verify "
                "IBKR positions. Skipping orphan detection.",
                snap.active_count,
            )
            snap.ibkr_unavailable = True
            return snap

        short_puts, stock_positions = fetched

        # ── Step 3: CSP exposure ──────────────────────────────────────
        for ticker, sp in short_puts.items():
            snap.csp_count += sp["count"]
            snap.csp_notional += sp["notional"]
            snap.csp_unrealized += sp["unrealized"]
            # Keep the per-ticker detail as well as the totals — the sum alone
            # cannot tell you WHICH put is underwater.
            snap.per_csp.append({
                "ticker": ticker,
                "count": sp["count"],
                "notional": sp["notional"],
                "unrealized": sp["unrealized"],
            })

        # ── Step 4: Underlyings (cost basis from DB) ───────────────────
        underlyings_rows = await db.run_query(
            "SELECT ticker, shares_held, avg_cost_basis FROM underlyings WHERE shares_held > 0"
        )
        underlyings: dict[str, dict] = {}
        for row in underlyings_rows:
            ticker = row["ticker"]
            if ticker in _0DTE_ETF_TICKERS:
                continue
            underlyings[ticker] = {
                "shares": int(row["shares_held"]),
                "avg_cost_basis": float(row["avg_cost_basis"]),
            }

        # ── Step 5: Current prices (yfinance batch) ────────────────────
        prices: dict[str, float] = {}
        tickers_needed = set()
        for t in stock_positions:
            tickers_needed.add(t)
        # Also include assigned tickers from underlyings (may not be in IBKR anymore)
        for t in underlyings:
            tickers_needed.add(t)

        if tickers_needed:
            prices = await fetch_spot_prices(tickers_needed)

        # Fall back to IBKR market data for any missing prices
        for t in tickers_needed - set(prices.keys()):
            if t in stock_positions and stock_positions[t]["market_price"] > 0:
                prices[t] = stock_positions[t]["market_price"]

        # ── Step 6: Assigned share exposure + underwater detection ─────
        # Build campaign premium map for net-cost-basis computation
        campaign_premium: dict[str, float] = {}  # ticker → net_premium
        campaign_id_map: dict[str, int] = {}     # ticker → campaign_id
        for c in snap.active_campaigns:
            t = c["ticker"]
            # Accumulate net premium per ticker (multiple campaigns possible)
            if c["assigned_strike"] is not None:
                if t in campaign_premium:
                    campaign_premium[t] += c["net_premium"]
                else:
                    campaign_premium[t] = c["net_premium"]
                    campaign_id_map[t] = c["id"]

        for ticker, stk in stock_positions.items():
            shares = stk["shares"]
            mkt_price = prices.get(ticker, stk["market_price"])
            mkt_value = shares * mkt_price
            ul = underlyings.get(ticker, {})
            avg_cost = ul.get("avg_cost_basis", stk["avg_cost"])

            # Premium cushion: net premium collected, distributed per share
            prem = campaign_premium.get(ticker, 0.0)
            premium_per_share = prem / shares if shares > 0 else 0.0

            # Net cost basis = avg_cost (strike) − premium_per_share
            # This is "what we actually paid after collecting premium"
            net_cost = round(avg_cost - premium_per_share, 2)

            unrealized = round((mkt_price - net_cost) * shares, 2)
            is_underwater = mkt_price < net_cost

            te = TickerExposure(
                ticker=ticker,
                shares=shares,
                avg_cost_basis=round(avg_cost, 2),
                net_cost_basis=net_cost,
                current_price=mkt_price,
                market_value=round(mkt_value, 2),
                unrealized_pnl=unrealized,
                is_underwater=is_underwater,
                campaign_id=campaign_id_map.get(ticker),
            )
            snap.per_ticker.append(te)
            snap.assigned_count += 1
            snap.assigned_value += mkt_value
            snap.assigned_cost += net_cost * shares
            snap.assigned_unrealized += unrealized

            if is_underwater:
                snap.underwater_count += 1
                snap.underwater_amount += unrealized  # negative

        # ── Step 6b: Pending-settlement shares ──────────────────────────
        # Tickers with shares in underlyings but not yet in IBKR (T+1).
        # These are legitimate assigned positions awaiting settlement.
        pending_ul = set(underlyings.keys()) - set(stock_positions.keys())
        for ticker in pending_ul:
            ul = underlyings[ticker]
            shares = ul["shares"]
            mkt_price = prices.get(ticker, 0)
            mkt_value = shares * mkt_price if mkt_price > 0 else 0
            avg_cost = ul["avg_cost_basis"]
            prem = campaign_premium.get(ticker, 0.0)
            premium_per_share = prem / shares if shares > 0 else 0.0
            net_cost = round(avg_cost - premium_per_share, 2)
            unrealized = round((mkt_price - net_cost) * shares, 2) if mkt_price > 0 else 0.0
            is_underwater = mkt_price > 0 and mkt_price < net_cost

            te = TickerExposure(
                ticker=ticker,
                shares=shares,
                avg_cost_basis=round(avg_cost, 2),
                net_cost_basis=net_cost,
                current_price=mkt_price,
                market_value=round(mkt_value, 2),
                unrealized_pnl=unrealized,
                is_underwater=is_underwater,
                campaign_id=campaign_id_map.get(ticker),
            )
            snap.per_ticker.append(te)
            snap.assigned_count += 1
            if mkt_value > 0:
                snap.assigned_value += mkt_value
                snap.assigned_cost += net_cost * shares
                snap.assigned_unrealized += unrealized
            if is_underwater:
                snap.underwater_count += 1
                snap.underwater_amount += unrealized

        # ── Step 7: Orphan detection ───────────────────────────────────
        # A campaign is orphaned if:
        #   - DB says ACTIVE or ROLL_IN_PROGRESS
        #   - No matching IBKR short put position
        #   - No matching IBKR stock position (assigned shares)
        #   - AND no shares in underlyings from a recent assignment (T+1 grace)
        active_tickers_from_ibkr = set(short_puts.keys()) | set(stock_positions.keys())
        # Tickers with shares in underlyings from assigned campaigns — these
        # may not appear in IBKR yet (T+1 settlement) but are legitimately active.
        assigned_ul_tickers = set(underlyings.keys())

        for c in snap.active_campaigns:
            ticker = c["ticker"]
            # Skip 0DTE ETF campaigns — they're managed by the 0DTE CC engine
            if ticker in _0DTE_ETF_TICKERS:
                continue
            if ticker not in active_tickers_from_ibkr and ticker not in assigned_ul_tickers:
                snap.orphaned_campaigns += 1
                if ticker not in snap.orphaned_tickers:
                    snap.orphaned_tickers.append(ticker)
                snap.orphaned_details.append(c)

    except Exception as exc:
        logger.error("Failed to build wheel exposure snapshot: %s", exc, exc_info=True)

    return snap


# ── 0DTE ETF Exposure ─────────────────────────────────────────────────────────


@dataclass
class ZeroDTEExposure:
    """Exposure snapshot for 0DTE ETF positions (SPY, QQQ, IWM)."""

    positions: list[dict] = field(default_factory=list)
    # Each: {ticker, shares, side ("long"/"short"), mkt_price, mkt_value,
    #         unrealized_pnl, net_cost (from underlyings if available)}


async def get_0dte_exposure() -> ZeroDTEExposure:
    """
    Fetch 0DTE ETF share exposure from IBKR and underlyings.

    Covers SPY, QQQ, IWM — the ETFs used by the 0DTE CC engine.
    Both long shares (from PUT assignment) and short shares (from
    naked CALL assignment) are tracked.
    """
    snap = ZeroDTEExposure()

    try:
        from ibkr.client import ibkr

        # ── Underlyings (cost basis for assigned shares) ──
        ul_rows = await db.run_query(
            "SELECT ticker, shares_held, avg_cost_basis FROM underlyings WHERE shares_held > 0"
        )
        underlyings: dict[str, dict] = {}
        for row in ul_rows:
            t = row["ticker"]
            if t in _0DTE_ETF_TICKERS:
                underlyings[t] = {
                    "shares": int(row["shares_held"]),
                    "avg_cost_basis": float(row["avg_cost_basis"]),
                }

        # ── IBKR stock positions ──
        ibkr_positions = ibkr.ib.positions()
        ibkr_stocks: dict[str, dict] = {}
        for item in ibkr_positions:
            c = item.contract
            if c.secType == "STK" and c.symbol in _0DTE_ETF_TICKERS:
                ibkr_stocks[c.symbol] = {
                    "shares": int(item.position),
                    "avg_cost": float(item.avgCost) if item.avgCost else 0.0,
                }

        # ── IBKR portfolio (unrealized P&L) ──
        for item in ibkr.ib.portfolio():
            c = item.contract
            if c.secType == "STK" and c.symbol in _0DTE_ETF_TICKERS:
                if c.symbol not in ibkr_stocks:
                    continue
                ibkr_stocks[c.symbol]["mkt_price"] = float(item.marketPrice or 0)
                ibkr_stocks[c.symbol]["mkt_value"] = float(item.marketValue or 0)
                ibkr_stocks[c.symbol]["unrealized"] = float(item.unrealizedPNL or 0)

        # ── Current prices (yfinance fallback) ──
        prices: dict[str, float] = {}
        tickers_needed = set(ibkr_stocks.keys()) | set(underlyings.keys())
        if tickers_needed:
            try:
                import yfinance as yf
                data = await asyncio.to_thread(
                    lambda: yf.download(
                        " ".join(sorted(tickers_needed)), period="1d",
                        interval="1d", progress=False,
                    )
                )
                if data is not None and len(data) > 0 and isinstance(data.columns, pd.MultiIndex):
                    for t in tickers_needed:
                        try:
                            if ("Close", t) in data.columns:
                                prices[t] = float(data[("Close", t)].iloc[-1])
                        except Exception:
                            pass
            except Exception:
                pass

        # Fill missing prices from IBKR
        for t in tickers_needed - set(prices.keys()):
            if t in ibkr_stocks and ibkr_stocks[t].get("mkt_price", 0) > 0:
                prices[t] = ibkr_stocks[t]["mkt_price"]

        # ── Build position list ──
        for ticker in sorted(set(list(ibkr_stocks.keys()) + list(underlyings.keys()))):
            stk = ibkr_stocks.get(ticker, {})
            ul = underlyings.get(ticker, {})
            shares = stk.get("shares", ul.get("shares", 0))
            if shares == 0:
                continue

            mkt_price = prices.get(ticker, stk.get("mkt_price", 0))
            mkt_value = stk.get("mkt_value", shares * mkt_price) if mkt_price > 0 else 0
            unrealized = stk.get("unrealized", 0.0)
            side = "long" if shares > 0 else "short"
            net_cost = ul.get("avg_cost_basis", stk.get("avg_cost", 0))
            if net_cost and shares > 0:
                net_cost = abs(net_cost)

            snap.positions.append({
                "ticker": ticker,
                "shares": shares,
                "side": side,
                "mkt_price": mkt_price,
                "mkt_value": mkt_value,
                "unrealized_pnl": unrealized,
                "net_cost": net_cost,
            })

    except Exception as exc:
        logger.error("Failed to build 0DTE exposure snapshot: %s", exc, exc_info=True)

    return snap


def format_0dte_exposure(snap: ZeroDTEExposure) -> list[str]:
    """Render 0DTE ETF exposure to human-readable lines."""
    if not snap.positions:
        return ["📈 <b>0DTE ETF Exposure</b>", "  No ETF positions."]

    lines: list[str] = ["📈 <b>0DTE ETF Exposure</b>"]
    total_unreal = 0.0
    for p in snap.positions:
        t = p["ticker"]
        shares = p["shares"]
        side = p["side"]
        mkt = p["mkt_price"]
        val = p["mkt_value"]
        unreal = p["unrealized_pnl"]
        net_cost = p["net_cost"]
        sign = "🔵" if side == "long" else "🔻"
        pnl_s = "+" if unreal >= 0 else ""
        total_unreal += unreal

        line = f"  {sign} {t:4s} {shares:+5d} sh"
        if mkt > 0:
            line += f"  mkt=${mkt:,.2f}"
        if net_cost and shares > 0:
            line += f"  cost=${net_cost:,.2f}"
        if val:
            line += f"  val=${val:,.0f}"
        line += f"  P&L={pnl_s}${unreal:,.2f}"
        lines.append(line)

    if total_unreal != 0:
        ts = "+" if total_unreal >= 0 else ""
        lines.append(f"  ── Total unrealized: {ts}${total_unreal:,.2f}")

    return lines


# ── Formatting ─────────────────────────────────────────────────────────────────


def format_exposure(snap: ExposureSnapshot) -> list[str]:
    """Render ExposureSnapshot to human-readable lines for Telegram/CLI."""

    lines: list[str] = ["📊 <b>WHEEL Exposure</b>"]

    # ── Active campaigns ──
    lines.append(
        f"  Active campaigns: {snap.active_count}  |  "
        f"Premium locked: ${snap.active_premium:+,.2f}"
    )

    # ── CSPs ──
    if snap.csp_count > 0:
        lines.append(
            f"  CSPs live: {snap.csp_count}  |  "
            f"Notional: ${snap.csp_notional:,.0f}  |  "
            f"Unrealized: ${snap.csp_unrealized:+,.2f}"
        )
    else:
        lines.append("  CSPs live: 0")

    # ── Assigned shares ──
    if snap.assigned_count > 0:
        lines.append(
            f"  Assigned shares: {snap.assigned_count} ticker(s)  |  "
            f"Value: ${snap.assigned_value:,.0f}  |  "
            f"Unrealized: ${snap.assigned_unrealized:+,.2f}"
        )

        # Per-ticker breakdown
        for te in snap.per_ticker:
            uw_flag = " 🔴" if te.is_underwater else ""
            lines.append(
                f"    {te.ticker}: {te.shares} shares | "
                f"net cost ${te.net_cost_basis:.2f} | "
                f"mkt ${te.current_price:.2f} | "
                f"${te.unrealized_pnl:+,.2f}{uw_flag}"
            )

        # Underwater summary
        if snap.underwater_count > 0:
            lines.append(
                f"  ⚠️ Underwater: {snap.underwater_count} position(s)  |  "
                f"Loss: ${snap.underwater_amount:,.2f}"
            )
    else:
        lines.append("  Assigned shares: 0")

    # ── Orphan alert ──
    if snap.orphaned_campaigns > 0:
        orphan_tickers = ", ".join(snap.orphaned_tickers[:8])
        if len(snap.orphaned_tickers) > 8:
            orphan_tickers += f" +{len(snap.orphaned_tickers) - 8} more"
        lines.append(
            f"  🚨 <b>ORPHANED: {snap.orphaned_campaigns} campaign(s)</b> "
            f"(DB ACTIVE, IBKR flat)"
        )
        lines.append(f"  <i>Tickers: {orphan_tickers}</i>")
        lines.append(
            f"  <i>⚠️ Realized P&L may be unreliable until these are resolved.</i>"
        )

    return lines
