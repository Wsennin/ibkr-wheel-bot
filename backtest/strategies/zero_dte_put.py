"""0DTE PUT strategy backtest simulator.

Reimplements the live strategy/zero_dte.py state machine using historical
intraday data and Black-Scholes pricing. No IBKR connection required.

State machine per ticker per day:
    WAITING → ENTRY → MONITORING → DONE_FOR_DAY
                                       ↓
    PROFIT_TAKEN / STOP_LOSS / EOD_CLOSED / ASSIGNED
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import time, timedelta

import pandas as pd

from backtest.data import fetch_intraday
from backtest.pricing import (
    black_scholes_put,
    find_strike_for_delta,
    ticker_iv,
)

logger = logging.getLogger(__name__)

# Eastern Time constants
EASTERN = "US/Eastern"


@dataclass
class ZeroDTEPutTrade:
    """Single 0DTE PUT trade outcome."""

    trade_date: str
    ticker: str
    strike: float
    entry_premium: float
    exit_premium: float | None
    entry_price: float
    exit_price: float | None
    delta_at_entry: float
    status: str  # PROFIT_TAKEN, STOP_LOSS, EOD_CLOSED, ASSIGNED, SKIPPED
    pnl: float
    opened_at: str | None
    closed_at: str | None
    quantity: int = 1


@dataclass
class BacktestResult:
    """Collection of trades from a backtest run."""

    trades: list[dict] = field(default_factory=list)
    skipped: int = 0
    restricted: int = 0
    capital_deployed: float = 0.0

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.trades)


def simulate_0dte_put(
    ticker: str,
    date_str: str,
    vix: float,
    *,
    target_delta: float = -0.30,
    min_premium: float = 0.10,
    profit_target_pct: float = 0.75,
    stop_loss_enabled: bool = False,
    stop_loss_pct: float = 0.75,
    entry_delay_minutes: int = 5,
    latest_entry_time: str = "11:00",
    hard_exit_time: str = "15:45",
    cash_buffer_pct: float = 0.10,        # unused for per-ticker sim
    available_pct: float = 0.75,           # unused for per-ticker sim
    max_contracts: int = 5,
    gap_check_enabled: bool = False,
    max_gap_pct: float = 0.75,
    r: float = 0.045,
) -> BacktestResult:
    """Simulate one day of 0DTE PUT trading for a single ticker.

    Steps:
    1. Load 1-minute intraday data for the date.
    2. At 09:35 ET, find the strike at target_delta, check premium.
    3. If entry passes gates: monitor each minute for profit target /
       stop loss / hard exit.
    4. At hard_exit_time: force-close if still open. If underlying < strike,
       mark as ASSIGNED (intrinsic loss).
    5. Record trade outcome.

    Args:
        ticker: Ticker symbol (e.g., 'SPY').
        date_str: Trading date 'YYYY-MM-DD'.
        vix: VIX value for that day (percentage, e.g., 18.5).
        target_delta: Put delta target (negative, e.g., -0.30).
        min_premium: Minimum premium to enter a trade.
        profit_target_pct: BTC when bid ≤ entry × (1 - pct).
        stop_loss_enabled: If True, BTC at stop_loss_pct loss.
        stop_loss_pct: Stop-loss threshold as fraction of entry premium.
        entry_delay_minutes: Minutes after market open to wait.
        latest_entry_time: Latest entry time (ET, 'HH:MM').
        hard_exit_time: Force-close time (ET, 'HH:MM').
        max_contracts: Max contracts per ticker.
        gap_check_enabled: If True, skip if overnight gap > max_gap_pct.
        max_gap_pct: Max overnight gap percentage.
        r: Risk-free rate.

    Returns:
        BacktestResult with trade records.
    """
    result = BacktestResult()

    # ── Load intraday data ─────────────────────────────────────────────
    df = fetch_intraday(ticker, date_str)
    if df.empty:
        logger.info("No intraday data for %s on %s", ticker, date_str)
        result.skipped += 1
        return result

    sigma = ticker_iv(ticker, vix)

    # Parse time strings
    entry_time = _add_minutes(time(9, 30), entry_delay_minutes)
    entry_cutoff = _parse_time(latest_entry_time)
    hard_exit = _parse_time(hard_exit_time)

    # ── Gap check ─────────────────────────────────────────────────────
    if gap_check_enabled:
        prev_close = _get_previous_close(ticker, date_str)
        if prev_close is not None:
            today_open = df.iloc[0]["Open"]
            gap_pct = abs(today_open - prev_close) / prev_close * 100
            if gap_pct > max_gap_pct:
                result.trades.append({
                    "trade_date": date_str,
                    "ticker": ticker,
                    "strike": 0.0,
                    "entry_premium": 0.0,
                    "exit_premium": None,
                    "entry_price": today_open,
                    "exit_price": None,
                    "delta_at_entry": 0.0,
                    "status": "RESTRICTED",
                    "pnl": 0.0,
                    "opened_at": None,
                    "closed_at": None,
                    "quantity": 0,
                })
                result.restricted += 1
                return result

    # ── Find entry bar ─────────────────────────────────────────────────
    # Convert index to ET if needed
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(EASTERN)
    elif str(df.index.tz) != EASTERN:
        df.index = df.index.tz_convert(EASTERN)

    entry_idx = None
    entry_row = None
    for idx, row in df.iterrows():
        t = idx.time()
        if t >= entry_time:
            entry_idx = idx
            entry_row = row
            break

    if entry_row is None:
        logger.debug("No bar at/after %s for %s on %s", entry_time, ticker, date_str)
        result.skipped += 1
        return result

    # Check entry cutoff
    if entry_idx.time() > entry_cutoff:
        logger.debug(
            "Entry time %s past cutoff %s for %s",
            entry_idx.time(), entry_cutoff, ticker,
        )
        result.skipped += 1
        return result

    S_entry = float(entry_row["Close"])
    if S_entry <= 0:
        result.skipped += 1
        return result

    # Time to expiry (fraction of year from entry bar to hard exit)
    T_entry = _frac_year(entry_idx, hard_exit)

    # ── Find strike and premium ────────────────────────────────────────
    strike = find_strike_for_delta(S_entry, T_entry, r, sigma, target_delta, "P")
    premium = black_scholes_put(S_entry, strike, T_entry, r, sigma)

    if premium < min_premium:
        logger.debug(
            "Premium $%.4f < min $%.2f for %s @ %s",
            premium, min_premium, ticker, date_str,
        )
        result.trades.append({
            "trade_date": date_str,
            "ticker": ticker,
            "strike": strike,
            "entry_premium": round(premium, 4),
            "exit_premium": None,
            "entry_price": S_entry,
            "exit_price": None,
            "delta_at_entry": target_delta,
            "status": "SKIPPED",
            "pnl": 0.0,
            "opened_at": str(entry_idx),
            "closed_at": None,
            "quantity": 0,
        })
        result.skipped += 1
        return result

    # ── ENTRY ──────────────────────────────────────────────────────────
    quantity = min(max_contracts, 1)  # per-ticker sim: 1 contract
    result.capital_deployed += strike * 100 * quantity

    # ── MONITORING loop ────────────────────────────────────────────────
    closed = False
    exit_premium = 0.0
    exit_idx = None
    exit_price_val = 0.0
    status = "EOD_CLOSED"

    for idx, row in df.loc[entry_idx:].iterrows():
        if idx == entry_idx:
            continue

        t = idx.time()
        S = float(row["Close"])
        T_remaining = _frac_year(idx, hard_exit)
        current_premium = black_scholes_put(S, strike, T_remaining, r, sigma)

        # Hard exit
        if t >= hard_exit:
            exit_premium = current_premium
            exit_idx = idx
            exit_price_val = S

            if S < strike:
                # Assigned: intrinsic loss
                intrinsic = (strike - S) * 100 * quantity
                pnl = (premium * 100 * quantity) - intrinsic
                status = "ASSIGNED"
            else:
                # Expired OTM
                pnl = premium * 100 * quantity
                status = "EOD_CLOSED"
            closed = True
            break

        # Profit target: bid ≤ entry × (1 - profit_target_pct)
        if current_premium <= premium * (1 - profit_target_pct):
            exit_premium = current_premium
            exit_idx = idx
            exit_price_val = S
            pnl = (premium - current_premium) * 100 * quantity
            status = "PROFIT_TAKEN"
            closed = True
            break

        # Stop loss: bid ≥ entry × (1 + stop_loss_pct)
        if stop_loss_enabled and current_premium >= premium * (1 + stop_loss_pct):
            exit_premium = current_premium
            exit_idx = idx
            exit_price_val = S
            pnl = (premium - current_premium) * 100 * quantity
            status = "STOP_LOSS"
            closed = True
            break

    # ── If loop finished without closing (e.g., data ended early) ──────
    if not closed:
        # Use last bar as forced close
        last_idx = df.index[-1]
        last_S = float(df.iloc[-1]["Close"])
        T_last = _frac_year(last_idx, hard_exit)
        exit_premium = black_scholes_put(last_S, strike, T_last, r, sigma)
        exit_idx = last_idx
        exit_price_val = last_S

        if last_S < strike:
            intrinsic = (strike - last_S) * 100 * quantity
            pnl = (premium * 100 * quantity) - intrinsic
            status = "ASSIGNED"
        else:
            pnl = premium * 100 * quantity
            status = "EOD_CLOSED"

    # ── Record trade ───────────────────────────────────────────────────
    result.trades.append({
        "trade_date": date_str,
        "ticker": ticker,
        "strike": strike,
        "entry_premium": round(premium, 4),
        "exit_premium": round(exit_premium, 4) if exit_premium else None,
        "entry_price": round(S_entry, 2),
        "exit_price": round(exit_price_val, 2) if exit_price_val else None,
        "delta_at_entry": round(target_delta, 4),
        "status": status,
        "pnl": round(pnl, 2),
        "opened_at": str(entry_idx),
        "closed_at": str(exit_idx) if exit_idx else None,
        "quantity": quantity,
    })

    logger.info(
        "%s %s: %s @ $%.2f strike $%.2f prem=$%.2f PnL=$%.2f",
        date_str, ticker, status, S_entry, strike, premium, pnl,
    )

    return result


# ── Helpers ────────────────────────────────────────────────────────────────────


def _parse_time(t_str: str) -> time:
    """Parse 'HH:MM' to time."""
    return time.fromisoformat(t_str)


def _add_minutes(t: time, minutes: int) -> time:
    """Add minutes to a time, wrapping at 24h."""
    total_minutes = t.hour * 60 + t.minute + minutes
    h = (total_minutes // 60) % 24
    m = total_minutes % 60
    return time(h, m)


def _frac_year(timestamp: pd.Timestamp, expiry_time: time) -> float:
    """Calculate time from timestamp to expiry_time as fraction of a year."""
    expiry_dt = pd.Timestamp.combine(timestamp.date(), expiry_time)
    if timestamp.tz is not None:
        expiry_dt = expiry_dt.tz_localize(timestamp.tz)
    remaining = expiry_dt - timestamp
    return max(remaining.total_seconds() / (365.25 * 24 * 3600), 1e-9)


def _get_previous_close(ticker: str, date_str: str) -> float | None:
    """Get the previous trading day's close for gap calculation."""
    from backtest.data import fetch_daily

    # Fetch a few days before the target date
    end = pd.Timestamp(date_str) - pd.Timedelta(days=1)
    start = end - pd.Timedelta(days=5)
    df = fetch_daily(ticker, start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
    if df.empty:
        return None
    return float(df.iloc[-1]["Close"])
