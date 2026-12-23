"""0DTE Covered Call strategy backtest simulator.

Reimplements the live strategy/zero_dte_cc.py state machine.
Sells covered calls against share inventory (acquired from PUT assignments).

Same 60-second monitoring loop, profit target, and hard exit as the PUT engine,
but for calls.

Key difference from PUT:
  - Sells calls (right='C') with positive delta target (e.g., 0.20)
  - Requires share inventory to sell against
  - Shares come from PUT engine assignments in the underlyings table
  - P&L includes both premium and share price movement if called away
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import time

import pandas as pd

from backtest.data import fetch_intraday
from backtest.pricing import (
    black_scholes_call,
    find_strike_for_delta,
    ticker_iv,
)

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """Collection of trades from a backtest run."""

    trades: list[dict] = field(default_factory=list)
    skipped: int = 0
    restricted: int = 0
    capital_deployed: float = 0.0

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.trades)


def simulate_0dte_cc(
    ticker: str,
    date_str: str,
    vix: float,
    *,
    shares_available: int = 0,
    cost_basis: float = 0.0,
    target_delta: float = 0.20,
    min_premium: float = 0.10,
    profit_target_pct: float = 0.75,
    stop_loss_enabled: bool = False,
    stop_loss_pct: float = 0.75,
    entry_delay_minutes: int = 5,
    latest_entry_time: str = "11:00",
    hard_exit_time: str = "15:45",
    max_contracts: int = 5,
    gap_check_enabled: bool = False,
    max_gap_pct: float = 0.75,
    r: float = 0.045,
) -> BacktestResult:
    """Simulate one day of 0DTE CC trading for a single ticker.

    Requires shares_available > 0 to enter. If no shares, returns empty result.

    Args:
        ticker: Ticker symbol.
        date_str: Trading date 'YYYY-MM-DD'.
        vix: VIX value for that day (percentage).
        shares_available: Number of shares available to write calls against.
        cost_basis: Average cost basis per share (for P&L if called away).
        target_delta: Call delta target (positive, e.g., 0.20).
        min_premium: Minimum premium to enter.
        profit_target_pct: BTC when ask ≤ entry × (1 - pct).
        stop_loss_enabled: If True, BTC at stop loss.
        stop_loss_pct: Stop-loss threshold as fraction of entry premium.
        entry_delay_minutes: Minutes after market open to wait.
        latest_entry_time: Latest entry time (ET, 'HH:MM').
        hard_exit_time: Force-close time (ET, 'HH:MM').
        max_contracts: Max contracts per ticker.
        gap_check_enabled: If True, skip if overnight gap > max_gap_pct.
        max_gap_pct: Max overnight gap percentage.
        r: Risk-free rate.

    Returns:
        BacktestResult.
    """
    result = BacktestResult()

    if shares_available <= 0:
        result.skipped += 1
        return result

    # ── Load intraday data ─────────────────────────────────────────────
    df = fetch_intraday(ticker, date_str)
    if df.empty:
        logger.info("No intraday data for %s on %s", ticker, date_str)
        result.skipped += 1
        return result

    sigma = ticker_iv(ticker, vix)

    # Parse time strings
    from backtest.strategies.zero_dte_put import (
        _parse_time, _add_minutes, _frac_year, _get_previous_close,
    )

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
                    "cost_basis": cost_basis,
                    "status": "RESTRICTED",
                    "pnl": 0.0,
                    "opened_at": None,
                    "closed_at": None,
                    "quantity": 0,
                })
                result.restricted += 1
                return result

    # ── Find entry bar ─────────────────────────────────────────────────
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert("US/Eastern")
    elif str(df.index.tz) != "US/Eastern":
        df.index = df.index.tz_convert("US/Eastern")

    entry_idx = None
    entry_row = None
    for idx, row in df.iterrows():
        if idx.time() >= entry_time:
            entry_idx = idx
            entry_row = row
            break

    if entry_row is None:
        result.skipped += 1
        return result

    if entry_idx.time() > entry_cutoff:
        logger.debug("Entry past cutoff for %s CC on %s", ticker, date_str)
        result.skipped += 1
        return result

    S_entry = float(entry_row["Close"])
    if S_entry <= 0:
        result.skipped += 1
        return result

    T_entry = _frac_year(entry_idx, hard_exit)

    # ── Find strike at target delta ────────────────────────────────────
    # Must be ≥ cost_basis to avoid locking in a loss
    strike = find_strike_for_delta(S_entry, T_entry, r, sigma, target_delta, "C")

    # Ensure strike is not below cost basis
    if cost_basis > 0 and strike < cost_basis:
        # Find nearest strike at or above cost basis
        strike = max(strike, round(cost_basis + 0.5))

    premium = black_scholes_call(S_entry, strike, T_entry, r, sigma)

    if premium < min_premium:
        logger.debug("CC premium $%.4f below min for %s", premium, ticker)
        result.trades.append({
            "trade_date": date_str,
            "ticker": ticker,
            "strike": strike,
            "entry_premium": round(premium, 4),
            "exit_premium": None,
            "entry_price": S_entry,
            "exit_price": None,
            "delta_at_entry": target_delta,
            "cost_basis": cost_basis,
            "status": "SKIPPED",
            "pnl": 0.0,
            "opened_at": str(entry_idx),
            "closed_at": None,
            "quantity": 0,
        })
        result.skipped += 1
        return result

    # ── ENTRY ──────────────────────────────────────────────────────────
    contracts = min(max_contracts, shares_available // 100)
    if contracts <= 0:
        result.skipped += 1
        return result

    quantity = contracts
    result.capital_deployed += cost_basis * 100 * quantity

    # ── MONITORING loop ────────────────────────────────────────────────
    closed = False
    exit_premium = 0.0
    exit_idx = None
    exit_price_val = 0.0
    status = "EOD_CLOSED"
    pnl = 0.0

    for idx, row in df.loc[entry_idx:].iterrows():
        if idx == entry_idx:
            continue

        t = idx.time()
        S = float(row["Close"])
        T_remaining = _frac_year(idx, hard_exit)
        current_premium = black_scholes_call(S, strike, T_remaining, r, sigma)

        # Hard exit
        if t >= hard_exit:
            exit_premium = current_premium
            exit_idx = idx
            exit_price_val = S

            if S > strike:
                # Called away: premium + share gain (strike - cost_basis)
                pnl = (
                    (premium * 100 * quantity)
                    + (strike - cost_basis) * 100 * quantity
                )
                status = "ASSIGNED"  # CC assignment = shares called away
            else:
                # Expired OTM: keep premium, shares retained
                pnl = premium * 100 * quantity
                status = "EOD_CLOSED"
            closed = True
            break

        # Profit target: ask ≤ entry × (1 - profit_target_pct)
        if current_premium <= premium * (1 - profit_target_pct):
            exit_premium = current_premium
            exit_idx = idx
            exit_price_val = S
            pnl = (premium - current_premium) * 100 * quantity
            status = "PROFIT_TAKEN"
            closed = True
            break

        # Stop loss
        if stop_loss_enabled and current_premium >= premium * (1 + stop_loss_pct):
            exit_premium = current_premium
            exit_idx = idx
            exit_price_val = S
            pnl = (premium - current_premium) * 100 * quantity
            status = "STOP_LOSS"
            closed = True
            break

    # ── If loop finished without closing ──────────────────────────────
    if not closed:
        last_idx = df.index[-1]
        last_S = float(df.iloc[-1]["Close"])
        T_last = _frac_year(last_idx, hard_exit)
        exit_premium = black_scholes_call(last_S, strike, T_last, r, sigma)
        exit_idx = last_idx
        exit_price_val = last_S

        if last_S > strike:
            pnl = (
                (premium * 100 * quantity)
                + (strike - cost_basis) * 100 * quantity
            )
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
        "cost_basis": round(cost_basis, 2),
        "status": status,
        "pnl": round(pnl, 2),
        "opened_at": str(entry_idx),
        "closed_at": str(exit_idx) if exit_idx else None,
        "quantity": quantity,
    })

    logger.info(
        "%s %s CC: %s @ $%.2f strike $%.2f prem=$%.2f PnL=$%.2f",
        date_str, ticker, status, S_entry, strike, premium, pnl,
    )

    return result
