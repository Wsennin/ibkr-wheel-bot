"""Wheel strategy backtest simulator.

Simulates the full wheel cycle using daily OHLCV data:
    1. Sell CSP (cash-secured put) at target delta, 25-45 DTE
    2. At expiry: if ITM (close < strike) → assigned shares; if OTM → keep premium
    3. Sell CC (covered call) on assigned shares at target delta
    4. At CC expiry: if ITM (close > strike) → shares called away + capital gain;
       if OTM → keep premium, repeat CC
    5. Track campaigns from CSP through assignment to CC completion.

Operates on daily bars — options are priced at each decision point using
Black-Scholes.  Because this is a backtest, assignment and exercise are
determined by the underlying close price vs strike at expiry.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import timedelta

import pandas as pd

from backtest.data import fetch_daily, get_trading_days
from backtest.pricing import (
    black_scholes_put,
    black_scholes_call,
    find_strike_for_delta,
    ticker_iv,
)

logger = logging.getLogger(__name__)

RISK_FREE_RATE = 0.045


# ── Data Structures ────────────────────────────────────────────────────────────


@dataclass
class WheelPosition:
    """A single option position in the wheel cycle."""

    ticker: str
    option_type: str  # 'PUT' or 'CALL'
    strike: float
    premium: float
    dte: int
    contracts: int = 1
    opened_on: pd.Timestamp | None = None
    expires_on: pd.Timestamp | None = None
    closed_on: pd.Timestamp | None = None
    status: str = "OPEN"  # OPEN, EXPIRED, ASSIGNED, EXERCISED, BTC


@dataclass
class WheelCampaign:
    """Tracks a full wheel cycle: CSP → shares → CC → done."""

    ticker: str
    csp_strike: float
    csp_premium: float
    csp_opened_on: pd.Timestamp
    csp_expires_on: pd.Timestamp
    status: str = "CSP_OPEN"  # CSP_OPEN, ASSIGNED, CC_OPEN, COMPLETED
    assigned_shares: int = 0
    cost_basis: float = 0.0
    cc_strike: float = 0.0
    cc_premium: float = 0.0
    cc_opened_on: pd.Timestamp | None = None
    cc_expires_on: pd.Timestamp | None = None
    total_premium: float = 0.0
    capital_gain: float = 0.0
    realized_pnl: float = 0.0
    closed_on: pd.Timestamp | None = None


@dataclass
class BacktestResult:
    """Collection of wheel trades."""

    trades: list[dict] = field(default_factory=list)
    skipped: int = 0
    campaigns: list[WheelCampaign] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.trades)


# ── Main Simulation ────────────────────────────────────────────────────────────


def simulate_wheel(
    ticker: str,
    start_date: str,
    end_date: str,
    vix_series: pd.Series,
    *,
    dte_min: int = 25,
    dte_max: int = 45,
    dte_target: int = 35,
    target_delta_csp: float = -0.30,
    target_delta_cc: float = 0.20,
    min_premium: float = 0.50,
    profit_close_pct: float = 0.50,
    cash: float = 100_000.0,
    max_positions: int = 10,
    r: float = RISK_FREE_RATE,
) -> BacktestResult:
    """Simulate the wheel strategy on a single ticker.

    The simulation walks through each trading day, checking for CSP expiry,
    assignment, CC selling, and CC expiry/exercise.

    Args:
        ticker: Ticker symbol (e.g., 'AAPL').
        start_date: Start date 'YYYY-MM-DD'.
        end_date: End date 'YYYY-MM-DD'.
        vix_series: VIX values indexed by date.
        dte_min: Minimum DTE for CSP.
        dte_max: Maximum DTE for CSP.
        dte_target: Target DTE for new CSPs.
        target_delta_csp: CSP delta target (negative).
        target_delta_cc: CC delta target (positive).
        min_premium: Minimum premium to enter.
        profit_close_pct: BTC at this fraction of max profit (unused in v1).
        cash: Starting cash for CSP collateral.
        max_positions: Max concurrent open CSPs.
        r: Risk-free rate.

    Returns:
        BacktestResult with all completed campaigns and trades.
    """
    result = BacktestResult()

    # Load daily data
    df = fetch_daily(ticker, start_date, end_date)
    if df.empty:
        logger.warning("No daily data for %s [%s → %s]", ticker, start_date, end_date)
        return result

    # Trading days within range
    tdays = get_trading_days(start_date, end_date, ticker)
    tdays_list: list[pd.Timestamp] = list(tdays)
    if len(tdays_list) == 0:
        return result

    # State
    open_campaigns: list[WheelCampaign] = []
    completed_campaigns: list[WheelCampaign] = []
    shares_held: int = 0
    cost_basis: float = 0.0
    available_cash: float = cash

    for day_idx, today in enumerate(tdays_list):
        today_dt = today.date()
        today_str = today.strftime("%Y-%m-%d")

        if today not in df.index:
            continue

        close_price = float(df.loc[today, "Close"])
        vix_val = _get_vix(vix_series, today_str)
        sigma = ticker_iv(ticker, vix_val)

        # ── Step 1: Check existing CSP expirations ─────────────────────
        for camp in open_campaigns[:]:
            if camp.status != "CSP_OPEN":
                continue

            if today_dt >= camp.csp_expires_on.date():
                # CSP expired — check assignment
                if close_price < camp.csp_strike:
                    # Assigned: buy shares at strike
                    shares = camp.csp_strike * 100  # simplified: 1 contract = 100 shares
                    assigned_shares = 100  # per contract
                    shares_held += assigned_shares
                    # Average down cost basis
                    if cost_basis > 0 and shares_held > assigned_shares:
                        # Weighted average
                        total_cost = (cost_basis * (shares_held - assigned_shares)
                                      + camp.csp_strike * 100 * assigned_shares / 100)
                        cost_basis = total_cost / shares_held
                    else:
                        cost_basis = camp.csp_strike

                    camp.assigned_shares = assigned_shares
                    camp.cost_basis = cost_basis
                    camp.status = "ASSIGNED"
                    camp.total_premium = camp.csp_premium * 100

                    logger.info(
                        "%s %s CSP assigned: %d shares @ $%.2f",
                        today_str, ticker, assigned_shares, camp.csp_strike,
                    )
                else:
                    # Expired OTM: keep premium, campaign complete
                    camp.total_premium = camp.csp_premium * 100
                    camp.realized_pnl = camp.total_premium
                    camp.status = "COMPLETED"
                    camp.closed_on = today
                    completed_campaigns.append(camp)

                    available_cash += camp.csp_strike * 100  # Free collateral

                    result.trades.append({
                        "trade_date": today_str,
                        "ticker": ticker,
                        "strike": camp.csp_strike,
                        "entry_premium": round(camp.csp_premium, 4),
                        "exit_premium": 0.0,
                        "entry_price": 0.0,
                        "exit_price": close_price,
                        "delta_at_entry": target_delta_csp,
                        "status": "EXPIRED",
                        "pnl": round(camp.realized_pnl, 2),
                        "opened_at": str(camp.csp_opened_on),
                        "closed_at": str(today),
                        "quantity": 1,
                        "option_type": "PUT",
                        "dte": camp.csp_premium,  # reused field, actually DTE
                    })

                    logger.info(
                        "%s %s CSP expired OTM: PnL=$%.2f",
                        today_str, ticker, camp.realized_pnl,
                    )

        # Clean up completed campaigns
        open_campaigns = [c for c in open_campaigns if c.status != "COMPLETED"]

        # ── Step 1b: Early BTC on open CSPs ────────────────────────────
        # Check if any open CSP has reached profit_close_pct of max profit.
        # If so, buy to close early, free collateral, record the trade.
        for camp in open_campaigns[:]:
            if camp.status != "CSP_OPEN":
                continue
            if profit_close_pct <= 0:
                continue  # BTC disabled

            remaining_days = (camp.csp_expires_on - today).days
            if remaining_days <= 0:
                continue  # expiring today, let Step 1 handle it

            T_remaining = remaining_days / 365.25
            current_put_value = black_scholes_put(
                close_price, camp.csp_strike, T_remaining, r, sigma,
            )

            # BTC when premium has decayed to (1 - profit_close_pct) of entry
            btc_threshold = camp.csp_premium * (1 - profit_close_pct)
            if current_put_value <= btc_threshold:
                profit = (camp.csp_premium - current_put_value) * 100
                camp.total_premium = profit
                camp.realized_pnl = profit
                camp.status = "COMPLETED"
                camp.closed_on = today
                completed_campaigns.append(camp)

                available_cash += camp.csp_strike * 100  # Free collateral

                result.trades.append({
                    "trade_date": today_str,
                    "ticker": ticker,
                    "strike": camp.csp_strike,
                    "entry_premium": round(camp.csp_premium, 4),
                    "exit_premium": round(current_put_value, 4),
                    "entry_price": close_price,
                    "exit_price": close_price,
                    "delta_at_entry": target_delta_csp,
                    "status": "BTC",
                    "pnl": round(profit, 2),
                    "opened_at": str(camp.csp_opened_on),
                    "closed_at": str(today),
                    "quantity": 1,
                    "option_type": "PUT",
                    "dte": remaining_days,
                })

                logger.info(
                    "%s %s CSP BTC: $%.0f strike, prem $%.2f→$%.2f (%.0f%%), PnL=$%.2f, freed $%.0f",
                    today_str, ticker, camp.csp_strike,
                    camp.csp_premium, current_put_value,
                    profit_close_pct * 100, profit, camp.csp_strike * 100,
                )

        open_campaigns = [c for c in open_campaigns if c.status != "COMPLETED"]

        # ── Step 2: Sell CCs on assigned shares ────────────────────────
        assigned_camps = [c for c in open_campaigns if c.status == "ASSIGNED" and c.cc_expires_on is None]
        for camp in assigned_camps:
            # Check enough DTE to sell CC
            # Find a trading day ~25-35 days out
            future_idx = day_idx + dte_target
            if future_idx >= len(tdays_list):
                continue
            expiry_day = tdays_list[future_idx]

            T_cc = (expiry_day - today).days / 365.25
            if T_cc <= 0:
                continue

            # Find CC strike at target delta, but ≥ cost_basis
            cc_strike = find_strike_for_delta(
                close_price, T_cc, r, sigma, target_delta_cc, "C",
            )
            if cc_strike < camp.cost_basis:
                cc_strike = max(cc_strike, round(camp.cost_basis + 0.5))
                # Re-check: can we still get premium?
                cc_premium = black_scholes_call(close_price, cc_strike, T_cc, r, sigma)
            else:
                cc_premium = black_scholes_call(close_price, cc_strike, T_cc, r, sigma)

            if cc_premium < min_premium:
                logger.debug("CC premium too low for %s: $%.2f", ticker, cc_premium)
                continue

            camp.cc_strike = cc_strike
            camp.cc_premium = cc_premium
            camp.cc_opened_on = today
            camp.cc_expires_on = expiry_day
            camp.status = "CC_OPEN"

            logger.info(
                "%s %s CC sold: $%.0f strike, $%.2f prem, expires %s",
                today_str, ticker, cc_strike, cc_premium,
                expiry_day.strftime("%Y-%m-%d"),
            )

        # ── Step 3: Check CC expirations ───────────────────────────────
        for camp in open_campaigns[:]:
            if camp.status != "CC_OPEN":
                continue

            if today_dt >= camp.cc_expires_on.date():
                if close_price > camp.cc_strike:
                    # Exercised: shares called away at strike
                    capital_gain = (camp.cc_strike - camp.cost_basis) * 100
                    camp.capital_gain = capital_gain
                    camp.total_premium += camp.cc_premium * 100
                    camp.realized_pnl = camp.total_premium + capital_gain
                    camp.status = "COMPLETED"
                    camp.closed_on = today
                    completed_campaigns.append(camp)

                    shares_held = max(0, shares_held - camp.assigned_shares)
                    if shares_held == 0:
                        cost_basis = 0.0

                    logger.info(
                        "%s %s CC exercised: $%.0f → $%.0f, cap gain=$%.2f, total=$%.2f",
                        today_str, ticker, camp.cost_basis, camp.cc_strike,
                        capital_gain, camp.realized_pnl,
                    )
                else:
                    # Expired OTM: keep CC premium, retain shares
                    camp.total_premium += camp.cc_premium * 100
                    camp.cc_strike = 0.0
                    camp.cc_premium = 0.0
                    camp.cc_opened_on = None
                    camp.cc_expires_on = None
                    camp.status = "ASSIGNED"  # Still holding shares

                result.trades.append({
                    "trade_date": today_str,
                    "ticker": ticker,
                    "strike": camp.cc_strike if camp.cc_strike > 0 else camp.csp_strike,
                    "entry_premium": round(camp.cc_premium, 4),
                    "exit_premium": 0.0,
                    "entry_price": float(camp.cost_basis),
                    "exit_price": close_price,
                    "delta_at_entry": target_delta_cc,
                    "status": "EXERCISED" if camp.status == "COMPLETED" else "EXPIRED",
                    "pnl": round(
                        (camp.cc_premium * 100) if camp.status == "ASSIGNED"
                        else camp.realized_pnl, 2,
                    ),
                    "opened_at": str(camp.cc_opened_on) if camp.cc_opened_on else "",
                    "closed_at": str(today),
                    "quantity": 1,
                    "option_type": "CALL",
                })

        # ── Step 4: Sell new CSPs ──────────────────────────────────────
        active_csps = sum(1 for c in open_campaigns if c.status in ("CSP_OPEN", "ASSIGNED", "CC_OPEN"))
        if active_csps < max_positions and available_cash > 0:
            # Find expiry day dte_target trading days ahead
            future_idx = day_idx + dte_target
            if future_idx < len(tdays_list):
                expiry_day = tdays_list[future_idx]
                T_csp = (expiry_day - today).days / 365.25

                if T_csp > 0:
                    csp_strike = find_strike_for_delta(
                        close_price, T_csp, r, sigma, target_delta_csp, "P",
                    )
                    csp_premium = black_scholes_put(
                        close_price, csp_strike, T_csp, r, sigma,
                    )

                    if csp_premium >= min_premium:
                        # Check cash available for collateral
                        collateral_needed = csp_strike * 100
                        if available_cash >= collateral_needed:
                            campaign = WheelCampaign(
                                ticker=ticker,
                                csp_strike=csp_strike,
                                csp_premium=csp_premium,
                                csp_opened_on=today,
                                csp_expires_on=expiry_day,
                            )
                            open_campaigns.append(campaign)
                            available_cash -= collateral_needed

                            logger.info(
                                "%s %s CSP sold: $%.0f strike, $%.2f prem, expires %s",
                                today_str, ticker, csp_strike, csp_premium,
                                expiry_day.strftime("%Y-%m-%d"),
                            )
                        else:
                            logger.debug(
                                "%s %s CSP skipped: need $%.0f collateral, have $%.0f",
                                today_str, ticker, collateral_needed, available_cash,
                            )

    # ── Finalize: liquidate remaining positions at end date ──────
    # Any shares still held are sold at the last available close price.
    # This surfaces unrealized losses that were hidden in INCOMPLETE campaigns.
    for camp in open_campaigns:
        if camp.status in ("ASSIGNED", "CC_OPEN"):
            last_close = float(df.iloc[-1]["Close"])
            # Liquidate shares at market
            share_pnl = (last_close - camp.cost_basis) * camp.assigned_shares
            camp.total_premium += (camp.cc_premium * 100) if camp.cc_premium > 0 else 0
            camp.capital_gain = share_pnl
            camp.realized_pnl = camp.total_premium + share_pnl
            camp.status = "COMPLETED"
            camp.closed_on = df.index[-1]
            completed_campaigns.append(camp)

            result.trades.append({
                "trade_date": str(df.index[-1].date()),
                "ticker": ticker,
                "strike": camp.csp_strike,
                "entry_premium": round(camp.csp_premium + (camp.cc_premium or 0), 4),
                "exit_premium": 0.0,
                "entry_price": float(camp.cost_basis),
                "exit_price": float(last_close),
                "delta_at_entry": camp.csp_strike,  # reused
                "status": "LIQUIDATED",
                "pnl": round(camp.realized_pnl, 2),
                "opened_at": str(camp.csp_opened_on),
                "closed_at": str(df.index[-1]),
                "quantity": camp.assigned_shares // 100,
                "option_type": "SHARES",
            })

            logger.info(
                "%s %s LIQUIDATED: %d shares @ $%.2f → $%.2f, PnL=$%.2f",
                str(df.index[-1].date()), ticker,
                camp.assigned_shares, camp.cost_basis, last_close,
                camp.realized_pnl,
            )
        elif camp.status in ("CSP_OPEN",):
            camp.status = "INCOMPLETE"

    result.campaigns = completed_campaigns

    return result


# ── Helpers ────────────────────────────────────────────────────────────────────


def _get_vix(vix_series: pd.Series, date_str: str) -> float:
    """Get VIX for a date, with fallback to mean."""
    val = vix_series.get(date_str)
    if val is None or pd.isna(val):
        return float(vix_series.mean()) if len(vix_series) > 0 else 20.0
    return float(val)
