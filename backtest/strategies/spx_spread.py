"""SPX Put Credit Spread strategy backtest.

SPX (S&P 500 index) options:
  - Cash-settled, European exercise, no assignment risk
  - 10× SPY notional — strikes are ~5,500-7,500

A put credit spread:
  - Sell a put at strike K_short (target delta)
  - Buy a put at strike K_long = K_short − width
  - Net credit = short_premium − long_premium
  - Max profit = net_credit × 100
  - Max loss = (width − net_credit) × 100
  - Risk-defined — no naked tail, no margin expansion

Parameters swept:
  - Entry delta (short put): 0.10, 0.16, 0.30
  - Spread width (points): 10, 25, 50
  - DTE: 0, 1, 7, 45
  - Profit take: 50% of max profit
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from datetime import time, timedelta

import pandas as pd

from backtest.data import fetch_daily, fetch_intraday, get_trading_days, fetch_vix
from backtest.pricing import (
    black_scholes_put,
    find_strike_for_delta,
    ticker_iv,
)
from backtest.benchmark import benchmark_buy_hold
from backtest.metrics import compute_metrics

logger = logging.getLogger(__name__)

RISK_FREE_RATE = 0.045


# ── Data Structures ────────────────────────────────────────────────────────────


@dataclass
class SpreadTrade:
    trade_date: str
    dte: int
    delta: float
    width: float
    short_strike: float
    long_strike: float
    net_credit: float
    max_profit: float
    max_loss: float
    entry_underlying: float
    exit_underlying: float | None
    exit_net_premium: float | None
    status: str  # PROFIT_TAKEN, EXPIRED_WORTHLESS, MAX_LOSS, PARTIAL_LOSS
    pnl: float
    opened_at: str | None
    closed_at: str | None


# ── Simulation ─────────────────────────────────────────────────────────────────


def _parse_time(t_str: str) -> time:
    return time.fromisoformat(t_str)


def _add_minutes(t: time, minutes: int) -> time:
    total = t.hour * 60 + t.minute + minutes
    return time((total // 60) % 24, total % 60)


def _frac_year(ts: pd.Timestamp, expiry_time: time) -> float:
    expiry_dt = pd.Timestamp.combine(ts.date(), expiry_time)
    if ts.tz is not None:
        expiry_dt = expiry_dt.tz_localize(ts.tz)
    remaining = expiry_dt - ts
    return max(remaining.total_seconds() / (365.25 * 24 * 3600), 1e-9)


def simulate_spx_spread(
    date_str: str,
    vix: float,
    *,
    dte: int = 0,
    target_delta: float = -0.16,
    width: float = 25,
    profit_target_pct: float = 0.50,
    entry_delay_minutes: int = 5,
    hard_exit_time: str = "15:45",
    r: float = RISK_FREE_RATE,
) -> SpreadTrade | None:
    """Simulate one SPX put credit spread trade for a single entry.

    For 0DTE: uses 1-minute intraday data (entry at 09:35 ET, monitored each bar)
    For 1+ DTE: uses daily data (entry at close, monitored each day)

    SPX ticker: ^SPX on yfinance, ~10× SPY level (~7,500).
    We proxy SPX pricing with ^SPX data but use SPY's IV multiplier.

    Args:
        date_str: Entry date 'YYYY-MM-DD'.
        vix: VIX value.
        dte: Days to expiry (0 = same-day, 1 = next day, etc.).
        target_delta: Short put delta (negative).
        width: Spread width in points.
        profit_target_pct: Close at this fraction of max profit.
        entry_delay_minutes: Minutes after open for 0DTE entries.
        hard_exit_time: Force-close time for 0DTE.
        r: Risk-free rate.

    Returns:
        SpreadTrade or None if no trade (skip).
    """
    sigma = ticker_iv("SPY", vix)  # SPX IV proxy via SPY

    if dte == 0:
        return _simulate_0dte_spread(
            date_str, vix, sigma, target_delta, width,
            profit_target_pct, entry_delay_minutes, hard_exit_time, r,
        )
    else:
        return _simulate_multiday_spread(
            date_str, vix, sigma, dte, target_delta, width,
            profit_target_pct, r,
        )


def _simulate_0dte_spread(
    date_str: str,
    vix: float,
    sigma: float,
    target_delta: float,
    width: float,
    profit_target_pct: float,
    entry_delay_minutes: int,
    hard_exit_time: str,
    r: float,
) -> SpreadTrade | None:
    """Simulate a 0DTE spread using 1-minute bars."""
    df = fetch_intraday("^SPX", date_str)
    if df.empty:
        # Fallback: use SPY and scale by ~10
        df_spy = fetch_intraday("SPY", date_str)
        if df_spy.empty:
            return None
        df = df_spy.copy()
        df["Close"] = df["Close"] * 9.98  # rough SPX/SPY ratio
        df["Open"] = df["Open"] * 9.98
        df["High"] = df["High"] * 9.98
        df["Low"] = df["Low"] * 9.98

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert("US/Eastern")
    elif str(df.index.tz) != "US/Eastern":
        df.index = df.index.tz_convert("US/Eastern")

    entry_time = _add_minutes(time(9, 30), entry_delay_minutes)
    hard_exit = _parse_time(hard_exit_time)

    # Find entry bar
    entry_idx = None
    entry_row = None
    for idx, row in df.iterrows():
        if idx.time() >= entry_time:
            entry_idx = idx
            entry_row = row
            break

    if entry_row is None:
        return None

    S_entry = float(entry_row["Close"])
    T_entry = _frac_year(entry_idx, hard_exit)

    short_strike = find_strike_for_delta(S_entry, T_entry, r, sigma, target_delta, "P")
    long_strike = short_strike - width
    if long_strike <= 0:
        return None

    short_prem = black_scholes_put(S_entry, short_strike, T_entry, r, sigma)
    long_prem = black_scholes_put(S_entry, long_strike, T_entry, r, sigma)
    net_credit = short_prem - long_prem

    if net_credit <= 0:
        return None

    max_profit = net_credit * 100
    max_loss = (width - net_credit) * 100

    # Monitor
    closed = False
    exit_premium_total = 0.0
    exit_idx = None
    exit_S = 0.0
    status = "EXPIRED_WORTHLESS"
    pnl = 0.0

    for idx, row in df.loc[entry_idx:].iterrows():
        if idx == entry_idx:
            continue

        t = idx.time()
        S = float(row["Close"])

        if t >= hard_exit:
            exit_idx = idx
            exit_S = S
            short_val = black_scholes_put(S, short_strike, _frac_year(idx, hard_exit), r, sigma)
            long_val = black_scholes_put(S, long_strike, _frac_year(idx, hard_exit), r, sigma)
            exit_premium_total = short_val - long_val

            if S <= long_strike:
                pnl = -max_loss
                status = "MAX_LOSS"
            elif S >= short_strike:
                pnl = max_profit
                status = "EXPIRED_WORTHLESS"
            else:
                # Between strikes: intrinsic on short − intrinsic on long
                intrinsic = (short_strike - S) * 100
                long_intrinsic = max(long_strike - S, 0) * 100
                pnl = max_profit - intrinsic + long_intrinsic
                if pnl <= -max_loss:
                    pnl = -max_loss
                status = "PARTIAL_LOSS"
            closed = True
            break

        T_rem = _frac_year(idx, hard_exit)
        short_val = black_scholes_put(S, short_strike, T_rem, r, sigma)
        long_val = black_scholes_put(S, long_strike, T_rem, r, sigma)
        current_spread_value = short_val - long_val

        # Profit target: spread value ≤ net_credit × (1 − profit_target_pct)
        if current_spread_value <= net_credit * (1 - profit_target_pct):
            exit_premium_total = current_spread_value
            exit_idx = idx
            exit_S = S
            pnl = (net_credit - current_spread_value) * 100
            status = "PROFIT_TAKEN"
            closed = True
            break

    if not closed:
        exit_idx = df.index[-1]
        exit_S = float(df.iloc[-1]["Close"])
        # At expiry
        if exit_S <= long_strike:
            pnl = -max_loss
            status = "MAX_LOSS"
        elif exit_S >= short_strike:
            pnl = max_profit
            status = "EXPIRED_WORTHLESS"
        else:
            intrinsic = (short_strike - exit_S) * 100
            long_intrinsic = max(long_strike - exit_S, 0) * 100
            pnl = max_profit - intrinsic + long_intrinsic
            if pnl <= -max_loss:
                pnl = -max_loss
            status = "PARTIAL_LOSS"

    return SpreadTrade(
        trade_date=date_str,
        dte=0,
        delta=target_delta,
        width=width,
        short_strike=short_strike,
        long_strike=long_strike,
        net_credit=round(net_credit, 4),
        max_profit=round(max_profit, 2),
        max_loss=round(max_loss, 2),
        entry_underlying=round(S_entry, 2),
        exit_underlying=round(exit_S, 2) if exit_S else None,
        exit_net_premium=round(exit_premium_total, 4) if exit_premium_total else None,
        status=status,
        pnl=round(pnl, 2),
        opened_at=str(entry_idx),
        closed_at=str(exit_idx) if exit_idx else None,
    )


def _simulate_multiday_spread(
    date_str: str,
    vix: float,
    sigma: float,
    dte: int,
    target_delta: float,
    width: float,
    profit_target_pct: float,
    r: float,
) -> SpreadTrade | None:
    """Simulate a multi-day spread using daily bars."""
    # Fetch enough data to cover DTE
    end_date = (pd.Timestamp(date_str) + timedelta(days=dte + 5)).strftime("%Y-%m-%d")
    df_spy = fetch_daily("SPY", date_str, end_date)
    if df_spy.empty:
        return None

    # Proxy SPX as ~10× SPY
    df = df_spy.copy()
    for col in ["Open", "High", "Low", "Close"]:
        df[col] = df[col] * 9.98

    # Entry at close of entry date
    if pd.Timestamp(date_str) not in df.index:
        return None

    entry_row = df.loc[pd.Timestamp(date_str)]
    S_entry = float(entry_row["Close"])

    T_entry = dte / 365.25  # years

    short_strike = find_strike_for_delta(S_entry, T_entry, r, sigma, target_delta, "P")
    long_strike = short_strike - width
    if long_strike <= 0:
        return None

    short_prem = black_scholes_put(S_entry, short_strike, T_entry, r, sigma)
    long_prem = black_scholes_put(S_entry, long_strike, T_entry, r, sigma)
    net_credit = short_prem - long_prem

    if net_credit <= 0:
        return None

    max_profit = net_credit * 100
    max_loss = (width - net_credit) * 100

    # Find expiry date
    trading_days = get_trading_days(date_str, end_date, "SPY")
    if len(trading_days) <= dte:
        expiry_idx = -1
    else:
        expiry_idx = dte

    expiry_date = trading_days[expiry_idx] if abs(expiry_idx) < len(trading_days) else trading_days[-1]

    if expiry_date not in df.index:
        return None

    exit_row = df.loc[expiry_date]
    S_exit = float(exit_row["Close"])

    # Check daily for profit target
    status = "EXPIRED_WORTHLESS"
    pnl = 0.0
    exit_S = S_exit
    closed_early = False

    entry_loc = df.index.get_loc(pd.Timestamp(date_str))
    expiry_loc = df.index.get_loc(expiry_date)

    for i in range(entry_loc + 1, expiry_loc + 1):
        day = df.index[i]
        S = float(df.loc[day, "Close"])
        days_left = (expiry_date - day).days
        T_rem = max(days_left, 0) / 365.25

        short_val = black_scholes_put(S, short_strike, T_rem, r, sigma)
        long_val = black_scholes_put(S, long_strike, T_rem, r, sigma)
        spread_val = short_val - long_val

        if spread_val <= net_credit * (1 - profit_target_pct):
            pnl = (net_credit - spread_val) * 100
            exit_S = S
            status = "PROFIT_TAKEN"
            closed_early = True
            break

    if not closed_early:
        if S_exit <= long_strike:
            pnl = -max_loss
            status = "MAX_LOSS"
        elif S_exit >= short_strike:
            pnl = max_profit
            status = "EXPIRED_WORTHLESS"
        else:
            intrinsic = (short_strike - S_exit) * 100
            long_intrinsic = max(long_strike - S_exit, 0) * 100
            pnl = max_profit - intrinsic + long_intrinsic
            if pnl <= -max_loss:
                pnl = -max_loss
            status = "PARTIAL_LOSS"

    return SpreadTrade(
        trade_date=date_str,
        dte=dte,
        delta=target_delta,
        width=width,
        short_strike=short_strike,
        long_strike=long_strike,
        net_credit=round(net_credit, 4),
        max_profit=round(max_profit, 2),
        max_loss=round(max_loss, 2),
        entry_underlying=round(S_entry, 2),
        exit_underlying=round(exit_S, 2),
        exit_net_premium=None,
        status=status,
        pnl=round(pnl, 2),
        opened_at=date_str,
        closed_at=str(expiry_date.date()) if not closed_early else str(day.date()),
    )


# ── Sweep ──────────────────────────────────────────────────────────────────────


def run_sweep(
    start_date: str,
    end_date: str,
    deltas: list[float],
    widths: list[float],
    dtes: list[int],
    profit_target_pct: float = 0.50,
) -> pd.DataFrame:
    """Run a full parameter sweep across deltas × widths × DTEs.

    Returns DataFrame with one row per (delta, width, dte) combination.
    """
    vix = fetch_vix(start_date, end_date)
    vix_mean = float(vix.mean()) if len(vix) > 0 else 20.0

    tdays = get_trading_days(start_date, end_date)
    if len(tdays) == 0:
        return pd.DataFrame()

    rows = []

    for dte in dtes:
        for delta in deltas:
            for width in widths:
                trades = []
                skipped = 0
                maxlosses = 0

                for d in tdays:
                    ds = d.strftime("%Y-%m-%d")
                    vix_val = float(vix.get(ds, vix_mean))

                    trade = simulate_spx_spread(
                        ds, vix_val,
                        dte=dte,
                        target_delta=-abs(delta),
                        width=width,
                        profit_target_pct=profit_target_pct,
                    )

                    if trade is None:
                        skipped += 1
                        continue

                    trades.append({
                        "trade_date": trade.trade_date,
                        "dte": dte,
                        "delta": delta,
                        "width": width,
                        "short_strike": trade.short_strike,
                        "net_credit": trade.net_credit,
                        "max_profit": trade.max_profit,
                        "max_loss": trade.max_loss,
                        "status": trade.status,
                        "pnl": trade.pnl,
                    })

                    if trade.status == "MAX_LOSS":
                        maxlosses += 1

                metrics = compute_metrics(trades, f"SPX_SPREAD_{dte}D")
                total_pnl = sum(t["pnl"] for t in trades)

                rows.append({
                    "dte": dte,
                    "delta": delta,
                    "width": width,
                    "n": metrics.n,
                    "skipped": skipped,
                    "winners": metrics.winners,
                    "losers": metrics.losers,
                    "win_rate": metrics.win_rate,
                    "expectancy": metrics.expectancy,
                    "total_pnl": total_pnl,
                    "avg_win": metrics.avg_win,
                    "avg_loss_magnitude": metrics.avg_loss_magnitude,
                    "largest_loss": metrics.largest_loss,
                    "max_loss_events": maxlosses,
                })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("expectancy", ascending=False)
    return df


# ── CLI ────────────────────────────────────────────────────────────────────────


def main():
    p = argparse.ArgumentParser(description="SPX Put Credit Spread backtest sweep")
    p.add_argument("--start", required=True, help="Start date (YYYY-MM-DD)")
    p.add_argument("--end", required=True, help="End date (YYYY-MM-DD)")
    p.add_argument("--deltas", default="0.10,0.16,0.30", help="Short put deltas (comma-separated)")
    p.add_argument("--width", default="10,25,50", help="Spread widths in points")
    p.add_argument("--dte", default="0,1,7,45", help="Days to expiry")
    p.add_argument("--profit-take", type=float, default=0.50, help="Profit target % of max profit")
    p.add_argument("--benchmark", default=None, help="Benchmark ticker (e.g., SPY)")
    p.add_argument("--top", type=int, default=20, help="Show top N results")

    args = p.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    deltas = [float(x.strip()) for x in args.deltas.split(",")]
    widths = [float(x.strip()) for x in args.width.split(",")]
    dtes = [int(x.strip()) for x in args.dte.split(",")]

    print(f"SPX Put Credit Spread Sweep")
    print(f"Period:  {args.start} → {args.end}")
    print(f"Deltas:  {deltas}")
    print(f"Widths:  {widths}")
    print(f"DTEs:    {dtes}")
    print(f"Profit target: {args.profit_take:.0%}")
    print()

    df = run_sweep(args.start, args.end, deltas, widths, dtes, args.profit_take)

    if df.empty:
        print("No results — check data availability.")
        return

    # Print top results
    pd.set_option("display.max_rows", args.top)
    pd.set_option("display.width", 160)
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}")

    display_cols = [
        "dte", "delta", "width", "n", "win_rate", "expectancy",
        "total_pnl", "avg_win", "avg_loss_magnitude", "largest_loss",
        "max_loss_events",
    ]

    print(df[display_cols].head(args.top).to_string(index=False))

    # Benchmark
    if args.benchmark:
        print()
        bench = benchmark_buy_hold(args.benchmark, args.start, args.end, 100_000)
        print(f"Benchmark: {args.benchmark} Buy & Hold")
        print(f"  Entry: ${bench['entry_price']:,.2f} → Exit: ${bench['exit_price']:,.2f}")
        print(f"  Return: {bench['return_pct']:+.1f}% | P&L: ${bench['pnl']:+,.2f}")

        if not df.empty:
            best = df.iloc[0]
            print(f"\nBest spread: DTE={int(best['dte'])} delta={best['delta']:.2f} width={int(best['width'])}")
            print(f"  Expectancy: ${best['expectancy']:+,.2f}/trade")
            print(f"  Total P&L:  ${best['total_pnl']:+,.2f}")
            print(f"  Win rate:   {best['win_rate']:.1%}")
            print(f"  Max losses: {int(best['max_loss_events'])}")


if __name__ == "__main__":
    main()
