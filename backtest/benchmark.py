"""Benchmark strategies for backtest comparison.

Simple buy-and-hold benchmarks to compare against active strategies.
"""

from __future__ import annotations

from backtest.data import fetch_daily


def benchmark_buy_hold(
    ticker: str,
    start_date: str,
    end_date: str,
    initial_capital: float = 100_000.0,
) -> dict:
    """Simulate buy-and-hold on a single ticker.

    Buys as many shares as possible at the first available open price
    and sells at the last close. No commissions, no slippage.

    Args:
        ticker: Ticker symbol.
        start_date: Start date 'YYYY-MM-DD'.
        end_date: End date 'YYYY-MM-DD'.
        initial_capital: Starting cash.

    Returns:
        Dict with pnl, return_pct, shares, entry_price, exit_price, final_value.
    """
    df = fetch_daily(ticker, start_date, end_date)
    if df.empty:
        return {
            "ticker": ticker,
            "pnl": 0.0,
            "return_pct": 0.0,
            "shares": 0,
            "entry_price": 0.0,
            "exit_price": 0.0,
            "final_value": initial_capital,
            "error": "No data",
        }

    entry_price = float(df.iloc[0]["Open"])
    exit_price = float(df.iloc[-1]["Close"])
    shares = int(initial_capital / entry_price)
    pnl = (exit_price - entry_price) * shares
    ret_pct = (exit_price / entry_price - 1) * 100
    final_value = initial_capital + pnl

    return {
        "ticker": ticker,
        "pnl": round(pnl, 2),
        "return_pct": round(ret_pct, 2),
        "shares": shares,
        "entry_price": round(entry_price, 2),
        "exit_price": round(exit_price, 2),
        "final_value": round(final_value, 2),
        "entry_date": str(df.index[0].date()),
        "exit_date": str(df.index[-1].date()),
    }
