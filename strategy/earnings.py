"""
Earnings blacklist filter using yfinance.

Fetches upcoming earnings dates and blacklists tickers that have
earnings within the configured blackout window (default 21 days).
"""

import logging
from datetime import date, timedelta
import asyncio

import yfinance as yf

from config import settings
from db.connection import db

logger = logging.getLogger("wheel.earnings")


async def refresh_earnings_blacklist() -> set[str]:
    """
    Check all watchlist tickers for upcoming earnings.
    Updates the earnings_blacklist table and returns the set of
    tickers that should NOT be traded.

    Uses asyncio.gather to parallelize yfinance calls across all tickers.
    """
    blackout_days = settings.earnings_blackout_days
    today = date.today()
    cutoff = today + timedelta(days=blackout_days)
    blacklisted: set[str] = set()

    logger.info(
        "Checking earnings for %d tickers (blackout window: %s to %s) ...",
        len(settings.wheel_tickers), today, cutoff,
    )

    # Filter out ETFs first (they don't have earnings)
    non_etf_tickers = [
        t for t in settings.wheel_tickers
        if t not in settings.etf_tickers
    ]

    if not non_etf_tickers:
        logger.info("All watchlist tickers are ETFs — no earnings to check.")
        return blacklisted

    # Parallelize yfinance earnings lookups across all non-ETF tickers
    async def _check_single_ticker(ticker: str) -> tuple[str, date | None, Exception | None]:
        """Check earnings for a single ticker — runs in executor for yfinance."""
        try:
            earnings_date = await asyncio.to_thread(_get_next_earnings_date, ticker)
            return ticker, earnings_date, None
        except Exception as exc:
            return ticker, None, exc

    results = await asyncio.gather(
        *[_check_single_ticker(t) for t in non_etf_tickers],
        return_exceptions=False,
    )

    for ticker, earnings_date, error in results:
        if error:
            logger.error("Error checking earnings for %s: %s", ticker, error)
            continue

        if earnings_date and today <= earnings_date <= cutoff:
            blacklisted.add(ticker)
            await _upsert_blacklist(ticker, earnings_date)
            logger.warning(
                "BLACKLISTED %s — earnings on %s (within %d days).",
                ticker, earnings_date, blackout_days,
            )
        else:
            await _remove_from_blacklist(ticker)
            logger.info(
                "%s — no earnings in blackout window (next: %s).",
                ticker, earnings_date or "unknown",
            )

    logger.info("Earnings check complete. Blacklisted: %s", blacklisted or "none")
    return blacklisted


def _get_next_earnings_date(ticker: str) -> date | None:
    """Use yfinance to get the next earnings date for a ticker."""
    try:
        stock = yf.Ticker(ticker)
        cal = stock.calendar
        if cal is None or cal.empty if hasattr(cal, 'empty') else not cal:
            return None
        if isinstance(cal, dict):
            earnings_raw = cal.get("Earnings Date")
            if earnings_raw:
                if isinstance(earnings_raw, list) and len(earnings_raw) > 0:
                    return earnings_raw[0].date() if hasattr(earnings_raw[0], 'date') else earnings_raw[0]
                elif hasattr(earnings_raw, 'date'):
                    return earnings_raw.date()
        else:
            # DataFrame format
            if "Earnings Date" in cal.columns:
                vals = cal["Earnings Date"].dropna()
                if not vals.empty:
                    return vals.iloc[0].date() if hasattr(vals.iloc[0], 'date') else vals.iloc[0]
    except Exception as exc:
        logger.debug("yfinance calendar lookup failed for %s: %s", ticker, exc)

    # Fallback: try earnings_dates property
    try:
        stock = yf.Ticker(ticker)
        dates = stock.earnings_dates
        if dates is not None and not dates.empty:
            future_dates = dates.index[dates.index >= str(date.today())]
            if len(future_dates) > 0:
                return future_dates[0].date()
    except Exception:
        pass

    return None


async def _upsert_blacklist(ticker: str, earnings_date: date) -> None:
    """Insert or update a ticker in the earnings blacklist."""
    await db.execute(
        """
        INSERT INTO earnings_blacklist (ticker, earnings_date)
        VALUES ($1, $2)
        ON CONFLICT (ticker, earnings_date) DO NOTHING
        """,
        ticker, earnings_date,
    )


async def _remove_from_blacklist(ticker: str) -> None:
    """Remove a ticker from the earnings blacklist if it's no longer relevant."""
    await db.execute(
        "DELETE FROM earnings_blacklist WHERE ticker = $1 AND earnings_date < $2",
        ticker, date.today(),
    )


async def get_blacklisted_tickers() -> set[str]:
    """Get the current set of blacklisted tickers from the database."""
    today = date.today()
    cutoff = today + timedelta(days=settings.earnings_blackout_days)
    rows = await db.run_query(
        "SELECT DISTINCT ticker FROM earnings_blacklist WHERE earnings_date BETWEEN $1 AND $2",
        today, cutoff,
    )
    return {row["ticker"] for row in rows}
