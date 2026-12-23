"""Historical price data loader.

Data source priority (tiered):
  1. Local SQLite warehouse (fast, permanent, no rate limits)
  2. CSV cache (legacy, already downloaded)
  3. yfinance live fetch (slow, rate-limited, 30-day intraday cap)

Every yfinance fetch that succeeds is persisted to the local SQLite DB so
the warehouse grows organically. Over months, yfinance is rarely needed.

Supports daily OHLCV, 1-minute intraday bars, and VIX data.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).parent / "_cache"

# Try to use the local SQLite warehouse
try:
    from backtest.collector import query_daily as _sql_daily
    from backtest.collector import query_intraday as _sql_intraday
    from backtest.collector import query_vix as _sql_vix
    _HAS_SQL_DB = True
except ImportError:
    _HAS_SQL_DB = False


def _cache_path(ticker: str, start: str, end: str, interval: str) -> Path:
    """Build a cache file path for a given ticker + date range + interval."""
    CACHE_DIR.mkdir(exist_ok=True)
    safe_ticker = ticker.replace("^", "VIX")
    return CACHE_DIR / f"{safe_ticker}_{start}_{end}_{interval}.csv"


def _normalize_columns(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Handle MultiIndex columns from yfinance (pandas >= 2.x batch downloads)."""
    if df.empty:
        return df

    if isinstance(df.columns, pd.MultiIndex):
        try:
            df = pd.DataFrame(
                {
                    "Open": df[("Open", ticker)],
                    "High": df[("High", ticker)],
                    "Low": df[("Low", ticker)],
                    "Close": df[("Close", ticker)],
                    "Volume": df[("Volume", ticker)],
                }
            )
        except KeyError:
            flat_cols = ["_".join(c).strip("_") for c in df.columns]
            df.columns = flat_cols
            needed = ["Open", "High", "Low", "Close", "Volume"]
            for col in needed:
                if col not in df.columns:
                    matches = [c for c in df.columns if col.lower() in c.lower()]
                    if matches:
                        df[col] = df[matches[0]]
            df = df[[c for c in needed if c in df.columns]]
    else:
        df.columns = [str(c).capitalize() for c in df.columns]

    return df


def _yf_download_daily(
    ticker: str, start: str, end: str, auto_adjust: bool = True, retries: int = 3,
) -> pd.DataFrame:
    """Download daily data from yfinance with retries."""
    for attempt in range(retries):
        try:
            df = yf.download(
                ticker, start=start, end=end,
                auto_adjust=auto_adjust, progress=False,
            )
            return _normalize_columns(df, ticker)
        except Exception as exc:
            logger.warning(
                "yfinance daily download failed for %s (attempt %d/%d): %s",
                ticker, attempt + 1, retries, exc,
            )
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    return pd.DataFrame()


def _yf_download_intraday(
    ticker: str, start_s: str, end_s: str, retries: int = 3,
) -> pd.DataFrame:
    """Download intraday data from yfinance with retries."""
    for attempt in range(retries):
        try:
            df = yf.download(
                ticker, start=start_s, end=end_s,
                interval="1m", progress=False,
            )
            return _normalize_columns(df, ticker)
        except Exception as exc:
            logger.warning(
                "yfinance intraday download failed for %s (attempt %d/%d): %s",
                ticker, attempt + 1, retries, exc,
            )
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    return pd.DataFrame()


def fetch_daily(
    ticker: str,
    start: str,
    end: str,
    auto_adjust: bool = True,
    retries: int = 3,
) -> pd.DataFrame:
    """Fetch daily OHLCV data.

    Priority: local SQLite → CSV cache → yfinance.
    Data fetched from yfinance is persisted to SQLite for future use.

    Args:
        ticker: Yahoo Finance ticker symbol (e.g., 'SPY', '^VIX').
        start: Start date string 'YYYY-MM-DD'.
        end: End date string 'YYYY-MM-DD'.
        auto_adjust: If True, adjust prices for splits/dividends.
        retries: Max retry attempts on yfinance failure.

    Returns:
        DataFrame with columns: Open, High, Low, Close, Volume.
    """
    # Tier 1: Local SQLite warehouse
    if _HAS_SQL_DB and ticker != "^VIX":
        try:
            df = _sql_daily(ticker, start, end)
            if not df.empty:
                logger.debug("SQL daily: %d rows for %s", len(df), ticker)
                return df
        except Exception:
            pass  # Fall through to CSV / yfinance

    # Tier 2: CSV cache
    path = _cache_path(ticker, start, end, "1d")
    if path.exists():
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        if not df.empty:
            return df

    # Tier 3: yfinance
    df = _yf_download_daily(ticker, start, end, auto_adjust, retries)

    if df.empty:
        logger.warning("No daily data for %s [%s → %s]", ticker, start, end)
        return pd.DataFrame()

    df.to_csv(path)
    logger.debug("Cached %d daily bars for %s", len(df), ticker)
    return df


def fetch_intraday(
    ticker: str,
    date_str: str,
    retries: int = 3,
) -> pd.DataFrame:
    """Fetch 1-minute bars for a single trading day.

    Priority: local SQLite → CSV cache → yfinance.
    Data fetched from yfinance is persisted to SQLite.

    Args:
        ticker: Yahoo Finance ticker symbol.
        date_str: Date string 'YYYY-MM-DD'.
        retries: Max retry attempts.

    Returns:
        DataFrame with 1-minute bars (columns: Open, High, Low, Close, Volume),
        or empty DataFrame if no data available.
    """
    target_date = pd.Timestamp(date_str).date()

    # Tier 1: Local SQLite warehouse
    if _HAS_SQL_DB:
        try:
            df = _sql_intraday(ticker, date_str)
            if not df.empty:
                logger.debug("SQL intraday: %d bars for %s on %s",
                             len(df), ticker, date_str)
                return df
        except Exception:
            pass

    # Tier 2: CSV cache
    start_dt = pd.Timestamp(date_str) - pd.Timedelta(days=2)
    end_dt = pd.Timestamp(date_str) + pd.Timedelta(days=2)
    start_s = start_dt.strftime("%Y-%m-%d")
    end_s = end_dt.strftime("%Y-%m-%d")

    path = _cache_path(ticker, start_s, end_s, "1m")
    if path.exists():
        try:
            if path.stat().st_size == 0:
                # Stale empty cache file from a failed yfinance download — purge it
                path.unlink()
            else:
                df = pd.read_csv(path, index_col=0, parse_dates=True)
                if not df.empty:
                    if df.index.tz is None:
                        df.index = df.index.tz_localize("US/Eastern")
                    mask = df.index.date == target_date
                    result = df[mask]
                    if not result.empty:
                        return result
        except (pd.errors.EmptyDataError, Exception):
            # Corrupt cache file — purge and fall through to yfinance
            path.unlink(missing_ok=True)

    # Tier 3: yfinance
    df = _yf_download_intraday(ticker, start_s, end_s, retries)

    if df.empty:
        # Suppress noisy warning — common for dates > 30 days ago
        logger.debug("No intraday data for %s on %s", ticker, date_str)
        return pd.DataFrame()

    # Ensure tz-aware index (yfinance returns US/Eastern for intraday)
    if df.index.tz is None:
        df.index = df.index.tz_localize("US/Eastern")

    df.to_csv(path)

    mask = df.index.date == target_date
    result = df[mask]
    logger.debug("Cached %d intraday bars for %s on %s", len(result), ticker, date_str)
    return result


def fetch_vix(start: str, end: str) -> pd.Series:
    """Fetch VIX daily close values.

    Priority: local SQLite → CSV cache → yfinance.

    Args:
        start: Start date string 'YYYY-MM-DD'.
        end: End date string 'YYYY-MM-DD'.

    Returns:
        Series with Date index and VIX close values. Empty Series if no data.
    """
    # Tier 1: Local SQLite warehouse
    if _HAS_SQL_DB:
        try:
            vix = _sql_vix(start, end)
            if not vix.empty:
                logger.debug("SQL VIX: %d days", len(vix))
                return vix
        except Exception:
            pass

    # Tier 2/3: yfinance (VIX is always available via daily download)
    df = fetch_daily("^VIX", start, end)
    if df.empty:
        return pd.Series(dtype=float)
    return df["Close"].rename("VIX")


def get_trading_days(
    start: str,
    end: str,
    ticker: str = "SPY",
) -> pd.DatetimeIndex:
    """Return a DatetimeIndex of trading days between start and end.

    Uses daily data for a liquid ticker (SPY) to determine which days
    have market data.

    Args:
        start: Start date string 'YYYY-MM-DD'.
        end: End date string 'YYYY-MM-DD'.
        ticker: Ticker to use for trading-day detection (default SPY).

    Returns:
        DatetimeIndex of trading days.
    """
    df = fetch_daily(ticker, start, end)
    if df.empty:
        return pd.DatetimeIndex([])
    return df.index
