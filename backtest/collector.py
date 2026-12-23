"""Historical market data collector and local SQLite warehouse.

Solves yfinance's 30-day intraday limitation by accumulating data locally.
Each run fetches today's bars and stores them permanently. Over months, the
local DB becomes a full historical dataset for backtesting.

Usage:
    # Collect today's data for all tickers
    python -m backtest.collector

    # Collect specific date range (for backfilling)
    python -m backtest.collector --start 2026-06-01 --end 2026-06-30

    # Collect intraday only (faster, for 0DTE backtests)
    python -m backtest.collector --intraday-only

    # Collect daily only (for wheel backtests)
    python -m backtest.collector --daily-only

Database: backtest/_historical/market_data.db (SQLite, WAL mode)

Tables:
    daily_bars     — (ticker, date, open, high, low, close, volume, collected_at)
    intraday_bars  — (ticker, timestamp, open, high, low, close, volume, collected_at)
    vix_daily      — (date, close, collected_at)
    collection_log — (id, started_at, completed_at, tickers, status, ...)
"""

from __future__ import annotations

import logging
import sqlite3
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────

HISTORICAL_DIR = Path(__file__).parent / "_historical"
DB_PATH = HISTORICAL_DIR / "market_data.db"

# ── Default tickers ────────────────────────────────────────────────────────────

_0DTE_TICKERS = ["SPY", "QQQ", "IWM"]
_WHEEL_TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "TSLA", "META", "GOOG",
    "MU", "RKLB", "ASTS", "PLTR", "AMD",
]


# ── Schema ─────────────────────────────────────────────────────────────────────


def init_db(conn: sqlite3.Connection) -> None:
    """Create tables and indexes if they don't exist."""
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")

    conn.executescript("""
        CREATE TABLE IF NOT EXISTS daily_bars (
            ticker      TEXT NOT NULL,
            date        DATE NOT NULL,
            open        REAL,
            high        REAL,
            low         REAL,
            close       REAL,
            volume      INTEGER,
            collected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (ticker, date)
        );

        CREATE TABLE IF NOT EXISTS intraday_bars (
            ticker      TEXT NOT NULL,
            timestamp   TIMESTAMP NOT NULL,
            open        REAL,
            high        REAL,
            low         REAL,
            close       REAL,
            volume      INTEGER,
            collected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (ticker, timestamp)
        );

        CREATE TABLE IF NOT EXISTS vix_daily (
            date        DATE PRIMARY KEY,
            close       REAL,
            collected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS collection_log (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            completed_at    TIMESTAMP,
            tickers         TEXT,
            interval        TEXT,
            start_date      DATE,
            end_date        DATE,
            status          TEXT DEFAULT 'running',
            bars_collected  INTEGER DEFAULT 0,
            error           TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_daily_ticker_date
            ON daily_bars(ticker, date);
        CREATE INDEX IF NOT EXISTS idx_intraday_ticker_ts
            ON intraday_bars(ticker, timestamp);
        CREATE INDEX IF NOT EXISTS idx_intraday_ticker_date
            ON intraday_bars(ticker, date(timestamp));
        CREATE INDEX IF NOT EXISTS idx_collection_status
            ON collection_log(status);
    """)
    conn.commit()


# ── Collection ─────────────────────────────────────────────────────────────────


def collect_daily(
    conn: sqlite3.Connection,
    tickers: list[str],
    target_date: date,
    log_id: Optional[int] = None,
) -> int:
    """Fetch and store daily bars for a single date. Returns bars collected."""
    # yfinance end date is exclusive — use next day
    start_s = target_date.isoformat()
    end_s = (target_date + timedelta(days=1)).isoformat()
    collected = 0

    # Download per-ticker (more reliable than batch for single dates)
    for ticker in tickers:
        try:
            df = yf.download(
                ticker, start=start_s, end=end_s,
                auto_adjust=True, progress=False,
            )
        except Exception as e:
            logger.debug("yfinance daily failed for %s on %s: %s",
                         ticker, target_date, e)
            continue

        if df.empty:
            continue

        try:
            if isinstance(df.columns, pd.MultiIndex):
                row_data = {
                    "open": float(df.iloc[0][("Open", ticker)]),
                    "high": float(df.iloc[0][("High", ticker)]),
                    "low": float(df.iloc[0][("Low", ticker)]),
                    "close": float(df.iloc[0][("Close", ticker)]),
                    "volume": int(df.iloc[0][("Volume", ticker)]),
                }
            else:
                row_data = {
                    "open": float(df.iloc[0]["Open"]),
                    "high": float(df.iloc[0]["High"]),
                    "low": float(df.iloc[0]["Low"]),
                    "close": float(df.iloc[0]["Close"]),
                    "volume": int(df.iloc[0]["Volume"]),
                }
        except (KeyError, IndexError, ValueError) as e:
            logger.debug("Skipping %s daily: %s", ticker, e)
            continue

        conn.execute(
            """INSERT OR REPLACE INTO daily_bars
               (ticker, date, open, high, low, close, volume)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (ticker, target_date.isoformat(),
             row_data["open"], row_data["high"], row_data["low"],
             row_data["close"], row_data["volume"]),
        )
        collected += 1

    return collected


def collect_intraday(
    conn: sqlite3.Connection,
    tickers: list[str],
    target_date: date,
    log_id: Optional[int] = None,
) -> int:
    """Fetch and store 1-minute bars for a single date. Returns bars collected."""
    # yfinance needs a window around the date
    start_dt = target_date - timedelta(days=2)
    end_dt = target_date + timedelta(days=2)
    collected = 0

    for ticker in tickers:
        try:
            df = yf.download(
                ticker,
                start=start_dt.isoformat(),
                end=end_dt.isoformat(),
                interval="1m",
                progress=False,
            )
        except Exception as e:
            logger.warning("yfinance intraday failed for %s on %s: %s",
                           ticker, target_date, e)
            continue

        if df.empty:
            continue

        # Normalize columns
        if isinstance(df.columns, pd.MultiIndex):
            try:
                df = pd.DataFrame({
                    "Open": df[("Open", ticker)],
                    "High": df[("High", ticker)],
                    "Low": df[("Low", ticker)],
                    "Close": df[("Close", ticker)],
                    "Volume": df[("Volume", ticker)],
                })
            except KeyError:
                continue

        # Filter to target date
        if df.index.tz is None:
            df.index = df.index.tz_localize("US/Eastern")
        mask = df.index.date == target_date
        day_bars = df[mask]

        if day_bars.empty:
            continue

        # Batch insert
        rows = []
        for ts, row in day_bars.iterrows():
            rows.append((
                ticker,
                ts.isoformat(),
                float(row["Open"]),
                float(row["High"]),
                float(row["Low"]),
                float(row["Close"]),
                int(row["Volume"]) if pd.notna(row["Volume"]) else 0,
            ))

        conn.executemany(
            """INSERT OR REPLACE INTO intraday_bars
               (ticker, timestamp, open, high, low, close, volume)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            rows,
        )
        collected += len(rows)

    return collected


def collect_vix(
    conn: sqlite3.Connection,
    target_date: date,
) -> int:
    """Fetch and store VIX close for a single date. Returns 1 if collected."""
    start_s = target_date.isoformat()
    end_s = (target_date + timedelta(days=1)).isoformat()

    try:
        df = yf.download("^VIX", start=start_s, end=end_s,
                          auto_adjust=True, progress=False)
    except Exception as e:
        logger.warning("VIX download failed for %s: %s", start_s, e)
        return 0

    if df.empty:
        return 0

    try:
        if isinstance(df.columns, pd.MultiIndex):
            close_val = float(df.iloc[0][("Close", "^VIX")])
        else:
            close_val = float(df.iloc[0]["Close"])
    except (KeyError, IndexError, ValueError):
        return 0

    conn.execute(
        "INSERT OR REPLACE INTO vix_daily (date, close) VALUES (?, ?)",
        (target_date.isoformat(), close_val),
    )
    return 1


# ── Orchestration ──────────────────────────────────────────────────────────────


def collect_date_range(
    conn: sqlite3.Connection,
    tickers: list[str],
    start_date: date,
    end_date: date,
    intraday: bool = True,
    daily: bool = True,
    vix: bool = True,
) -> dict:
    """Collect market data for a range of dates. Skips weekends.

    Returns summary dict with counts.
    """
    # Create log entry
    cur = conn.execute(
        """INSERT INTO collection_log
           (tickers, interval, start_date, end_date, status)
           VALUES (?, ?, ?, ?, 'running')""",
        (",".join(tickers), "1m+daily" if (intraday and daily) else
         "1m" if intraday else "daily",
         start_date.isoformat(), end_date.isoformat()),
    )
    log_id = cur.lastrowid

    total_daily = 0
    total_intraday = 0
    total_vix = 0
    days_processed = 0
    errors: list[str] = []

    current = start_date
    while current <= end_date:
        # Skip weekends
        if current.weekday() >= 5:
            current += timedelta(days=1)
            continue

        try:
            if daily:
                n = collect_daily(conn, tickers, current, log_id)
                total_daily += n

            if intraday:
                n = collect_intraday(conn, tickers, current, log_id)
                total_intraday += n

            if vix:
                n = collect_vix(conn, current)
                total_vix += n

            days_processed += 1

            if days_processed % 5 == 0:
                conn.commit()
                logger.info("Collected %d days so far (%d intraday bars)...",
                            days_processed, total_intraday)

        except Exception as e:
            msg = f"{current}: {e}"
            errors.append(msg)
            logger.error("Collection error on %s: %s", current, e)

        current += timedelta(days=1)

    conn.commit()

    total_bars = total_daily + total_intraday + total_vix

    # Update log
    conn.execute(
        """UPDATE collection_log
           SET completed_at = CURRENT_TIMESTAMP,
               status = ?,
               bars_collected = ?,
               error = ?
           WHERE id = ?""",
        ("completed" if not errors else "completed_with_errors",
         total_bars,
         "; ".join(errors[:5]) if errors else None,
         log_id),
    )
    conn.commit()

    return {
        "log_id": log_id,
        "days_processed": days_processed,
        "daily_bars": total_daily,
        "intraday_bars": total_intraday,
        "vix_bars": total_vix,
        "total_bars": total_bars,
        "errors": len(errors),
    }


def collect_today(
    intraday_tickers: list[str] | None = None,
    daily_tickers: list[str] | None = None,
) -> dict:
    """Collect today's market data. Safe to call multiple times (UPSERT).

    This is the function called by the daily cron job.
    """
    if intraday_tickers is None:
        intraday_tickers = _0DTE_TICKERS
    if daily_tickers is None:
        daily_tickers = _WHEEL_TICKERS

    HISTORICAL_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    init_db(conn)

    today = date.today()

    # On weekends, just log and return
    if today.weekday() >= 5:
        logger.info("Market closed (weekend) — nothing to collect for %s", today)
        conn.close()
        return {
            "date": today.isoformat(),
            "status": "weekend",
            "days_processed": 0,
            "total_bars": 0,
        }

    result = collect_date_range(
        conn,
        tickers=list(set(intraday_tickers + daily_tickers)),
        start_date=today,
        end_date=today,
        intraday=True,
        daily=True,
        vix=True,
    )
    result["status"] = "collected"
    conn.close()

    logger.info(
        "Collected %s: %d daily + %d intraday + %d VIX = %d bars",
        today, result["daily_bars"], result["intraday_bars"],
        result["vix_bars"], result["total_bars"],
    )
    return result


# ── DB Query Helpers (used by backtest/data.py) ────────────────────────────────


def get_connection() -> sqlite3.Connection:
    """Get a read-only connection to the historical DB."""
    HISTORICAL_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    init_db(conn)
    return conn


def query_daily(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Query daily bars from local DB. Returns empty DataFrame if none."""
    try:
        conn = get_connection()
        rows = conn.execute(
            """SELECT date, open, high, low, close, volume
               FROM daily_bars
               WHERE ticker = ? AND date >= ? AND date <= ?
               ORDER BY date""",
            (ticker, start, end),
        ).fetchall()
        conn.close()

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame([dict(r) for r in rows])
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
        df.columns = df.columns.str.capitalize()
        return df
    except Exception:
        return pd.DataFrame()


def query_intraday(ticker: str, date_str: str) -> pd.DataFrame:
    """Query 1-minute bars from local DB for a single date."""
    try:
        conn = get_connection()
        rows = conn.execute(
            """SELECT timestamp, open, high, low, close, volume
               FROM intraday_bars
               WHERE ticker = ? AND date(timestamp) = ?
               ORDER BY timestamp""",
            (ticker, date_str),
        ).fetchall()
        conn.close()

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame([dict(r) for r in rows])
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.set_index("timestamp")
        # Localize to US/Eastern
        if df.index.tz is None:
            df.index = df.index.tz_localize("US/Eastern")
        df.columns = df.columns.str.capitalize()
        return df
    except Exception:
        return pd.DataFrame()


def query_vix(start: str, end: str) -> pd.Series:
    """Query VIX daily from local DB."""
    try:
        conn = get_connection()
        rows = conn.execute(
            """SELECT date, close FROM vix_daily
               WHERE date >= ? AND date <= ?
               ORDER BY date""",
            (start, end),
        ).fetchall()
        conn.close()

        if not rows:
            return pd.Series(dtype=float)

        data = {r["date"]: r["close"] for r in rows}
        idx = pd.DatetimeIndex(list(data.keys()))
        return pd.Series(list(data.values()), index=idx, name="VIX")
    except Exception:
        return pd.Series(dtype=float)


def get_db_stats() -> dict:
    """Return statistics about the local data warehouse."""
    try:
        conn = get_connection()
        daily_count = conn.execute("SELECT COUNT(*) FROM daily_bars").fetchone()[0]
        intra_count = conn.execute("SELECT COUNT(*) FROM intraday_bars").fetchone()[0]
        vix_count = conn.execute("SELECT COUNT(*) FROM vix_daily").fetchone()[0]

        # Date ranges
        daily_range = conn.execute(
            "SELECT MIN(date), MAX(date) FROM daily_bars"
        ).fetchone()
        intra_range = conn.execute(
            "SELECT MIN(date(timestamp)), MAX(date(timestamp)) FROM intraday_bars"
        ).fetchone()
        vix_range = conn.execute(
            "SELECT MIN(date), MAX(date) FROM vix_daily"
        ).fetchone()

        # Ticker coverage
        tickers = conn.execute(
            "SELECT DISTINCT ticker, COUNT(*) as cnt FROM daily_bars GROUP BY ticker ORDER BY cnt DESC"
        ).fetchall()

        conn.close()

        return {
            "daily_bars": daily_count,
            "intraday_bars": intra_count,
            "vix_days": vix_count,
            "daily_range": f"{daily_range[0]} → {daily_range[1]}" if daily_range[0] else "empty",
            "intraday_range": f"{intra_range[0]} → {intra_range[1]}" if intra_range[0] else "empty",
            "vix_range": f"{vix_range[0]} → {vix_range[1]}" if vix_range[0] else "empty",
            "tickers": [{"ticker": t[0], "days": t[1]} for t in tickers],
        }
    except Exception as e:
        return {"error": str(e)}


# ── CLI ────────────────────────────────────────────────────────────────────────


def main():
    """CLI entry point."""
    import argparse

    p = argparse.ArgumentParser(
        description="Historical market data collector for backtesting",
    )
    p.add_argument("--start", help="Start date (YYYY-MM-DD), default: today")
    p.add_argument("--end", help="End date (YYYY-MM-DD), default: same as start")
    p.add_argument("--tickers", help="Comma-separated tickers (default: 0DTE + wheel tickers)")
    p.add_argument("--intraday-only", action="store_true", help="Only collect 1-minute bars")
    p.add_argument("--daily-only", action="store_true", help="Only collect daily bars")
    p.add_argument("--stats", action="store_true", help="Show database statistics and exit")
    p.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")

    args = p.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("yfinance").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)

    if args.stats:
        stats = get_db_stats()
        import json
        print(json.dumps(stats, indent=2, default=str))
        return

    # Determine dates
    if args.start:
        start_date = date.fromisoformat(args.start)
    else:
        start_date = date.today()

    if args.end:
        end_date = date.fromisoformat(args.end)
    else:
        end_date = start_date

    # Determine tickers
    if args.tickers:
        tickers = [t.strip().upper() for t in args.tickers.split(",")]
    else:
        tickers = list(set(_0DTE_TICKERS + _WHEEL_TICKERS))

    # Determine mode
    intraday = not args.daily_only
    daily = not args.intraday_only

    HISTORICAL_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    init_db(conn)

    print(f"Collecting {'intraday' if intraday else ''}"
          f"{' + ' if intraday and daily else ''}"
          f"{'daily' if daily else ''} data")
    print(f"Tickers: {', '.join(tickers)}")
    print(f"Period:  {start_date} → {end_date}")
    print()

    result = collect_date_range(
        conn, tickers, start_date, end_date,
        intraday=intraday, daily=daily, vix=True,
    )
    conn.close()

    print(f"Done: {result['days_processed']} days processed")
    print(f"  Daily bars:    {result['daily_bars']}")
    print(f"  Intraday bars: {result['intraday_bars']}")
    print(f"  VIX days:      {result['vix_bars']}")
    print(f"  Total:         {result['total_bars']}")
    if result["errors"]:
        print(f"  Errors:        {result['errors']}")


if __name__ == "__main__":
    main()
