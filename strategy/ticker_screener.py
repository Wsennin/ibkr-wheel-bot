"""
Dynamic ticker screener for wheel trading.

Selects the top N most liquid/suitable tickers daily using
pre-market screening with yfinance. Designed to run standalone
at 08:30 ET and write results to a daily log.

Does NOT modify the wheel engine — that integration comes later.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import requests
import yfinance as yf
from bs4 import BeautifulSoup

from config import settings

logger = logging.getLogger("wheel.screener")


def _schema_param(name: str, default):
    """
    Read a parameter from the self-improving params_schema.json.
    Falls back to settings.*, then to the provided default.
    This keeps the screener in sync with what the LLM optimizer sets.
    """
    try:
        schema_path = Path(__file__).parent.parent / "self_improving" / "params_schema.json"
        if schema_path.exists():
            schema = json.loads(schema_path.read_text())
            for strategy in schema.get("strategies", {}).values():
                params = strategy.get("params", {})
                if name in params:
                    return params[name]["value"]
    except Exception:
        pass
    try:
        return getattr(settings, name, default)
    except Exception:
        return default


def _budget_price_ceiling() -> float:
    """Highest share price the wheel's per-position cap can actually trade.

    Derived from the capital budget, then intersected with the schema's
    `wheel_max_stock_price` so the optimizer can tighten it but never loosen it
    past what the budget affords. Surfacing a $400 name to an engine that can
    only secure a $125 strike wastes a chain fetch every cycle and reports as a
    rejection rather than as the screener's own mistake.

    `wheel_max_capital` is intentionally absent from params_schema.json (it is a
    risk boundary, not a tunable), so `_schema_param` reaches it via the
    settings fallback.
    """
    from strategy.wheel_capital import per_position_cap, max_affordable_spot

    budget = _schema_param("wheel_max_capital", 50_000.0)
    pct = _schema_param("wheel_max_position_pct", 0.25)
    derived = max_affordable_spot(per_position_cap(budget, pct))
    configured = _schema_param("wheel_max_stock_price", 500)
    return min(configured, derived) if derived > 0 else configured


# ──────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────

# S&P 500 constituent cache (refreshed weekly)
_SP500_CACHE = Path(__file__).parent.parent / ".cache" / "sp500_constituents.json"

# Minimum delay between yfinance API calls (seconds)
_YF_CALL_DELAY = 2.0
_YF_JITTER = 0.5  # random jitter per call

# How many candidates to verify options data for (after price filter)
_MAX_OPTIONS_VERIFY = 100

# Minimum average daily options volume to consider a ticker
_MIN_OPTION_VOLUME = 10_000

# OptionCharts.io — free, live options volume data (no API key needed)
# Use the HTMX async endpoint which returns a proper HTML table
# (the main page loads this via Turbo/HTMX after initial render).
_OPTIONCHARTS_URL = "https://optioncharts.io/async/trending_most_active_stock_options"
_OPTIONCHARTS_HEADERS = {
    "User-Agent": "IBKR_Bot/1.0 (screening; contact@example.com)",
    "Accept": "text/html",
}
_OPTIONCHARTS_TIMEOUT = 15


# ──────────────────────────────────────────────────────────────────────
# Data classes
# ──────────────────────────────────────────────────────────────────────

@dataclass
class TickerScore:
    """Scored ticker with all screening metrics."""
    ticker: str
    score: float
    sector: str = ""
    price: float = 0.0
    avg_volume_5d: int = 0
    dollar_volume: float = 0.0
    option_volume: int = 0
    option_oi: int = 0
    spread_pct: float = 0.0  # ATM bid/ask spread as % of mid
    iv_percentile: float = 0.0
    has_weeklies: bool = False
    avg_daily_pct: float = 0.0  # OptionCharts: today's vol as % of avg (only from OC)
    # Subscores
    price_score: float = 0.0
    opt_vol_score: float = 0.0
    spread_score: float = 0.0
    oi_score: float = 0.0
    dol_vol_score: float = 0.0
    iv_score: float = 0.0
    reason_excluded: str = ""

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "score": round(self.score, 4),
            "sector": self.sector,
            "price": round(self.price, 2),
            "avg_volume_5d": self.avg_volume_5d,
            "dollar_volume": round(self.dollar_volume, 0),
            "option_volume": self.option_volume,
            # False = absent from the OptionCharts leaderboard, so option volume
            # was never sampled. Not a liquidity verdict — the contract-level
            # spread gate in scanner.py is what actually decides tradeability.
            "options_measured": self.option_volume > 0,
            "option_oi": self.option_oi,
            "spread_pct": round(self.spread_pct, 4),
            "iv_percentile": round(self.iv_percentile, 4),
            "has_weeklies": self.has_weeklies,
            "avg_daily_pct": round(self.avg_daily_pct, 1),
            "subscores": {
                "price": round(self.price_score, 4),
                "opt_vol": round(self.opt_vol_score, 4),
                "spread": round(self.spread_score, 4),
                "oi": round(self.oi_score, 4),
                "dol_vol": round(self.dol_vol_score, 4),
                "iv": round(self.iv_score, 4),
            },
        }


@dataclass
class ScreeningResult:
    """Complete screening output for one day."""
    timestamp: str
    universe: str
    params: dict
    candidates_screened: int
    candidates_passed: int
    selected: list[TickerScore]
    excluded_sample: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "universe": self.universe,
            "params": self.params,
            "candidates_screened": self.candidates_screened,
            "candidates_passed": self.candidates_passed,
            "selected": [s.to_dict() for s in self.selected],
            "excluded_sample": self.excluded_sample,
        }


# ──────────────────────────────────────────────────────────────────────
# Rate-limited yfinance helpers
# ──────────────────────────────────────────────────────────────────────

class YFRateLimiter:
    """Enforce minimum delay between yfinance API calls."""

    def __init__(self, min_delay: float = _YF_CALL_DELAY, jitter: float = _YF_JITTER):
        self._min_delay = min_delay
        self._jitter = jitter
        self._last_call: float = 0.0

    async def wait(self) -> None:
        """Wait until the cooldown period has passed."""
        now = time.monotonic()
        since_last = now - self._last_call
        if since_last < self._min_delay:
            delay = self._min_delay - since_last + random.uniform(0, self._jitter)
            await asyncio.sleep(delay)
        self._last_call = time.monotonic()


# ──────────────────────────────────────────────────────────────────────
# S&P 500 universe
# ──────────────────────────────────────────────────────────────────────

async def _fetch_sp500_tickers() -> list[dict]:
    """
    Fetch current S&P 500 constituents from Wikipedia.

    Returns list of dicts with keys: ticker, name, sector, industry.
    Result is cached to disk for 7 days.
    """
    _SP500_CACHE.parent.mkdir(parents=True, exist_ok=True)

    # Check cache
    if _SP500_CACHE.exists():
        cache_age = time.time() - _SP500_CACHE.stat().st_mtime
        if cache_age < 7 * 86400:  # 7 days
            logger.info("Using cached S&P 500 constituents (%d days old).", int(cache_age / 86400))
            return json.loads(_SP500_CACHE.read_text())

    logger.info("Fetching S&P 500 constituents from Wikipedia ...")
    try:
        import requests
        import pandas as pd
        import io

        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        headers = {"User-Agent": "IBKR_Bot/1.0 (screening; contact@example.com)"}
        resp = requests.get(url, headers=headers, timeout=30)
        resp.raise_for_status()

        tables = pd.read_html(io.StringIO(resp.text))
        df = tables[0]
        constituents = []
        for _, row in df.iterrows():
            ticker = str(row["Symbol"]).strip().upper().replace(".", "-")
            constituents.append({
                "ticker": ticker,
                "name": str(row.get("Security", "")),
                "sector": str(row.get("GICS Sector", "")),
                "industry": str(row.get("GICS Sub-Industry", "")),
            })

        _SP500_CACHE.write_text(json.dumps(constituents, indent=2))
        logger.info("Cached %d S&P 500 constituents.", len(constituents))
        return constituents

    except Exception as exc:
        logger.error("Failed to fetch S&P 500 from Wikipedia: %s", exc)
        if _SP500_CACHE.exists():
            logger.warning("Falling back to cached S&P 500 list.")
            return json.loads(_SP500_CACHE.read_text())
        raise


# ──────────────────────────────────────────────────────────────────────
# OptionCharts.io scraper — free, live options volume
# ──────────────────────────────────────────────────────────────────────

@dataclass
class OptionChartsRow:
    """Parsed row from OptionCharts.io most-active-stock-options table."""
    symbol: str
    name: str
    opt_volume: int
    call_volume: int
    put_volume: int
    put_call_ratio: float
    avg_daily_pct: float


def _parse_optioncharts_page(html: str) -> list[OptionChartsRow]:
    """
    Parse the OptionCharts.io 'Most Active Stock Options' HTML table.

    The page uses Turbo/Hotwire frames which duplicate the table rows 4×
    in the HTML. We deduplicate by symbol (first occurrence wins).
    """
    soup = BeautifulSoup(html, "html.parser")
    rows_out: list[OptionChartsRow] = []
    seen: set[str] = set()

    # Find the data table (there are multiple due to Turbo frames)
    for table in soup.find_all("table"):
        # Handle both: <table><tbody><tr> and <table><tr> (no tbody)
        rows = table.find_all("tr")
        for tr in rows:
            cells = tr.find_all("td")
            if len(cells) < 7:
                continue
            try:
                symbol = cells[0].get_text(strip=True).upper()
                if not symbol or symbol in seen:
                    continue
                seen.add(symbol)

                name = cells[1].get_text(strip=True)
                opt_vol = int(cells[2].get_text(strip=True).replace(",", ""))
                call_vol = int(cells[3].get_text(strip=True).replace(",", ""))
                put_vol = int(cells[4].get_text(strip=True).replace(",", ""))
                pc_ratio = float(cells[5].get_text(strip=True))
                avg_daily = float(cells[6].get_text(strip=True).rstrip("%"))

                rows_out.append(OptionChartsRow(
                    symbol=symbol,
                    name=name,
                    opt_volume=opt_vol,
                    call_volume=call_vol,
                    put_volume=put_vol,
                    put_call_ratio=pc_ratio,
                    avg_daily_pct=avg_daily,
                ))
            except (ValueError, IndexError):
                continue

    logger.info("OptionCharts: parsed %d unique tickers from HTML.", len(rows_out))
    return rows_out


def fetch_optioncharts_volume() -> dict[str, OptionChartsRow]:
    """
    Fetch live options volume data from OptionCharts.io.

    Returns dict: ticker -> OptionChartsRow, or empty dict on failure.
    One HTTP request — no API key, no rate limits.
    """
    logger.info("Fetching option volume from OptionCharts.io ...")
    try:
        resp = requests.get(
            _OPTIONCHARTS_URL,
            headers=_OPTIONCHARTS_HEADERS,
            timeout=_OPTIONCHARTS_TIMEOUT,
        )
        resp.raise_for_status()
        rows = _parse_optioncharts_page(resp.text)
        result = {r.symbol: r for r in rows}
        logger.info("OptionCharts: %d tickers with live volume data.", len(result))
        return result
    except Exception as exc:
        logger.error("OptionCharts fetch failed: %s", exc)
        return {}


# ──────────────────────────────────────────────────────────────────────
# Screening steps
# ──────────────────────────────────────────────────────────────────────

async def _bulk_ohlcv(tickers: list[str]) -> dict[str, dict]:
    """
    Fetch 5-day OHLCV for all tickers in one bulk call.

    Returns dict: ticker -> {price, avg_volume_5d, dollar_volume}
    """
    if not tickers:
        return {}

    logger.info("Bulk downloading OHLCV for %d tickers ...", len(tickers))

    # yfinance can handle ~100-200 tickers per call. Split if needed.
    import pandas as pd
    chunk_size = 200
    results = {}

    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i : i + chunk_size]
        try:
            data = await asyncio.to_thread(
                lambda c=chunk: yf.download(
                    " ".join(c), period="5d", progress=False, auto_adjust=True
                )
            )
            if data is None or data.empty:
                logger.warning("Bulk download returned empty for chunk %d.", i // chunk_size)
                continue

            # Handle MultiIndex columns from multi-ticker download
            # Columns: (Close, AAPL), (Close, MSFT), (Volume, AAPL), ...
            if isinstance(data.columns, pd.MultiIndex):
                price_cols = ("Close",) if "Close" in data.columns.levels[0] else None
                vol_cols = ("Volume",) if "Volume" in data.columns.levels[0] else None
                for ticker in chunk:
                    try:
                        if ticker not in data.columns.levels[1]:
                            continue
                        close = data[("Close", ticker)].dropna()
                        vol = data[("Volume", ticker)].dropna()
                        if len(close) < 2:
                            continue
                        price = float(close.iloc[-1])
                        avg_vol = int(vol.tail(5).mean()) if len(vol) >= 1 else 0
                        dollar_vol = price * avg_vol
                        results[ticker] = {
                            "price": price,
                            "avg_volume_5d": avg_vol,
                            "dollar_volume": dollar_vol,
                        }
                    except Exception:
                        continue
            else:
                # Single ticker download
                ticker = chunk[0]
                close = data["Close"].dropna()
                vol = data["Volume"].dropna()
                if len(close) >= 2:
                    price = float(close.iloc[-1])
                    avg_vol = int(vol.tail(5).mean()) if len(vol) >= 1 else 0
                    results[ticker] = {
                        "price": price,
                        "avg_volume_5d": avg_vol,
                        "dollar_volume": price * avg_vol,
                    }

        except Exception as exc:
            logger.warning("Bulk download failed for chunk %d: %s", i // chunk_size, exc)
            continue

    logger.info("Got OHLCV data for %d/%d tickers.", len(results), len(tickers))
    return results


async def _check_weekly_options(
    tickers: list[str], rate_limiter: YFRateLimiter
) -> set[str]:
    """
    Check which tickers have weekly options (expiration within 7 days).

    Returns set of ticker symbols that have weeklies.
    """
    weekly_tickers: set[str] = set()
    total = len(tickers)

    for idx, ticker in enumerate(tickers):
        await rate_limiter.wait()
        try:
            yt = await asyncio.to_thread(lambda t=ticker: yf.Ticker(t))
            expirations = await asyncio.to_thread(lambda: yt.options)
            if not expirations:
                continue

            # Parse expiration dates, check if any are within 7 days
            today = date.today()
            cutoff = today + timedelta(days=7)
            for exp_str in expirations:
                try:
                    exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()
                    if today < exp_date <= cutoff:
                        weekly_tickers.add(ticker)
                        break
                except ValueError:
                    continue

        except Exception as exc:
            logger.debug("Weekly check failed for %s: %s", ticker, exc)
            continue

        if (idx + 1) % 50 == 0:
            logger.info("  Weeklies check: %d/%d (%d yes) ...", idx + 1, total, len(weekly_tickers))

    logger.info("Weekly options: %d/%d tickers.", len(weekly_tickers), total)
    return weekly_tickers


async def _fetch_options_metrics(
    tickers: list[str], rate_limiter: YFRateLimiter
) -> dict[str, dict]:
    """
    Fetch options volume, OI, and spread for a set of tickers.

    Returns dict: ticker -> {option_volume, option_oi, spread_pct, iv_percentile}
    """
    metrics: dict[str, dict] = {}
    total = len(tickers)

    for idx, ticker in enumerate(tickers):
        await rate_limiter.wait()
        try:
            yt = await asyncio.to_thread(lambda t=ticker: yf.Ticker(t))
            expirations = await asyncio.to_thread(lambda: yt.options)

            if not expirations:
                continue

            # Use the nearest expiration (most liquid)
            nearest = expirations[0]
            chain = await asyncio.to_thread(lambda e=nearest: yt.option_chain(e))

            calls = chain.calls
            puts = chain.puts

            # ATM strike = closest to current price
            info = await asyncio.to_thread(lambda: yt.fast_info)
            try:
                price = float(info.last_price or info.regular_market_price or 0)
            except Exception:
                price = 0.0

            # Total volume and OI across all strikes
            total_vol = int(calls["volume"].sum() + puts["volume"].sum()) if not calls.empty else 0
            total_oi = int(calls["openInterest"].sum() + puts["openInterest"].sum()) if not calls.empty else 0

            # ATM bid-ask spread
            spread_pct = _estimate_atm_spread(calls, puts, price)

            # IV proxy: use average implied volatility from ATM options
            iv_pct = _estimate_iv(calls, puts, price)

            metrics[ticker] = {
                "option_volume": total_vol,
                "option_oi": total_oi,
                "spread_pct": spread_pct,
                "iv_percentile": iv_pct,
            }

        except Exception as exc:
            logger.debug("Options fetch failed for %s: %s", ticker, exc)
            continue

        if (idx + 1) % 20 == 0:
            logger.info("  Options metrics: %d/%d ...", idx + 1, total)

    logger.info("Options metrics fetched for %d/%d tickers.", len(metrics), total)
    return metrics


def _estimate_atm_spread(calls, puts, price: float) -> float:
    """Estimate ATM bid-ask spread as percentage of mid price.

    When market is closed, bid/ask are zero. Falls back to last-price
    based estimate or returns -1 to signal 'no data available'.
    """
    if price <= 0:
        return -1.0

    try:
        import pandas as pd
        df = pd.concat([calls, puts])
        if df.empty:
            return -1.0

        # Only consider options with valid bid/ask (non-zero, non-NaN)
        valid = df[(df["bid"].notna()) & (df["ask"].notna()) & (df["bid"] > 0) & (df["ask"] > 0)]
        if valid.empty:
            # Market closed — bid/ask are all zero. Use lastPrice as fallback estimate.
            # Spread can't be calculated; signal via -1 that this metric is unavailable.
            return -1.0

        # Find ATM strikes by distance to current price
        valid = valid.copy()
        valid["dist"] = (valid["strike"] - price).abs()
        atm = valid.nsmallest(min(4, len(valid)), "dist")

        spreads = []
        for _, row in atm.iterrows():
            bid = float(row["bid"])
            ask = float(row["ask"])
            mid = (bid + ask) / 2
            if mid > 0.001:
                spreads.append((ask - bid) / mid)

        if spreads:
            return float(sum(spreads) / len(spreads))
    except Exception:
        pass

    return -1.0


def _estimate_iv(calls, puts, price: float) -> float:
    """Estimate IV from ATM options as a rough percentile proxy."""
    try:
        import pandas as pd
        df = pd.concat([calls, puts])
        if df.empty or "impliedVolatility" not in df.columns:
            return 0.0

        df["dist"] = (df["strike"] - price).abs()
        atm = df.nsmallest(4, "dist")

        ivs = atm["impliedVolatility"].dropna()
        if not ivs.empty:
            return float(ivs.mean())
    except Exception:
        pass

    return 0.0


def _normalize(values: list[float], invert: bool = False) -> list[float]:
    """
    Min-max normalize a list of values to [0, 1].

    If invert=True, lower values get higher scores (for spread, where
    tighter is better).
    """
    if not values:
        return []
    mn = min(values)
    mx = max(values)
    if mx == mn:
        return [0.5] * len(values)
    normalized = [(v - mn) / (mx - mn) for v in values]
    if invert:
        normalized = [1.0 - n for n in normalized]
    return normalized


# ──────────────────────────────────────────────────────────────────────
# Main screening function
# ──────────────────────────────────────────────────────────────────────

async def screen_tickers(
    top_n: int = 10,
    max_per_sector: int = 2,
    min_score: float = 0.30,
    universe: str = "sp500",
    fallback_tickers: Optional[list[str]] = None,
    stats: Optional[dict] = None,
) -> list[TickerScore]:
    """
    Run the full screening pipeline and return ranked tickers.

    Args:
        top_n: Number of tickers to select.
        max_per_sector: Maximum tickers per GICS sector.
        min_score: Minimum composite score to be selected.
        universe: Currently only 'sp500' is supported.
        fallback_tickers: Tickers to add if screening produces too few.
        stats: Optional dict, populated in place with funnel counts, the
            exclusion list and any relaxations applied. Passed in rather than
            returned so the return type stays a plain list for every existing
            caller. `run_and_log` uses it to write a daily file that explains
            itself — it previously reported `candidates_screened: 0` (hardcoded)
            and an always-empty `excluded_sample`, so a run that rejected 480
            names was indistinguishable from one that never looked.

    Returns:
        Ranked list of TickerScore, length <= top_n.
    """
    if fallback_tickers is None:
        fallback_tickers = ["AAPL", "MSFT", "NVDA", "AMZN", "TSLA"]
    if stats is None:
        stats = {}

    rate_limiter = YFRateLimiter()
    excluded: list[dict] = []
    stats["excluded"] = excluded  # same list object — accumulates as we go

    # ── Step 1: Get universe ──
    constituents = await _fetch_sp500_tickers()
    ticker_map: dict[str, dict] = {c["ticker"]: c for c in constituents}
    all_tickers = list(ticker_map.keys())
    stats["universe_size"] = len(all_tickers)
    logger.info("Universe: %d tickers from %s.", len(all_tickers), universe)

    # ── Step 2: Bulk OHLCV (include fallback tickers for when screening falls short) ──
    all_for_ohlcv = list(all_tickers)
    for fb in fallback_tickers:
        if fb not in all_for_ohlcv:
            all_for_ohlcv.append(fb)
    ohlcv = await _bulk_ohlcv(all_for_ohlcv)

    # ── Step 3: Price + Volume filters ──
    price_min = _schema_param("wheel_min_stock_price", 10)
    price_max = _budget_price_ceiling()
    vol_min = _schema_param("wheel_min_avg_volume", 1_000_000)
    candidates = []
    for ticker in all_tickers:
        if ticker not in ohlcv:
            excluded.append({"ticker": ticker, "reason": "no_ohlcv_data"})
            continue

        data = ohlcv[ticker]
        price = data["price"]

        if price < price_min:
            excluded.append({"ticker": ticker, "reason": f"price_too_low_${price:.0f}_min=${price_min:.0f}"})
            continue

        if price > price_max:
            excluded.append({"ticker": ticker, "reason": f"price_too_high_${price:.0f}_max=${price_max:.0f}"})
            continue

        # Stock volume filter (30-day average daily volume)
        if data.get("avg_volume_5d", 0) < vol_min:
            excluded.append({
                "ticker": ticker,
                "reason": f"volume_too_low_{data['avg_volume_5d']:,}_min={vol_min:,}",
            })
            continue

        # Dollar volume filter: at least $50M/day (basic liquidity)
        if data["dollar_volume"] < 50_000_000:
            excluded.append({
                "ticker": ticker,
                "reason": f"dollar_volume_too_low_${data['dollar_volume']:,.0f}",
            })
            continue

        data["ticker"] = ticker
        candidates.append(data)

    stats["after_price_volume"] = len(candidates)
    logger.info(
        "After price/volume filters: %d/%d candidates (price $%.0f-$%.0f).",
        len(candidates), len(all_tickers), price_min, price_max,
    )

    if not candidates:
        logger.error("No candidates passed basic filters. Using fallback.")
        return _build_fallback(fallback_tickers, ohlcv, ticker_map)

    # ── Step 4: Fetch live options volume from OptionCharts.io ──
    oc_data = fetch_optioncharts_volume()
    opt_metrics: dict[str, dict] = {}  # only used in yfinance fallback

    if not oc_data:
        logger.warning("OptionCharts data unavailable — falling back to yfinance per-ticker calls.")
        # Fallback: use the old yfinance-based checks
        verify_tickers = [c["ticker"] for c in candidates[:_MAX_OPTIONS_VERIFY]]
        weekly_set = await _check_weekly_options(verify_tickers, rate_limiter)
        candidates = [c for c in candidates if c["ticker"] in weekly_set]
        opt_metrics = await _fetch_options_metrics(
            [c["ticker"] for c in candidates[:80]], rate_limiter
        )
    else:
        # OptionCharts success — fast path.
        #
        # Membership is a RANKING BONUS, not a gate. The endpoint serves a
        # 20-row "most active today" leaderboard, so excluding everything else
        # meant requiring a name to be top-20 in the entire US options market.
        # That is wildly overtight for selling a single contract — the lowest
        # name on the list trades ~310,000 contracts a day, 31x the nominal
        # _MIN_OPTION_VOLUME threshold, which therefore never fired. The real
        # filter was the rank.
        #
        # It was also anti-correlated with a capital-constrained book: a
        # most-active leaderboard is mega-cap heavy, and the intersection of
        # (S&P 500) x (top 20) x (affordable) was five names for four slots.
        #
        # Absence from the list means UNMEASURED, not illiquid. Those names are
        # kept, scored below every measured one, and gated for real at the
        # contract level in scanner.py — where a 1-lot's actual bid/ask spread
        # can be seen, which is what execution cost really depends on.
        measured = sum(1 for c in candidates if c["ticker"] in oc_data)
        logger.info(
            "OptionCharts: %d/%d candidates have live option volume "
            "(the rest are kept but rank below them).",
            measured, len(candidates),
        )

    # ── Step 5: Build TickerScore objects ──
    qualified: list[TickerScore] = []
    for c in candidates:
        ticker = c["ticker"]
        info = ticker_map.get(ticker, {})

        if oc_data:
            # OptionCharts fast path. A ticker absent from the leaderboard is
            # unmeasured, not disqualified: volume 0 marks it as such and
            # `_compute_scores` ranks it below every measured name.
            row = oc_data.get(ticker)
            opt_vol = row.opt_volume if row else 0
            opt_oi = 0       # not available from optioncharts
            spread_pct = -1.0  # not available
            iv_pct = 0.0       # not available
            has_weeklies = True  # assume: if optioncharts tracks it, it has weeklies
            avg_daily = row.avg_daily_pct if row else 0.0
        else:
            # yfinance fallback path
            om = opt_metrics.get(ticker, {})
            opt_vol = om.get("option_volume", 0)
            opt_oi = om.get("option_oi", 0)
            spread_pct = om.get("spread_pct", -1.0)
            iv_pct = om.get("iv_percentile", 0.0)
            has_weeklies = True  # already filtered by weekly check
            avg_daily = 0.0

        score = TickerScore(
            ticker=ticker,
            score=0.0,
            sector=info.get("sector", ""),
            price=c["price"],
            avg_volume_5d=c["avg_volume_5d"],
            dollar_volume=c["dollar_volume"],
            option_volume=opt_vol,
            option_oi=opt_oi,
            spread_pct=spread_pct,
            iv_percentile=iv_pct,
            has_weeklies=has_weeklies,
            avg_daily_pct=avg_daily,
        )
        qualified.append(score)

    source = "optioncharts" if oc_data else "yfinance"
    stats["after_options"] = len(qualified)
    stats["source"] = source
    logger.info("Qualified tickers: %d (data source: %s).", len(qualified), source)

    # ── Step 6: Score normalization ──
    if qualified:
        _compute_scores(qualified, source=source, max_spot=price_max)
    stats["qualified"] = len(qualified)

    # ── Step 6b: IV Rank + Spread hard filters (self-improving) ──
    #
    # yfinance path only. On the OptionCharts path iv_percentile and spread_pct
    # are hardcoded placeholders (0 and -1), and the per-ticker `> 0` guards
    # below meant these filters silently never fired there — the configured
    # limits looked active in the daily JSON while doing nothing. Skipping the
    # block explicitly, and saying so, beats a filter that lies.
    iv_rank_min = _schema_param("wheel_iv_rank_min", 25)
    spread_max = _schema_param("wheel_max_bid_ask_spread_pct", 0.10)
    if oc_data:
        logger.info(
            "IV rank / spread filters skipped — the OptionCharts path carries "
            "no IV or spread data."
        )
    elif iv_rank_min > 0 or spread_max > 0:
        filtered = []
        for s in qualified:
            if s.iv_percentile > 0 and s.iv_percentile < iv_rank_min:
                excluded.append({
                    "ticker": s.ticker,
                    "reason": f"iv_rank_too_low_{s.iv_percentile:.0f}_min={iv_rank_min}",
                })
                continue
            if s.spread_pct > 0 and s.spread_pct > spread_max:
                excluded.append({
                    "ticker": s.ticker,
                    "reason": f"spread_too_wide_{s.spread_pct:.1%}_max={spread_max:.1%}",
                })
                continue
            filtered.append(s)
        logger.info(
            "After IV rank (≥%d) + spread (≤%.0f%%) filters: %d/%d candidates.",
            iv_rank_min, spread_max * 100, len(filtered), len(qualified),
        )
        qualified = filtered

    # ── Step 7: Rank, apply sector cap, select top N ──
    #
    # Bounded relaxation ladder. The previous "fill remaining slots" pass
    # appended every leftover candidate by raw score with an explicit comment
    # that it skipped the sector cap — which also skipped `min_score`. The
    # result was that both configured limits were inert: a run with
    # min_score=0.3 and max_per_sector=2 selected five Information Technology
    # names, four of them below 0.3, and the JSON still reported the limits as
    # if they had been applied.
    #
    # Now each loosening is a deliberate rung, floored, and recorded in the
    # output so a thin day is visible rather than silently papered over.
    # The ladder fills toward `top_n`, not merely up to `min_pool`. The engine
    # applies its own exclusions AFTER the screener — earnings blackout, open
    # positions, assigned shares, T+1 cooldown — so a watchlist that exactly
    # matches the number of slots leaves no slack.
    #
    # `min_pool` remains the STARVATION threshold: it decides when to warn, not
    # when to stop filling. Rungs below it are a real problem; rungs above it
    # are just bench depth.
    min_pool = max(1, top_n // 2)
    selected, strict, relaxations = _select_with_ladder(
        qualified, top_n, max_per_sector, min_score
    )

    # Which names cleared full strictness, recorded verbatim rather than as a
    # count: relaxing the sector cap can admit a HIGHER-scoring name that the cap
    # had cut, so it sorts above some strict picks and "the first N are strict"
    # would be false.
    stats["strict_selection"] = [s.ticker for s in strict]

    if relaxations:
        logger.info(
            "Bench filled to %d via %s (%d cleared full strictness).",
            len(selected), ", ".join(relaxations), len(strict),
        )

    if len(strict) < min_pool:
        logger.warning(
            "Only %d candidates cleared full strictness (wanted >=%d) — the bench "
            "below them is unproven, not merely lower-ranked.",
            len(strict), min_pool,
        )

    # ── Step 8: Last-resort hardcoded fallback (only if qualified is completely empty) ──
    if not selected and fallback_tickers:
        logger.warning("No qualified candidates — using hardcoded fallback.")
        # The fallback bypasses every filter above, including the price ceiling.
        # Re-apply the ceiling, or an unaffordable name reaches the engine.
        ceiling = _budget_price_ceiling()
        built = _build_fallback(fallback_tickers, ohlcv, ticker_map)
        affordable = [s for s in built if not s.price or s.price <= ceiling]
        if len(affordable) < len(built):
            dropped = [s.ticker for s in built if s not in affordable]
            logger.warning("Fallback dropped %s — above the $%.0f affordability ceiling.",
                           ", ".join(dropped), ceiling)
            relaxations.append("hardcoded_fallback")
        selected = affordable[:top_n]

    if len(selected) < min_pool:
        logger.warning(
            "Screener produced only %d tickers (wanted >=%d). The wheel has fewer "
            "candidates than slots — widen the universe rather than loosening the cap.",
            len(selected), min_pool,
        )

    logger.info("Final selection: %d tickers: %s", len(selected), [s.ticker for s in selected])
    stats["relaxations"] = relaxations
    return selected


# ──────────────────────────────────────────────────────────────────────
# Scoring
# ──────────────────────────────────────────────────────────────────────

# Weights for the composite score, per data source.
#
# The OptionCharts fast path hardcodes option_oi=0, spread_pct=-1 and
# iv_percentile=0 — they are placeholders, not measurements. Weighting them
# anyway gave every ticker the same neutral 0.5 on 35% of the score, which is
# not neutral at all: it compressed the spread between good and bad candidates
# and made `min_score` mean something different on each path. Splitting the
# weights says out loud which metrics actually exist.
#
# Backfilling the missing metrics was considered and rejected: it needs
# `_fetch_options_metrics` behind a 2s-per-ticker limiter (~3 minutes for 80
# names), and `_estimate_atm_spread` returns -1 whenever bid/ask are zero, which
# is exactly the state at the hour this screener runs. Three minutes to obtain
# the same placeholder.
_SCORE_WEIGHTS_YFINANCE = {
    "opt_vol": 0.50,   # options volume — most important
    "spread": 0.15,    # bid-ask spread
    "oi": 0.15,        # open interest
    "dol_vol": 0.15,   # dollar volume
    "iv": 0.05,        # implied volatility
}

# `price_fit` replaces the dead weights rather than redistributing them onto
# volume. It does real work for a capital-constrained book: among equally liquid
# names, prefer the ones cheap enough that several fit alongside each other.
_SCORE_WEIGHTS_OPTIONCHARTS = {
    "opt_vol": 0.60,
    "dol_vol": 0.25,
    "price_fit": 0.15,
}

# Back-compat alias: the yfinance path is the full-information one.
_SCORE_WEIGHTS = _SCORE_WEIGHTS_YFINANCE


def _compute_scores(qualified: list[TickerScore], source: str = "yfinance",
                    max_spot: float | None = None) -> None:
    """Compute normalized subscores and composite score in-place.

    `source` selects the weight set — "optioncharts" drops the metrics that path
    does not measure. `max_spot` is the affordable-price ceiling used for the
    price_fit subscore; without it price_fit is neutral.
    """
    if not qualified:
        return

    # Extract raw values
    opt_vols = [float(q.option_volume) for q in qualified]
    spreads_raw = [q.spread_pct for q in qualified]
    ois = [float(q.option_oi) for q in qualified]
    dol_vols = [q.dollar_volume for q in qualified]
    ivs = [q.iv_percentile for q in qualified]

    # For spread: -1 means no data (market closed). Normalize only valid values.
    valid_spreads = [s for s in spreads_raw if s >= 0]
    if valid_spreads:
        n_spread = _normalize(valid_spreads, invert=True)
    else:
        n_spread = [0.5]  # all invalid → all neutral

    # Option volume is measured only for names on the OptionCharts leaderboard;
    # everything else reads 0 because it was never sampled. Normalising the two
    # populations together would rank a measured-but-modest name at ~0.18 while
    # an unmeasured one sits at 0.0 — a distinction too small to express "we
    # have proof this one is liquid".
    #
    # So: measured names occupy the top half of the subscore [0.5, 1.0], ranked
    # among themselves; unmeasured names get 0.0. Membership is a clear bonus
    # and non-membership is not an exclusion.
    measured_idx = [i for i, v in enumerate(opt_vols) if v > 0]
    n_opt_vol = [0.0] * len(qualified)
    if measured_idx:
        ranked = _normalize([opt_vols[i] for i in measured_idx])
        for slot, i in enumerate(measured_idx):
            n_opt_vol[i] = 0.5 + 0.5 * ranked[slot]

    n_oi = _normalize(ois)
    n_dol_vol = _normalize(dol_vols)
    n_iv = _normalize(ivs)

    weights = (_SCORE_WEIGHTS_OPTIONCHARTS if source == "optioncharts"
               else _SCORE_WEIGHTS_YFINANCE)

    # Assign subscores and composite
    for i, q in enumerate(qualified):
        q.opt_vol_score = n_opt_vol[i]
        q.oi_score = n_oi[i]
        q.dol_vol_score = n_dol_vol[i]
        q.iv_score = n_iv[i]

        # price_fit: 1.0 for a free stock, 0.0 at the affordability ceiling.
        # Previously `price_score` was declared, serialised into every daily
        # JSON, and never once assigned — it read 0.0 for every ticker forever.
        if max_spot and max_spot > 0:
            q.price_score = max(0.0, min(1.0, 1.0 - (q.price / max_spot)))
        else:
            q.price_score = 0.5

        # Spread: use 0.5 (neutral) when no data (-1), otherwise map from normalized
        if spreads_raw[i] < 0:
            q.spread_score = 0.5
        else:
            # Find index in valid_spreads
            valid_idx = sum(1 for s in spreads_raw[:i] if s >= 0)
            q.spread_score = n_spread[valid_idx] if valid_idx < len(n_spread) else 0.5

        subscores = {
            "opt_vol": q.opt_vol_score,
            "spread": q.spread_score,
            "oi": q.oi_score,
            "dol_vol": q.dol_vol_score,
            "iv": q.iv_score,
            "price_fit": q.price_score,
        }
        q.score = sum(w * subscores[k] for k, w in weights.items())


# ──────────────────────────────────────────────────────────────────────
# Selection
# ──────────────────────────────────────────────────────────────────────

def _select_with_ladder(
    qualified: list[TickerScore],
    top_n: int,
    max_per_sector: int,
    min_score: float,
) -> tuple[list[TickerScore], list[TickerScore], list[str]]:
    """Select up to `top_n`, loosening in bounded, recorded steps.

    Returns (selected, strict, relaxations) — `strict` being the subset that
    cleared full strictness, so the caller can tell proven picks from bench.

    Replaces a "fill remaining slots" pass that appended every leftover
    candidate by raw score, explicitly skipping the sector cap and, by
    consequence, `min_score` too. Both configured limits were inert: a run with
    min_score=0.3 and max_per_sector=2 returned five Information Technology
    names, four scoring below 0.3, while the daily JSON reported the limits as
    though they had been applied.

    Fills toward `top_n` rather than stopping at a minimum, because the engine
    applies its own exclusions afterwards — earnings blackout, open positions,
    assigned shares, T+1 cooldown — so a watchlist the same size as the slot
    count leaves no slack.

    Never relaxes below `min_score / 2`, and never touches the price ceiling:
    an unaffordable name is not a bench candidate, it is untradeable.
    """
    strict = _select_top(qualified, top_n, max_per_sector, min_score)
    selected = strict
    relaxations: list[str] = []

    if len(selected) < top_n:
        relaxed = _select_top(qualified, top_n, max_per_sector + 1, min_score)
        if len(relaxed) > len(selected):
            relaxations.append(f"sector_cap={max_per_sector + 1}")
            selected = relaxed

    if len(selected) < top_n:
        floor = min_score / 2
        relaxed = _select_top(qualified, top_n, max_per_sector + 1, floor)
        if len(relaxed) > len(selected):
            relaxations.append(f"min_score={floor:.3f}")
            selected = relaxed

    return selected, strict, relaxations


def _select_top(
    qualified: list[TickerScore],
    top_n: int,
    max_per_sector: int,
    min_score: float,
) -> list[TickerScore]:
    """Select top N tickers with sector diversity and score threshold."""
    # Sort by score descending
    sorted_candidates = sorted(qualified, key=lambda x: x.score, reverse=True)

    selected: list[TickerScore] = []
    sector_counts: dict[str, int] = {}

    for candidate in sorted_candidates:
        if len(selected) >= top_n:
            break

        if candidate.score < min_score:
            continue

        sector = candidate.sector or "Unknown"

        # Sector cap
        if sector_counts.get(sector, 0) >= max_per_sector:
            continue

        selected.append(candidate)
        sector_counts[sector] = sector_counts.get(sector, 0) + 1

    return selected


def _build_fallback(
    fallback_tickers: list[str],
    ohlcv: dict[str, dict],
    ticker_map: dict[str, dict],
) -> list[TickerScore]:
    """Build TickerScore objects from fallback list using available OHLCV data."""
    results = []
    for ticker in fallback_tickers:
        data = ohlcv.get(ticker, {})
        info = ticker_map.get(ticker, {})
        results.append(TickerScore(
            ticker=ticker,
            score=0.0,
            sector=info.get("sector", ""),
            price=data.get("price", 0.0),
            avg_volume_5d=data.get("avg_volume_5d", 0),
            dollar_volume=data.get("dollar_volume", 0.0),
            has_weeklies=True,  # assume fallback tickers are fine
        ))
    return results


# ──────────────────────────────────────────────────────────────────────
# Daily log output
# ──────────────────────────────────────────────────────────────────────

def _log_dir() -> Path:
    p = Path(__file__).parent.parent / "screening_logs"
    p.mkdir(parents=True, exist_ok=True)
    return p


async def run_and_log(
    top_n: int = 10,
    max_per_sector: int = 2,
    min_score: float = 0.30,
    universe: str = "sp500",
) -> ScreeningResult:
    """
    Run screening and write results to logs/ticker_screening_YYYY-MM-DD.json.

    All filter thresholds are read from self_improving/params_schema.json
    (or config.settings as fallback). Hardcoded defaults here are last-resort.
    """
    start = time.monotonic()
    today = date.today()

    # Read filter params from schema (self-improving aware)
    _price_min = _schema_param("wheel_min_stock_price", 10)
    _price_max = _schema_param("wheel_max_stock_price", 500)
    _vol_min = _schema_param("wheel_min_avg_volume", 1_000_000)
    _iv_rank_min = _schema_param("wheel_iv_rank_min", 25)
    _spread_max = _schema_param("wheel_max_bid_ask_spread_pct", 0.10)
    _sector_cap = _schema_param("wheel_max_per_sector", max_per_sector)
    _derived_max = _budget_price_ceiling()

    logger.info("=" * 60)
    logger.info("TICKER SCREENING — %s", today.isoformat())
    logger.info("  Top N: %d, Max/sector: %d, Min score: %.2f",
                top_n, _sector_cap, min_score)
    logger.info("  Price: $%.0f-$%.0f (schema $%.0f, budget-derived $%.0f)",
                _price_min, _derived_max, _price_max, _derived_max)
    logger.info("  Volume: >=%s, IV rank: >=%s, Spread: <=%.0f%%",
                f"{_vol_min:,}", _iv_rank_min, _spread_max * 100)
    logger.info("=" * 60)

    params = {
        "top_n": top_n,
        "max_per_sector": _sector_cap,
        "min_score": min_score,
        "price_min": _price_min,
        # Effective ceiling, and the two inputs it came from, so a reader can
        # tell whether the schema or the capital budget is the binding limit.
        "price_max": _derived_max,
        "price_max_configured": _price_max,
        "price_max_derived": _derived_max,
        "volume_min": _vol_min,
        "iv_rank_min": _iv_rank_min,
        "spread_max": _spread_max,
        "universe": universe,
    }

    stats: dict = {}
    selected = await screen_tickers(
        top_n=top_n,
        max_per_sector=_sector_cap,
        min_score=min_score,
        universe=universe,
        stats=stats,
    )

    elapsed = time.monotonic() - start
    logger.info("Screening completed in %.0f seconds.", elapsed)

    excluded = stats.get("excluded", [])
    # Counts by reason kind, because a 500-name universe produces ~480
    # exclusions and dumping them all would bloat the daily file. The reason
    # strings embed values ("price_too_high_$612_max=$134"), so key on the
    # prefix before the first "$" or digit run.
    excluded_counts: dict[str, int] = {}
    for item in excluded:
        kind = re.split(r"[_\s]?[$\d]", item.get("reason", "unknown"), maxsplit=1)[0]
        excluded_counts[kind] = excluded_counts.get(kind, 0) + 1

    params["relaxations"] = stats.get("relaxations", [])
    # Names that cleared full strictness. Anything in `selected` but not here is
    # bench depth — kept so the engine has somewhere to go when a primary name is
    # in earnings blackout or already holds a position, and ranked last so it is
    # only reached in that case.
    params["strict_selection"] = stats.get("strict_selection", [])
    params["funnel"] = {
        "universe": stats.get("universe_size", 0),
        "after_price_volume": stats.get("after_price_volume", 0),
        "after_options": stats.get("after_options", 0),
        "selected": len(selected),
        "source": stats.get("source", "unknown"),
    }
    params["excluded_counts"] = excluded_counts

    result = ScreeningResult(
        timestamp=datetime.now().isoformat(),
        universe=universe,
        params=params,
        candidates_screened=stats.get("universe_size", 0),
        candidates_passed=len(selected),
        selected=selected,
        excluded_sample=excluded[:50],
    )

    # Write daily log
    log_file = _log_dir() / f"ticker_screening_{today.isoformat()}.json"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.write_text(json.dumps(result.to_dict(), indent=2))
    logger.info("Screening results written to %s", log_file)

    # Print summary
    print(f"\nTop {len(selected)} wheel candidates for {today.isoformat()}:")
    for i, s in enumerate(selected):
        extra = f"  avg_day={int(s.avg_daily_pct)}%" if s.avg_daily_pct > 0 else ""
        print(f"  {i+1:2d}. {s.ticker:5s}  score={s.score:.3f}  "
              f"sector={s.sector or 'N/A':20s}  "
              f"price=${s.price:,.0f}  "
              f"opt_vol={s.option_volume:,}"
              f"{extra}")

    return result


# ──────────────────────────────────────────────────────────────────────
# CLI entry point (for standalone testing and cron)
# ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    print("Running ticker screener (standalone mode) ...")
    print("This will take ~30-60 seconds.\n")

    asyncio.run(run_and_log())

    print("\nDone.")
