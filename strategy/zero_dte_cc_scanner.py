"""
0DTE Covered Call Scanner.

Fetches the same-day expiration (0DTE) options chain from IBKR
and selects the Call contract closest to the target delta for
covered call selling. Strike must be >= cost_basis.
"""

import asyncio
import logging
from datetime import date, datetime

from ib_insync import Stock, Option

from config import settings
from ibkr.client import ibkr
from strategy.market_hours import EASTERN
from strategy.scanner import OptionCandidate
from strategy.utils import ibkr_request, wait_for_greeks

logger = logging.getLogger("zero_dte.cc.scanner")


def _md_error_suffix(ticker: str) -> str:
    """Append IBKR's own explanation for a NaN spot price, when it gave one.

    A missing price is a symptom; the errorEvent code (354 not subscribed,
    10197 competing live session, 200 no security definition) is the cause.
    Returns "" when IBKR was silent, so the message reads unchanged.
    """
    reason = ibkr.last_market_data_error(ticker)
    return f" IBKR said: {reason}" if reason else ""


async def find_zero_dte_call(ticker: str, cost_basis: float) -> OptionCandidate | None:
    """Scan for a 0DTE call, returning None if IBKR stops answering.

    See find_zero_dte_put() — same deadline handling, same reasoning. Both
    scanners need the guard.
    """
    try:
        return await _scan_zero_dte_call(ticker, cost_basis)
    except asyncio.TimeoutError:
        logger.error(
            "[0DTE-CC] Scan for %s abandoned — IBKR did not answer in time. "
            "Skipping this ticker for this cycle.", ticker,
        )
        return None


async def _scan_zero_dte_call(ticker: str, cost_basis: float) -> OptionCandidate | None:
    """
    Find the best 0DTE Covered Call to sell for a given ticker.

    Selection criteria:
    - Expiration is TODAY (0 DTE)
    - Strike >= cost_basis (don't sell below net cost)
    - Delta closest to target (e.g., 0.10)
    - Bid > 0 (tradeable)
    - Mid >= configured minimum premium
    """
    logger.info("[0DTE-CC] Scanning 0DTE call candidates for %s (cost=$%.2f) ...", ticker, cost_basis)

    stock = Stock(ticker, "SMART", "USD")
    await ibkr_request(ibkr.ib.qualifyContractsAsync(stock), f"qualify {ticker} stock")

    chains = await ibkr_request(
        ibkr.ib.reqSecDefOptParamsAsync(stock.symbol, "", stock.secType, stock.conId),
        f"option chain for {ticker}")
    if not chains:
        logger.warning("[0DTE-CC] No option chains found for %s.", ticker)
        return None

    today = datetime.now(EASTERN).date()
    today_str_iso = today.isoformat().replace("-", "")
    today_exp = None
    smart_strikes: set[float] = set()
    other_strikes: set[float] = set()

    smart_chains = [c for c in chains if c.exchange == "SMART"]
    other_chains = [c for c in chains if c.exchange != "SMART"]

    for c in smart_chains:
        for exp in c.expirations:
            exp_clean = exp.replace("-", "")
            if exp_clean == today_str_iso:
                today_exp = exp
                smart_strikes.update(c.strikes)

    for c in other_chains:
        for exp in c.expirations:
            exp_clean = exp.replace("-", "")
            if exp_clean == today_str_iso:
                if today_exp is None:
                    today_exp = exp
                other_strikes.update(c.strikes)

    if today_exp is None:
        logger.info("[0DTE-CC] No 0DTE expiration available for %s today (%s).", ticker, today)
        return None

    today_strikes = smart_strikes if smart_strikes else other_strikes

    # Get current stock price
    [ticker_data] = await ibkr_request(ibkr.ib.reqTickersAsync(stock), f"spot price for {ticker}")
    await asyncio.sleep(0.5)

    stock_price = ticker_data.marketPrice()
    if not stock_price or stock_price != stock_price:
        stock_price = ticker_data.close
    if not stock_price or stock_price != stock_price:
        stock_price = ticker_data.last
    if not stock_price or stock_price != stock_price:
        logger.warning("[0DTE-CC] Cannot get price for %s — skipping.%s", ticker,
                       _md_error_suffix(ticker))
        return None

    logger.info("[0DTE-CC] %s current price: $%.2f", ticker, stock_price)

    # For 0DTE calls, we want OTM strikes at/above cost_basis
    # Target ~delta 0.10 means fairly far OTM
    strike_floor = max(cost_basis, stock_price)
    sorted_strikes = sorted(today_strikes)
    strikes = [s for s in sorted_strikes if s >= strike_floor and s <= stock_price * 1.05]

    # Limit to 15 strikes closest to the money
    if len(strikes) > 15:
        strikes = strikes[:15]

    if not strikes:
        logger.info("[0DTE-CC] No valid OTM call strikes >= $%.2f for %s.", strike_floor, ticker)
        return None

    # Build option contracts for today's expiration — CALLs
    contracts = [
        Option(ticker, today_exp, strike, "C", "SMART")
        for strike in strikes
    ]
    qualified = await ibkr_request(ibkr.ib.qualifyContractsAsync(*contracts), f"qualify {ticker} contracts")
    qualified = [c for c in qualified if c.conId > 0]
    if not qualified:
        logger.warning("[0DTE-CC] No qualified 0DTE call contracts for %s.", ticker)
        return None

    tickers = await ibkr_request(ibkr.ib.reqTickersAsync(*qualified), f"greeks for {ticker}")
    await wait_for_greeks(tickers)

    target_delta = settings.zero_dte_delta
    best: OptionCandidate | None = None

    for tick in tickers:
        if tick.modelGreeks is None and tick.bidGreeks is None:
            continue

        greeks = tick.modelGreeks or tick.bidGreeks
        delta = greeks.delta if greeks and greeks.delta else None
        if delta is None:
            continue

        # Calls have positive delta
        if delta <= 0:
            continue

        bid = tick.bid if tick.bid and tick.bid > 0 else 0
        ask = tick.ask if tick.ask and tick.ask > 0 else 0
        if bid <= 0:
            continue

        mid = round((bid + ask) / 2, 2) if ask > 0 else bid

        if mid < settings.zero_dte_min_premium:
            continue

        candidate = OptionCandidate(
            ticker=ticker,
            strike=tick.contract.strike,
            expiration=tick.contract.lastTradeDateOrContractMonth,
            option_type="C",
            bid=bid,
            ask=ask,
            mid=mid,
            delta=delta,
            dte=0,
            contract=tick.contract,
        )

        if best is None or abs(delta - target_delta) < abs(best.delta - target_delta):
            best = candidate

    if best:
        logger.info(
            "[0DTE-CC] Best 0DTE call for %s: $%.2f strike, delta=%.4f, mid=$%.2f",
            ticker, best.strike, best.delta, best.mid,
        )
    else:
        logger.info("[0DTE-CC] No suitable 0DTE call found for %s.", ticker)

    return best
