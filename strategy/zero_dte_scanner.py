"""
0DTE Options Chain Scanner.

Fetches the same-day expiration (0DTE) options chain from IBKR
and selects the Put contract closest to the target delta for
cash-secured put selling.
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

logger = logging.getLogger("zero_dte.scanner")


def _md_error_suffix(ticker: str) -> str:
    """Append IBKR's own explanation for a NaN spot price, when it gave one.

    A missing price is a symptom; the errorEvent code (354 not subscribed,
    10197 competing live session, 200 no security definition) is the cause.
    Returns "" when IBKR was silent, so the message reads unchanged.
    """
    reason = ibkr.last_market_data_error(ticker)
    return f" IBKR said: {reason}" if reason else ""


async def find_zero_dte_put(ticker: str) -> OptionCandidate | None:
    """Scan for a 0DTE put, returning None if IBKR stops answering.

    Every IBKR call below runs under ibkr_request()'s deadline. Catching the
    timeout here rather than at each call keeps the engine cycling: an
    abandoned scan costs one skipped entry, whereas letting the await hang
    strands the whole task and every open position with it.
    """
    try:
        return await _scan_zero_dte_put(ticker)
    except asyncio.TimeoutError:
        logger.error(
            "[0DTE] Scan for %s abandoned — IBKR did not answer in time. "
            "Skipping this ticker for this cycle.", ticker,
        )
        return None


async def _scan_zero_dte_put(ticker: str) -> OptionCandidate | None:
    """
    Find the best 0DTE Cash-Secured Put to sell for a given ticker.

    Selection criteria:
    - Expiration is TODAY (0 DTE)
    - Delta closest to -target (e.g., -0.10)
    - Bid > 0 (tradeable)
    - Mid >= configured minimum premium
    """
    logger.info("[0DTE] Scanning 0DTE put candidates for %s ...", ticker)

    stock = Stock(ticker, "SMART", "USD")
    await ibkr_request(ibkr.ib.qualifyContractsAsync(stock), f"qualify {ticker} stock")

    chains = await ibkr_request(
        ibkr.ib.reqSecDefOptParamsAsync(stock.symbol, "", stock.secType, stock.conId),
        f"option chain for {ticker}")
    if not chains:
        logger.warning("[0DTE] No option chains found for %s.", ticker)
        return None

    # Find today's expiration and collect strikes
    # Prefer SMART exchange chain (standard strike increments)
    today = datetime.now(EASTERN).date()
    today_str_iso = today.isoformat().replace("-", "")  # "20260525"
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
        logger.info("[0DTE] No 0DTE expiration available for %s today (%s).", ticker, today)
        return None

    # Use SMART strikes if available, otherwise fall back to other exchanges
    today_strikes = smart_strikes if smart_strikes else other_strikes

    # Get current stock price
    [ticker_data] = await ibkr_request(ibkr.ib.reqTickersAsync(stock), f"spot price for {ticker}")
    await asyncio.sleep(0.5)

    stock_price = ticker_data.marketPrice()
    if not stock_price or stock_price != stock_price:  # NaN check
        stock_price = ticker_data.close
    if not stock_price or stock_price != stock_price:
        stock_price = ticker_data.last
    if not stock_price or stock_price != stock_price:
        logger.warning("[0DTE] Cannot get price for %s — skipping.%s", ticker,
                       _md_error_suffix(ticker))
        return None

    logger.info("[0DTE] %s current price: $%.2f", ticker, stock_price)

    # For 0DTE puts, we want OTM strikes below current price
    # Target ~delta -0.10 means fairly far OTM
    # Look at strikes between 95% and 100% of stock price
    sorted_strikes = sorted(today_strikes)
    strikes = [s for s in sorted_strikes if s < stock_price and s >= stock_price * 0.95]

    # Limit to 15 strikes closest to the money
    if len(strikes) > 15:
        strikes = strikes[-15:]

    if not strikes:
        logger.info("[0DTE] No valid OTM put strikes for %s.", ticker)
        return None

    # Build option contracts for today's expiration
    contracts = [
        Option(ticker, today_exp, strike, "P", "SMART")
        for strike in strikes
    ]
    qualified = await ibkr_request(ibkr.ib.qualifyContractsAsync(*contracts), f"qualify {ticker} contracts")
    qualified = [c for c in qualified if c.conId > 0]
    if not qualified:
        logger.warning("[0DTE] No qualified 0DTE contracts for %s.", ticker)
        return None

    # Request market data with greeks
    tickers = await ibkr_request(ibkr.ib.reqTickersAsync(*qualified), f"greeks for {ticker}")
    await wait_for_greeks(tickers)

    # Find the contract closest to target delta
    target_delta = settings.zero_dte_delta  # positive value, e.g., 0.10
    best: OptionCandidate | None = None

    for tick in tickers:
        if tick.modelGreeks is None and tick.bidGreeks is None:
            continue

        greeks = tick.modelGreeks or tick.bidGreeks
        delta = greeks.delta if greeks and greeks.delta else None
        if delta is None:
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
            option_type="P",
            bid=bid,
            ask=ask,
            mid=mid,
            delta=delta,
            dte=0,
            contract=tick.contract,
        )

        # Select closest to target delta (puts have negative delta, target is -0.10)
        if best is None or abs(delta + target_delta) < abs(best.delta + target_delta):
            best = candidate

    if best:
        logger.info(
            "[0DTE] Best 0DTE put for %s: $%.2f strike, delta=%.4f, mid=$%.2f",
            ticker, best.strike, best.delta, best.mid,
        )
    else:
        logger.info("[0DTE] No suitable 0DTE put found for %s.", ticker)

    return best


async def get_option_current_price(contract) -> float | None:
    """
    Get the current mid price of an option contract.
    Used for monitoring open 0DTE positions.
    """
    try:
        # Under ibkr_request()'s deadline like every other call in this module:
        # this is the hottest path in the engine (once per open position per
        # cycle, plus each rung of the BTC ladder) and a bare reqTickersAsync
        # that never answers hangs the whole task. The except below turns the
        # resulting TimeoutError into None, which callers already handle.
        [tick] = await ibkr_request(
            ibkr.ib.reqTickersAsync(contract), f"price for {contract.localSymbol or contract.conId}"
        )
        await asyncio.sleep(0.3)

        bid = tick.bid if tick.bid and tick.bid > 0 else 0
        ask = tick.ask if tick.ask and tick.ask > 0 else 0

        if bid <= 0 and ask <= 0:
            return None

        if ask > 0:
            return round((bid + ask) / 2, 2)
        return bid
    except Exception as exc:
        logger.error("[0DTE] Failed to get price for contract %s: %s", contract.conId, exc)
        return None


