"""
Options chain scanner.

Fetches option chains from IBKR and selects the best contract
to sell based on DTE, delta, and premium criteria.
"""

import asyncio
import logging
from datetime import date, timedelta
from dataclasses import dataclass

from ib_insync import Option, Contract

from config import settings
from ibkr.client import ibkr
from strategy.utils import wait_for_greeks, build_chain_map
from strategy.wheel_capital import (
    CSP_MONEYNESS_FLOOR,
    STRIKE_INCREMENT,
    STRIKE_INCREMENT_FLOOR,
)

logger = logging.getLogger("wheel.scanner")


def _md_error_suffix(ticker: str) -> str:
    """Append IBKR's own explanation for a NaN spot price, when it gave one.

    A missing price is a symptom; the errorEvent code (354 not subscribed,
    10197 competing live session, 200 no security definition) is the cause.
    Returns "" when IBKR was silent, so the message reads unchanged.
    """
    reason = ibkr.last_market_data_error(ticker)
    return f" IBKR said: {reason}" if reason else ""


class CandidateRejected(Exception):
    """A ticker was rejected for a specific, reportable reason.

    Distinct from returning None, which means "scanned and found nothing
    suitable" (`no_candidate`). This carries a `wheel_rejections` category so
    the caller can tally *why* without string-matching a log line.
    """

    def __init__(self, category: str, reason: str):
        super().__init__(reason)
        self.category = category
        self.reason = reason


@dataclass
class OptionCandidate:
    """Represents a candidate option contract to sell."""
    ticker: str
    strike: float
    expiration: str
    option_type: str  # 'P' or 'C'
    bid: float
    ask: float
    mid: float
    delta: float
    dte: int
    contract: Contract


async def find_csp_candidate(
    ticker: str, max_strike: float | None = None
) -> OptionCandidate | None:
    """
    Find the best Cash-Secured Put to sell for a given ticker.

    Selection criteria:
    - DTE within configured range
    - Strike at or below `max_strike`, when the caller imposes a collateral cap
    - Delta within `wheel_delta_tolerance` of target (OTM puts, delta is negative)
    - Premium >= minimum threshold

    Raises `CandidateRejected` when the ticker is unusable for a nameable
    reason; returns None when it was scanned and simply offered nothing.
    """
    logger.info("Scanning CSP candidates for %s ...", ticker)

    stock, exp_strikes_map, sorted_expirations = await build_chain_map(ticker)
    if not exp_strikes_map:
        logger.warning("No option chains found for %s.", ticker)
        return None

    # Step 1: Filter expirations to only those within our 25-45 DTE window
    # This is done BEFORE requesting any market data to save API calls.
    today = date.today()
    valid_expirations = _filter_expirations(sorted_expirations, today)
    if not valid_expirations:
        logger.warning("No valid expirations found for %s in DTE range [%d, %d].",
                       ticker, settings.target_dte_min, settings.target_dte_max)
        return None

    # Step 2: Limit to nearest 3 within the DTE window to cap API requests
    # (~30 requests max: 3 expirations × 10 strikes)
    valid_expirations = valid_expirations[:3]
    logger.info("%s — %d expirations in DTE window, evaluating first %d: %s",
                ticker, len(valid_expirations), min(3, len(valid_expirations)),
                valid_expirations)

    # Get current stock price for strike selection
    [ticker_data] = await ibkr.ib.reqTickersAsync(stock)
    await asyncio.sleep(0.5)  # Allow delayed data to populate

    stock_price = ticker_data.marketPrice()
    if not stock_price or stock_price != stock_price:  # NaN check
        stock_price = ticker_data.close
    if not stock_price or stock_price != stock_price:  # Still NaN
        stock_price = ticker_data.last
    if not stock_price or stock_price != stock_price:
        logger.warning("Cannot get price for %s — skipping.%s", ticker,
                       _md_error_suffix(ticker))
        return None

    logger.info("%s current price: $%.2f", ticker, stock_price)

    # Bail before qualifying a single contract. The strike band below starts at
    # `stock_price * CSP_MONEYNESS_FLOOR`, so if even that floor sits above the
    # cap, no strike this ticker offers can fit and the ~30 contract requests
    # that follow would all be wasted. This fetch-avoidance is what pays for
    # evaluating every candidate before ranking them.
    if max_strike is not None and stock_price * CSP_MONEYNESS_FLOOR > max_strike:
        raise CandidateRejected(
            "price_too_high",
            f"${stock_price:.2f} share price — cheapest strike in band "
            f"(${stock_price * CSP_MONEYNESS_FLOOR:.2f}) is above the ${max_strike:,.2f} cap",
        )

    best_candidate = None
    reject_totals: dict[str, int] = {}

    for expiration in valid_expirations:
        # Get strikes valid for this expiration (from chains that list it)
        available_strikes = sorted(exp_strikes_map.get(expiration, set()))
        # Filter to standard increments (avoids trying $2.50 weekly-only strikes on monthlies)
        available_strikes = _standard_strikes(available_strikes, stock_price)
        # Get strikes that are OTM for puts (below current price)
        # Narrow to 93-100% of stock price to avoid flooding IBKR with requests
        strikes = [
            s for s in available_strikes
            if s < stock_price and s >= stock_price * CSP_MONEYNESS_FLOOR
        ]
        # Belt-and-braces against the pre-check above: a ticker can pass on spot
        # yet still list individual strikes over the cap.
        if max_strike is not None:
            strikes = [s for s in strikes if s <= max_strike]
        # Limit to ~10 strikes closest to the money to stay within market data limits
        if len(strikes) > 10:
            strikes = strikes[-10:]
        if not strikes:
            continue

        candidate, rejects = await _evaluate_put_strikes(
            ticker, expiration, strikes, stock_price, today
        )
        for reason, count in rejects.items():
            reject_totals[reason] = reject_totals.get(reason, 0) + count
        if candidate is None:
            continue

        if best_candidate is None or abs(candidate.delta + settings.target_delta_csp) < abs(best_candidate.delta + settings.target_delta_csp):
            best_candidate = candidate

    if best_candidate:
        logger.info(
            "Best CSP candidate for %s: $%.2f strike, %s exp, delta=%.3f, mid=$%.2f",
            ticker, best_candidate.strike, best_candidate.expiration,
            best_candidate.delta, best_candidate.mid,
        )
        return best_candidate

    logger.info("No suitable CSP candidate found for %s (%s).", ticker,
                ", ".join(f"{k}={v}" for k, v in sorted(reject_totals.items())) or "no strikes")

    # Distinguish "the chain is too illiquid to trade" from the generic
    # "nothing matched". This matters now that the screener keeps S&P names
    # whose option liquidity was never measured: it is the signal that the
    # loosened universe is reaching too far, and it is the number to watch
    # before trusting the wider candidate pool.
    illiquid = reject_totals.get("spread_too_wide", 0) + reject_totals.get("low_open_interest", 0)
    if illiquid and illiquid >= max(reject_totals.values()):
        raise CandidateRejected(
            "illiquid_chain",
            f"every candidate strike failed the liquidity gate "
            f"({illiquid} rejected: spread/open interest)",
        )

    return None


async def find_cc_candidate(ticker: str, shares_cost_basis: float) -> OptionCandidate | None:
    """
    Find the best Covered Call to sell for a given ticker.

    Selection criteria:
    - DTE within configured range
    - Strike above cost basis (to avoid selling at a loss)
    - Delta closest to target (OTM calls)
    - Premium >= minimum threshold
    """
    logger.info("Scanning CC candidates for %s (cost basis: $%.2f) ...", ticker, shares_cost_basis)

    stock, exp_strikes_map, sorted_expirations = await build_chain_map(ticker)
    if not exp_strikes_map:
        logger.warning("No option chains found for %s.", ticker)
        return None

    # Step 1: Filter expirations to only those within our 25-45 DTE window
    today = date.today()
    valid_expirations = _filter_expirations(sorted_expirations, today)
    if not valid_expirations:
        logger.warning("No valid expirations found for %s.", ticker)
        return None

    # Step 2: Limit to nearest 3 within the DTE window to cap API requests
    valid_expirations = valid_expirations[:3]
    logger.info("%s — evaluating %d expirations in DTE window: %s",
                ticker, len(valid_expirations), valid_expirations)

    [ticker_data] = await ibkr.ib.reqTickersAsync(stock)
    await asyncio.sleep(0.5)  # Allow delayed data to populate

    stock_price = ticker_data.marketPrice()
    if not stock_price or stock_price != stock_price:
        stock_price = ticker_data.close
    if not stock_price or stock_price != stock_price:
        stock_price = ticker_data.last
    if not stock_price or stock_price != stock_price:
        logger.warning("Cannot get price for %s — skipping.%s", ticker,
                       _md_error_suffix(ticker))
        return None

    logger.info("%s current price: $%.2f", ticker, stock_price)

    best_candidate = None

    for expiration in valid_expirations:
        # Get strikes valid for this expiration (from chains that list it)
        available_strikes = sorted(exp_strikes_map.get(expiration, set()))
        # Filter to standard increments (avoids trying $2.50 weekly-only strikes on monthlies)
        available_strikes = _standard_strikes(available_strikes, stock_price)
        # OTM calls above current price AND above cost basis
        min_strike = max(stock_price, shares_cost_basis)
        strikes = [s for s in available_strikes if s > min_strike and s <= stock_price * 1.07]
        # Limit to ~10 strikes to stay within market data limits
        if len(strikes) > 10:
            strikes = strikes[:10]
        if not strikes:
            continue

        candidate = await _evaluate_call_strikes(ticker, expiration, strikes, stock_price, today)
        if candidate is None:
            continue

        if best_candidate is None or abs(candidate.delta - settings.target_delta_cc) < abs(best_candidate.delta - settings.target_delta_cc):
            best_candidate = candidate

    if best_candidate:
        logger.info(
            "Best CC candidate for %s: $%.2f strike, %s exp, delta=%.3f, mid=$%.2f",
            ticker, best_candidate.strike, best_candidate.expiration,
            best_candidate.delta, best_candidate.mid,
        )
    else:
        logger.info("No suitable CC candidate found for %s.", ticker)

    return best_candidate


async def _evaluate_put_strikes(
    ticker: str, expiration: str, strikes: list[float], stock_price: float, today: date
) -> tuple[OptionCandidate | None, dict[str, int]]:
    """Evaluate put strikes for one expiration.

    Returns the best candidate and a count of why the others were rejected. The
    counts exist because the screener no longer pre-filters on options
    liquidity — this is the layer that does, and it has to be able to say so.
    """
    rejects: dict[str, int] = {}

    def _reject(reason: str) -> None:
        rejects[reason] = rejects.get(reason, 0) + 1

    contracts = [
        Option(ticker, expiration, strike, "P", "SMART")
        for strike in strikes
    ]
    qualified = await ibkr.ib.qualifyContractsAsync(*contracts)
    qualified = [c for c in qualified if c.conId > 0]
    if not qualified:
        return None, rejects

    tickers = await ibkr.ib.reqTickersAsync(*qualified)
    await wait_for_greeks(tickers)

    best = None
    for tick in tickers:
        if tick.modelGreeks is None and tick.bidGreeks is None:
            _reject("no_greeks")
            continue

        greeks = tick.modelGreeks or tick.bidGreeks
        delta = greeks.delta if greeks and greeks.delta else None
        if delta is None:
            _reject("no_delta")
            continue

        bid = tick.bid if tick.bid and tick.bid > 0 else 0
        ask = tick.ask if tick.ask and tick.ask > 0 else 0
        if bid <= 0:
            _reject("no_bid")
            continue

        mid = round((bid + ask) / 2, 2) if ask > 0 else bid

        if mid < settings.min_premium:
            _reject("premium_too_low")
            continue

        # ── Contract-level liquidity ──────────────────────────────────────
        #
        # This is where liquidity is actually decided. It used to be decided at
        # the ticker level, by whether the underlying appeared on a 20-row
        # "most active options today" leaderboard — a market-wide popularity
        # rank standing in for whether ONE contract can be entered and exited
        # cheaply. Those are different questions, and only this one is
        # answerable from the contract in front of us.
        #
        # Spread matters more than volume for a 1-lot held 25-45 days: it is
        # paid on entry, on every defensive roll, and again on the buy-to-close
        # at 50% profit.
        if ask > 0 and mid > 0:
            spread_pct = (ask - bid) / mid
            if spread_pct > settings.wheel_max_bid_ask_spread_pct:
                logger.debug(
                    "  %s $%.2f — bid/ask $%.2f/$%.2f is %.1f%% of mid (max %.0f%%).",
                    ticker, tick.contract.strike, bid, ask,
                    spread_pct * 100, settings.wheel_max_bid_ask_spread_pct * 100,
                )
                _reject("spread_too_wide")
                continue
        # `ask <= 0` (no offer quoted) is left as-is rather than rejected:
        # that is the normal state outside regular hours, and rejecting it
        # would make the wheel untradeable pre-market rather than merely
        # unable to measure the spread.

        # Open interest is opportunistic. It needs generic tick 101, which
        # reqTickersAsync does not request, so it is usually NaN — requesting it
        # would add a market-data line per contract, and this codebase has a
        # history of incidents from unbounded IBKR requests. Check it when the
        # broker happens to supply it; never fail a contract for its absence.
        oi = getattr(tick, "putOpenInterest", None)
        if oi is not None and oi == oi and oi > 0:  # not None, not NaN
            if oi < settings.wheel_min_open_interest:
                logger.debug("  %s $%.2f — open interest %d below %d.",
                             ticker, tick.contract.strike, int(oi),
                             settings.wheel_min_open_interest)
                _reject("low_open_interest")
                continue

        # Delta band. Selection below picks the strike NEAREST the target with
        # no floor or ceiling, so a coarse chain silently returns whatever it
        # has. On a sub-$134 name the $5 strike grid over a 7%-wide moneyness
        # band often leaves a single eligible strike, and taking it regardless
        # means selling a materially riskier put than -0.27 was meant to be.
        # Reject rather than quietly accept. `delta` is negative for puts.
        if abs(abs(delta) - settings.target_delta_csp) > settings.wheel_delta_tolerance:
            logger.debug(
                "  %s $%.2f — delta %.3f outside the %.2f +/- %.2f band.",
                ticker, tick.contract.strike, delta,
                settings.target_delta_csp, settings.wheel_delta_tolerance,
            )
            _reject("delta_out_of_band")
            continue

        dte = (date.fromisoformat(tick.contract.lastTradeDateOrContractMonth[:10]) - today).days

        candidate = OptionCandidate(
            ticker=ticker,
            strike=tick.contract.strike,
            expiration=tick.contract.lastTradeDateOrContractMonth,
            option_type="P",
            bid=bid,
            ask=ask,
            mid=mid,
            delta=delta,
            dte=dte,
            contract=tick.contract,
        )

        # Select closest to target delta (puts have negative delta)
        if best is None or abs(delta + settings.target_delta_csp) < abs(best.delta + settings.target_delta_csp):
            best = candidate

    return best, rejects


async def _evaluate_call_strikes(
    ticker: str, expiration: str, strikes: list[float], stock_price: float, today: date
) -> OptionCandidate | None:
    """Evaluate call strikes for a given expiration and return the best candidate."""
    contracts = [
        Option(ticker, expiration, strike, "C", "SMART")
        for strike in strikes
    ]
    qualified = await ibkr.ib.qualifyContractsAsync(*contracts)
    qualified = [c for c in qualified if c.conId > 0]
    if not qualified:
        return None

    tickers = await ibkr.ib.reqTickersAsync(*qualified)
    await wait_for_greeks(tickers)

    best = None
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

        if mid < settings.min_premium:
            continue

        dte = (date.fromisoformat(tick.contract.lastTradeDateOrContractMonth[:10]) - today).days

        candidate = OptionCandidate(
            ticker=ticker,
            strike=tick.contract.strike,
            expiration=tick.contract.lastTradeDateOrContractMonth,
            option_type="C",
            bid=bid,
            ask=ask,
            mid=mid,
            delta=delta,
            dte=dte,
            contract=tick.contract,
        )

        # Select closest to target delta (calls have positive delta)
        if best is None or abs(delta - settings.target_delta_cc) < abs(best.delta - settings.target_delta_cc):
            best = candidate

    return best


def _standard_strikes(strikes: list[float], stock_price: float) -> list[float]:
    """
    Filter strikes to standard increments for monthly options.
    - Stock > $25: only $5 increments (divisible by 5)
    - Stock <= $25: $2.50 increments (all strikes valid)
    This removes $2.50 weekly-only strikes that cause Error 200 on monthlies.

    The thresholds live in `wheel_capital` because `max_affordable_strike` has
    to round to this same grid — a $12,500 cap does not buy a $127.50 strike if
    no such strike is listed.
    """
    if stock_price <= STRIKE_INCREMENT_FLOOR:
        return strikes
    return [s for s in strikes if s % STRIKE_INCREMENT == 0]


def _filter_expirations(expirations: list[str], today: date) -> list[str]:
    """Filter expirations to those within the target DTE range."""
    valid = []
    for exp in sorted(expirations):
        try:
            exp_date = date.fromisoformat(exp[:10]) if len(exp) >= 10 else date(int(exp[:4]), int(exp[4:6]), int(exp[6:8]))
            dte = (exp_date - today).days
            if settings.target_dte_min <= dte <= settings.target_dte_max:
                valid.append(exp)
        except (ValueError, IndexError):
            continue
    return valid


