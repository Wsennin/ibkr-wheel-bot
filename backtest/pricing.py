"""Black-Scholes option pricing and greeks for backtest simulation.

Uses scipy.stats.norm for cumulative distribution function.
All functions handle the T=0 edge case (intrinsic value only).

Key functions:
  - black_scholes_put / black_scholes_call: theoretical price
  - put_delta / call_delta: option delta
  - find_strike_for_delta: binary-search strike to match target delta
  - ticker_iv: per-ticker IV estimate from VIX
"""

from __future__ import annotations

import logging
import math

import numpy as np
from scipy.stats import norm

logger = logging.getLogger(__name__)

# Risk-free rate (10-year Treasury proxy, mid-2026)
RISK_FREE_RATE = 0.045


# ── Core Pricing ──────────────────────────────────────────────────────────────


def black_scholes_put(
    S: float,
    K: float,
    T: float,
    r: float = RISK_FREE_RATE,
    sigma: float = 0.20,
) -> float:
    """Price a European put option using Black-Scholes.

    Args:
        S: Underlying price.
        K: Strike price.
        T: Time to expiry in years (fraction for intraday).
        r: Risk-free rate (annualized).
        sigma: Implied volatility (annualized, decimal).

    Returns:
        Theoretical put price. At T=0, returns max(K-S, 0).
    """
    if T <= 1e-9:
        return max(K - S, 0.0)

    d1 = (math.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def black_scholes_call(
    S: float,
    K: float,
    T: float,
    r: float = RISK_FREE_RATE,
    sigma: float = 0.20,
) -> float:
    """Price a European call option using Black-Scholes.

    At T=0, returns max(S-K, 0).
    """
    if T <= 1e-9:
        return max(S - K, 0.0)

    d1 = (math.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)


# ── Greeks ─────────────────────────────────────────────────────────────────────


def put_delta(
    S: float,
    K: float,
    T: float,
    r: float = RISK_FREE_RATE,
    sigma: float = 0.20,
) -> float:
    """Delta of a European put option. Range: [-1.0, 0.0].

    At T=0: -1.0 if ITM (K > S), 0.0 if OTM.
    """
    if T <= 1e-9:
        return -1.0 if K > S else 0.0

    d1 = (math.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * math.sqrt(T))
    return -norm.cdf(-d1)


def call_delta(
    S: float,
    K: float,
    T: float,
    r: float = RISK_FREE_RATE,
    sigma: float = 0.20,
) -> float:
    """Delta of a European call option. Range: [0.0, 1.0].

    At T=0: 1.0 if ITM (S > K), 0.0 if OTM.
    """
    if T <= 1e-9:
        return 1.0 if S > K else 0.0

    d1 = (math.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * math.sqrt(T))
    return norm.cdf(d1)


# ── Strike Selection ───────────────────────────────────────────────────────────


def find_strike_for_delta(
    S: float,
    T: float,
    r: float,
    sigma: float,
    target_delta: float,
    right: str = "P",
    strike_step: float = 1.0,
    max_strikes: int = 300,
) -> float:
    """Find the strike price closest to the target delta.

    For PUT (right='P'): target_delta is typically negative (e.g., -0.30).
    For CALL (right='C'): target_delta is typically positive (e.g., 0.20).

    Searches outward from ATM until the delta crosses the target, then
    returns the nearest strike.

    Args:
        S: Underlying price.
        T: Time to expiry in years.
        r: Risk-free rate.
        sigma: Implied volatility.
        target_delta: Desired delta.
        right: 'P' for put, 'C' for call.
        strike_step: Strike increment (default $1.00).
        max_strikes: Max strikes to search in each direction.

    Returns:
        Strike price closest to target delta.
    """
    atm_strike = round(S / strike_step) * strike_step
    best_strike = atm_strike
    best_diff = float("inf")

    delta_fn = put_delta if right == "P" else call_delta

    for i in range(-max_strikes // 2, max_strikes // 2 + 1):
        K = atm_strike + i * strike_step
        if K <= 0:
            continue

        delta_val = delta_fn(S, K, T, r, sigma)
        diff = abs(delta_val - target_delta)
        if diff < best_diff:
            best_diff = diff
            best_strike = K

            # Early exit if we're within 0.005 delta
            if diff < 0.005:
                break

    return best_strike


# ── IV Estimation ──────────────────────────────────────────────────────────────


# Per-ticker IV multipliers relative to VIX.
# Rough heuristics based on historical correlation:
#   - SPY options IV tracks VIX closely (same underlying)
#   - QQQ (Nasdaq-100) is ~15% more volatile than S&P 500
#   - IWM (Russell 2000) is ~25% more volatile
#   - Individual stocks default to 1.2× VIX
_TICKER_IV_MULT: dict[str, float] = {
    "SPY": 1.00,
    "QQQ": 1.15,
    "IWM": 1.25,
}


def ticker_iv(ticker: str, vix: float) -> float:
    """Estimate implied volatility for a ticker from VIX.

    Args:
        ticker: Ticker symbol.
        vix: Current VIX value (as percentage, e.g., 18.5).

    Returns:
        Estimated IV as a decimal (e.g., 0.185 for 18.5%).
    """
    mult = _TICKER_IV_MULT.get(ticker.upper(), 1.20)
    return (vix / 100.0) * mult
