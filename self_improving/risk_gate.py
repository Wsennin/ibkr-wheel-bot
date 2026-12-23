"""
Self-Improving Module — Risk Gate

Centralized pre-trade checks used by all engines before entering positions.
Each function returns (passed: bool, reason: str) — engines call these gates
and skip/log when a gate blocks entry.

All gates read from config.settings (which is bridged from params_schema.json
by the bridge module). Graceful fallback: if a parameter doesn't exist, the
gate passes (doesn't block).

Gate functions:
    check_vix_gate()         — Block 0DTE trades if VIX > zero_dte_vix_max
    check_extreme_vix_gate() — Block all premium-selling if VIX > vix_extreme_threshold
    check_contract_cap()     — Block if ticker has >= max contracts today
    check_spread()           — Block if bid-ask spread > max allowed %
    check_daily_loss()       — Block if realized daily loss > limit
"""

import logging
from datetime import datetime
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from strategy.scanner import OptionCandidate

logger = logging.getLogger("self_improving.gate")

# ── Helpers ──────────────────────────────────────────────────────

def _get_param(name: str, default=None):
    """Get a parameter from config.settings (bridged from schema)."""
    try:
        from config import settings
        return getattr(settings, name, default)
    except ImportError:
        return default


def _get_vix() -> Optional[float]:
    """Fetch current VIX from yfinance. Returns None on failure."""
    try:
        import yfinance as yf
        ticker = yf.Ticker("^VIX")
        df = ticker.history(period="1d", interval="1m")
        if not df.empty:
            return float(df["Close"].iloc[-1])
    except Exception as e:
        logger.warning("VIX fetch failed: %s", e)
    return None


# ── Gates ─────────────────────────────────────────────────────────

def check_vix_gate() -> tuple[bool, str]:
    """
    Check if 0DTE trading should be blocked due to high VIX.

    Reads zero_dte_vix_max from settings. If VIX > threshold, block.
    Returns (True, "") if VIX is OK or gate is disabled/not configured.
    """
    vix_max = _get_param("zero_dte_vix_max", None)
    if vix_max is None:
        return True, ""

    vix = _get_vix()
    if vix is None:
        return True, ""  # can't determine — don't block

    if vix > vix_max:
        return False, f"VIX {vix:.1f} > {vix_max} — 0DTE blocked"

    return True, ""


def check_extreme_vix_gate() -> tuple[bool, str]:
    """
    Check if ALL premium selling should be blocked due to extreme VIX.
    Reads vix_extreme_threshold and vix_extreme_action from settings.

    Returns (True, "") if OK, (False, reason) if blocked.
    """
    enabled = _get_param("vix_regime_enabled", False)
    if not enabled:
        return True, ""

    threshold = _get_param("vix_extreme_threshold", None)
    if threshold is None:
        return True, ""

    action = _get_param("vix_extreme_action", "no_new_entries")

    vix = _get_vix()
    if vix is None:
        return True, ""

    if vix > threshold:
        if action == "no_new_entries":
            return False, f"VIX {vix:.1f} > {threshold} — no new entries (action={action})"
        elif action == "close_all":
            return False, f"VIX {vix:.1f} > {threshold} — CLOSE ALL (action={action})"
        elif action == "alert_only":
            logger.warning("VIX %.1f > %d — alert only, trading continues", vix, threshold)
            return True, ""

    return True, ""


def check_contract_cap(ticker: str, current_contracts: int) -> tuple[bool, str]:
    """
    Check if we've hit the per-ticker contract cap.
    Reads zero_dte_max_contracts_per_ticker from settings.

    Args:
        ticker: The ticker symbol
        current_contracts: Number of contracts already open for this ticker today

    Returns (True, "") if OK, (False, reason) if cap exceeded.
    """
    cap = _get_param("zero_dte_max_contracts_per_ticker", None)
    if cap is None:
        return True, ""

    if current_contracts >= cap:
        return False, f"{ticker} at contract cap ({current_contracts}/{cap})"

    return True, ""


def check_spread(candidate: "OptionCandidate") -> tuple[bool, str]:
    """
    Check if the bid-ask spread is acceptable.
    Reads zero_dte_max_bid_ask_spread_pct from settings.

    Formula: spread_pct = (ask - bid) / mid

    Args:
        candidate: OptionCandidate with bid, ask, mid attributes

    Returns (True, "") if OK, (False, reason) if spread too wide.
    """
    max_spread = _get_param("zero_dte_max_bid_ask_spread_pct", None)
    if max_spread is None:
        return True, ""

    if candidate.mid <= 0:
        return True, ""  # can't compute spread

    spread_pct = (candidate.ask - candidate.bid) / candidate.mid
    if spread_pct > max_spread:
        return False, (
            f"{candidate.ticker} ${candidate.strike:.0f}{candidate.option_type} "
            f"spread {spread_pct:.1%} > {max_spread:.1%}"
        )

    return True, ""


def check_daily_loss(current_pnl: float) -> tuple[bool, str]:
    """
    Check if daily loss limit has been exceeded.
    Reads max_daily_loss and max_daily_loss_enabled from settings.

    Args:
        current_pnl: Cumulative realized P&L for the day (negative = loss)

    Returns (True, "") if OK, (False, reason) if limit exceeded.
    """
    enabled = _get_param("max_daily_loss_enabled", False)
    if not enabled:
        return True, ""

    limit = _get_param("max_daily_loss", None)
    if limit is None:
        return True, ""

    if current_pnl < -limit:
        return False, (
            f"Daily loss ${abs(current_pnl):,.0f} exceeds limit ${limit:,.0f}"
        )

    return True, ""


def check_vix_position_scale() -> float:
    """
    If VIX regime is enabled, return a position size multiplier based on VIX.
    1.0 = full size, lower values = reduced size.

    Returns 1.0 if VIX is below high threshold or regime disabled.
    """
    enabled = _get_param("vix_regime_enabled", False)
    if not enabled:
        return 1.0

    high_threshold = _get_param("vix_high_threshold", None)
    if high_threshold is None:
        return 1.0

    vix = _get_vix()
    if vix is None:
        return 1.0

    if vix > high_threshold:
        multiplier = _get_param("vix_high_position_multiplier", 0.75)
        logger.info("VIX %.1f > %d — position size scaled to %.0f%%",
                     vix, high_threshold, multiplier * 100)
        return multiplier

    return 1.0
