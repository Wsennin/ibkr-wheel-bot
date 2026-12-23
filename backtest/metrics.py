"""Performance metrics for backtest results.

Reuses the _compute_metrics function from reporting/performance.py where possible.
Provides a thin adapter to convert backtest trade dicts to the expected format.
"""

from __future__ import annotations

from reporting.performance import _compute_metrics, PerformanceMetrics


def compute_metrics(
    trades: list[dict],
    strategy: str,
    period_days: int | None = None,
) -> PerformanceMetrics:
    """Compute performance metrics from backtest trade records.

    Filters to decisive trades (non-SKIPPED, non-RESTRICTED) and
    delegates to the live _compute_metrics function for consistency.

    Args:
        trades: List of trade dicts from backtest simulation.
        strategy: Strategy name (e.g., '0DTE_PUT', 'WHEEL').
        period_days: Window size for ROC calculation.

    Returns:
        PerformanceMetrics dataclass with all computed values.
    """
    # Filter to decisive trades only
    decisive_statuses = {
        "PROFIT_TAKEN", "STOP_LOSS", "EOD_CLOSED",
        "ASSIGNED", "EXERCISED", "EXPIRED", "LIQUIDATED",
        "MAX_LOSS", "PARTIAL_LOSS", "EXPIRED_WORTHLESS",
    }

    decisive = [t for t in trades if t.get("status", "") in decisive_statuses]

    # Compute capital deployed from strikes
    capital = sum(
        t.get("strike", 0) * 100 * t.get("quantity", 1)
        for t in trades
    )

    return _compute_metrics(strategy, period_days, decisive, capital)
