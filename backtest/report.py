"""Report generation for backtest results.

Produces:
  - Console/text summary
  - CSV export of individual trades
  - JSON export of full results
"""

from __future__ import annotations

import csv
import json
import logging
from datetime import date
from pathlib import Path

from reporting.performance import PerformanceMetrics

logger = logging.getLogger(__name__)


def generate_summary(
    metrics: PerformanceMetrics,
    trades: list[dict],
    config,
) -> str:
    """Generate a human-readable text summary of backtest results.

    Args:
        metrics: Computed PerformanceMetrics.
        trades: All trade records.
        config: BacktestConfig used for the run.

    Returns:
        Multi-line string summary.
    """
    decisive_statuses = {
        "PROFIT_TAKEN", "STOP_LOSS", "EOD_CLOSED",
        "ASSIGNED", "EXERCISED", "EXPIRED",
    }
    decisive = [t for t in trades if t.get("status", "") in decisive_statuses]
    skipped = sum(1 for t in trades if t.get("status") == "SKIPPED")

    lines = []
    lines.append("=" * 60)
    lines.append(f"  BACKTEST RESULTS — {metrics.strategy}")
    lines.append("=" * 60)
    lines.append(f"  Period:  {config.start_date} → {config.end_date}")
    lines.append(f"  Tickers: {', '.join(config.tickers)}")
    lines.append(f"  Trades:  {len(trades)} total ({len(decisive)} decisive, {skipped} skipped)")
    lines.append("")

    if metrics.n == 0:
        lines.append("  No completed trades to analyze.")
        return "\n".join(lines)

    # Win/Loss breakdown
    lines.append(f"  Winners:  {metrics.winners}")
    lines.append(f"  Losers:   {metrics.losers}")
    lines.append(f"  Scratches: {metrics.scratches}")
    lines.append(f"  Win Rate: {metrics.win_rate:.1%}")
    lines.append("")

    # P&L
    pnl_sign = "+" if metrics.total_net_pnl >= 0 else ""
    exp_sign = "+" if metrics.expectancy >= 0 else ""
    lines.append(f"  Total P&L:      {pnl_sign}${metrics.total_net_pnl:,.2f}")
    lines.append(f"  Expectancy:     {exp_sign}${metrics.expectancy:,.2f}/trade")
    lines.append(f"  Avg Win:        ${metrics.avg_win:+,.2f}")
    lines.append(f"  Avg Loss:       ${metrics.avg_loss_magnitude:,.2f}")
    lines.append(f"  Largest Loss:   ${metrics.largest_loss:,.2f}")
    lines.append("")

    # Ratios
    if metrics.win_loss_ratio > 0:
        lines.append(f"  W/L Ratio:      {metrics.win_loss_ratio:.2f}")
        lines.append(f"  Breakeven WR:   {metrics.breakeven_win_rate:.1%}")
    else:
        lines.append(f"  W/L Ratio:      N/A")
    lines.append("")

    # ROC
    if metrics.roc_annualized > 0:
        lines.append(f"  ROC (ann. est.): {metrics.roc_annualized:.1%}")
    lines.append(f"  Capital Deployed: ${metrics.capital_deployed:,.2f}")
    lines.append("")

    # Confidence
    if metrics.low_confidence:
        lines.append(f"  ⚠️  LOW CONFIDENCE — {metrics.low_confidence_reason}")
    if metrics.assignments_excluded > 0:
        lines.append(f"  📌 {metrics.assignments_excluded} assignments excluded")
    lines.append("")

    # Status breakdown
    lines.append("  Status Breakdown:")
    status_counts: dict[str, int] = {}
    for t in decisive:
        s = t.get("status", "UNKNOWN")
        status_counts[s] = status_counts.get(s, 0) + 1
    for status, count in sorted(status_counts.items()):
        lines.append(f"    {status:16s}: {count:3d}")
    lines.append("")

    lines.append("=" * 60)

    return "\n".join(lines)


def export_csv(trades: list[dict], filepath: str) -> None:
    """Export trade records to CSV.

    Args:
        trades: List of trade dicts.
        filepath: Output file path.
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)

    if not trades:
        logger.warning("No trades to export")
        return

    # Determine all field names from all trades
    fieldnames = list(trades[0].keys())
    # Ensure consistent ordering
    preferred_order = [
        "trade_date", "ticker", "option_type", "status", "strike",
        "entry_premium", "exit_premium", "entry_price", "exit_price",
        "delta_at_entry", "cost_basis", "quantity", "pnl",
        "opened_at", "closed_at",
    ]
    fieldnames = [f for f in preferred_order if f in fieldnames] + [
        f for f in fieldnames if f not in preferred_order
    ]

    with open(filepath, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(trades)

    logger.info("Exported %d trades to %s", len(trades), filepath)


def export_json(results: dict, filepath: str) -> None:
    """Export full backtest results to JSON.

    Args:
        results: Dict with keys config (as dict), trades, metrics (as dict), summary.
        filepath: Output file path.
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)

    # Convert non-serializable objects
    output = {
        "strategy": results.get("config").strategy if results.get("config") else "",
        "start_date": results.get("config").start_date if results.get("config") else "",
        "end_date": results.get("config").end_date if results.get("config") else "",
        "tickers": results.get("config").tickers if results.get("config") else [],
        "trades": results.get("trades", []),
        "metrics": _metrics_to_dict(results.get("metrics")),
        "trading_days": results.get("trading_days", 0),
        "skipped": results.get("skipped", 0),
    }

    with open(filepath, "w") as f:
        json.dump(output, f, indent=2, default=str)

    logger.info("Exported results to %s", filepath)


def _metrics_to_dict(m: PerformanceMetrics | None) -> dict:
    """Convert PerformanceMetrics to a JSON-serializable dict."""
    if m is None:
        return {}
    return {
        "strategy": m.strategy,
        "n": m.n,
        "winners": m.winners,
        "losers": m.losers,
        "scratches": m.scratches,
        "total_net_pnl": m.total_net_pnl,
        "avg_win": m.avg_win,
        "avg_loss_magnitude": m.avg_loss_magnitude,
        "win_rate": m.win_rate,
        "expectancy": m.expectancy,
        "win_loss_ratio": m.win_loss_ratio,
        "breakeven_win_rate": m.breakeven_win_rate,
        "largest_loss": m.largest_loss,
        "capital_deployed": m.capital_deployed,
        "roc_annualized": m.roc_annualized,
        "low_confidence": m.low_confidence,
        "low_confidence_reason": m.low_confidence_reason,
        "assignments_excluded": m.assignments_excluded,
        "total_rows_scanned": m.total_rows_scanned,
    }
