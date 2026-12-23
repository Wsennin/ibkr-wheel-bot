"""Self-Improving Module — Backtest Validator

Wires the backtest module into the self-improving loop. Three integration paths:

A) ENRICHED REPORT — Add backtest sweep results to the self-improving report
   so the LLM sees "what-if" scenarios alongside live metrics.

B) VALIDATION GATE — Before applying an LLM-suggested parameter change,
   run a quick backtest comparison. If the change doesn't improve expectancy,
   reject it with evidence (and optionally suggest a better value found by
   backtest sweep).

C) BACKTEST-DRIVEN OPTIMIZER — Find optimal parameters purely via backtest
   grid search, then propose them to the optimizer.

Usage:
    # A) Enrich a report with backtest data
    python -m self_improving.backtest_validator enrich --days 30

    # B) Validate LLM-proposed changes before applying
    python -m self_improving.backtest_validator validate '<json_changes>'

    # C) Find optimal params via backtest sweep
    python -m self_improving.backtest_validator optimize --strategy 0DTE_PUT
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

# Add project root
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backtest.engine import BacktestConfig, run_backtest
from self_improving.params import ParamManager

logger = logging.getLogger(__name__)


# ── Data Structures ────────────────────────────────────────────────────────────


@dataclass
class SweepResult:
    """Result of a single parameter sweep point."""
    param: str
    value: float
    n: int
    winners: int
    losers: int
    win_rate: float
    expectancy: float
    total_pnl: float

    def to_dict(self) -> dict:
        return {
            "param": self.param,
            "value": self.value,
            "n": self.n,
            "winners": self.winners,
            "losers": self.losers,
            "win_rate": round(self.win_rate, 4),
            "expectancy": round(self.expectancy, 2),
            "total_pnl": round(self.total_pnl, 2),
        }


@dataclass
class ValidationResult:
    """Result of validating a proposed parameter change against backtest."""
    param: str
    current_value: float
    proposed_value: float
    current_expectancy: float
    proposed_expectancy: float
    delta_expectancy: float
    passed: bool
    reason: str
    sweep_results: list[SweepResult] = field(default_factory=list)
    best_backtest_value: float | None = None
    best_backtest_expectancy: float | None = None

    def to_dict(self) -> dict:
        return {
            "param": self.param,
            "current_value": self.current_value,
            "proposed_value": self.proposed_value,
            "current_expectancy": round(self.current_expectancy, 2),
            "proposed_expectancy": round(self.proposed_expectancy, 2),
            "delta_expectancy": round(self.delta_expectancy, 2),
            "passed": self.passed,
            "reason": self.reason,
            "best_backtest_value": self.best_backtest_value,
            "best_backtest_expectancy": (
                round(self.best_backtest_expectancy, 2)
                if self.best_backtest_expectancy is not None else None
            ),
            "sweep": [s.to_dict() for s in self.sweep_results],
        }


# ── Parameter Sweep via Backtest ───────────────────────────────────────────────


def sweep_parameter(
    strategy: str,
    param: str,
    tickers: list[str],
    start_date: str,
    end_date: str,
    values: list[float],
) -> list[SweepResult]:
    """Run a backtest sweep across multiple parameter values.

    Args:
        strategy: '0DTE_PUT', '0DTE_CC', or 'WHEEL'.
        param: Parameter name (must be a BacktestConfig attribute).
        tickers: Tickers to backtest.
        start_date: Start date 'YYYY-MM-DD'.
        end_date: End date 'YYYY-MM-DD'.
        values: Parameter values to test.

    Returns:
        List of SweepResult, one per value.
    """
    results: list[SweepResult] = []

    for val in values:
        config = BacktestConfig(
            strategy=strategy,
            tickers=tickers,
            start_date=start_date,
            end_date=end_date,
            **{param: val},
        )

        bt_results = run_backtest(config)
        m = bt_results["metrics"]

        results.append(SweepResult(
            param=param,
            value=val,
            n=m.n,
            winners=m.winners,
            losers=m.losers,
            win_rate=m.win_rate,
            expectancy=m.expectancy,
            total_pnl=m.total_net_pnl,
        ))

        logger.info(
            "Sweep %s=%s: N=%d win=%.1f%% exp=$%.2f total=$%.2f",
            param, val, m.n, m.win_rate * 100, m.expectancy, m.total_net_pnl,
        )

    return results


# ── Validation Gate ────────────────────────────────────────────────────────────


def validate_change(
    strategy: str,
    param: str,
    current_value: float,
    proposed_value: float,
    tickers: list[str] | None = None,
    lookback_days: int = 30,
    min_improvement: float = 0.0,
    sweep_around: bool = True,
) -> ValidationResult:
    """Validate a proposed parameter change by running backtests.

    Compares the current and proposed parameter values via backtest.
    Optionally sweeps around the proposed value to find the best setting.

    Args:
        strategy: '0DTE_PUT', '0DTE_CC', or 'WHEEL'.
        param: Parameter name (must map to BacktestConfig field).
        current_value: Currently active parameter value.
        proposed_value: LLM-suggested new value.
        tickers: Tickers to test on (auto-selects based on strategy).
        lookback_days: How many days of history to backtest.
        min_improvement: Minimum expectancy improvement required ($).
        sweep_around: If True, sweep 5 values around proposed to find optimum.

    Returns:
        ValidationResult with pass/fail and evidence.
    """
    if tickers is None:
        tickers = _default_tickers(strategy)

    end_date = date.today().isoformat()
    # Use last N calendar days; backtest filters to actual trading days
    start_date = (date.today() - timedelta(days=lookback_days + 10)).isoformat()

    # Run backtest with current value
    config_current = BacktestConfig(
        strategy=strategy,
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
        **{param: current_value},
    )
    result_current = run_backtest(config_current)
    current_expectancy = result_current["metrics"].expectancy

    # Run backtest with proposed value
    config_proposed = BacktestConfig(
        strategy=strategy,
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
        **{param: proposed_value},
    )
    result_proposed = run_backtest(config_proposed)
    proposed_expectancy = result_proposed["metrics"].expectancy

    delta = proposed_expectancy - current_expectancy

    # Default sweep range around proposed value
    sweep_results: list[SweepResult] = []
    best_val = proposed_value
    best_exp = proposed_expectancy

    if sweep_around:
        # Generate 5 values around proposed (±20%, ±40%)
        pct_range = 0.20
        step = abs(proposed_value * pct_range) if proposed_value != 0 else 0.01
        if param in ("target_delta", "zero_dte_delta", "target_delta_csp", "target_delta_cc"):
            step = 0.05

        sweep_vals = [
            proposed_value - 2 * step,
            proposed_value - step,
            proposed_value,
            proposed_value + step,
            proposed_value + 2 * step,
        ]
        # Filter out duplicates and negatives for premium/percentage params
        sweep_vals = sorted(set(round(v, 4) for v in sweep_vals if v > 0 or param.endswith("_delta")))

        sweep_results = sweep_parameter(
            strategy, param, tickers, start_date, end_date, sweep_vals,
        )

        # Find best in sweep
        for sr in sweep_results:
            if sr.expectancy > best_exp:
                best_exp = sr.expectancy
                best_val = sr.value

    # Decision
    if delta >= min_improvement:
        passed = True
        reason = (
            f"Expectancy improves: ${current_expectancy:+.2f} → "
            f"${proposed_expectancy:+.2f} (Δ=${delta:+.2f})"
        )
    else:
        passed = False
        reason = (
            f"Expectancy does NOT improve enough: "
            f"${current_expectancy:+.2f} → ${proposed_expectancy:+.2f} "
            f"(Δ=${delta:+.2f}, need ≥${min_improvement:+.2f})"
        )

    if best_val != proposed_value:
        reason += (
            f" | Best backtest value: {best_val} "
            f"(expectancy=${best_exp:+.2f})"
        )

    return ValidationResult(
        param=param,
        current_value=current_value,
        proposed_value=proposed_value,
        current_expectancy=current_expectancy,
        proposed_expectancy=proposed_expectancy,
        delta_expectancy=delta,
        passed=passed,
        reason=reason,
        sweep_results=sweep_results,
        best_backtest_value=best_val if best_val != proposed_value else None,
        best_backtest_expectancy=best_exp if best_exp > proposed_expectancy else None,
    )


# ── Enriched Report ────────────────────────────────────────────────────────────


def _warehouse_date_range() -> tuple[str, str] | None:
    """Return (earliest_date, latest_date) from the local SQLite warehouse.

    Returns None if the warehouse is unavailable or empty.
    """
    import sqlite3
    from pathlib import Path

    db_path = Path(__file__).parent.parent / "backtest" / "_historical" / "market_data.db"
    if not db_path.exists():
        return None

    try:
        conn = sqlite3.connect(str(db_path))
        row = conn.execute(
            "SELECT MIN(date(timestamp)), MAX(date(timestamp)) FROM intraday_bars WHERE ticker='SPY'"
        ).fetchone()
        conn.close()
        if row and row[0] and row[1]:
            return (row[0], row[1])
        return None
    except Exception:
        return None


def enrich_report(report: dict, lookback_days: int = 30) -> dict:
    """Add backtest sweep results to an existing self-improving report.

    For each strategy in the report, runs a delta sweep and adds
    'backtest_insights' to the report dict.

    Args:
        report: The dict returned by self_improving.report.generate_report().
        lookback_days: Days of history to backtest.

    Returns:
        Report dict with added 'backtest_insights' key.
    """
    end_date = date.today().isoformat()
    # Constrain start_date to available warehouse data
    wh_range = _warehouse_date_range()
    if wh_range:
        wh_earliest = wh_range[0]
        requested_start = (date.today() - timedelta(days=lookback_days + 10)).isoformat()
        if requested_start < wh_earliest:
            logger.info(
                "Warehouse has data from %s — clamping lookback start to match (requested %s).",
                wh_earliest, requested_start,
            )
            start_date = wh_earliest
        else:
            start_date = requested_start
    else:
        logger.warning("No SQLite warehouse found — backtest may fail if dates >30 days old.")
        start_date = (date.today() - timedelta(days=lookback_days + 10)).isoformat()

    insights: dict[str, Any] = {}

    # 0DTE PUT sweep: delta from -0.05 to -0.40
    if "zero_dte" in report.get("active_params", {}):
        tickers = ["SPY", "QQQ", "IWM"]
        delta_sweep = sweep_parameter(
            "0DTE_PUT", "target_delta",
            tickers, start_date, end_date,
            [-0.05, -0.10, -0.15, -0.20, -0.25, -0.30, -0.35, -0.40],
        )
        insights["0dte_put_delta_sweep"] = [s.to_dict() for s in delta_sweep]

        # Profit target sweep
        pt_sweep = sweep_parameter(
            "0DTE_PUT", "profit_target_pct",
            tickers, start_date, end_date,
            [0.25, 0.50, 0.60, 0.75, 0.85, 0.90],
        )
        insights["0dte_put_profit_target_sweep"] = [s.to_dict() for s in pt_sweep]

        # Find optimal values
        if delta_sweep:
            best_delta = max(delta_sweep, key=lambda s: s.expectancy)
            insights["optimal_0dte_delta"] = best_delta.to_dict()
        if pt_sweep:
            best_pt = max(pt_sweep, key=lambda s: s.expectancy)
            insights["optimal_0dte_profit_target"] = best_pt.to_dict()

    # Wheel sweep: delta
    if "wheel" in report.get("active_params", {}):
        tickers = ["AAPL", "MSFT"]
        delta_sweep = sweep_parameter(
            "WHEEL", "target_delta",
            tickers, start_date, end_date,
            [-0.15, -0.20, -0.25, -0.30, -0.35, -0.40],
        )
        insights["wheel_delta_sweep"] = [s.to_dict() for s in delta_sweep]

    report["backtest_insights"] = insights
    report["backtest_period"] = {
        "start": start_date,
        "end": end_date,
        "lookback_days": lookback_days,
    }

    return report


# ── LLM Prompt Builder ─────────────────────────────────────────────────────────


def build_llm_context(report: dict) -> str:
    """Build a prompt section from backtest insights for the LLM.

    Call this before sending the report to the LLM for parameter optimization.
    Embed the returned string into the LLM's system prompt.

    Args:
        report: An enriched report (after calling enrich_report()).

    Returns:
        Markdown-formatted string to inject into LLM context.
    """
    insights = report.get("backtest_insights", {})
    if not insights:
        return ""

    lines = ["## Backtest Insights (last 30 trading days)", ""]

    # Delta sweep
    delta_sweep = insights.get("0dte_put_delta_sweep", [])
    if delta_sweep:
        lines.append("### 0DTE PUT — Delta Sweep")
        lines.append("| Delta | Trades | Win Rate | Expectancy | Total P&L |")
        lines.append("|-------|--------|----------|------------|-----------|")
        for s in delta_sweep:
            lines.append(
                f"| {s['value']:+.2f} | {s['n']} | {s['win_rate']:.1%} | "
                f"${s['expectancy']:+,.2f} | ${s['total_pnl']:+,.2f} |"
            )
        lines.append("")

        optimal = insights.get("optimal_0dte_delta", {})
        if optimal:
            lines.append(
                f"**Optimal delta: {optimal['value']:+.2f}** "
                f"(expectancy=${optimal['expectancy']:+,.2f}/trade, "
                f"win rate={optimal['win_rate']:.1%})"
            )
            lines.append("")

    # Profit target sweep
    pt_sweep = insights.get("0dte_put_profit_target_sweep", [])
    if pt_sweep:
        lines.append("### 0DTE PUT — Profit Target Sweep")
        lines.append("| Target % | Trades | Win Rate | Expectancy | Total P&L |")
        lines.append("|----------|--------|----------|------------|-----------|")
        for s in pt_sweep:
            lines.append(
                f"| {s['value']:.0%} | {s['n']} | {s['win_rate']:.1%} | "
                f"${s['expectancy']:+,.2f} | ${s['total_pnl']:+,.2f} |"
            )
        lines.append("")

    # Wheel sweep
    wheel_sweep = insights.get("wheel_delta_sweep", [])
    if wheel_sweep:
        lines.append("### Wheel — CSP Delta Sweep")
        lines.append("| Delta | Trades | Win Rate | Expectancy | Total P&L |")
        lines.append("|-------|--------|----------|------------|-----------|")
        for s in wheel_sweep:
            lines.append(
                f"| {s['value']:+.2f} | {s['n']} | {s['win_rate']:.1%} | "
                f"${s['expectancy']:+,.2f} | ${s['total_pnl']:+,.2f} |"
            )
        lines.append("")

    lines.append(
        "**Use these insights to propose parameter changes. "
        "Prefer values near the optimal range found by backtesting.**"
    )

    return "\n".join(lines)


# ── Backtest-Driven Optimizer ──────────────────────────────────────────────────


def find_optimal_params(
    strategy: str,
    tickers: list[str] | None = None,
    lookback_days: int = 60,
) -> dict:
    """Find optimal parameters purely via backtest grid search.

    Args:
        strategy: '0DTE_PUT', '0DTE_CC', or 'WHEEL'.
        tickers: Tickers to test.
        lookback_days: Days of history.

    Returns:
        Dict with optimal_params, sweep_results, and proposed_changes
        (ready to pass to optimizer.apply_llm_changes).
    """
    if tickers is None:
        tickers = _default_tickers(strategy)

    end_date = date.today().isoformat()
    start_date = (date.today() - timedelta(days=lookback_days + 10)).isoformat()

    # Load current params for reference
    pm = ParamManager().load()
    strategy_key = "zero_dte" if "0DTE" in strategy else "wheel"

    results: dict[str, Any] = {
        "strategy": strategy,
        "tickers": tickers,
        "period": {"start": start_date, "end": end_date},
        "sweeps": {},
        "optimal_params": {},
        "proposed_changes": [],
    }

    if strategy == "0DTE_PUT":
        # Sweep delta
        delta_sweep = sweep_parameter(
            strategy, "target_delta", tickers, start_date, end_date,
            [-0.05, -0.10, -0.15, -0.20, -0.25, -0.30, -0.35],
        )
        results["sweeps"]["delta"] = [s.to_dict() for s in delta_sweep]

        # Sweep profit target
        pt_sweep = sweep_parameter(
            strategy, "profit_target_pct", tickers, start_date, end_date,
            [0.25, 0.40, 0.50, 0.60, 0.75, 0.85],
        )
        results["sweeps"]["profit_target"] = [s.to_dict() for s in pt_sweep]

        # Find optimal
        if delta_sweep:
            best = max(delta_sweep, key=lambda s: s.expectancy)
            results["optimal_params"]["target_delta"] = best.value
            current = pm.get(strategy_key, "zero_dte_delta") if strategy_key in pm.strategies else None
            results["proposed_changes"].append({
                "strategy": strategy_key,
                "param": "zero_dte_delta",
                "value": best.value,
                "reason": (
                    f"Backtest optimal delta: {best.value} "
                    f"(expectancy=${best.expectancy:+.2f}/trade, "
                    f"win rate={best.win_rate:.1%}, N={best.n})"
                ),
            })

        if pt_sweep:
            best = max(pt_sweep, key=lambda s: s.expectancy)
            results["optimal_params"]["profit_target_pct"] = best.value
            results["proposed_changes"].append({
                "strategy": strategy_key,
                "param": "zero_dte_profit_target_pct",
                "value": best.value,
                "reason": (
                    f"Backtest optimal profit target: {best.value:.0%} "
                    f"(expectancy=${best.expectancy:+.2f}/trade)"
                ),
            })

    elif strategy == "WHEEL":
        delta_sweep = sweep_parameter(
            strategy, "target_delta", tickers, start_date, end_date,
            [-0.15, -0.20, -0.25, -0.30, -0.35, -0.40],
        )
        results["sweeps"]["delta"] = [s.to_dict() for s in delta_sweep]

        if delta_sweep:
            best = max(delta_sweep, key=lambda s: s.expectancy)
            results["optimal_params"]["target_delta_csp"] = best.value
            results["proposed_changes"].append({
                "strategy": strategy_key,
                "param": "target_delta_csp",
                "value": best.value,
                "reason": (
                    f"Backtest optimal CSP delta: {best.value} "
                    f"(expectancy=${best.expectancy:+.2f}/trade)"
                ),
            })

    return results


# ── Helpers ────────────────────────────────────────────────────────────────────


def _default_tickers(strategy: str) -> list[str]:
    """Default tickers per strategy."""
    if "0DTE" in strategy.upper():
        return ["SPY", "QQQ", "IWM"]
    elif strategy.upper() == "WHEEL":
        return ["AAPL", "MSFT", "NVDA"]
    return ["SPY"]


_PARAM_TO_CONFIG_MAP: dict[str, str] = {
    # 0DTE PUT
    "zero_dte_delta": "target_delta",
    "zero_dte_profit_target_pct": "profit_target_pct",
    "zero_dte_stop_loss_enabled": "stop_loss_enabled",
    "zero_dte_stop_loss_pct": "stop_loss_pct",
    "zero_dte_min_premium": "min_premium",
    # Wheel
    "target_delta_csp": "target_delta",
    "target_delta_cc": "target_delta",
    "target_dte_min": "dte_min",
    "target_dte_max": "dte_max",
    "min_premium": "min_premium",
    "profit_close_pct": "profit_target_pct",
}


def schema_param_to_config_param(schema_param: str) -> str:
    """Map a params_schema.json parameter name to a BacktestConfig field name."""
    return _PARAM_TO_CONFIG_MAP.get(schema_param, schema_param)


# ── CLI ────────────────────────────────────────────────────────────────────────


def main():
    """CLI entry point for backtest validator operations."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == "enrich":
        # Generate an enriched report
        lookback = int(sys.argv[2]) if len(sys.argv) > 2 else 30
        from self_improving.report import generate_report
        import asyncio

        print(f"Generating report with backtest enrichment (lookback={lookback}d)...")
        report = asyncio.run(generate_report())
        report = enrich_report(report, lookback)
        print(json.dumps(report, indent=2, default=str))

    elif cmd == "validate":
        # Validate LLM-proposed changes
        if len(sys.argv) < 3:
            print("Usage: backtest_validator validate '<json_changes>'")
            sys.exit(1)

        changes = json.loads(sys.argv[2])
        pm = ParamManager().load()

        for change in changes:
            param = change["param"]
            strategy = change["strategy"]
            proposed = change["value"]

            # Get current value from schema
            try:
                current = pm.get(strategy, param)
            except (KeyError, TypeError):
                current = proposed  # Can't determine — trust LLM

            config_param = schema_param_to_config_param(param)
            bt_strategy = "0DTE_PUT" if strategy == "zero_dte" else "WHEEL"

            print(f"\nValidating {strategy}.{param}: {current} → {proposed}")
            result = validate_change(bt_strategy, config_param, current, proposed)
            print(f"  {'✓ PASS' if result.passed else '✗ FAIL'}: {result.reason}")
            print(f"  Current exp: ${result.current_expectancy:+.2f}")
            print(f"  Proposed exp: ${result.proposed_expectancy:+.2f}")
            if result.best_backtest_value:
                print(f"  Best backtest value: {result.best_backtest_value} "
                      f"(exp=${result.best_backtest_expectancy:+.2f})")

    elif cmd == "optimize":
        # Find optimal params via backtest
        # Default was 0DTE_PUT; 0DTE is parked (see optimizer.PARKED_STRATEGIES).
        strategy = sys.argv[2] if len(sys.argv) > 2 else "WHEEL"
        lookback = int(sys.argv[3]) if len(sys.argv) > 3 else 60

        print(f"Optimizing {strategy} via backtest (lookback={lookback}d)...")
        result = find_optimal_params(strategy, lookback_days=lookback)
        print(json.dumps(result, indent=2, default=str))

    elif cmd == "prompt":
        # Generate LLM prompt section from backtest insights
        lookback = int(sys.argv[2]) if len(sys.argv) > 2 else 30
        from self_improving.report import generate_report
        import asyncio

        report = asyncio.run(generate_report())
        report = enrich_report(report, lookback)
        prompt = build_llm_context(report)
        print(prompt)

    else:
        print(f"Unknown command: {cmd}")
        print("Commands: enrich, validate, optimize, prompt")
        sys.exit(1)


if __name__ == "__main__":
    main()
