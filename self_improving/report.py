"""
Self-Improving Module — Structured Performance Report

Dumps a machine-readable JSON report of today's trading activity
designed for LLM analysis and parameter optimization.

Usage (inside Docker container or host — auto-connects to DB):
    python -m self_improving.report              # today, stdout
    python -m self_improving.report 2026-07-02   # specific date
    python -m self_improving.report --json-file /tmp/report.json

From cron:
    docker exec wheel_engine python -m self_improving.report
"""

import asyncio
import json
import logging
import sys
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo


PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import settings
from self_improving.params import ParamManager

logger = logging.getLogger("self_improving.report")

LOCAL_TZ = ZoneInfo(settings.local_timezone)


async def _ensure_db_connected() -> None:
    """Ensure the DB pool is initialized (idempotent)."""
    from db.connection import db as _db

    if _db.pool is None:
        await _db.connect()


async def _load_performance_metrics() -> dict:
    """
    Load performance metrics using the existing reporting module.
    Runs inside the Docker container with DB + IBKR access.
    """
    metrics = {"zero_dte_put": None, "zero_dte_cc": None,
               "wheel": None, "exposure": None, "errors": []}

    # ── Zero DTE Performance ──
    try:
        from reporting.performance import (
            get_put_performance,
            get_cc_performance,
            get_wheel_performance,
        )
        put = await get_put_performance(None)
        cc = await get_cc_performance(None)
        metrics["zero_dte_put"] = asdict(put)
        metrics["zero_dte_cc"] = asdict(cc)
    except Exception as e:
        metrics["errors"].append(f"zero_dte performance: {e}")
        logger.warning("Zero DTE performance load failed: %s", e)

    # ── Wheel Performance ──
    try:
        from reporting.performance import get_wheel_performance
        wheel = await get_wheel_performance(None)
        metrics["wheel"] = asdict(wheel)
    except Exception as e:
        metrics["errors"].append(f"wheel performance: {e}")
        logger.warning("Wheel performance load failed: %s", e)

    # ── Exposure ──
    try:
        from reporting.exposure import get_wheel_exposure
        exposure = await get_wheel_exposure()
        metrics["exposure"] = asdict(exposure)
    except Exception as e:
        metrics["errors"].append(f"exposure: {e}")
        logger.warning("Exposure load failed: %s", e)

    return metrics


async def _load_db_trade_summary(report_date: str) -> dict:
    """Load today's trade counts directly from PostgreSQL."""
    try:
        from db.connection import db as pg_db
        from datetime import date as date_cls, datetime as datetime_cls

        parsed_date = date_cls.fromisoformat(report_date)
        start_dt = datetime_cls.fromisoformat(f"{report_date}T00:00:00+03:00")
        end_dt = datetime_cls.fromisoformat(f"{report_date}T23:59:59+03:00")

        # Zero DTE PUT
        put_rows = await pg_db.run_query(
            """SELECT status, COUNT(*) as cnt, COALESCE(SUM(pnl), 0) as total_pnl
               FROM zero_dte_log WHERE trade_date = $1 GROUP BY status""",
            parsed_date,
        )

        # Zero DTE CC
        cc_rows = await pg_db.run_query(
            """SELECT status, COUNT(*) as cnt, COALESCE(SUM(pnl), 0) as total_pnl
               FROM zero_dte_cc_log WHERE trade_date = $1 GROUP BY status""",
            parsed_date,
        )

        # Wheel campaigns opened today
        wheel_rows = await pg_db.run_query(
            """SELECT status, COUNT(*) as cnt
               FROM campaigns
               WHERE started_at >= $1 AND started_at <= $2
               GROUP BY status""",
            start_dt, end_dt,
        )

        return {
            "zero_dte_put": [dict(r) for r in put_rows],
            "zero_dte_cc": [dict(r) for r in cc_rows],
            "wheel": [dict(r) for r in wheel_rows],
        }
    except Exception as e:
        logger.warning("DB trade query failed: %s", e)
        return {"error": str(e)}


async def generate_report(report_date: Optional[str] = None) -> dict:
    """
    Generate a structured performance report for LLM analysis.

    Args:
        report_date: 'YYYY-MM-DD' or None for today.
    """
    if report_date is None:
        report_date = date.today().isoformat()

    # Ensure DB is connected (no-op if already connected in Docker)
    await _ensure_db_connected()

    # Load active parameters
    pm = ParamManager().load()

    # Load performance metrics (async — needs DB + IBKR)
    perf = await _load_performance_metrics()

    # Load DB trade summary
    db_trades = await _load_db_trade_summary(report_date)

    # Load parameter change history from self-improving SQLite
    param_history = {
        "zero_dte": pm.get_history("zero_dte", limit=10),
        "wheel": pm.get_history("wheel", limit=10),
    }
    version_history = {
        "zero_dte": pm.get_version_history("zero_dte", limit=5),
        "wheel": pm.get_version_history("wheel", limit=5),
    }

    # Current active params
    active_params = {
        "zero_dte": pm.get_all("zero_dte"),
        "wheel": pm.get_all("wheel"),
    }

    # Current param boundaries (what the LLM can adjust within)
    param_boundaries = {}
    for strategy in ["zero_dte", "wheel"]:
        param_boundaries[strategy] = {}
        for key in active_params[strategy]:
            lo, hi = pm.get_boundaries(strategy, key)
            param_boundaries[strategy][key] = {"min": lo, "max": hi}

    # Build recommendations-needed list — prompts for the LLM.
    # A parked strategy contributes no prompts: its performance numbers are
    # still reported below (the history stays worth reading), but asking the
    # LLM to tune an engine that will never trade again is the resource burn
    # the park exists to stop. `apply_llm_changes` would reject the answer
    # anyway; this saves the round trip.
    from self_improving.optimizer import PARKED_STRATEGIES

    recommendations_needed = []
    put = perf.get("zero_dte_put")
    if ("zero_dte" not in PARKED_STRATEGIES
            and put and isinstance(put, dict) and put.get("n", 0) > 0):
        recommendations_needed.append({
            "strategy": "zero_dte",
            "engine": "put",
            "prompt": (
                f"Analyze 0DTE PUT performance: {put['n']} trades, "
                f"{put['winners']}W/{put['losers']}L/{put.get('scratches',0)}S, "
                f"P&L=${put.get('total_net_pnl', 0):.2f}, "
                f"expectancy=${put.get('expectancy', 0):.2f}/trade. "
                f"Current params: delta={active_params['zero_dte']['zero_dte_delta']}, "
                f"profit_target={active_params['zero_dte']['zero_dte_profit_target_pct']}, "
                f"stop_loss_enabled={active_params['zero_dte']['zero_dte_stop_loss_enabled']}. "
                f"Suggest parameter adjustments within schema boundaries."
            ),
        })

    cc = perf.get("zero_dte_cc")
    if ("zero_dte" not in PARKED_STRATEGIES
            and cc and isinstance(cc, dict) and cc.get("n", 0) > 0):
        recommendations_needed.append({
            "strategy": "zero_dte",
            "engine": "cc",
            "prompt": (
                f"Analyze 0DTE CC performance: {cc['n']} trades, "
                f"{cc['winners']}W/{cc['losers']}L/{cc.get('scratches',0)}S, "
                f"P&L=${cc.get('total_net_pnl', 0):.2f}. "
                f"Suggest parameter adjustments."
            ),
        })

    wheel = perf.get("wheel")
    if wheel and isinstance(wheel, dict) and wheel.get("n", 0) > 0:
        recommendations_needed.append({
            "strategy": "wheel",
            "engine": "csp_cc",
            "prompt": (
                f"Analyze Wheel performance: {wheel['n']} campaigns, "
                f"{wheel['winners']}W/{wheel['losers']}L, "
                f"P&L=${wheel.get('total_net_pnl', 0):.2f}, "
                f"expectancy=${wheel.get('expectancy', 0):.2f}/trade. "
                f"Current: delta_csp={active_params['wheel']['target_delta_csp']}, "
                f"delta_cc={active_params['wheel']['target_delta_cc']}, "
                f"dte={active_params['wheel']['target_dte_min']}-{active_params['wheel']['target_dte_max']}. "
                f"Suggest parameter adjustments."
            ),
        })

    # Orphan detection — always included so the LLM knows data integrity status
    exposure = perf.get("exposure")
    ibkr_unavailable = False
    if exposure and isinstance(exposure, dict):
        ibkr_unavailable = exposure.get("ibkr_unavailable", False)
        if ibkr_unavailable:
            recommendations_needed.insert(0, {
                "strategy": "wheel",
                "engine": "reconciliation",
                "priority": "WARNING",
                "prompt": (
                    "IBKR connection unavailable — could not verify IBKR positions "
                    "against DB campaigns. Orphan detection SKIPPED. "
                    "Run this report inside Docker (docker exec wheel_engine) to "
                    "get full IBKR position data."
                ),
            })
        else:
            orphans = exposure.get("orphaned_campaigns", 0)
            orphan_tickers = exposure.get("orphaned_tickers", [])
            if orphans > 0:
                recommendations_needed.insert(0, {
                    "strategy": "wheel",
                    "engine": "reconciliation",
                    "priority": "CRITICAL",
                    "prompt": (
                        f"{orphans} orphaned campaigns detected — ACTIVE in DB but flat in IBKR. "
                        f"Tickers: {', '.join(orphan_tickers[:8])}. "
                        f"Reconciliation needed before trusting wheel realized P&L."
                    ),
                })
            else:
                # Explicitly confirm clean state — the LLM needs this signal
                # to know it can trust wheel performance data
                recommendations_needed.insert(0, {
                    "strategy": "wheel",
                    "engine": "reconciliation",
                    "priority": "OK",
                    "prompt": (
                        "Orphaned campaigns check: 0 — all ACTIVE DB campaigns "
                        "have matching IBKR positions. Wheel realized P&L data is trustworthy."
                    ),
                })

    return {
        "report_date": report_date,
        "generated_at": datetime.now(LOCAL_TZ).isoformat(),
        "schema_version": pm.version,
        "data_integrity": {
            "orphaned_campaigns": (
                None if ibkr_unavailable
                else (exposure.get("orphaned_campaigns", 0) if (exposure and isinstance(exposure, dict)) else None)
            ),
            "orphaned_tickers": (
                [] if ibkr_unavailable
                else (exposure.get("orphaned_tickers", []) if (exposure and isinstance(exposure, dict)) else [])
            ),
            "clean": (
                None if ibkr_unavailable
                else ((exposure.get("orphaned_campaigns", -1) == 0) if (exposure and isinstance(exposure, dict)) else None)
            ),
            "ibkr_unavailable": ibkr_unavailable,
        },
        "active_params": active_params,
        "param_boundaries": param_boundaries,
        "performance": perf,
        "db_trade_summary": db_trades,
        "param_change_history": param_history,
        "version_history": version_history,
        "recommendations_needed": recommendations_needed,
    }


def print_report(report_date: Optional[str] = None) -> None:
    """Print the report as formatted JSON to stdout."""
    report = asyncio.run(generate_report(report_date))
    print(json.dumps(report, indent=2, default=str))


def save_report_json(report_date: Optional[str] = None,
                     output_path: Optional[str] = None) -> None:
    """Save the report to a JSON file."""
    if report_date is None:
        report_date = date.today().isoformat()

    if output_path is None:
        reports_dir = PROJECT_ROOT / "reports" / "self_improving"
        reports_dir.mkdir(parents=True, exist_ok=True)
        output_path = reports_dir / f"{report_date}.json"

    report = asyncio.run(generate_report(report_date))
    Path(str(output_path)).write_text(json.dumps(report, indent=2, default=str))
    logger.info("Report saved to %s", output_path)
    print(f"Report saved to {output_path}")


def main():
    """CLI entry point."""
    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    report_date = None
    output_path = None

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--json-file" and i + 1 < len(args):
            output_path = args[i + 1]
            i += 2
        elif args[i] in ("--help", "-h"):
            print(__doc__)
            return
        else:
            report_date = args[i]
            i += 1

    if output_path:
        save_report_json(report_date, output_path)
    else:
        print_report(report_date)


if __name__ == "__main__":
    main()
