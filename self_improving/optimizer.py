"""
Self-Improving Module — Parameter Optimizer

Accepts LLM-suggested parameter changes, validates against schema boundaries,
applies them immediately (auto-apply mode), and records full audit trail.

Usage (from Python — e.g. from a scheduled LLM analysis job):
    from self_improving.optimizer import apply_llm_changes

    result = apply_llm_changes([
        {"strategy": "zero_dte", "param": "zero_dte_delta", "value": 0.15,
         "reason": "Win rate 49% — increasing delta from 0.10→0.15 to capture more premium"},
        {"strategy": "wheel", "param": "target_delta_csp", "value": 0.35,
         "reason": "Assignment rate too low at 0.30, targeting higher premium"},
    ])

    # Returns: {"applied": 2, "rejected": 0, "details": [...]}

Usage (from CLI):
    python -m self_improving.optimizer --apply '[
        {"strategy":"zero_dte","param":"zero_dte_delta","value":0.15,"reason":"..."}
    ]'
"""

import json
import logging
import sys
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from config import settings
from self_improving.params import ParamManager

logger = logging.getLogger("self_improving.optimizer")
LOCAL_TZ = ZoneInfo(settings.local_timezone)

#: Strategies whose params are frozen because the engine is parked. Changes
#: targeting one are rejected before the backtest gate, which is the point:
#: validating a change costs a 30-day sweep plus the LLM call that proposed it.
#: The schema block is kept so the values stay readable and the config<->schema
#: consistency test keeps passing; it is simply not a tuning target.
#: Unpark by removing the entry here and flipping ZERO_DTE_ENABLED.
PARKED_STRATEGIES = frozenset({"zero_dte"})


def apply_llm_changes(
    changes: list[dict[str, Any]],
    applied_by: str = "llm-optimizer",
    validate_with_backtest: bool = True,
) -> dict:
    """
    Apply a batch of LLM-suggested parameter changes.

    Each change dict must have:
        strategy:   'zero_dte' or 'wheel'
        param:      parameter name (e.g., 'zero_dte_delta')
        value:      new value (within boundaries)
        reason:     human-readable reason for the change

    Auto-apply mode: every valid change is written to params_schema.json
    immediately and recorded in the SQLite audit trail.

    When validate_with_backtest=True:
        Before applying, each change is backtest-validated. The backtest
        compares current vs proposed parameter value over recent history.
        Changes that don't improve expectancy are rejected with evidence.
        This is the PRIMARY safeguard against LLM hallucinations — the
        backtest provides objective evidence before any live param change.

    Returns:
        {
            "applied": 2,
            "rejected": 0,
            "validated_via_backtest": 1,  # how many passed backtest validation
            "rejected_by_backtest": 1,    # how many failed backtest validation
            "details": [
                {"status": "applied", "param": "zero_dte_delta", ...},
                {"status": "rejected_by_backtest", "param": "...", "backtest_reason": "..."},
            ]
        }
    """
    pm = ParamManager().load()
    results = []
    applied_count = 0
    rejected_count = 0
    validated_count = 0
    rejected_by_backtest = 0

    for change in changes:
        strategy = change.get("strategy", "")
        param = change.get("param", "")
        value = change.get("value")
        reason = change.get("reason", "No reason provided")

        if not strategy or not param or value is None:
            result = {"status": "rejected", "param": param,
                      "reason": "Missing strategy/param/value"}
            results.append(result)
            rejected_count += 1
            continue

        if strategy in PARKED_STRATEGIES:
            logger.info(
                "Rejecting %s.%s — strategy is parked, params are frozen.",
                strategy, param,
            )
            result = {"status": "rejected", "param": param,
                      "strategy": strategy,
                      "reason": f"Strategy '{strategy}' is parked — params frozen"}
            results.append(result)
            rejected_count += 1
            continue

        # ── Backtest validation gate ──────────────────────────────
        if validate_with_backtest:
            try:
                from self_improving.backtest_validator import (
                    validate_change, schema_param_to_config_param,
                )
                current_val = pm.get(strategy, param)
                config_param = schema_param_to_config_param(param)
                bt_strategy = "0DTE_PUT" if strategy == "zero_dte" else "WHEEL"

                validation = validate_change(
                    strategy=bt_strategy,
                    param=config_param,
                    current_value=current_val,
                    proposed_value=value,
                    lookback_days=30,
                    sweep_around=True,
                )

                if not validation.passed:
                    result = {
                        "status": "rejected_by_backtest",
                        "strategy": strategy,
                        "param": param,
                        "current_value": current_val,
                        "proposed_value": value,
                        "reason": reason,
                        "backtest_reason": validation.reason,
                        "current_expectancy": validation.current_expectancy,
                        "proposed_expectancy": validation.proposed_expectancy,
                        "best_backtest_value": validation.best_backtest_value,
                    }
                    results.append(result)
                    rejected_count += 1
                    rejected_by_backtest += 1
                    logger.warning(
                        "BACKTEST REJECTED %s.%s: %s → %s | %s",
                        strategy, param, current_val, value, validation.reason,
                    )
                    continue
                else:
                    validated_count += 1
                    logger.info(
                        "BACKTEST PASSED %s.%s: %s → %s | %s",
                        strategy, param, current_val, value, validation.reason,
                    )
            except Exception as e:
                # Backtest validation failed (missing data, etc.) —
                # don't block the change, just log and proceed
                logger.warning(
                    "Backtest validation skipped for %s.%s: %s — "
                    "applying change without backtest safety check",
                    strategy, param, e,
                )

        result = pm.apply_change(
            strategy=strategy,
            param=param,
            new_value=value,
            reason=reason,
            applied_by=applied_by,
        )

        results.append(result)
        if result["status"] == "applied":
            applied_count += 1
        else:
            rejected_count += 1

    summary = {
        "applied": applied_count,
        "rejected": rejected_count,
        "total": len(changes),
        "validated_via_backtest": validated_count,
        "rejected_by_backtest": rejected_by_backtest,
        "applied_at": datetime.now(LOCAL_TZ).isoformat(),
        "applied_by": applied_by,
        "details": results,
    }

    if applied_count > 0:
        logger.info("Applied %d/%d parameter changes (%d validated via backtest).",
                     applied_count, len(changes), validated_count)
    if rejected_count > 0:
        logger.warning("Rejected %d/%d parameter changes (%d by backtest).",
                       rejected_count, len(changes), rejected_by_backtest)
        for r in results:
            if r["status"] == "rejected":
                logger.warning("  REJECTED %s.%s: %s",
                               r.get("strategy", "?"), r.get("param", "?"),
                               r.get("reason", "unknown"))
            elif r["status"] == "rejected_by_backtest":
                logger.warning("  BACKTEST-REJECTED %s.%s: %s",
                               r.get("strategy", "?"), r.get("param", "?"),
                               r.get("backtest_reason", "unknown"))

    return summary


def format_change_summary(summary: dict) -> str:
    """Format the change summary for human readability (e.g., Telegram message)."""
    lines = []
    lines.append(f"Applied {summary['applied']}/{summary['total']} parameter changes"
                  f" ({summary.get('validated_via_backtest', 0)} validated via backtest):")

    for detail in summary.get("details", []):
        if detail["status"] == "applied":
            lines.append(
                f"  ✓ {detail['strategy']}.{detail['param']}: "
                f"{detail['old_value']} → {detail['new_value']}"
            )
            lines.append(f"    Reason: {detail['reason']}")
            if detail.get("description"):
                lines.append(f"    Context: {detail['description']}")
        elif detail["status"] == "rejected_by_backtest":
            lines.append(
                f"  ✗ BACKTEST-REJECTED {detail['strategy']}.{detail['param']}: "
                f"{detail['current_value']} → {detail['proposed_value']}"
            )
            lines.append(f"    LLM reason: {detail.get('reason', '?')}")
            lines.append(f"    Backtest: {detail['backtest_reason']}")
            if detail.get("best_backtest_value"):
                lines.append(
                    f"    Best backtest value: {detail['best_backtest_value']} "
                    f"(exp=${detail.get('proposed_expectancy', 0):+.2f})"
                )
        else:
            lines.append(
                f"  ✗ REJECTED {detail.get('strategy','?')}.{detail.get('param','?')}: "
                f"{detail.get('reason', 'unknown')}"
            )

    if summary["rejected"] > 0:
        bt_rejected = summary.get("rejected_by_backtest", 0)
        other_rejected = summary["rejected"] - bt_rejected
        parts = []
        if bt_rejected > 0:
            parts.append(f"{bt_rejected} by backtest validation")
        if other_rejected > 0:
            parts.append(f"{other_rejected} by schema boundary")
        lines.append(f"\n{summary['rejected']} change(s) rejected — {', '.join(parts)}.")

    return "\n".join(lines)


def main():
    """CLI entry point for applying changes from JSON."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if len(sys.argv) < 2:
        print(__doc__)
        print("Usage: python -m self_improving.optimizer --apply '<json_array>'")
        print("       python -m self_improving.optimizer --history zero_dte")
        sys.exit(1)

    if sys.argv[1] == "--apply" and len(sys.argv) >= 3:
        # Check for --no-validate flag (anywhere after --apply)
        validate = "--no-validate" not in sys.argv
        changes_json = sys.argv[2] if sys.argv[2] != "--no-validate" else sys.argv[3]
        try:
            changes = json.loads(changes_json)
        except json.JSONDecodeError as e:
            print(f"Invalid JSON: {e}")
            sys.exit(1)

        summary = apply_llm_changes(changes, validate_with_backtest=validate)
        print(format_change_summary(summary))
        print()
        print(json.dumps(summary, indent=2, default=str))

    elif sys.argv[1] == "--history" and len(sys.argv) >= 3:
        pm = ParamManager().load()
        strategy = sys.argv[2]
        history = pm.get_history(strategy)
        print(json.dumps(history, indent=2, default=str))

    elif sys.argv[1] == "--params":
        pm = ParamManager().load()
        strategy = sys.argv[2] if len(sys.argv) >= 3 else None
        if strategy:
            print(json.dumps(pm.get_all(strategy), indent=2, default=str))
        else:
            for s in pm.strategies:
                print(f"\n=== {s} ===")
                print(json.dumps(pm.get_all(s), indent=2, default=str))

    else:
        print(f"Unknown command: {sys.argv[1]}")
        sys.exit(1)


if __name__ == "__main__":
    main()
