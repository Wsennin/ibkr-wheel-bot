"""
Self-Improving Module for IBKR Options Trading Bot.

Autonomous parameter optimization via LLM-driven feedback loops.
Architecture:

  1. PARAMS  — Versioned JSON schema with hard boundaries (params_schema.json)
  2. REPORT  — Structured daily performance dump for LLM analysis (report.py)
  3. OPTIMIZE — Apply LLM-suggested changes within boundaries (optimizer.py)
  4. AUDIT   — Full change history in isolated SQLite DB (schema.py)

All three strategy groups are managed independently:
  - zero_dte  : 0DTE PUT + CC engines (shared parameters)
  - wheel     : Wheel CSP → CC strategy on individual stocks

Key design decisions:
  - Separate SQLite DB — isolated from production PostgreSQL, zero risk
  - Auto-apply — changes written to params_schema.json immediately
  - Fully documented — every change logged with who, when, why, what
  - Per-strategy — each group has its own boundaries and history

Usage:
    from self_improving import ParamManager, apply_llm_changes, generate_report

    # View current params
    pm = ParamManager().load()
    print(pm.get_all("zero_dte"))

    # Apply an LLM-suggested change
    result = apply_llm_changes([{
        "strategy": "zero_dte",
        "param": "zero_dte_delta",
        "value": 0.15,
        "reason": "Increasing delta from 0.10→0.15 to boost premium capture"
    }])

    # Generate EOD report for LLM analysis
    report = await generate_report("2026-07-03")
"""

from self_improving.params import ParamManager, param_manager
from self_improving.optimizer import apply_llm_changes, format_change_summary
from self_improving.report import generate_report
from self_improving.bridge import apply_params_to_config, get_param
from self_improving.schema import init_db, DB_FILE

__all__ = [
    "ParamManager",
    "param_manager",
    "apply_llm_changes",
    "format_change_summary",
    "generate_report",
    "apply_params_to_config",
    "get_param",
    "init_db",
    "DB_FILE",
]
