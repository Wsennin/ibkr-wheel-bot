"""
Self-Improving Module — Strategy Parameter Manager

Loads, validates, and versions strategy parameters from the JSON schema.
Writes parameter changes to the SQLite audit trail.

Usage:
    from self_improving.params import ParamManager

    pm = ParamManager()
    pm.load()                              # load from params_schema.json
    pm.get("zero_dte", "zero_dte_delta")   # → 0.10
    pm.apply_change("zero_dte", "zero_dte_delta", 0.15,
                    reason="RSI oversold — increasing delta to capture more premium",
                    applied_by="llm-optimizer")
"""

import json
import logging
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from self_improving.schema import db as get_db, init_db
from self_improving.schema import DB_FILE

logger = logging.getLogger("self_improving.params")

SCHEMA_FILE = Path(__file__).parent / "params_schema.json"


class ParamManager:
    """
    Manages strategy parameters with versioning and boundary enforcement.

    The schema file (params_schema.json) is the source of truth for current
    values and boundaries. Every change is versioned in SQLite.

    Auto-apply mode: changes are written to the JSON immediately.
    Every change is fully documented (who, when, why, what).
    """

    def __init__(self):
        self._schema: dict = {}
        self._strategies: dict[str, dict] = {}

    # ── Load / Save ──────────────────────────────────────

    def load(self) -> "ParamManager":
        """Load params from the JSON schema file."""
        init_db()
        raw = json.loads(SCHEMA_FILE.read_text())
        self._schema = raw
        self._strategies = raw.get("strategies", {})
        logger.info("Loaded schema v%s — strategies: %s",
                     raw.get("version"), ", ".join(self._strategies.keys()))
        return self

    def save_schema(self) -> None:
        """Write current params back to the JSON schema file."""
        SCHEMA_FILE.write_text(json.dumps(self._schema, indent=2) + "\n")
        logger.info("Schema saved to %s", SCHEMA_FILE)

    # ── Accessors ────────────────────────────────────────

    @property
    def version(self) -> int:
        return self._schema.get("version", 0)

    @property
    def strategies(self) -> list[str]:
        return list(self._strategies.keys())

    def get(self, strategy: str, param: str) -> Any:
        """Get a parameter's current value."""
        return self._strategies[strategy]["params"][param]["value"]

    def get_all(self, strategy: str) -> dict[str, Any]:
        """Get all parameter values for a strategy as a flat dict."""
        return {k: v["value"] for k, v in self._strategies[strategy]["params"].items()}

    def get_boundaries(self, strategy: str, param: str) -> tuple[Optional[float], Optional[float]]:
        """Get (min, max) boundaries for a parameter."""
        p = self._strategies[strategy]["params"][param]
        return p.get("min"), p.get("max")

    def get_param_meta(self, strategy: str, param: str) -> dict:
        """Get full metadata for a parameter (value, type, min, max, description)."""
        return dict(self._strategies[strategy]["params"][param])

    # ── Validation ───────────────────────────────────────

    def validate_change(self, strategy: str, param: str, new_value: Any) -> tuple[bool, str]:
        """
        Check if a parameter change is within allowed boundaries.
        Returns (valid: bool, message: str).
        """
        if strategy not in self._strategies:
            return False, f"Unknown strategy '{strategy}'. Known: {self.strategies}"

        params = self._strategies[strategy]["params"]
        if param not in params:
            return False, f"Unknown parameter '{param}' in strategy '{strategy}'"

        meta = params[param]
        ptype = meta["type"]
        old_value = meta["value"]

        # Type coercion
        try:
            if ptype == "float":
                new_value = float(new_value)
            elif ptype == "int":
                new_value = int(new_value)
            elif ptype == "bool":
                if isinstance(new_value, str):
                    new_value = new_value.lower() in ("true", "1", "yes")
                new_value = bool(new_value)
            elif ptype == "time":
                # Validate HH:MM format
                parts = str(new_value).split(":")
                if len(parts) != 2:
                    return False, f"Time must be HH:MM format, got '{new_value}'"
                hour, minute = int(parts[0]), int(parts[1])
                if not (0 <= hour <= 23 and 0 <= minute <= 59):
                    return False, f"Invalid time '{new_value}'"
                new_value = f"{hour:02d}:{minute:02d}"
        except (ValueError, TypeError, AttributeError):
            return False, f"Cannot convert '{new_value}' to {ptype}"

        # Boundary check (only for numeric types)
        if ptype in ("float", "int") and meta.get("min") is not None:
            if new_value < meta["min"]:
                return False, (
                    f"{param} = {new_value} is below minimum {meta['min']} "
                    f"(current: {old_value})"
                )
            if new_value > meta["max"]:
                return False, (
                    f"{param} = {new_value} is above maximum {meta['max']} "
                    f"(current: {old_value})"
                )

        return True, f"Valid change: {param} {old_value} → {new_value}"

    # ── Apply ────────────────────────────────────────────

    def apply_change(
        self,
        strategy: str,
        param: str,
        new_value: Any,
        reason: str,
        applied_by: str = "llm-optimizer",
    ) -> dict:
        """
        Apply a parameter change: validate, update schema, version in DB, log.
        Returns a result dict with status and details.

        Auto-apply mode: the change is written to params_schema.json immediately.
        Full audit trail recorded in SQLite.
        """
        # Validate
        valid, msg = self.validate_change(strategy, param, new_value)
        if not valid:
            logger.warning("REJECTED: %s", msg)
            return {"status": "rejected", "strategy": strategy, "param": param,
                    "reason": msg}

        # Get old value
        meta = self._strategies[strategy]["params"][param]
        old_value = meta["value"]
        ptype = meta["type"]

        # Coerce type
        if ptype == "float":
            new_value = float(new_value)
        elif ptype == "int":
            new_value = int(new_value)
        elif ptype == "bool":
            if isinstance(new_value, str):
                new_value = new_value.lower() in ("true", "1", "yes")
            new_value = bool(new_value)

        # Apply to schema
        old_version = self._schema["version"]
        meta["value"] = new_value
        self._schema["version"] = old_version + 1
        self._schema["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._schema["updated_by"] = applied_by
        self._schema["change_reason"] = reason

        # Write schema file (auto-apply)
        self.save_schema()

        # Record in DB
        boundaries = {"min": meta.get("min"), "max": meta.get("max")}
        with get_db() as conn:
            conn.execute("""
                INSERT INTO param_versions
                    (version, strategy, params_json, applied_at, applied_by,
                     reason, parent_version, diff_summary)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                self._schema["version"],
                strategy,
                json.dumps({param: {"old": old_value, "new": new_value, "boundaries": boundaries}}),
                datetime.now(timezone.utc).isoformat(),
                applied_by,
                reason,
                old_version,
                f"{strategy}.{param}: {old_value} → {new_value}",
            ))

            conn.execute("""
                INSERT INTO param_changes
                    (change_at, strategy, param_name, old_value, new_value,
                     boundaries, reason)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                datetime.now(timezone.utc).isoformat(),
                strategy,
                param,
                str(old_value),
                str(new_value),
                json.dumps(boundaries),
                reason,
            ))

        logger.info("APPLIED: %s.%s %s → %s (v%d→v%d, %s)",
                     strategy, param, old_value, new_value,
                     old_version, self._schema["version"], applied_by)

        return {
            "status": "applied",
            "strategy": strategy,
            "param": param,
            "old_value": old_value,
            "new_value": new_value,
            "version": self._schema["version"],
            "previous_version": old_version,
            "reason": reason,
            "boundaries": boundaries,
            "description": meta.get("description", ""),
        }

    # ── History ──────────────────────────────────────────

    def get_history(self, strategy: str, limit: int = 20) -> list[dict]:
        """Get recent parameter change history for a strategy."""
        with get_db() as conn:
            rows = conn.execute("""
                SELECT * FROM param_changes
                WHERE strategy = ?
                ORDER BY change_at DESC
                LIMIT ?
            """, (strategy, limit)).fetchall()
        return [dict(r) for r in rows]

    def get_version_history(self, strategy: str, limit: int = 10) -> list[dict]:
        """Get recent version history for a strategy."""
        with get_db() as conn:
            rows = conn.execute("""
                SELECT * FROM param_versions
                WHERE strategy = ?
                ORDER BY applied_at DESC
                LIMIT ?
            """, (strategy, limit)).fetchall()
        return [dict(r) for r in rows]

    # ── Diff ─────────────────────────────────────────────

    def diff_from_defaults(self, strategy: str) -> list[dict]:
        """
        Compare current params against a fresh load of the schema.
        Useful for showing what's been changed since baseline.
        """
        # Load a fresh copy
        fresh = json.loads(SCHEMA_FILE.read_text())
        current = self._strategies[strategy]["params"]
        diffs = []
        for key, meta in current.items():
            # We can't know the "original" default without a separate baseline,
            # so this compares against what's in the file right now.
            # The param_versions table is the actual source of truth for history.
            diffs.append({
                "param": key,
                "value": meta["value"],
                "type": meta["type"],
                "boundaries": {"min": meta.get("min"), "max": meta.get("max")},
            })
        return diffs


# Singleton
param_manager = ParamManager()
