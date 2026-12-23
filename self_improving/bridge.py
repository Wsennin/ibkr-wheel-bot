"""
Self-Improving Module — Config Bridge

Maps parameters from params_schema.json to the live config.settings object
at engine startup. This is the wiring that makes self-improving params
actually control the trading engines.

The mapping is 1:1 — schema parameter keys match config.py attribute names.
For example:
    params_schema.json: zero_dte.params.zero_dte_delta = 0.10
    config.settings.zero_dte_delta = 0.10  (was set by env var)

The bridge runs early in main.py, BEFORE engines are started, so every
engine reads the schema-driven values.

Parameters that exist in the schema but NOT in config.py (newly added
params like risk.*, wheel.iv_rank_*, etc.) are added dynamically to
the settings object as plain attributes.

Usage:
    from self_improving.bridge import apply_params_to_config
    summary = apply_params_to_config()  # call once at startup
"""

import logging
from typing import Any

logger = logging.getLogger("self_improving.bridge")


def apply_params_to_config(dry_run: bool = False) -> dict:
    """
    Load params from params_schema.json and apply them to config.settings.

    Called once at engine startup, after config is loaded but before
    engines are initialized. All subsequent engine reads of settings.*
    will reflect the schema-driven values.

    Args:
        dry_run: If True, log what would change but don't apply.

    Returns:
        {
            "applied": 45,          # params successfully set on settings
            "skipped_new": 16,      # params in schema but not in config (added dynamically)
            "skipped_missing": 0,   # params referenced but not in schema
            "details": [
                {"param": "zero_dte_delta", "old": 0.10, "new": 0.10, "source": "schema", "changed": False},
                ...
            ]
        }
    """
    try:
        from self_improving.params import ParamManager
    except ImportError as e:
        logger.warning("ParamManager not available — skipping config bridge: %s", e)
        return {"applied": 0, "skipped_new": 0, "skipped_missing": 0,
                "details": [], "error": str(e)}

    try:
        from config import settings
    except ImportError as e:
        logger.warning("config.settings not available — cannot bridge params: %s", e)
        return {"applied": 0, "skipped_new": 0, "skipped_missing": 0,
                "details": [], "error": str(e)}

    pm = ParamManager().load()
    applied = 0
    skipped_new = 0
    skipped_missing = 0
    details: list[dict[str, Any]] = []

    # Flatten all strategy params into a single dict
    all_params: dict[str, Any] = {}
    for strategy in pm.strategies:
        all_params.update(pm.get_all(strategy))

    logger.info("Bridging %d params from schema v%d to config.settings ...",
                 len(all_params), pm.version)

    for param_name, schema_value in all_params.items():
        # Get current value from settings (may not exist for new params)
        old_value = getattr(settings, param_name, None)
        has_attr = hasattr(settings, param_name)

        if has_attr:
            # Existing config attribute — override with schema value
            if not dry_run:
                try:
                    setattr(settings, param_name, schema_value)
                except (TypeError, ValueError, AttributeError) as e:
                    logger.warning("Cannot set settings.%s = %s: %s",
                                   param_name, schema_value, e)
                    skipped_missing += 1
                    details.append({
                        "param": param_name,
                        "old": old_value,
                        "new": schema_value,
                        "source": "schema",
                        "changed": old_value != schema_value,
                        "error": str(e),
                    })
                    continue
            changed = old_value != schema_value
            details.append({
                "param": param_name,
                "old": old_value,
                "new": schema_value,
                "source": "schema",
                "changed": changed,
            })
            if changed:
                logger.info("  OVERRIDE settings.%s: %s → %s",
                            param_name, old_value, schema_value)
            applied += 1
        else:
            # New param — doesn't exist in config.py yet
            # Add it dynamically to the settings object
            if not dry_run:
                try:
                    object.__setattr__(settings, param_name, schema_value)
                except (TypeError, AttributeError) as e:
                    logger.warning("Cannot add settings.%s = %s: %s",
                                   param_name, schema_value, e)
                    skipped_missing += 1
                    details.append({
                        "param": param_name,
                        "old": None,
                        "new": schema_value,
                        "source": "schema",
                        "changed": True,
                        "added": True,
                        "error": str(e),
                    })
                    continue
            skipped_new += 1
            details.append({
                "param": param_name,
                "old": None,
                "new": schema_value,
                "source": "schema",
                "changed": True,
                "added": True,
            })
            logger.debug("  NEW settings.%s = %s (added dynamically)",
                         param_name, schema_value)

    logger.info("Config bridge complete: %d applied, %d new (dynamic), %d skipped",
                 applied, skipped_new, skipped_missing)

    return {
        "applied": applied,
        "skipped_new": skipped_new,
        "skipped_missing": skipped_missing,
        "details": details,
        "schema_version": pm.version,
    }


def get_param(param_name: str, default: Any = None) -> Any:
    """
    Get a single parameter value, checking schema first, then config.
    Use this in engine code for params that should be self-improving aware.

    Example:
        from self_improving.bridge import get_param
        delta = get_param("zero_dte_delta", 0.10)
    """
    try:
        from self_improving.params import ParamManager
        pm = ParamManager().load()
        for strategy in pm.strategies:
            params = pm.get_all(strategy)
            if param_name in params:
                return params[param_name]
    except ImportError:
        pass

    # Fall back to config
    try:
        from config import settings
        return getattr(settings, param_name, default)
    except ImportError:
        return default
