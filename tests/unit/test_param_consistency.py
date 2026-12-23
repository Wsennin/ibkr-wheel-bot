"""
Config and params_schema.json must agree on risk-critical parameters.

There are two paths to the same settings. The screener reads
`self_improving/params_schema.json` directly via `_schema_param`, falling back
to `settings`. The engines read `settings` after `bridge.apply_params_to_config()`
has copied the schema over it. So the schema wins wherever it defines a
parameter — and where it does NOT, the two paths can quietly disagree.

They already had: `max_positions` was 15 in the schema and 10 in config.py,
`target_delta_csp` 0.27 versus 0.30. Nothing failed; the screener and the engine
simply used different numbers. These tests exist so that stops being possible
without someone noticing.
"""

import json
from pathlib import Path

import pytest

from config import Settings

pytestmark = pytest.mark.unit

SCHEMA_FILE = Path(__file__).parent.parent.parent / "self_improving" / "params_schema.json"

#: Parameters where a config/schema disagreement changes risk, not just
#: behaviour. Deliberately an allowlist: most params live in exactly one place
#: and requiring both would be noise.
RISK_CRITICAL = [
    "max_positions",
    "target_delta_csp",
    "cash_reserve_pct",
    "wheel_max_position_pct",
    "wheel_min_stock_price",
    "wheel_max_stock_price",
]


def _schema_params() -> dict:
    schema = json.loads(SCHEMA_FILE.read_text())
    params = {}
    for strategy in schema.get("strategies", {}).values():
        params.update(strategy.get("params", {}))
    return params


@pytest.fixture(scope="module")
def schema_params():
    return _schema_params()


@pytest.fixture(scope="module")
def config_defaults():
    """Defaults declared on the Settings class, before .env or the bridge."""
    return {name: field.default for name, field in Settings.model_fields.items()}


class TestRiskCriticalParams:

    @pytest.mark.parametrize("name", RISK_CRITICAL)
    def test_param_exists_in_config(self, name, config_defaults):
        """The attribute must exist BEFORE the bridge runs.

        `_schema_param` falls through to `getattr(settings, name, default)`, and
        the engine reads `settings` directly. A schema-only param raises
        AttributeError in the engine and silently takes the literal default in
        the screener.
        """
        assert name in config_defaults, (
            f"{name} is in params_schema.json but has no config.py default"
        )

    @pytest.mark.parametrize("name", RISK_CRITICAL)
    def test_param_agrees_between_config_and_schema(self, name, schema_params,
                                                    config_defaults):
        if name not in schema_params:
            pytest.skip(f"{name} is config-only")

        schema_value = schema_params[name]["value"]
        config_value = config_defaults[name]

        assert float(schema_value) == pytest.approx(float(config_value)), (
            f"{name}: schema={schema_value} but config.py default={config_value}. "
            f"The schema wins at runtime, so the config default is a lie."
        )

    @pytest.mark.parametrize("name", RISK_CRITICAL)
    def test_schema_value_is_inside_its_own_bounds(self, name, schema_params):
        """`ParamManager.validate_change` rejects out-of-range values, so a
        schema whose current value is outside its own min/max cannot be tuned."""
        if name not in schema_params:
            pytest.skip(f"{name} is config-only")

        entry = schema_params[name]
        assert entry["min"] <= entry["value"] <= entry["max"], (
            f"{name}={entry['value']} outside [{entry['min']}, {entry['max']}]"
        )


class TestCapitalBudgetIsNotTunable:
    """The hard risk boundary must stay out of the optimizer's reach."""

    def test_wheel_max_capital_is_not_in_params_schema(self, schema_params):
        """It is a risk boundary, not a tunable.

        In the schema, an optimizer run could raise the account's hard cap.
        `_schema_param` reaches it through the settings fallback instead, so the
        screener still sees the right number.
        """
        assert "wheel_max_capital" not in schema_params

    def test_wheel_max_capital_has_a_config_default(self, config_defaults):
        assert config_defaults.get("wheel_max_capital") == 50_000.0

    def test_position_pct_cannot_be_tuned_past_the_whole_budget(self, schema_params):
        """A per-position cap at or above 1.0 would let one trade take the book."""
        assert schema_params["wheel_max_position_pct"]["max"] < 1.0


class TestDerivedLimitsAreCoherent:

    def test_the_price_ceiling_can_afford_at_least_one_strike(self, schema_params,
                                                              config_defaults):
        """The budget must buy at least one position, or the wheel never trades."""
        from strategy.wheel_capital import max_affordable_strike, per_position_cap

        cap = per_position_cap(
            config_defaults["wheel_max_capital"],
            schema_params["wheel_max_position_pct"]["value"],
        )
        min_price = schema_params["wheel_min_stock_price"]["value"]

        assert max_affordable_strike(cap) >= min_price, (
            "the per-position cap cannot afford even the cheapest allowed stock"
        )

    def test_max_positions_can_cover_the_implied_slots(self, schema_params,
                                                       config_defaults):
        """max_positions is a backstop; it must not bind before the budget does."""
        pct = schema_params["wheel_max_position_pct"]["value"]
        implied_slots = int(1 / pct)

        assert schema_params["max_positions"]["value"] >= implied_slots, (
            f"max_positions={schema_params['max_positions']['value']} binds before "
            f"the budget, which allows ~{implied_slots} positions"
        )
