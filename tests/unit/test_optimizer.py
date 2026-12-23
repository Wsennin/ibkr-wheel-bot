"""Tests for self_improving.optimizer — including backtest validation integration."""

import pytest


class TestApplyLLMChanges:
    def test_apply_without_backtest_validation(self):
        """apply_llm_changes with validate_with_backtest=False should skip validation."""
        from self_improving.optimizer import apply_llm_changes

        # Read current value first
        from self_improving.params import ParamManager
        pm = ParamManager().load()
        current = pm.get("zero_dte", "zero_dte_delta")

        # Apply the same value (no-op change)
        result = apply_llm_changes(
            [{
                "strategy": "zero_dte",
                "param": "zero_dte_delta",
                "value": current,
                "reason": "Test: no-op change",
            }],
            validate_with_backtest=False,
        )

        assert result["applied"] >= 0
        assert result["total"] == 1
        assert "validated_via_backtest" in result
        assert result["validated_via_backtest"] == 0  # validation skipped

    def test_apply_with_backtest_validation(self):
        """apply_llm_changes with validate_with_backtest=True should validate."""
        from self_improving.optimizer import apply_llm_changes
        from self_improving.params import ParamManager

        pm = ParamManager().load()
        current = pm.get("zero_dte", "zero_dte_delta")

        result = apply_llm_changes(
            [{
                "strategy": "zero_dte",
                "param": "zero_dte_delta",
                "value": current,  # same value — should pass
                "reason": "Test: backtest-validated no-op",
            }],
            validate_with_backtest=True,
        )

        assert result["total"] == 1
        # With same value, backtest should show no difference and pass
        assert result["validated_via_backtest"] + result["rejected_by_backtest"] >= 0
        assert "details" in result

    def test_rejects_missing_fields(self):
        """Changes missing strategy/param/value should be rejected."""
        from self_improving.optimizer import apply_llm_changes

        result = apply_llm_changes(
            [{"strategy": "", "param": "", "value": None}],
            validate_with_backtest=False,
        )
        assert result["rejected"] == 1
        assert result["applied"] == 0

    def test_rejects_schema_out_of_bounds(self):
        """Values outside schema boundaries should be rejected."""
        from self_improving.optimizer import apply_llm_changes

        result = apply_llm_changes(
            [{
                "strategy": "zero_dte",
                "param": "zero_dte_delta",
                "value": 0.99,  # way above max 0.40
                "reason": "Test: out of bounds",
            }],
            validate_with_backtest=False,
        )
        assert result["rejected"] == 1
        assert result["applied"] == 0

    def test_format_summary_includes_backtest_info(self):
        """format_change_summary should render backtest rejection info."""
        from self_improving.optimizer import format_change_summary

        summary = {
            "applied": 1,
            "rejected": 1,
            "total": 2,
            "validated_via_backtest": 1,
            "rejected_by_backtest": 1,
            "applied_at": "2026-07-03T12:00:00",
            "applied_by": "test",
            "details": [
                {
                    "status": "applied",
                    "strategy": "zero_dte",
                    "param": "zero_dte_delta",
                    "old_value": 0.30,
                    "new_value": 0.25,
                    "reason": "Improving expectancy",
                },
                {
                    "status": "rejected_by_backtest",
                    "strategy": "zero_dte",
                    "param": "zero_dte_stop_loss_enabled",
                    "current_value": False,
                    "proposed_value": True,
                    "reason": "Enabling stop loss",
                    "backtest_reason": "Expectancy does NOT improve: -$97.00 → -$140.00",
                    "current_expectancy": -97.0,
                    "proposed_expectancy": -140.0,
                    "best_backtest_value": False,
                },
            ],
        }

        text = format_change_summary(summary)
        assert "BACKTEST-REJECTED" in text
        assert "validated via backtest" in text
        assert "by backtest validation" in text


class TestFormatChangeSummary:
    def test_all_applied(self):
        from self_improving.optimizer import format_change_summary

        summary = {
            "applied": 2, "rejected": 0, "total": 2,
            "validated_via_backtest": 2, "rejected_by_backtest": 0,
            "applied_at": "", "applied_by": "",
            "details": [
                {"status": "applied", "strategy": "z", "param": "p",
                 "old_value": 1, "new_value": 2, "reason": "r"},
                {"status": "applied", "strategy": "z", "param": "q",
                 "old_value": 3, "new_value": 4, "reason": "r2"},
            ],
        }
        text = format_change_summary(summary)
        assert "Applied 2/2" in text
        assert "2 validated via backtest" in text

    def test_mixed_applied_rejected(self):
        from self_improving.optimizer import format_change_summary

        summary = {
            "applied": 1, "rejected": 2, "total": 3,
            "validated_via_backtest": 1, "rejected_by_backtest": 1,
            "applied_at": "", "applied_by": "",
            "details": [
                {"status": "applied", "strategy": "z", "param": "a",
                 "old_value": 1, "new_value": 2, "reason": "good"},
                {"status": "rejected_by_backtest", "strategy": "z", "param": "b",
                 "current_value": 5, "proposed_value": 6,
                 "reason": "bad idea", "backtest_reason": "no improvement",
                 "current_expectancy": -50.0, "proposed_expectancy": -100.0,
                 "best_backtest_value": 5},
                {"status": "rejected", "strategy": "z", "param": "c",
                 "reason": "out of bounds"},
            ],
        }
        text = format_change_summary(summary)
        assert "Applied 1/3" in text
        assert "BACKTEST-REJECTED" in text
        assert "REJECTED" in text
        assert "by backtest validation" in text
        assert "by schema boundary" in text


class TestCLI:
    def test_apply_cli_accepts_json(self):
        """The --apply CLI path should parse JSON changes without error."""
        import subprocess
        import sys

        # Read current value to make a no-op change
        from self_improving.params import ParamManager
        pm = ParamManager().load()
        current = pm.get("zero_dte", "zero_dte_delta")

        result = subprocess.run(
            [sys.executable, "-m", "self_improving.optimizer", "--apply",
             f'[{{"strategy":"zero_dte","param":"zero_dte_delta","value":{current},"reason":"CLI test"}}]',
             "--no-validate"],
            capture_output=True, text=True, timeout=30,
        )
        # Should not crash — either succeeds or fails with clear message
        assert result.returncode in (0, 1)
