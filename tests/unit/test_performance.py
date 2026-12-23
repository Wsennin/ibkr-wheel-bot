"""
Unit tests for reporting/performance.py — the strategy-agnostic metrics engine.

Tests cover:
- _compute_metrics with various P&L distributions
- ASSIGNED exclusion (positive pnl = excluded, negative = included)
- FROZEN exclusion
- Scratch separation
- Low-confidence flagging
- Edge cases: empty, single trade, all wins, all losses
- Derived metrics (expectancy, W/L ratio, breakeven, ROC)
"""

import pytest
from reporting.performance import _compute_metrics, PerformanceMetrics


def _make_rows(pnl_values: list[tuple[float, str]]) -> list[dict]:
    """Build synthetic trade rows from (pnl, status) pairs."""
    return [{"status": status, "pnl": pnl} for pnl, status in pnl_values]


# ── Basic _compute_metrics ────────────────────────────────────────────────────


class TestComputeMetrics:
    """Test _compute_metrics core logic."""

    def test_all_winners(self):
        """All positive P&L — 100% win rate, no losers."""
        rows = _make_rows([(100.0, "PROFIT_TAKEN"), (50.0, "EOD_CLOSED"), (25.0, "PROFIT_TAKEN")])
        m = _compute_metrics("0DTE_PUT", 30, rows, 30000.0)

        assert m.n == 3
        assert m.winners == 3
        assert m.losers == 0
        assert m.scratches == 0
        assert m.winners_pnl == 175.0
        assert m.losers_pnl == 0.0
        assert m.total_net_pnl == 175.0
        assert m.avg_win == pytest.approx(58.33, rel=1e-2)
        assert m.avg_loss_magnitude == 0.0
        assert m.win_rate == 1.0
        assert m.expectancy == pytest.approx(58.33, rel=1e-2)
        assert m.win_loss_ratio == 0.0  # no losers
        assert m.breakeven_win_rate == 0.0
        assert m.largest_loss == 0.0

    def test_all_losers(self):
        """All negative P&L — 0% win rate."""
        rows = _make_rows([(-100.0, "STOP_LOSS"), (-50.0, "EOD_CLOSED")])
        m = _compute_metrics("0DTE_PUT", 30, rows, 10000.0)

        assert m.n == 2
        assert m.winners == 0
        assert m.losers == 2
        assert m.scratches == 0
        assert m.winners_pnl == 0.0
        assert m.losers_pnl == -150.0
        assert m.total_net_pnl == -150.0
        assert m.avg_win == 0.0
        assert m.avg_loss_magnitude == 75.0
        assert m.win_rate == 0.0
        assert m.expectancy == -75.0
        assert m.largest_loss == -100.0
        assert m.low_confidence is True  # only 2 losers

    def test_mixed_with_scratches(self):
        """Winners, losers, and scratches — scratches excluded from win rate."""
        rows = _make_rows([
            (200.0, "PROFIT_TAKEN"),
            (100.0, "PROFIT_TAKEN"),
            (-75.0, "STOP_LOSS"),
            (-125.0, "EOD_CLOSED"),
            (0.0, "EOD_CLOSED"),
            (0.0, "PROFIT_TAKEN"),
        ])
        m = _compute_metrics("0DTE_PUT", 30, rows, 50000.0)

        assert m.n == 4  # winners + losers only
        assert m.winners == 2
        assert m.losers == 2
        assert m.scratches == 2
        assert m.win_rate == 0.5  # 2 / (2+2)
        assert m.total_net_pnl == 100.0  # 300 - 200
        assert m.avg_win == 150.0
        assert m.avg_loss_magnitude == 100.0
        assert m.expectancy == pytest.approx(25.0)  # 0.5*150 - 0.5*100
        assert m.win_loss_ratio == 1.5
        assert m.breakeven_win_rate == pytest.approx(0.4)  # 1/(1+1.5)
        assert m.largest_loss == -125.0

    def test_empty_rows(self):
        """No rows at all — all zeros, low confidence."""
        m = _compute_metrics("0DTE_PUT", 30, [], 0.0)

        assert m.n == 0
        assert m.winners == 0
        assert m.losers == 0
        assert m.scratches == 0
        assert m.total_net_pnl == 0.0
        assert m.win_rate == 0.0
        assert m.expectancy == 0.0
        assert m.largest_loss == 0.0
        assert m.low_confidence is True

    def test_single_winner(self):
        """Single winning trade — no losers, W/L ratio should be N/A."""
        rows = _make_rows([(45.0, "PROFIT_TAKEN")])
        m = _compute_metrics("0DTE_CC", 30, rows, 5000.0)

        assert m.n == 1
        assert m.win_rate == 1.0
        assert m.expectancy == 45.0
        assert m.win_loss_ratio == 0.0
        assert m.low_confidence is True  # only 1 trade

    def test_roc_computation(self):
        """ROC annualized = total_pnl / capital * 252 / days."""
        rows = _make_rows([(500.0, "PROFIT_TAKEN"), (-200.0, "STOP_LOSS")])
        m = _compute_metrics("0DTE_PUT", 30, rows, 50000.0)

        assert m.total_net_pnl == 300.0
        # roc_window = 300 / 50000 = 0.006
        # roc_annualized = 0.006 * 252 / 30 = 0.0504
        assert m.roc_annualized == pytest.approx(0.0504, rel=1e-3)

    def test_roc_zero_for_alltime(self):
        """All-time window (period_days=None) → ROC = 0."""
        rows = _make_rows([(500.0, "PROFIT_TAKEN")])
        m = _compute_metrics("0DTE_PUT", None, rows, 50000.0)
        assert m.roc_annualized == 0.0

    def test_largest_loss_from_losers_only(self):
        """Largest loss = min of loser P&Ls, not all P&Ls."""
        rows = _make_rows([(500.0, "PROFIT_TAKEN"), (-50.0, "STOP_LOSS"), (-300.0, "EOD_CLOSED"), (-10.0, "STOP_LOSS")])
        m = _compute_metrics("0DTE_PUT", 30, rows, 40000.0)

        assert m.largest_loss == -300.0
        assert m.losers == 3


# ── ASSIGNED / FROZEN Filtering ───────────────────────────────────────────────


class TestAssignedFiltering:
    """Test that unre-priced ASSIGNED rows are excluded."""

    def test_assigned_positive_pnl_excluded(self):
        """ASSIGNED with positive pnl (unre-priced) → excluded from all buckets."""
        rows = _make_rows([
            (80.0, "ASSIGNED"),       # unre-priced, excluded
            (45.0, "PROFIT_TAKEN"),   # included winner
            (-30.0, "STOP_LOSS"),     # included loser
        ])
        m = _compute_metrics("0DTE_PUT", 30, rows, 20000.0)

        assert m.assignments_excluded == 1
        assert m.n == 2  # only the non-assigned trades
        assert m.winners == 1
        assert m.losers == 1
        assert m.total_net_pnl == 15.0  # 45 - 30, not including +80
        assert m.total_rows_scanned == 3

    def test_assigned_negative_pnl_included(self):
        """ASSIGNED with negative pnl (already re-priced) → included as loser."""
        rows = _make_rows([
            (-850.0, "ASSIGNED"),     # re-priced, included
            (100.0, "PROFIT_TAKEN"),
        ])
        m = _compute_metrics("0DTE_PUT", 30, rows, 30000.0)

        assert m.assignments_excluded == 0
        assert m.n == 2
        assert m.winners == 1
        assert m.losers == 1
        assert m.total_net_pnl == -750.0

    def test_assigned_zero_pnl_excluded(self):
        """ASSIGNED with zero pnl → excluded (still unre-priced, trivial)."""
        rows = _make_rows([
            (0.0, "ASSIGNED"),
            (50.0, "PROFIT_TAKEN"),
        ])
        m = _compute_metrics("0DTE_PUT", 30, rows, 10000.0)

        assert m.assignments_excluded == 1
        assert m.n == 1

    def test_frozen_excluded(self):
        """FROZEN rows excluded entirely."""
        rows = _make_rows([
            (0.0, "FROZEN"),
            (50.0, "PROFIT_TAKEN"),
            (-100.0, "FROZEN"),
        ])
        m = _compute_metrics("0DTE_PUT", 30, rows, 15000.0)

        assert m.n == 1  # only the PROFIT_TAKEN
        assert m.winners == 1
        assert m.total_rows_scanned == 3


# ── Confidence Flags ───────────────────────────────────────────────────────────


class TestConfidenceFlags:
    """Test low_confidence flagging thresholds."""

    def test_few_losers_triggers_low_confidence(self):
        """3 losers < 20 threshold → low confidence."""
        rows = _make_rows([(100.0, "PROFIT_TAKEN")] * 30 + [(-50.0, "STOP_LOSS")] * 3)
        m = _compute_metrics("0DTE_PUT", 30, rows, 100000.0)
        assert m.low_confidence is True
        assert "only 3 losing trades" in m.low_confidence_reason

    def test_few_total_trades_triggers(self):
        """10 winners, 5 losers → 15 < 30 threshold."""
        rows = _make_rows([(50.0, "PROFIT_TAKEN")] * 10 + [(-30.0, "STOP_LOSS")] * 5)
        m = _compute_metrics("0DTE_PUT", 30, rows, 50000.0)
        assert m.low_confidence is True
        assert "only 15 completed trades" in m.low_confidence_reason

    def test_sufficient_data_no_flag(self):
        """30 winners, 25 losers → both thresholds met."""
        rows = _make_rows([(50.0, "PROFIT_TAKEN")] * 30 + [(-20.0, "STOP_LOSS")] * 25)
        m = _compute_metrics("0DTE_PUT", 30, rows, 200000.0)
        assert m.low_confidence is False
        assert m.low_confidence_reason == ""


# ── Derived Metrics Edge Cases ─────────────────────────────────────────────────


class TestDerivedMetricsEdgeCases:
    """Test boundary conditions for derived metrics."""

    def test_no_losers_wl_ratio_zero(self):
        """All winners → W/L ratio = 0, breakeven = 0."""
        rows = _make_rows([(100.0, "PROFIT_TAKEN"), (50.0, "PROFIT_TAKEN")])
        m = _compute_metrics("0DTE_PUT", 30, rows, 15000.0)
        assert m.win_loss_ratio == 0.0
        assert m.breakeven_win_rate == 0.0

    def test_no_winners_avg_win_zero(self):
        """All losers → avg_win = 0, expectancy negative."""
        rows = _make_rows([(-100.0, "STOP_LOSS"), (-50.0, "EOD_CLOSED")])
        m = _compute_metrics("0DTE_PUT", 30, rows, 15000.0)
        assert m.avg_win == 0.0
        assert m.expectancy == -75.0

    def test_all_scratches(self):
        """All trades are scratches → zero across the board."""
        rows = _make_rows([(0.0, "PROFIT_TAKEN"), (0.0, "EOD_CLOSED")])
        m = _compute_metrics("0DTE_PUT", 30, rows, 10000.0)

        assert m.n == 0
        assert m.scratches == 2
        assert m.win_rate == 0.0
        assert m.total_net_pnl == 0.0


# ── PerformanceMetrics Dataclass ───────────────────────────────────────────────


class TestPerformanceMetricsDataclass:
    """Test PerformanceMetrics defaults and construction."""

    def test_defaults(self):
        m = PerformanceMetrics(strategy="0DTE_PUT", period_days=30)
        assert m.strategy == "0DTE_PUT"
        assert m.period_days == 30
        assert m.n == 0
        assert m.win_rate == 0.0
        assert m.expectancy == 0.0
        assert m.low_confidence is True
        assert m.assignments_excluded == 0

    def test_alltime_period(self):
        m = PerformanceMetrics(strategy="WHEEL", period_days=None)
        assert m.period_days is None
