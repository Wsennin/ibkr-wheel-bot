"""
Unit tests for the wheel capital ledger (strategy/wheel_capital.py).

The ledger is what makes a $50k budget mean anything, so these pin the
arithmetic that the engine's entry gate depends on — in particular the two
places it is easy to get wrong: double-counting an assignment, and reporting a
negative "remaining" when the book is already over budget.
"""

import pytest
from unittest.mock import AsyncMock, patch

from strategy.wheel_capital import (
    CSP_MONEYNESS_FLOOR,
    STRIKE_INCREMENT,
    WheelCapital,
    check_affordable,
    get_wheel_capital,
    get_zero_dte_committed_today,
    max_affordable_spot,
    max_affordable_strike,
    per_position_cap,
)

pytestmark = pytest.mark.unit


def _rows(csp=None, shares=None):
    """Build the two result sets get_wheel_capital issues, in order."""
    return [csp or [], shares or []]


class TestDerivedLimits:
    """The budget -> strike -> spot chain the screener and engine both use."""

    def test_per_position_cap_is_a_fraction_of_the_budget(self):
        assert per_position_cap(50_000, 0.25) == 12_500

    def test_per_position_cap_never_goes_negative(self):
        assert per_position_cap(-1_000, 0.25) == 0.0

    def test_max_affordable_strike_respects_the_five_dollar_increment(self):
        # $12,500 buys a $125 strike exactly.
        assert max_affordable_strike(12_500) == 125.0

    def test_max_affordable_strike_rounds_down_to_the_grid(self):
        # $12,800 would afford $128, but no $128 strike is listed above $25 —
        # only multiples of $5. Promising $128 would promise a strike that does
        # not exist.
        assert max_affordable_strike(12_800) == 125.0
        assert max_affordable_strike(12_800) % STRIKE_INCREMENT == 0

    def test_cheap_underlyings_are_not_forced_onto_the_five_dollar_grid(self):
        # At or below $25 the scanner accepts every listed strike, so the cap
        # should not be rounded away.
        assert max_affordable_strike(2_000) == 20.0

    def test_max_affordable_spot_derives_from_the_moneyness_floor(self):
        # The scanner only looks at strikes in [spot * 0.93, spot), so a $125
        # strike ceiling admits a share price up to 125 / 0.93.
        assert max_affordable_spot(12_500) == pytest.approx(125.0 / CSP_MONEYNESS_FLOOR)
        assert max_affordable_spot(12_500) == pytest.approx(134.4, abs=0.1)

    def test_a_zero_cap_affords_nothing(self):
        assert max_affordable_strike(0) == 0.0
        assert max_affordable_spot(0) == 0.0


class TestLedger:
    """What the wheel consumes, read from the DB."""

    @pytest.mark.asyncio
    async def test_csp_collateral_is_strike_times_100_times_contracts(self, mock_db):
        mock_db.run_query = AsyncMock(side_effect=_rows(
            csp=[{"ticker": "INTC", "collateral": 26_000.0}],  # 130 x 100 x 2
        ))
        with patch("db.connection.db", mock_db):
            cap = await get_wheel_capital({"SPY"}, budget=50_000, position_pct=0.25)

        assert cap.csp_collateral == 26_000.0
        assert cap.total == 26_000.0
        assert cap.remaining == 24_000.0

    @pytest.mark.asyncio
    async def test_assigned_shares_consume_budget_at_gross_cost_basis(self, mock_db):
        # Gross, NOT net of premium. reporting/exposure.py deliberately reports
        # the netted figure for breakeven; using it here would understate
        # consumed capital and let the engine over-allocate.
        mock_db.run_query = AsyncMock(side_effect=_rows(
            shares=[{"ticker": "PLTR", "shares_held": 100, "avg_cost_basis": 150.0}],
        ))
        with patch("db.connection.db", mock_db):
            cap = await get_wheel_capital({"SPY"}, budget=50_000, position_pct=0.25)

        assert cap.assigned_cost == pytest.approx(15_000.0)
        assert cap.total == pytest.approx(15_000.0)

    @pytest.mark.asyncio
    async def test_assignment_does_not_double_count_collateral_and_shares(self, mock_db):
        # An assigned put leaves the OPEN-PUT query (status becomes ASSIGNED) at
        # the same moment its shares enter `underlyings`. Total must not jump.
        before = AsyncMock(side_effect=_rows(
            csp=[{"ticker": "PLTR", "collateral": 13_000.0}],
        ))
        after = AsyncMock(side_effect=_rows(
            shares=[{"ticker": "PLTR", "shares_held": 100, "avg_cost_basis": 130.0}],
        ))

        with patch("db.connection.db", mock_db):
            mock_db.run_query = before
            pre = await get_wheel_capital({"SPY"}, budget=50_000, position_pct=0.25)
            mock_db.run_query = after
            post = await get_wheel_capital({"SPY"}, budget=50_000, position_pct=0.25)

        assert pre.total == post.total == 13_000.0

    @pytest.mark.asyncio
    async def test_zero_dte_tickers_are_excluded_from_the_wheel_ledger(self, mock_db):
        # ETF shares assigned from 0DTE puts must not count: they would swamp
        # the wheel budget with capital the wheel never controlled.
        mock_db.run_query = AsyncMock(side_effect=_rows(
            csp=[{"ticker": "IWM", "collateral": 30_000.0},
                 {"ticker": "INTC", "collateral": 13_000.0}],
            shares=[{"ticker": "IWM", "shares_held": 500, "avg_cost_basis": 300.0},
                    {"ticker": "AMZN", "shares_held": 100, "avg_cost_basis": 250.0}],
        ))
        with patch("db.connection.db", mock_db):
            cap = await get_wheel_capital({"SPY", "QQQ", "IWM"}, budget=50_000, position_pct=0.25)

        assert cap.csp_collateral == 13_000.0
        assert cap.assigned_cost == pytest.approx(25_000.0)
        assert "IWM" not in cap.per_ticker

    @pytest.mark.asyncio
    async def test_over_budget_reports_zero_remaining_not_a_negative(self, mock_db):
        # An existing book far larger than the budget.
        # A negative `remaining` would compare as "affordable" against a small
        # enough position in check_affordable.
        mock_db.run_query = AsyncMock(side_effect=_rows(
            csp=[{"ticker": "MU", "collateral": 400_000.0}],
            shares=[{"ticker": "AMZN", "shares_held": 1000, "avg_cost_basis": 100.0}],
        ))
        with patch("db.connection.db", mock_db):
            cap = await get_wheel_capital({"SPY"}, budget=50_000, position_pct=0.25)

        assert cap.total == pytest.approx(500_000.0)
        assert cap.remaining == 0.0
        assert cap.over_budget is True
        assert cap.overage == pytest.approx(450_000.0)

    @pytest.mark.asyncio
    async def test_an_empty_book_consumes_nothing(self, mock_db):
        mock_db.run_query = AsyncMock(side_effect=_rows())
        with patch("db.connection.db", mock_db):
            cap = await get_wheel_capital({"SPY"}, budget=50_000, position_pct=0.25)

        assert (cap.total, cap.remaining, cap.over_budget) == (0.0, 50_000.0, False)

    @pytest.mark.asyncio
    async def test_zero_dte_committed_reads_todays_open_contracts(self, mock_db):
        mock_db.run_query = AsyncMock(return_value=[{"committed": 45_000.0}])
        with patch("db.connection.db", mock_db):
            assert await get_zero_dte_committed_today() == 45_000.0


class TestCheckAffordable:
    """Three independent limits, most-structural reason recorded first."""

    def _cap(self, remaining=50_000.0, per_position=12_500.0, budget=50_000.0):
        return WheelCapital(
            csp_collateral=0.0, assigned_cost=0.0, total=budget - remaining,
            budget=budget, remaining=remaining, per_position_cap=per_position,
            over_budget=False, overage=0.0,
        )

    def test_an_affordable_position_passes(self):
        ok, category, _ = check_affordable(self._cap(), 100.0, 1, 50_000.0)
        assert ok is True and category is None

    def test_a_position_over_the_per_position_cap_is_rejected(self):
        ok, category, reason = check_affordable(self._cap(), 130.0, 1, 50_000.0)
        assert ok is False
        assert category == "position_cap"
        assert "12,500" in reason

    def test_position_cap_is_reported_before_budget_when_both_bind(self):
        # $13,000 exceeds both the $12,500 cap and the $5,000 left. The cap is
        # the more informative reason: it will still be true tomorrow.
        ok, category, _ = check_affordable(self._cap(remaining=5_000.0), 130.0, 1, 50_000.0)
        assert (ok, category) == (False, "position_cap")

    def test_an_exhausted_budget_is_rejected(self):
        ok, category, reason = check_affordable(self._cap(remaining=3_000.0), 100.0, 1, 50_000.0)
        assert ok is False
        assert category == "budget_exhausted"
        assert "3,000" in reason

    def test_settled_cash_can_bind_while_the_budget_still_has_room(self):
        # A cash account: budget headroom is not money until T+1 settles.
        ok, category, _ = check_affordable(self._cap(), 100.0, 1, cash_ceiling=4_000.0)
        assert (ok, category) == (False, "insufficient_cash")

    def test_contracts_multiply_the_requirement(self):
        ok, category, _ = check_affordable(self._cap(), 100.0, 2, 50_000.0)
        assert (ok, category) == (False, "position_cap")
