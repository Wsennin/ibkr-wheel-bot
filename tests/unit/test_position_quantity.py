"""
Unit tests for position-quantity reconciliation (strategy/monitor.py).

`_reconcile_positions()` only imports contracts whose conId is entirely absent
from the DB. A tracked contract recorded at the wrong *size* is invisible to it
— and the DB is the wheel's only view of how much collateral it has committed.
These tests pin the two behaviours that close that hole:

  * IBKR holds MORE than the row records -> auto-heal upward, because the
    broker is the source of truth and the extra contract is a real short
    obligation with real premium behind it.
  * IBKR holds FEWER than the row records -> never auto-shrink, because
    shrinking rewrites the P&L of a close the bot did not place.
"""

from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from strategy.monitor import _reconcile_contract_quantity, quantity_drift

pytestmark = pytest.mark.unit


def _pos(**overrides) -> dict:
    """An OPEN position row, shaped like the monitor's SELECT."""
    base = {
        "id": 1,
        "ticker": "INTC",
        "option_type": "PUT",
        "strike_price": 115.0,
        "expiration": date(2026, 10, 23),
        "contracts": 1,
    }
    base.update(overrides)
    return base


def _item(position: float, avg_cost: float = 650.0) -> SimpleNamespace:
    """The bits of an ib_insync PortfolioItem this check reads."""
    return SimpleNamespace(position=position, averageCost=avg_cost)


class TestQuantityDrift:
    def test_matching_counts_report_no_drift(self):
        assert quantity_drift(1, -1.0) is None
        assert quantity_drift(2, -2.0) is None

    def test_ibkr_holding_more_is_positive(self):
        # One contract recorded, two held.
        assert quantity_drift(1, -2.0) == 1

    def test_ibkr_holding_fewer_is_negative(self):
        assert quantity_drift(2, -1.0) == -1

    def test_unknown_position_reports_no_drift(self):
        assert quantity_drift(1, None) is None

    def test_fractional_position_rounds_to_nearest_contract(self):
        # ib_insync can report float dust (and 4:1 splits leave quarters) —
        # compare rounded counts, not raw floats, or every cycle screams.
        assert quantity_drift(2, -1.999999) is None
        assert quantity_drift(2, -1.6) is None
        assert quantity_drift(1, -2.4) == 1


class TestReconcileContractQuantity:
    async def test_understated_row_is_healed_from_ibkr(self):
        fake_db = AsyncMock()
        fake_db.run_query.return_value = [{"campaign_id": 1}]
        notify = AsyncMock()

        with patch("strategy.monitor.db", fake_db), patch("strategy.monitor.notify", notify):
            contracts = await _reconcile_contract_quantity(_pos(contracts=1), _item(-2, 650.0))

        assert contracts == 2, "this cycle's assignment maths must use the real size"

        update_args = fake_db.execute.await_args_list[0].args
        assert update_args[1] == 2, "positions.contracts corrected to IBKR count"
        assert update_args[2] == pytest.approx(1300.0), "premium scaled to both contracts"

        # Campaign premium tops up by the extra contract only, not the whole lot.
        campaign_args = [
            call.args for call in fake_db.execute.await_args_list
            if call.args and "campaigns" in call.args[0]
        ]
        assert campaign_args and campaign_args[0][1] == pytest.approx(650.0)

        logged = [call.args for call in fake_db.execute.await_args_list if "trade_log" in call.args[0]]
        assert logged, "the correction must leave an audit trail"
        notify.assert_awaited_once()

    async def test_overstated_row_is_flagged_but_not_shrunk(self):
        fake_db = AsyncMock()
        fake_db.run_query.side_effect = [[], []]  # no prior flag, then campaign lookup
        notify = AsyncMock()

        with patch("strategy.monitor.db", fake_db), patch("strategy.monitor.notify", notify):
            contracts = await _reconcile_contract_quantity(_pos(contracts=2), _item(-1, 650.0))

        assert contracts == 2, "DB size is kept — closing a position is not the bot's call"
        assert not any(
            "UPDATE positions" in (call.args[0] if call.args else "")
            for call in fake_db.execute.await_args_list
        ), "must never rewrite the row automatically"
        notify.assert_awaited_once()

    async def test_overstated_row_alerts_only_once(self):
        fake_db = AsyncMock()
        fake_db.run_query.side_effect = [[{"?column?": 1}], [{"campaign_id": 1}]]
        notify = AsyncMock()

        with patch("strategy.monitor.db", fake_db), patch("strategy.monitor.notify", notify):
            contracts = await _reconcile_contract_quantity(_pos(contracts=2), _item(-1, 650.0))

        assert contracts == 2
        # A mismatch that would otherwise repeat every 5 minutes must not spam.
        notify.assert_not_awaited()

    async def test_matching_row_touches_nothing(self):
        fake_db = AsyncMock()
        notify = AsyncMock()

        with patch("strategy.monitor.db", fake_db), patch("strategy.monitor.notify", notify):
            contracts = await _reconcile_contract_quantity(_pos(contracts=1), _item(-1, 650.0))

        assert contracts == 1
        fake_db.execute.assert_not_awaited()
        notify.assert_not_awaited()
