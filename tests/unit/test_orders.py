"""
Retry-ladder sizing for wheel SELL orders (`strategy/orders.py`).

Guards a unit mismatch: `order_slippage_step` was a percentage of the base price
while `order_max_slippage` was a flat $0.10, so `attempt * step > cap` tripped on
the FIRST retry for any premium above ~$20. Those orders got a single attempt at
the bid and were then logged as "all_retries_exhausted" with `max_retries: 3`,
which looks like a liquidity problem.
"""

import pytest

from config import settings
from strategy.orders import slippage_ladder

pytestmark = pytest.mark.unit


def _attempts(base_price: float, step: float, cap: float) -> int:
    """Replay the ladder loop in sell_option and count orders actually placed."""
    placed = 0
    for attempt in range(settings.order_max_retries):
        if attempt * step > cap:
            break
        if round(base_price - attempt * step, 2) < settings.min_premium:
            break
        placed += 1
    return placed


class TestSlippageLadderUnits:
    """Step and cap must scale together, or the cap silently disables retries."""

    # Base prices from under $1 to well above the ~$20 threshold.
    @pytest.mark.parametrize("base_price", [100.0, 25.0, 12.0, 9.0, 4.0, 1.5, 0.85])
    def test_cap_never_bites_before_the_first_retry(self, base_price):
        """One step must always fit under the cap — otherwise zero retries fire."""
        step, cap = slippage_ladder(base_price)
        assert step <= cap, (
            f"${base_price:.2f}: step ${step:.2f} exceeds cap ${cap:.2f}, so the "
            f"ladder breaks before placing a single retry"
        )

    @pytest.mark.parametrize("base_price", [100.0, 25.0, 12.0, 9.0, 4.0, 1.5, 0.85])
    def test_full_ladder_is_reachable(self, base_price):
        """Every configured retry gets placed for prices the wheel can trade."""
        step, cap = slippage_ladder(base_price)
        assert _attempts(base_price, step, cap) == settings.order_max_retries

    def test_expensive_contract_regression(self):
        """A $100 premium used to get exactly one attempt."""
        base_price = 100.0
        step, cap = slippage_ladder(base_price)

        # The old behaviour, pinned so the regression is unambiguous.
        old_cap = settings.order_max_slippage
        assert step > old_cap, "test premise: 0.5% of $106 must exceed a flat $0.10"
        assert _attempts(base_price, step, old_cap) == 1

        # The fix: the cap scales with the premium, so all retries fire.
        assert _attempts(base_price, step, cap) == settings.order_max_retries

    def test_cheap_contracts_behave_identically(self):
        """Sub-$20 premiums already got the full ladder; the fix must not alter that.

        The cap VALUE may rise (the percentage arm overtakes the $0.10 floor
        above a $5 premium), but the observable behaviour must not move: these
        contracts placed all three attempts before and must still do so.
        """
        for base_price in (8.90, 3.91, 1.56, 0.85):
            step, cap = slippage_ladder(base_price)
            old = _attempts(base_price, step, settings.order_max_slippage)
            new = _attempts(base_price, step, cap)
            assert old == new == settings.order_max_retries, (
                f"${base_price:.2f}: attempts changed from {old} to {new}"
            )


class TestSlippageLadderFloors:
    """Both arms keep an absolute floor for contracts where a percentage vanishes."""

    def test_step_floors_on_penny_options(self):
        step, _ = slippage_ladder(0.55)
        assert step == settings.order_slippage_step

    def test_cap_floors_on_penny_options(self):
        _, cap = slippage_ladder(0.55)
        assert cap == settings.order_max_slippage

    def test_both_arms_scale_on_expensive_options(self):
        step, cap = slippage_ladder(200.00)
        assert step == pytest.approx(200.00 * settings.order_slippage_pct, abs=0.01)
        assert cap == pytest.approx(200.00 * settings.order_max_slippage_pct, abs=0.01)

    def test_total_concession_stays_bounded(self):
        """The ladder must not become an unbounded giveaway on large premiums."""
        base_price = 100.0
        step, cap = slippage_ladder(base_price)
        total = (settings.order_max_retries - 1) * step
        assert total <= cap
        assert total / base_price <= 0.02, "total concession above 2% of premium"
