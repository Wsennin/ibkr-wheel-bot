"""
Tests for wheel skip accounting.

The point of this feature is that a quiet day should be explicable. These tests
pin the two things that would silently undermine that: tallies collapsing to the
wrong key (so reports show nonsense), and the CSP eligibility rewrite
changing WHICH tickers trade rather than just recording why the others didn't.
"""
from datetime import date
from unittest.mock import AsyncMock, patch

import pytest

from strategy.wheel import WheelEngine
from strategy.wheel_rejections import (ALL_CATEGORIES, BLOCKING_CATEGORIES,
                                       CC_CATEGORIES, CSP_CATEGORIES,
                                       record_wheel_rejections)


class TestCategories:
    def test_blocking_is_a_subset_of_all(self):
        """A blocking category the engine never emits would be a dead banner."""
        assert BLOCKING_CATEGORIES <= ALL_CATEGORIES

    def test_earnings_is_blocking_on_both_engines(self):
        """The reason this feature exists — it must reach the operator."""
        assert "earnings" in CC_CATEGORIES
        assert "earnings" in CSP_CATEGORIES
        assert "earnings" in BLOCKING_CATEGORIES

    def test_routine_state_is_not_blocking(self):
        """cc_open/holds_shares are the system working — not worth a warning."""
        assert "cc_open" not in BLOCKING_CATEGORIES
        assert "holds_shares" not in BLOCKING_CATEGORIES
        assert "open_position" not in BLOCKING_CATEGORIES


class TestTally:
    def test_repeated_skips_collapse_onto_one_key(self):
        """The whole reason the 5-minute cadence is affordable."""
        eng = WheelEngine()
        for _ in range(78):                       # a full day of cycles
            eng._tally_skip("AAPL", "cc", "earnings", "earnings blackout window")

        assert len(eng._rejections) == 1
        assert eng._rejections[("AAPL", "cc", "earnings")]["count"] == 78

    def test_engine_and_category_are_part_of_the_key(self):
        """Same ticker can be skipped by both engines for different reasons."""
        eng = WheelEngine()
        eng._tally_skip("AAPL", "cc", "earnings", "x")
        eng._tally_skip("AAPL", "csp", "earnings", "x")
        eng._tally_skip("AAPL", "cc", "no_candidate", "y")

        assert len(eng._rejections) == 3

    def test_last_reason_keeps_the_most_recent(self):
        eng = WheelEngine()
        eng._tally_skip("KO", "cc", "ex_div_lockout", "lockout until 2026-08-01")
        eng._tally_skip("KO", "cc", "ex_div_lockout", "lockout until 2026-08-15")

        entry = eng._rejections[("KO", "cc", "ex_div_lockout")]
        assert entry["count"] == 2
        assert entry["last_reason"] == "lockout until 2026-08-15"

    @pytest.mark.asyncio
    async def test_flush_clears_and_survives_a_write_failure(self):
        """Diagnostics must never take the trading loop down with them."""
        eng = WheelEngine()
        eng._tally_skip("AAPL", "cc", "earnings", "boom")

        with patch("strategy.wheel.record_wheel_rejections",
                   new=AsyncMock(side_effect=RuntimeError("db down"))):
            await eng._flush_skips()              # must not raise

        assert eng._rejections == {}              # swapped out regardless

    @pytest.mark.asyncio
    async def test_flush_is_a_noop_when_nothing_pending(self):
        eng = WheelEngine()
        with patch("strategy.wheel.record_wheel_rejections", new=AsyncMock()) as rec:
            await eng._flush_skips()
        rec.assert_not_called()


class TestRecordWheelRejections:
    @pytest.mark.asyncio
    async def test_accumulates_rather_than_replaces(self):
        """ON CONFLICT must add to the counter, or a restart resets the day."""
        executed = []
        fake_db = AsyncMock()
        fake_db.execute = AsyncMock(side_effect=lambda q, *a: executed.append((q, a)))

        with patch("db.connection.db", fake_db):
            await record_wheel_rejections(
                date(2026, 7, 27),
                {("AAPL", "cc", "earnings"): {"count": 3, "last_reason": "blackout"}},
            )

        assert len(executed) == 1
        query, args = executed[0]
        assert "ON CONFLICT" in query
        assert "wheel_rejections.count + EXCLUDED.count" in query
        assert args[1:5] == ("AAPL", "cc", "earnings", 3)

    @pytest.mark.asyncio
    async def test_one_bad_row_does_not_lose_the_others(self):
        calls = {"n": 0}

        async def flaky(query, *args):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("constraint violation")

        fake_db = AsyncMock()
        fake_db.execute = flaky

        with patch("db.connection.db", fake_db):
            written = await record_wheel_rejections(date(2026, 7, 27), {
                ("AAPL", "cc", "earnings"): {"count": 1, "last_reason": "a"},
                ("MSFT", "cc", "no_candidate"): {"count": 2, "last_reason": "b"},
            })

        assert calls["n"] == 2      # kept going after the failure
        assert written == 1


class TestCspEligibilityUnchanged:
    """The one behavioural risk: the comprehension became a loop.

    It must still exclude exactly the same tickers — only the reason is new.
    """

    @staticmethod
    def _old_eligible(wheel_tickers, open_tickers, blacklisted, zero_dte_set,
                      cooldown_tickers, share_tickers):
        """The original list comprehension, verbatim, as the oracle."""
        return [
            t for t in wheel_tickers
            if t not in open_tickers and t not in blacklisted
            and t not in zero_dte_set and t not in cooldown_tickers
            and t not in share_tickers
        ]

    @pytest.mark.parametrize("scenario", [
        # (wheel, open, blacklisted, zero_dte, cooldown, shares)
        (["AAPL", "MSFT", "KO"], set(), set(), set(), set(), set()),
        (["AAPL", "MSFT", "KO"], {"AAPL"}, set(), set(), set(), set()),
        (["AAPL", "MSFT", "KO"], set(), {"MSFT"}, set(), set(), set()),
        (["AAPL", "IWM", "KO"], set(), set(), {"IWM"}, set(), set()),
        (["AAPL", "MSFT", "KO"], set(), set(), set(), {"KO"}, set()),
        (["AAPL", "MSFT", "KO"], set(), set(), set(), set(), {"AAPL"}),
        # Overlapping exclusions — the case where ordering could have mattered
        (["IWM"], {"IWM"}, {"IWM"}, {"IWM"}, {"IWM"}, {"IWM"}),
        (["AAPL", "MSFT"], {"AAPL"}, {"AAPL"}, set(), {"MSFT"}, set()),
        # Everything excluded
        (["AAPL"], {"AAPL"}, set(), set(), set(), set()),
    ])
    def test_same_tickers_eligible_as_before(self, scenario):
        wheel, open_t, black, zdte, cool, shares = scenario
        eng = WheelEngine()

        old = self._old_eligible(wheel, open_t, black, zdte, cool, shares)
        # The real production method, not a copy of it — a copy would keep
        # passing after the implementation drifted.
        new = eng._csp_eligibility(wheel, open_t, black, zdte, cool, shares)

        assert new == old, f"eligibility changed for {scenario}"

    def test_overlapping_exclusion_records_exactly_one_reason(self):
        """A ticker failing five checks is one skip, not five."""
        eng = WheelEngine()
        eng._csp_eligibility(["IWM"], {"IWM"}, {"IWM"}, {"IWM"}, {"IWM"}, {"IWM"})

        assert len(eng._rejections) == 1
        # Most structural reason wins: IWM belongs to the 0DTE engine.
        assert ("IWM", "csp", "zero_dte_ticker") in eng._rejections


class TestBudgetCategories:
    """Categories added with the capital budget.

    Four of them close gaps where the CSP path only logged while its CC twin
    had a category, so a put that found no candidate, went unfilled, was
    rejected by IBKR, or could not be afforded went unreported.
    """

    @pytest.mark.parametrize("category", [
        "no_candidate", "not_filled", "order_rejected", "insufficient_cash",
        "budget_exhausted", "position_cap", "price_too_high",
        "delta_out_of_band", "scan_timeout", "scan_budget",
    ])
    def test_category_is_registered(self, category):
        assert category in CSP_CATEGORIES

    def test_budget_categories_are_not_blocking(self):
        """At a $50k budget these are the steady state, most cycles.

        Banner-ing them would train the operator to ignore the banner.
        """
        for category in ("budget_exhausted", "position_cap", "price_too_high"):
            assert category not in BLOCKING_CATEGORIES

    def test_scan_timeout_is_blocking(self):
        """A hung IBKR chain request is the class that killed the 0DTE engine."""
        assert "scan_timeout" in BLOCKING_CATEGORIES

    def test_every_category_fits_the_varchar_32_column(self):
        """wheel_rejections.category is VARCHAR(32) with no CHECK constraint."""
        too_long = [c for c in ALL_CATEGORIES if len(c) > 32]
        assert not too_long, f"category names exceed VARCHAR(32): {too_long}"

    def test_csp_and_cc_agree_on_shared_category_names(self):
        """A reason present on both engines must mean the same thing."""
        for shared in set(CSP_CATEGORIES) & set(CC_CATEGORIES):
            assert CSP_CATEGORIES[shared] == CC_CATEGORIES[shared], shared


class TestPriceTooHighEligibility:
    """The cheap pre-filter added to _csp_eligibility."""

    def test_an_expensive_ticker_is_excluded_with_its_own_reason(self):
        eng = WheelEngine()
        eligible = eng._csp_eligibility(
            ["MU", "INTC"], set(), set(), set(), set(), set(),
            too_expensive=frozenset({"MU"}),
        )

        assert eligible == ["INTC"]
        assert ("MU", "csp", "price_too_high") in eng._rejections

    def test_the_filter_is_inert_when_nothing_is_too_expensive(self):
        """Default empty set — the pre-budget behaviour, unchanged."""
        eng = WheelEngine()
        eligible = eng._csp_eligibility(["MU", "INTC"], set(), set(), set(), set(), set())

        assert eligible == ["MU", "INTC"]

    def test_structural_reasons_still_outrank_price(self):
        """A 0DTE ticker reads as 0DTE territory, not as 'too expensive'."""
        eng = WheelEngine()
        eng._csp_eligibility(
            ["IWM"], set(), set(), {"IWM"}, set(), set(),
            too_expensive=frozenset({"IWM"}),
        )

        assert ("IWM", "csp", "zero_dte_ticker") in eng._rejections
