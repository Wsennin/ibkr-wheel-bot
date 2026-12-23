"""
Unit tests for scanner logic in strategy/scanner.py.

Tests cover:
- _standard_strikes() filtering
- _filter_expirations() date filtering
- Edge cases for strike selection
"""
import pytest
from datetime import date, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

from strategy.scanner import (
    _standard_strikes,
    _filter_expirations,
    _evaluate_put_strikes,
)


class TestStandardStrikes:
    """Test _standard_strikes filtering logic."""

    def test_stocks_above_25_only_5_dollar_increments(self):
        """Stock > $25: only $5 increments (divisible by 5)."""
        strikes = [145.0, 147.5, 150.0, 152.5, 155.0, 157.5, 160.0]
        stock_price = 150.0
        
        result = _standard_strikes(strikes, stock_price)
        
        # Should keep only $5 increments: 145, 150, 155, 160
        assert result == [145.0, 150.0, 155.0, 160.0]

    def test_stocks_at_25_exactly_allows_2_50(self):
        """Stock <= $25: all strikes valid (including $2.50 increments)."""
        strikes = [20.0, 22.5, 25.0, 27.5, 30.0]
        stock_price = 25.0
        
        result = _standard_strikes(strikes, stock_price)
        
        # All strikes should be kept
        assert result == [20.0, 22.5, 25.0, 27.5, 30.0]

    def test_stocks_below_25_allows_2_50(self):
        """Stock < $25: all strikes valid."""
        strikes = [15.0, 17.5, 20.0, 22.5]
        stock_price = 20.0
        
        result = _standard_strikes(strikes, stock_price)
        
        # All strikes should be kept
        assert result == [15.0, 17.5, 20.0, 22.5]

    def test_empty_strikes_list(self):
        """Empty strikes list returns empty."""
        result = _standard_strikes([], 150.0)
        assert result == []

    def test_all_strikes_filtered_out(self):
        """When no strikes match $5 increments, returns empty."""
        strikes = [147.5, 152.5, 157.5]
        stock_price = 150.0
        
        result = _standard_strikes(strikes, stock_price)
        
        assert result == []


class TestFilterExpirations:
    """Test _filter_expirations date filtering."""

    def test_filter_within_dte_range(self):
        """Filter expirations to those within 25-45 DTE."""
        today = date(2026, 6, 1)
        expirations = [
            "2026-06-15",  # 14 DTE - too soon
            "2026-06-25",  # 24 DTE - too soon
            "2026-06-26",  # 25 DTE - in range
            "2026-07-10",  # 39 DTE - in range
            "2026-07-15",  # 44 DTE - in range
            "2026-07-16",  # 45 DTE - in range
            "2026-07-17",  # 46 DTE - too far
        ]
        
        with patch("strategy.scanner.settings") as mock_settings:
            mock_settings.target_dte_min = 25
            mock_settings.target_dte_max = 45
            result = _filter_expirations(expirations, today)
        
        # Should include 25-45 DTE
        assert "2026-06-26" in result  # 25 DTE
        assert "2026-07-10" in result  # 39 DTE
        assert "2026-07-15" in result  # 44 DTE
        assert "2026-07-16" in result  # 45 DTE
        assert "2026-06-15" not in result  # 14 DTE
        assert "2026-07-17" not in result  # 46 DTE

    def test_filter_with_YYYYMMDD_format(self):
        """Handle YYYYMMDD format expiration strings."""
        today = date(2026, 6, 1)
        expirations = [
            "20260626",  # 25 DTE
            "20260710",  # 39 DTE
        ]
        
        with patch("strategy.scanner.settings") as mock_settings:
            mock_settings.target_dte_min = 25
            mock_settings.target_dte_max = 45
            result = _filter_expirations(expirations, today)
        
        assert len(result) == 2

    def test_filter_invalid_date_format(self):
        """Skip invalid date formats gracefully."""
        today = date(2026, 6, 1)
        expirations = [
            "2026-06-26",
            "invalid_date",
            "20260710",
        ]
        
        with patch("strategy.scanner.settings") as mock_settings:
            mock_settings.target_dte_min = 25
            mock_settings.target_dte_max = 45
            result = _filter_expirations(expirations, today)
        
        # Should skip invalid_date
        assert len(result) == 2
        assert "invalid_date" not in result

    def test_empty_expirations_list(self):
        """Empty list returns empty."""
        result = _filter_expirations([], date(2026, 6, 1))
        assert result == []


class TestOptionCandidate:
    """Test OptionCandidate dataclass."""

    def test_option_candidate_creation(self):
        """Create OptionCandidate with all fields."""
        from strategy.scanner import OptionCandidate
        from ib_insync import Contract
        
        candidate = OptionCandidate(
            ticker="SPY",
            strike=550.0,
            expiration="2026-06-20",
            option_type="P",
            bid=1.20,
            ask=1.30,
            mid=1.25,
            delta=-0.25,
            dte=30,
            contract=Contract(),
        )
        
        assert candidate.ticker == "SPY"
        assert candidate.strike == 550.0
        assert candidate.option_type == "P"
        assert candidate.mid == 1.25


# Helper for patching settings
from unittest.mock import patch


class TestContractLiquidityGate:
    """Liquidity is decided at the contract, not by the underlying's fame.

    This gate is what makes loosening the screener safe: the ticker-level
    leaderboard filter is gone, so the real bid/ask spread on the actual strike
    now has to carry the weight. Spread matters more than volume for a 1-lot
    held 25-45 days — it is paid on entry, on every defensive roll, and again
    on the buy-to-close at 50% profit.
    """

    @staticmethod
    def _tick(strike, bid, ask, delta=-0.27, oi=None):
        tick = MagicMock()
        tick.modelGreeks = MagicMock(delta=delta)
        tick.bidGreeks = None
        tick.bid = bid
        tick.ask = ask
        tick.contract = MagicMock(strike=strike, lastTradeDateOrContractMonth="20260904")
        if oi is None:
            del tick.putOpenInterest        # attribute genuinely absent
        else:
            tick.putOpenInterest = oi
        return tick

    async def _evaluate(self, ticks):
        with patch("strategy.scanner.ibkr") as mock_ibkr, \
             patch("strategy.scanner.wait_for_greeks", AsyncMock()):
            mock_ibkr.ib.qualifyContractsAsync = AsyncMock(
                return_value=[MagicMock(conId=i + 1) for i in range(len(ticks))]
            )
            mock_ibkr.ib.reqTickersAsync = AsyncMock(return_value=ticks)
            return await _evaluate_put_strikes(
                "TEST", "20260904", [t.contract.strike for t in ticks],
                100.0, date(2026, 8, 3),
            )

    @pytest.mark.asyncio
    async def test_a_tight_spread_is_accepted(self):
        # $2.00/$2.10 -> 4.9% of mid, inside the 10% limit.
        best, rejects = await self._evaluate([self._tick(95.0, 2.00, 2.10)])

        assert best is not None
        assert best.strike == 95.0
        assert rejects == {}

    @pytest.mark.asyncio
    async def test_a_wide_spread_is_rejected(self):
        # $1.00/$2.00 -> 66% of mid. Entering and exiting costs more than the
        # premium is worth.
        best, rejects = await self._evaluate([self._tick(95.0, 1.00, 2.00)])

        assert best is None
        assert rejects["spread_too_wide"] == 1

    @pytest.mark.asyncio
    async def test_a_missing_ask_is_not_rejected(self):
        """No offer quoted is the normal state outside regular hours.

        Rejecting it would make the wheel untradeable pre-market rather than
        merely unable to measure the spread.
        """
        best, rejects = await self._evaluate([self._tick(95.0, 2.00, 0.0)])

        assert best is not None
        assert "spread_too_wide" not in rejects

    @pytest.mark.asyncio
    async def test_low_open_interest_is_rejected_when_reported(self):
        best, rejects = await self._evaluate([self._tick(95.0, 2.00, 2.10, oi=5)])

        assert best is None
        assert rejects["low_open_interest"] == 1

    @pytest.mark.asyncio
    async def test_absent_open_interest_never_fails_a_contract(self):
        """OI needs generic tick 101, which reqTickersAsync does not request.

        Requesting it would add a market-data line per contract, and this
        codebase has a history of incidents from unbounded IBKR requests. So it
        is checked when present and ignored when not.
        """
        best, rejects = await self._evaluate([self._tick(95.0, 2.00, 2.10, oi=None)])

        assert best is not None
        assert "low_open_interest" not in rejects

    @pytest.mark.asyncio
    async def test_nan_open_interest_never_fails_a_contract(self):
        best, _ = await self._evaluate([self._tick(95.0, 2.00, 2.10, oi=float("nan"))])

        assert best is not None

    @pytest.mark.asyncio
    async def test_a_liquid_strike_survives_alongside_an_illiquid_one(self):
        best, rejects = await self._evaluate([
            self._tick(90.0, 1.00, 3.00),   # 100% spread
            self._tick(95.0, 2.00, 2.10),   # tight
        ])

        assert best is not None
        assert best.strike == 95.0
        assert rejects["spread_too_wide"] == 1

    @pytest.mark.asyncio
    async def test_reject_reasons_are_counted_for_diagnosis(self):
        """The screener no longer pre-filters on liquidity, so this layer has
        to be able to say why a ticker produced nothing."""
        best, rejects = await self._evaluate([
            self._tick(90.0, 1.00, 3.00),
            self._tick(92.0, 1.00, 3.00),
            self._tick(95.0, 0.10, 0.12),   # premium below min_premium
        ])

        assert best is None
        assert rejects["spread_too_wide"] == 2
        assert rejects["premium_too_low"] == 1
