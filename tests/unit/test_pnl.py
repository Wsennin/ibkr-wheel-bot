"""
Unit tests for P&L calculations in reporting/pnl.py.

Tests cover:
- Basic campaign P&L (no assignment)
- Campaign with capital gain (assignment + exercise)
- Active premium calculation
- Edge cases: zero commissions, negative P&L
"""
import pytest
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

from reporting.pnl import _calculate_campaign_pnl, get_active_premium


class TestCalculateCampaignPnL:
    """Test _calculate_campaign_pnl function."""

    @pytest.mark.asyncio
    async def test_simple_expired_campaign(self, sample_campaign_row, mock_db):
        """CSP expired worthless: net_premium = premium - commissions."""
        with patch("reporting.pnl.db", mock_db):
            mock_db.run_query = AsyncMock(return_value=[])
            
            result = await _calculate_campaign_pnl(sample_campaign_row)
            
            # premium ($500) - close_cost ($0) - roll_debits ($0) - commissions ($1.30)
            # = $498.70
            assert result["net_premium"] == pytest.approx(498.70)
            assert result["capital_gain"] == 0.0
            assert result["realized_pnl"] == pytest.approx(498.70)

    @pytest.mark.asyncio
    async def test_assigned_campaign_with_capital_gain(
        self, sample_assigned_campaign_row, sample_cc_rows, mock_db
    ):
        """Campaign with assignment + exercise: capital_gain = (call_strike - put_strike) * 100."""
        with patch("reporting.pnl.db", mock_db):
            mock_db.run_query = AsyncMock(return_value=sample_cc_rows)
            
            result = await _calculate_campaign_pnl(sample_assigned_campaign_row)
            
            # net_premium = premium ($300) - close_cost ($0) - roll_debits ($50) - commissions ($1.95)
            # = $248.05
            # capital_gain = (455 - 450) * 100 = $500
            # realized_pnl = $248.05 + $500 = $748.05
            assert result["net_premium"] == pytest.approx(248.05)
            assert result["capital_gain"] == pytest.approx(500.0)
            assert result["realized_pnl"] == pytest.approx(748.05)

    @pytest.mark.asyncio
    async def test_campaign_with_close_cost(self, mock_db):
        """Profit-take BTC: close_cost reduces net premium."""
        with patch("reporting.pnl.db", mock_db):
            row = {
                "id": "campaign_789",
                "ticker": "IWM",
                "total_premium_received": 200.0,
                "close_cost": 50.0,  # BTC at 50% profit
                "total_roll_debits": 0.0,
                "total_commissions": 1.30,
                "assigned_strike": None,
            }
            mock_db.run_query = AsyncMock(return_value=[])
            
            result = await _calculate_campaign_pnl(row)
            
            # net_premium = $200 - $50 - $0 - $1.30 = $148.70
            assert result["net_premium"] == pytest.approx(148.70)
            assert result["capital_gain"] == 0.0
            assert result["realized_pnl"] == pytest.approx(148.70)

    @pytest.mark.asyncio
    async def test_campaign_with_roll_debits(self, mock_db):
        """Defensive roll debits reduce net premium."""
        with patch("reporting.pnl.db", mock_db):
            row = {
                "id": "campaign_rolled",
                "ticker": "SPY",
                "total_premium_received": 400.0,
                "close_cost": 0.0,
                "total_roll_debits": 75.0,  # Defensive roll cost
                "total_commissions": 2.60,  # STO + BTC commissions
                "assigned_strike": None,
            }
            mock_db.run_query = AsyncMock(return_value=[])
            
            result = await _calculate_campaign_pnl(row)
            
            # net_premium = $400 - $0 - $75 - $2.60 = $322.40
            assert result["net_premium"] == pytest.approx(322.40)
            assert result["capital_gain"] == 0.0
            assert result["realized_pnl"] == pytest.approx(322.40)

    @pytest.mark.asyncio
    async def test_negative_pnl_scenario(self, mock_db):
        """Loss scenario: capital loss exceeds premium."""
        with patch("reporting.pnl.db", mock_db):
            row = {
                "id": "campaign_loss",
                "ticker": "QQQ",
                "total_premium_received": 150.0,
                "close_cost": 0.0,
                "total_roll_debits": 0.0,
                "total_commissions": 1.30,
                "assigned_strike": 480.0,
            }
            # CC exercised at lower strike (loss)
            mock_db.run_query = AsyncMock(return_value=[{"strike_price": 475.0}])
            
            result = await _calculate_campaign_pnl(row)
            
            # net_premium = $150 - $0 - $0 - $1.30 = $148.70
            # capital_gain = (475 - 480) * 100 = -$500
            # realized_pnl = $148.70 - $500 = -$351.30
            assert result["net_premium"] == pytest.approx(148.70)
            assert result["capital_gain"] == pytest.approx(-500.0)
            assert result["realized_pnl"] == pytest.approx(-351.30)


class TestGetActivePremium:
    """Test get_active_premium function."""

    @pytest.mark.asyncio
    async def test_active_premium_calculation(self, sample_active_campaigns, mock_db):
        """Calculate active premium from active campaigns."""
        with patch("reporting.pnl.db", mock_db):
            mock_db.run_query = AsyncMock(return_value=[
                {"active_premium": 1696.10, "campaign_count": 2}
            ])
            
            result = await get_active_premium()
            
            # Campaign 1: $1000 - $100 - $2.60 = $897.40
            # Campaign 2: $800 - $0 - $1.30 = $798.70
            # Total: $897.40 + $798.70 = $1696.10
            assert result["active_premium"] == pytest.approx(1696.10)
            assert result["campaign_count"] == 2

    @pytest.mark.asyncio
    async def test_no_active_campaigns(self, mock_db):
        """Return zero when no active campaigns."""
        with patch("reporting.pnl.db", mock_db):
            mock_db.run_query = AsyncMock(return_value=[{"active_premium": None, "campaign_count": 0}])
            
            result = await get_active_premium()
            
            assert result["active_premium"] == 0.0
            assert result["campaign_count"] == 0

    @pytest.mark.asyncio
    async def test_empty_result_set(self, mock_db):
        """Return zero when query returns empty list."""
        with patch("reporting.pnl.db", mock_db):
            mock_db.run_query = AsyncMock(return_value=[])
            
            result = await get_active_premium()
            
            assert result["active_premium"] == 0.0
            assert result["campaign_count"] == 0


class TestCashUtilization:
    """`get_cash_utilization` had no test at all before the budget work.

    It now delegates its collateral arithmetic to `strategy.wheel_capital`, so
    the DB patch target is there — patching `reporting.pnl.db` alone would
    silently exercise nothing.
    """

    @pytest.mark.asyncio
    async def test_reports_collateral_and_the_budget_view(self):
        from unittest.mock import MagicMock
        mock_db = MagicMock()
        mock_db.run_query = AsyncMock(side_effect=[
            [{"ticker": "INTC", "collateral": 13_000.0}],
            [{"ticker": "PLTR", "shares_held": 100, "avg_cost_basis": 130.0}],
        ])
        mock_ibkr = MagicMock()
        mock_ibkr.get_settled_cash = AsyncMock(return_value=20_000.0)

        with patch("db.connection.db", mock_db), patch("ibkr.client.ibkr", mock_ibkr):
            from reporting.pnl import get_cash_utilization
            result = await get_cash_utilization()

        # Original keys three live consumers depend on.
        assert result["settled_cash"] == 20_000.0
        assert result["collateral_tied"] == 13_000.0
        assert result["total_capital"] == 33_000.0
        assert result["utilization_pct"] == pytest.approx(39.4, abs=0.1)

        # Budget view. Assigned stock counts against the budget but NOT against
        # collateral_tied, which is options-only by long-standing definition.
        assert result["assigned_cost"] == 13_000.0
        assert result["wheel_committed"] == 26_000.0
        assert result["budget_remaining"] == 24_000.0
        assert result["budget_used_pct"] == pytest.approx(52.0, abs=0.1)

    @pytest.mark.asyncio
    async def test_an_empty_book_does_not_divide_by_zero(self):
        from unittest.mock import MagicMock
        mock_db = MagicMock()
        mock_db.run_query = AsyncMock(side_effect=[[], []])
        mock_ibkr = MagicMock()
        mock_ibkr.get_settled_cash = AsyncMock(return_value=0.0)

        with patch("db.connection.db", mock_db), patch("ibkr.client.ibkr", mock_ibkr):
            from reporting.pnl import get_cash_utilization
            result = await get_cash_utilization()

        assert result["utilization_pct"] == 0
        assert result["total_capital"] == 0.0


class TestOpenCspMark:
    """The number the reports were getting wrong.

    `get_active_premium` sums premium collected and was displayed as
    "Active Premium (Unrealized)" with a + sign, even when the
    same positions marked at a large loss.
    """

    @pytest.mark.asyncio
    async def test_an_itm_put_marks_below_the_premium_collected(self):
        from unittest.mock import MagicMock
        mock_db = MagicMock()
        # TSLA sold at a $400 strike, trading at $300.0.
        mock_db.run_query = AsyncMock(return_value=[
            {"ticker": "TSLA", "strike_price": 400.0, "contracts": 1,
             "premium_received": 1200.0},
        ])

        with patch("reporting.pnl.db", mock_db), \
             patch("reporting.exposure.fetch_spot_prices",
                   AsyncMock(return_value={"TSLA": 300.0})):
            from reporting.pnl import get_open_csp_mark
            result = await get_open_csp_mark()

        # intrinsic = (400 - 300.0) * 100 = 10,000
        assert result["intrinsic"] == pytest.approx(10_000.0)
        assert result["mark"] == pytest.approx(1_200.0 - 10_000.0)
        assert result["mark"] < 0
        assert result["underwater"][0]["ticker"] == "TSLA"

    @pytest.mark.asyncio
    async def test_an_otm_put_marks_at_the_full_premium(self):
        from unittest.mock import MagicMock
        mock_db = MagicMock()
        mock_db.run_query = AsyncMock(return_value=[
            {"ticker": "AAPL", "strike_price": 320.0, "contracts": 1,
             "premium_received": 500.0},
        ])

        with patch("reporting.pnl.db", mock_db), \
             patch("reporting.exposure.fetch_spot_prices",
                   AsyncMock(return_value={"AAPL": 340.0})):
            from reporting.pnl import get_open_csp_mark
            result = await get_open_csp_mark()

        assert result["mark"] == pytest.approx(500.0)
        assert result["underwater"] == []

    @pytest.mark.asyncio
    async def test_contracts_scale_the_intrinsic_loss(self):
        from unittest.mock import MagicMock
        mock_db = MagicMock()
        mock_db.run_query = AsyncMock(return_value=[
            {"ticker": "INTC", "strike_price": 130.0, "contracts": 2,
             "premium_received": 2400.0},
        ])

        with patch("reporting.pnl.db", mock_db), \
             patch("reporting.exposure.fetch_spot_prices",
                   AsyncMock(return_value={"INTC": 90.0})):
            from reporting.pnl import get_open_csp_mark
            result = await get_open_csp_mark()

        # (130 - 90.0) * 100 * 2 contracts
        assert result["intrinsic"] == pytest.approx(8_000.0)

    @pytest.mark.asyncio
    async def test_an_unpriced_ticker_is_reported_not_silently_counted_as_a_win(self):
        """A stale-price day must not look like a good one."""
        from unittest.mock import MagicMock
        mock_db = MagicMock()
        mock_db.run_query = AsyncMock(return_value=[
            {"ticker": "WBD", "strike_price": 25.0, "contracts": 1,
             "premium_received": 100.0},
        ])

        with patch("reporting.pnl.db", mock_db), \
             patch("reporting.exposure.fetch_spot_prices", AsyncMock(return_value={})):
            from reporting.pnl import get_open_csp_mark
            result = await get_open_csp_mark()

        assert result["unpriced"] == ["WBD"]
        assert result["mark"] == pytest.approx(100.0)

    @pytest.mark.asyncio
    async def test_no_open_puts_marks_flat(self):
        from unittest.mock import MagicMock
        mock_db = MagicMock()
        mock_db.run_query = AsyncMock(return_value=[])

        with patch("reporting.pnl.db", mock_db):
            from reporting.pnl import get_open_csp_mark
            result = await get_open_csp_mark()

        assert result == {"mark": 0.0, "premium": 0.0, "intrinsic": 0.0,
                          "position_count": 0, "unpriced": [], "underwater": []}
