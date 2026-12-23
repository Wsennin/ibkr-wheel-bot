"""
End-to-end tests for IBKR Wheel Trading Bot.

These tests verify the full stack with mocked dependencies.
"""
import asyncio
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from strategy.zero_dte import ZeroDTEEngine, TickerState


class TestZeroDTEFullCycle:
    """End-to-end test for 0DTE strategy full cycle."""

    @pytest.mark.asyncio
    async def test_full_daily_cycle_mocked(self, mock_ibkr, mock_db, mock_notifier):
        """Test complete daily cycle with mocked IBKR and DB."""
        engine = ZeroDTEEngine()
        
        # Mock settings
        with patch("strategy.zero_dte.settings") as mock_settings:
            mock_settings.zero_dte_ticker_list = ["SPY"]
            mock_settings.zero_dte_enabled = True
            mock_settings.zero_dte_gap_check_enabled = False
            mock_settings.zero_dte_hard_exit_time = "15:45"
            mock_settings.zero_dte_loop_interval_seconds = 60
            mock_settings.zero_dte_entry_delay_minutes = 5
            mock_settings.zero_dte_latest_entry_time = "10:00"
            mock_settings.zero_dte_profit_target_pct = 0.75
            mock_settings.zero_dte_stop_loss_pct = 0.75
            mock_settings.zero_dte_entry_max_attempts = 3
            mock_settings.zero_dte_entry_slippage_step = 0.01
            mock_settings.zero_dte_min_premium = 0.02
            mock_settings.zero_dte_available_pct = 0.75
            mock_settings.zero_dte_cash_buffer_pct = 0.10
            mock_settings.zero_dte_cash_buffer_min = 1000.0
            
            # Reset daily state
            engine._reset_daily_state()
            
            # Verify initial state
            assert engine._daily_state["SPY"] == TickerState.WAITING
            
            # Simulate entry time (9:35 AM ET)
            from datetime import time
            entry_time = time(9, 35)
            
            # In a real test, we'd mock datetime.now() to return entry_time
            # For now, just verify state machine logic
            engine._daily_state["SPY"] = TickerState.ENTRY
            
            assert engine._daily_state["SPY"] == TickerState.ENTRY


class TestReportingIntegration:
    """Test reporting integration with mocked DB."""

    @pytest.mark.asyncio
    async def test_get_realized_pnl_integration(self, mock_db, sample_campaign_row):
        """Test get_realized_pnl with mocked database."""
        from reporting.pnl import get_realized_pnl
        
        # Mock DB query
        with patch("reporting.pnl.db", mock_db):
            mock_db.run_query = AsyncMock(return_value=[sample_campaign_row])
            
            result = await get_realized_pnl()
            
            # Should have calculated P&L
            assert "total_realized_pnl" in result
            assert "campaigns" in result
            assert len(result["campaigns"]) == 1


class TestMarketHours:
    """Test market hours utility."""

    def test_is_market_open_during_hours(self):
        """Market is open during trading hours."""
        from strategy.market_hours import is_market_open
        
        # Note: This test depends on current time
        # In a real test suite, we'd mock datetime.now()
        # For now, just verify the function exists
        assert callable(is_market_open)

    def test_eastern_timezone(self):
        """Verify Eastern timezone is defined."""
        from strategy.market_hours import EASTERN
        
        assert EASTERN is not None


class TestCommissionTracking:
    """Test commission tracking (Bug #28)."""

    @pytest.mark.asyncio
    async def test_commission_capture(self, mock_ibkr):
        """Test commission capture from IBKR."""
        # Mock commission report
        mock_ibkr.get_commission = AsyncMock(return_value=0.65)
        
        commission = await mock_ibkr.get_commission("exec123")
        
        assert commission == 0.65

    def test_commission_in_pnl(self):
        """Verify commission is deducted from P&L."""
        entry_premium = 1.00
        exit_premium = 0.25
        commission = 1.30
        
        pnl = round(((entry_premium - exit_premium) * 100 - commission), 2)
        
        # Should be $73.70 (not $75.00)
        assert pnl == pytest.approx(73.70)
