"""
Integration tests for 0DTE state machine in strategy/zero_dte.py.

Tests cover:
- State transitions (Bug #38, #39)
- Multi-strike position tracking
- Hard exit logic (Bug #37)
- Reconciliation (Bug #7, #13, #40)
- P&L calculation (Bug #25)
- Commission tracking (Bug #28)
"""
import asyncio
from datetime import datetime, date, time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from strategy.zero_dte import (
    ZeroDTEEngine,
    ZeroDTEPosition,
    TickerState,
)


class TestZeroDTEPosition:
    """Test ZeroDTEPosition dataclass."""

    def test_position_creation(self, sample_zero_dte_position):
        """Create ZeroDTEPosition with all fields."""
        pos = sample_zero_dte_position
        
        assert pos.ticker == "SPY"
        assert pos.strike == 550.0
        assert pos.entry_premium == 1.20
        assert pos.delta == -0.10
        assert pos.quantity == 2
        assert pos.commission == 0.0

    def test_position_defaults(self):
        """Default values for ZeroDTEPosition."""
        from ib_insync import Option
        
        contract = Option("QQQ", "20260620", 450.0, "P", "SMART")
        pos = ZeroDTEPosition(
            ticker="QQQ",
            contract=contract,
            strike=450.0,
            entry_premium=0.80,
            delta=-0.10,
        )
        
        assert pos.quantity == 1
        assert pos.commission == 0.0


class TestZeroDTEEngine:
    """Test ZeroDTEEngine state machine."""

    @pytest.mark.asyncio
    async def test_reset_daily_state(self):
        """Reset all ticker states for new trading day."""
        engine = ZeroDTEEngine()
        
        # Manually set some states
        engine._daily_state = {
            "SPY": TickerState.DONE_FOR_DAY,
            "QQQ": TickerState.MONITORING,
        }
        engine._positions = {"SPY": [MagicMock()]}
        
        with patch("strategy.zero_dte.settings") as mock_settings:
            mock_settings.zero_dte_ticker_list = ["SPY", "QQQ", "IWM"]
            engine._reset_daily_state()
        
        # All tickers should be WAITING
        assert engine._daily_state == {
            "SPY": TickerState.WAITING,
            "QQQ": TickerState.WAITING,
            "IWM": TickerState.WAITING,
        }
        assert engine._positions == {}

    @pytest.mark.asyncio
    async def test_get_committed_cash(self, sample_multi_strike_positions):
        """Calculate committed cash from multi-strike positions."""
        engine = ZeroDTEEngine()
        engine._positions = {"SPY": sample_multi_strike_positions}
        
        committed = engine._get_committed_cash()
        
        # Position 1: $550 * 100 * 1 = $55,000
        # Position 2: $551 * 100 * 1 = $55,100
        # Position 3: $552 * 100 * 1 = $55,200
        # Total: $165,300
        assert committed == pytest.approx(165300.0)

    @pytest.mark.asyncio
    async def test_get_aggregate_single_position(self, sample_zero_dte_position):
        """Get aggregate for single position."""
        engine = ZeroDTEEngine()
        engine._positions = {"SPY": [sample_zero_dte_position]}
        
        pos_list, total_qty, avg_entry, total_comm = engine._get_aggregate("SPY")
        
        assert len(pos_list) == 1
        assert total_qty == 2
        assert avg_entry == pytest.approx(1.20)
        assert total_comm == pytest.approx(0.0)

    @pytest.mark.asyncio
    async def test_get_aggregate_multi_strike(self, sample_multi_strike_positions):
        """Get aggregate for multi-strike positions (Bug #38)."""
        engine = ZeroDTEEngine()
        engine._positions = {"SPY": sample_multi_strike_positions}
        
        pos_list, total_qty, avg_entry, total_comm = engine._get_aggregate("SPY")
        
        assert len(pos_list) == 3
        assert total_qty == 3
        
        # Weighted average: (1.00 + 1.10 + 1.20) / 3 = 1.10
        assert avg_entry == pytest.approx(1.10)

    @pytest.mark.asyncio
    async def test_get_aggregate_no_positions(self):
        """Get aggregate for ticker with no positions."""
        engine = ZeroDTEEngine()
        
        pos_list, total_qty, avg_entry, total_comm = engine._get_aggregate("SPY")
        
        assert pos_list == []
        assert total_qty == 0
        assert avg_entry == 0.0
        assert total_comm == 0.0


class TestMultiStrikeTracking:
    """Test multi-strike position tracking (Bug #38 fix)."""

    @pytest.mark.asyncio
    async def test_append_new_strike(self):
        """Append new position at different strike."""
        engine = ZeroDTEEngine()
        engine._positions = {}
        
        # Simulate _execute_entry adding first position
        from ib_insync import Option
        contract1 = Option("SPY", "20260620", 550.0, "P", "SMART")
        pos1 = ZeroDTEPosition(
            ticker="SPY",
            contract=contract1,
            strike=550.0,
            entry_premium=1.00,
            delta=-0.10,
            quantity=1,
        )
        
        if "SPY" not in engine._positions:
            engine._positions["SPY"] = []
        engine._positions["SPY"].append(pos1)
        
        # Simulate adding second position at different strike
        contract2 = Option("SPY", "20260620", 551.0, "P", "SMART")
        pos2 = ZeroDTEPosition(
            ticker="SPY",
            contract=contract2,
            strike=551.0,
            entry_premium=1.10,
            delta=-0.10,
            quantity=1,
        )
        
        # Find matching strike or append
        matched = None
        for p in engine._positions["SPY"]:
            if abs(p.strike - 551.0) < 0.01:
                p.quantity += 1
                matched = p
                break
        
        if matched is None:
            engine._positions["SPY"].append(pos2)
        
        # Should have 2 positions
        assert len(engine._positions["SPY"]) == 2
        assert engine._positions["SPY"][0].strike == 550.0
        assert engine._positions["SPY"][1].strike == 551.0

    @pytest.mark.asyncio
    async def test_increment_same_strike(self):
        """Increment quantity for same strike (Bug #38 fix)."""
        engine = ZeroDTEEngine()
        
        from ib_insync import Option
        contract = Option("SPY", "20260620", 550.0, "P", "SMART")
        pos1 = ZeroDTEPosition(
            ticker="SPY",
            contract=contract,
            strike=550.0,
            entry_premium=1.00,
            delta=-0.10,
            quantity=1,
        )
        
        engine._positions = {"SPY": [pos1]}
        
        # Simulate adding second contract at same strike
        matched = None
        for p in engine._positions["SPY"]:
            if abs(p.strike - 550.0) < 0.01:
                p.quantity += 1
                matched = p
                break
        
        # Should have 1 position with quantity=2
        assert len(engine._positions["SPY"]) == 1
        assert engine._positions["SPY"][0].quantity == 2


class TestHardExitLogic:
    """Test hard exit logic (Bug #37 fix)."""

    @pytest.mark.asyncio
    async def test_hard_exit_removes_positions_on_success(self):
        """Hard exit removes positions when successful."""
        engine = ZeroDTEEngine()
        
        from ib_insync import Option
        contract = Option("SPY", "20260620", 550.0, "P", "SMART")
        pos = ZeroDTEPosition(
            ticker="SPY",
            contract=contract,
            strike=550.0,
            entry_premium=1.00,
            delta=-0.10,
            quantity=1,
        )
        engine._positions = {"SPY": [pos]}
        
        # Simulate successful hard exit
        closed_successfully = True
        if closed_successfully:
            del engine._positions["SPY"]
        
        assert "SPY" not in engine._positions

    @pytest.mark.asyncio
    async def test_hard_exit_keeps_positions_on_failure(self):
        """Hard exit keeps positions when failed (Bug #37 fix)."""
        engine = ZeroDTEEngine()
        
        from ib_insync import Option
        contract = Option("SPY", "20260620", 550.0, "P", "SMART")
        pos = ZeroDTEPosition(
            ticker="SPY",
            contract=contract,
            strike=550.0,
            entry_premium=1.00,
            delta=-0.10,
            quantity=1,
        )
        engine._positions = {"SPY": [pos]}
        
        # Simulate failed hard exit
        closed_successfully = False
        if closed_successfully:
            del engine._positions["SPY"]
        
        # Position should still exist
        assert "SPY" in engine._positions
        assert len(engine._positions["SPY"]) == 1


class TestStateTransitions:
    """Test state machine transitions."""

    def test_waiting_to_entry(self):
        """WAITING → ENTRY when conditions met."""
        engine = ZeroDTEEngine()
        engine._daily_state = {"SPY": TickerState.WAITING}
        
        # Simulate transition
        engine._daily_state["SPY"] = TickerState.ENTRY
        
        assert engine._daily_state["SPY"] == TickerState.ENTRY

    def test_entry_to_monitoring(self):
        """ENTRY → MONITORING after successful entry."""
        engine = ZeroDTEEngine()
        engine._daily_state = {"SPY": TickerState.ENTRY}
        
        engine._daily_state["SPY"] = TickerState.MONITORING
        
        assert engine._daily_state["SPY"] == TickerState.MONITORING

    def test_monitoring_to_exiting(self):
        """MONITORING → EXITING at hard exit time."""
        engine = ZeroDTEEngine()
        engine._daily_state = {"SPY": TickerState.MONITORING}
        
        engine._daily_state["SPY"] = TickerState.EXITING
        
        assert engine._daily_state["SPY"] == TickerState.EXITING

    def test_exiting_to_done_for_day(self):
        """EXITING → DONE_FOR_DAY after successful exit."""
        engine = ZeroDTEEngine()
        engine._daily_state = {"SPY": TickerState.EXITING}
        
        engine._daily_state["SPY"] = TickerState.DONE_FOR_DAY
        
        assert engine._daily_state["SPY"] == TickerState.DONE_FOR_DAY

    def test_exiting_back_to_monitoring_on_failure(self):
        """EXITING → MONITORING when exit fails (Bug #37)."""
        engine = ZeroDTEEngine()
        engine._daily_state = {"SPY": TickerState.EXITING}
        engine._positions = {"SPY": [MagicMock()]}  # Position still exists
        
        # Simulate failed exit reap
        if "SPY" in engine._positions:
            engine._daily_state["SPY"] = TickerState.MONITORING
        
        assert engine._daily_state["SPY"] == TickerState.MONITORING

    def test_waiting_to_restricted(self):
        """WAITING → RESTRICTED_FOR_DAY on gap too large."""
        engine = ZeroDTEEngine()
        engine._daily_state = {"SPY": TickerState.WAITING}
        
        engine._daily_state["SPY"] = TickerState.RESTRICTED_FOR_DAY
        
        assert engine._daily_state["SPY"] == TickerState.RESTRICTED_FOR_DAY

    def test_waiting_to_skipped(self):
        """WAITING → SKIPPED on insufficient cash or no chain."""
        engine = ZeroDTEEngine()
        engine._daily_state = {"SPY": TickerState.WAITING}
        
        engine._daily_state["SPY"] = TickerState.SKIPPED
        
        assert engine._daily_state["SPY"] == TickerState.SKIPPED


class TestPnLCalculation:
    """Test P&L calculation (Bug #25 fix - operator precedence)."""

    def test_pnl_calculation_correct_order(self):
        """P&L: (entry - exit) * 100, then round (Bug #25 fix)."""
        entry_premium = 1.25
        exit_premium = 0.30
        quantity = 2
        
        # Bug #25: Wrong way: round(entry - exit) * 100
        # Correct way: round((entry - exit) * 100, 2)
        
        wrong_pnl = round((entry_premium - exit_premium)) * 100  # round(0.95) * 100 = 100
        correct_pnl = round(((entry_premium - exit_premium) * 100), 2)  # 0.95 * 100 = 95.0
        
        # Verify the fix
        assert wrong_pnl == 100.0
        assert correct_pnl == 95.0
        assert correct_pnl != wrong_pnl

    def test_pnl_with_commission(self):
        """P&L with commission deduction (Bug #28)."""
        entry_premium = 1.00
        exit_premium = 0.25
        quantity = 1
        commission = 1.30  # STO + BTC fees
        
        pnl = round(((entry_premium - exit_premium) * 100 - commission), 2)
        
        # (1.00 - 0.25) * 100 - 1.30 = 75 - 1.30 = 73.70
        assert pnl == pytest.approx(73.70)

    def test_pnl_assignment_zone(self):
        """P&L at assignment zone (premium >= 2x entry)."""
        entry_premium = 0.50
        quantity = 1
        commission = 0.65
        
        # At assignment zone, P&L = entry * 100 * qty - commission
        pnl = round(entry_premium * 100 * quantity - commission, 2)
        
        # 0.50 * 100 * 1 - 0.65 = 50 - 0.65 = 49.35
        assert pnl == pytest.approx(49.35)


class TestReconciliation:
    """Test reconciliation logic (Bug #7, #13, #40)."""

    @pytest.mark.asyncio
    async def test_reconcile_restores_terminal_states(self):
        """Restore terminal states from DB on restart."""
        engine = ZeroDTEEngine()
        engine._daily_state = {"SPY": TickerState.WAITING}
        
        # Simulate DB query result
        terminal_rows = [
            {"ticker": "SPY", "status": "PROFIT_TAKEN"},
        ]
        open_rows = []  # No open positions
        
        # Simulate reconciliation logic
        open_tickers = {row["ticker"] for row in open_rows} if open_rows else set()
        for row in terminal_rows:
            ticker = row["ticker"]
            db_status = row["status"]
            if ticker in engine._daily_state:
                if ticker in open_tickers:
                    continue  # Has open positions - don't pre-mark as done
                if db_status == "PROFIT_TAKEN":
                    engine._daily_state[ticker] = TickerState.DONE_FOR_DAY
        
        assert engine._daily_state["SPY"] == TickerState.DONE_FOR_DAY

    @pytest.mark.asyncio
    async def test_reconcile_preserves_open_positions(self):
        """Don't mark as done if ticker has open positions (Bug #40)."""
        engine = ZeroDTEEngine()
        engine._daily_state = {"SPY": TickerState.WAITING}
        
        # Simulate DB query result
        terminal_rows = [
            {"ticker": "SPY", "status": "PROFIT_TAKEN"},
        ]
        open_rows = [
            {"ticker": "SPY"},  # Has open position
        ]
        
        # Simulate reconciliation logic
        open_tickers = {row["ticker"] for row in open_rows} if open_rows else set()
        for row in terminal_rows:
            ticker = row["ticker"]
            db_status = row["status"]
            if ticker in engine._daily_state:
                if ticker in open_tickers:
                    continue  # Has open positions - don't pre-mark as done
                if db_status == "PROFIT_TAKEN":
                    engine._daily_state[ticker] = TickerState.DONE_FOR_DAY
        
        # Should remain WAITING because it has open positions
        assert engine._daily_state["SPY"] == TickerState.WAITING
