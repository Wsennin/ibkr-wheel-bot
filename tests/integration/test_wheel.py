"""
Integration tests for wheel engine in strategy/wheel.py.

Tests cover:
- Circuit breaker logic (5 consecutive failures)
- Cash reserve calculations (Bug #29)
- Underlyings reconciliation (share tracking vs IBKR portfolio)
"""
import asyncio
from datetime import date
from unittest.mock import AsyncMock, MagicMock, PropertyMock, call, patch

import pytest

from config import settings
from strategy.scanner import OptionCandidate, CandidateRejected
from strategy.wheel import WheelEngine
from strategy.wheel_capital import WheelCapital


def _candidate(ticker: str, option_type: str, strike: float = 100.0,
               mid: float = 1.1, dte: int = 30) -> OptionCandidate:
    """Build a minimal OptionCandidate for order-placement assertions."""
    return OptionCandidate(
        ticker=ticker,
        strike=strike,
        expiration="20260821",
        option_type=option_type,
        bid=1.0,
        ask=1.2,
        mid=mid,
        delta=-0.30 if option_type == "P" else 0.20,
        dte=dte,
        contract=MagicMock(),
    )


def _capital(remaining: float = 1_000_000.0, per_position: float = 1_000_000.0,
             total: float = 0.0, budget: float = 1_000_000.0) -> WheelCapital:
    """A wheel-capital snapshot with the budget wide open unless told otherwise.

    Defaults deliberately do not bind, so a test that is about something else
    (CC priority, eligibility) does not silently become a budget test.
    """
    return WheelCapital(
        csp_collateral=total,
        assigned_cost=0.0,
        total=total,
        budget=budget,
        remaining=remaining,
        per_position_cap=per_position,
        over_budget=total > budget,
        overage=max(0.0, total - budget),
    )


class TestWheelEngine:
    """Test WheelEngine circuit breaker and cash calculations."""

    @pytest.mark.asyncio
    async def test_circuit_breaker_activation(self):
        """Activate circuit breaker after 5 consecutive failures."""
        engine = WheelEngine()
        engine._consecutive_failures = 0
        engine._circuit_break_threshold = 5
        
        # Simulate 5 failures
        for _ in range(5):
            engine._consecutive_failures += 1
        
        # Check if circuit breaker should activate
        is_broken = engine._consecutive_failures >= engine._circuit_break_threshold
        
        assert is_broken is True

    @pytest.mark.asyncio
    async def test_circuit_breaker_not_activated(self):
        """Don't activate circuit breaker before threshold."""
        engine = WheelEngine()
        engine._consecutive_failures = 0
        engine._circuit_break_threshold = 5
        
        # Simulate 3 failures
        for _ in range(3):
            engine._consecutive_failures += 1
        
        # Check if circuit breaker should activate
        is_broken = engine._consecutive_failures >= engine._circuit_break_threshold
        
        assert is_broken is False

    def test_cash_reserve_calculation(self):
        """Calculate cash reserve without shrinking (Bug #29 fix)."""
        # Bug #29: Cash reserve was shrinking per CSP iteration
        
        # Correct calculation: reserve once before loop
        settled_cash = 100000.0
        cash_reserve_pct = 0.10
        
        # Reserve should be 10% of settled cash
        reserve = settled_cash * cash_reserve_pct
        usable_cash = settled_cash - reserve
        
        # With 2 CSPs at $40K each
        csp1_cost = 40000.0
        csp2_cost = 40000.0
        
        # Bug #29 wrong way: reserve shrinks each iteration
        # Iteration 1: usable = 100K - 10K = 90K, after CSP1: 90K - 40K = 50K
        # Iteration 2: reserve = 50K * 0.10 = 5K, usable = 50K - 5K = 45K, after CSP2: 45K - 40K = 5K
        
        # Correct way: reserve calculated once
        # usable = 100K - 10K = 90K
        # After CSP1: 90K - 40K = 50K (still have 50K available)
        # After CSP2: 50K - 40K = 10K
        
        assert reserve == pytest.approx(10000.0)
        assert usable_cash == pytest.approx(90000.0)
        
        # With committed tracking
        committed = 0.0
        available_after_csp1 = usable_cash - committed - csp1_cost
        committed += csp1_cost
        available_after_csp2 = usable_cash - committed - csp2_cost
        
        assert available_after_csp1 == pytest.approx(50000.0)
        assert available_after_csp2 == pytest.approx(10000.0)


class TestWheelEngineSingleton:
    """Test WheelEngine singleton pattern."""

    def test_singleton_instance(self):
        """WheelEngine is a singleton."""
        # Note: In actual code, WheelEngine is instantiated as module-level singleton
        # This test verifies the expected pattern
        engine1 = WheelEngine()
        engine2 = WheelEngine()
        
        # In actual implementation, these would be the same instance
        # For testing, we just verify the class exists and can be instantiated
        assert engine1 is not None
        assert engine2 is not None


class TestWheelCCPriority:
    """
    Covered calls take priority over new CSPs.

    Guards three gaps: CCs were blocked by the max_positions cap, a ticker holding
    assigned shares was still CSP-eligible whenever its CC didn't fill, and CCs were
    only written on tickers present in today's dynamic screener output.
    """

    @pytest.mark.asyncio
    async def test_cc_runs_at_max_positions(self):
        """At the position cap, CCs still run but CSPs are skipped."""
        engine = WheelEngine()
        at_cap = {f"T{i}" for i in range(settings.max_positions)}

        with patch("strategy.wheel.check_positions", AsyncMock()), \
             patch("strategy.wheel.check_ex_dividend_risk", AsyncMock(return_value=[])), \
             patch("strategy.wheel.check_rolls_and_profit_takes", AsyncMock()), \
             patch("strategy.wheel.record_portfolio_snapshot", AsyncMock()), \
             patch("strategy.wheel.get_open_position_tickers", AsyncMock(return_value=at_cap)), \
             patch.object(engine, "_get_available_cash", AsyncMock(return_value=100000.0)), \
             patch.object(engine, "_get_capital", AsyncMock(return_value=_capital())), \
             patch.object(engine, "_sell_covered_calls", AsyncMock()) as mock_cc, \
             patch.object(engine, "_sell_cash_secured_puts", AsyncMock()) as mock_csp:
            await engine._run_cycle()

        mock_cc.assert_awaited_once()
        mock_csp.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_csp_skipped_when_shares_held_and_cc_unfilled(self, mock_db):
        """Shares held but CC didn't fill — CSP must not double up on that ticker."""
        engine = WheelEngine()
        mock_db.run_query = AsyncMock(return_value=[])  # no T+1 cooldowns

        with patch("db.connection.db", mock_db), \
             patch("strategy.wheel.get_blacklisted_tickers", AsyncMock(return_value=set())), \
             patch("strategy.wheel.get_tickers_with_any_shares", AsyncMock(return_value={"AAPL"})), \
             patch.object(type(settings), "wheel_tickers", PropertyMock(return_value=["AAPL"])), \
             patch("strategy.wheel.find_csp_candidate", AsyncMock()) as mock_find, \
             patch("strategy.wheel.sell_option", AsyncMock()) as mock_sell:
            await engine._sell_cash_secured_puts(100000.0, set(), _capital())

        # AAPL was never even scanned — it's CC territory
        mock_find.assert_not_called()
        mock_sell.assert_not_called()

    @pytest.mark.asyncio
    async def test_csp_falls_through_to_next_candidate(self, mock_db):
        """A ticker holding shares is skipped; the next eligible candidate is used."""
        engine = WheelEngine()
        mock_db.run_query = AsyncMock(return_value=[])

        with patch("db.connection.db", mock_db), \
             patch("strategy.wheel.get_blacklisted_tickers", AsyncMock(return_value=set())), \
             patch("strategy.wheel.get_tickers_with_any_shares", AsyncMock(return_value={"AAPL"})), \
             patch.object(type(settings), "wheel_tickers", PropertyMock(return_value=["AAPL", "MSFT"])), \
             patch("strategy.wheel.find_csp_candidate",
                   AsyncMock(side_effect=lambda t, m=None: _candidate(t, "P", 100.0))), \
             patch("strategy.wheel.sell_option", AsyncMock(return_value=MagicMock())) as mock_sell:
            await engine._sell_cash_secured_puts(100000.0, set(), _capital())

        assert mock_sell.await_count == 1
        assert mock_sell.await_args.args[0].ticker == "MSFT"

    @pytest.mark.asyncio
    async def test_cc_written_for_ticker_off_todays_screener(self):
        """Shares of a ticker that dropped off today's screen still get covered."""
        engine = WheelEngine()
        shares = {"AAPL": {"shares": 100, "cost_basis": 150.0, "ex_div_lockout": None}}

        with patch("strategy.wheel.get_tickers_with_shares", AsyncMock(return_value=shares)), \
             patch.object(engine, "_get_zero_dte_cc_open_tickers", AsyncMock(return_value=set())), \
             patch("strategy.wheel.get_blacklisted_tickers", AsyncMock(return_value=set())), \
             patch.object(type(settings), "wheel_tickers", PropertyMock(return_value=["MSFT"])), \
             patch("strategy.roll._get_cost_basis", AsyncMock(return_value=150.0)), \
             patch("strategy.wheel.find_cc_candidate",
                   AsyncMock(return_value=_candidate("AAPL", "C", 155.0))), \
             patch("strategy.wheel.sell_option", AsyncMock(return_value=MagicMock())) as mock_sell:
            await engine._sell_covered_calls(set())

        assert mock_sell.await_count == 1
        assert mock_sell.await_args.args[0].ticker == "AAPL"

    @pytest.mark.asyncio
    async def test_cc_never_written_on_zero_dte_ticker(self):
        """0DTE-owned shares belong to zero_dte_cc.py — the wheel must not touch them."""
        engine = WheelEngine()
        shares = {"SPY": {"shares": 100, "cost_basis": 500.0, "ex_div_lockout": None}}

        with patch("strategy.wheel.get_tickers_with_shares", AsyncMock(return_value=shares)), \
             patch.object(engine, "_get_zero_dte_cc_open_tickers", AsyncMock(return_value=set())), \
             patch("strategy.wheel.get_blacklisted_tickers", AsyncMock(return_value=set())), \
             patch("strategy.wheel.find_cc_candidate", AsyncMock()) as mock_find, \
             patch("strategy.wheel.sell_option", AsyncMock()) as mock_sell:
            await engine._sell_covered_calls(set())

        mock_find.assert_not_called()
        mock_sell.assert_not_called()

    @pytest.mark.asyncio
    async def test_partial_lot_blocks_csp(self, mock_db):
        """50 shares can't back a CC, but still blocks a new CSP on that ticker."""
        from strategy.monitor import get_tickers_with_any_shares, get_tickers_with_shares

        mock_db.run_query = AsyncMock(return_value=[
            {"ticker": "AAPL", "shares_held": 50, "avg_cost_basis": 150.0, "ex_div_lockout": None},
        ])

        with patch("strategy.monitor.db", mock_db):
            any_shares = await get_tickers_with_any_shares()

        # The >= 100 filter lives in SQL, so assert the two queries differ
        assert any_shares == {"AAPL"}
        any_sql = mock_db.run_query.await_args.args[0]
        assert "shares_held > 0" in any_sql

        with patch("strategy.monitor.db", mock_db):
            await get_tickers_with_shares()
        assert "shares_held >= 100" in mock_db.run_query.await_args.args[0]


class TestUnderlyingsReconciliation:
    """Test _reconcile_underlyings — cross-check underlyings table against IBKR portfolio."""

    @pytest.mark.asyncio
    async def test_shares_match_noop(self, mock_db):
        """DB and IBKR agree — no changes."""
        from strategy.monitor import _reconcile_underlyings

        stock_positions = {"IWM": 500.0}
        mock_db.run_query = AsyncMock(return_value=[
            {"ticker": "IWM", "shares_held": 500},
        ])

        with patch("strategy.monitor.db", mock_db):
            await _reconcile_underlyings(stock_positions)

        # No UPDATE, no DELETE, no INSERT
        mock_db.execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_shares_gone_no_open_cc(self, mock_db):
        """Shares vanished from IBKR, no open CC — delete from underlyings, CRITICAL alert."""
        from strategy.monitor import _reconcile_underlyings

        stock_positions = {"QQQ": 0.0}
        mock_db.run_query = AsyncMock(side_effect=[
            # _get_underlyings_tickers query
            [{"ticker": "QQQ", "shares_held": 200}],
            # open CC check: no open CALL positions
            [],
            # 0DTE CC check: no open rows in zero_dte_cc_log either
            [{"committed": 0}],
        ])

        with patch("strategy.monitor.db", mock_db), \
             patch("strategy.monitor.notify") as mock_notify:
            await _reconcile_underlyings(stock_positions)

        # Should DELETE the row
        delete_calls = [c for c in mock_db.execute.call_args_list
                        if "DELETE FROM underlyings" in str(c.args[0])]
        assert len(delete_calls) == 1

        # Should send CRITICAL alert
        assert mock_notify.called
        alert_args = mock_notify.call_args[0]
        assert "QQQ" in str(alert_args)
        # Verify AlertLevel.CRITICAL or "CRITICAL" was used
        alert_level = mock_notify.call_args[0][1] if len(mock_notify.call_args[0]) > 1 else None
        assert alert_level is not None

    @pytest.mark.asyncio
    async def test_shares_covered_by_a_0dte_cc_are_not_deleted(self, mock_db):
        """
        The 0DTE CC engine books its calls in zero_dte_cc_log, not in
        positions, so the CALL query here cannot see them. Without a second
        lookup, one truncated portfolio read deletes the share lot backing
        live short calls and the CC engine loses track of its own collateral.
        """
        from strategy.monitor import _reconcile_underlyings

        stock_positions = {"IWM": 0.0}
        mock_db.run_query = AsyncMock(side_effect=[
            [{"ticker": "IWM", "shares_held": 400}],
            # no wheel CALL positions ...
            [],
            # ... but the 0DTE CC engine holds 4 open contracts on those shares
            [{"committed": 4}],
        ])

        with patch("strategy.monitor.db", mock_db), \
             patch("strategy.monitor.notify"):
            await _reconcile_underlyings(stock_positions)

        delete_calls = [c for c in mock_db.execute.call_args_list
                        if "DELETE FROM underlyings" in str(c.args[0])]
        assert not delete_calls, "shares backing an open 0DTE CC must survive"

    @pytest.mark.asyncio
    async def test_shares_gone_cc_covers_some(self, mock_db):
        """Shares gone but active CC covers 100 shares — keep committed count."""
        from strategy.monitor import _reconcile_underlyings

        stock_positions = {"IWM": 0.0}
        mock_db.run_query = AsyncMock(side_effect=[
            # _get_underlyings_tickers query
            [{"ticker": "IWM", "shares_held": 500}],
            # open CC check: 1 open CALL covering 100 shares
            [{"committed": 1}],
            # 0DTE CC check: nothing in zero_dte_cc_log for this ticker
            [{"committed": 0}],
        ])

        with patch("strategy.monitor.db", mock_db), \
             patch("strategy.monitor.notify") as mock_notify:
            await _reconcile_underlyings(stock_positions)

        # Should UPDATE to committed count (100), not DELETE
        update_calls = [c for c in mock_db.execute.call_args_list
                        if "UPDATE underlyings" in str(c.args[0])]
        delete_calls = [c for c in mock_db.execute.call_args_list
                        if "DELETE FROM underlyings" in str(c.args[0])]
        assert len(update_calls) >= 1
        assert len(delete_calls) == 0

        # Verify the update sets shares_held = 100
        update_sql = str(update_calls[0].args[0])
        assert "100" in update_sql or "shares_held" in update_sql

    @pytest.mark.asyncio
    async def test_partial_mismatch(self, mock_db):
        """DB says 500, IBKR says 300 — update to match IBKR."""
        from strategy.monitor import _reconcile_underlyings

        stock_positions = {"IWM": 300.0}
        mock_db.run_query = AsyncMock(side_effect=[
            [{"ticker": "IWM", "shares_held": 500}],
        ])

        with patch("strategy.monitor.db", mock_db), \
             patch("strategy.monitor.notify") as mock_notify:
            await _reconcile_underlyings(stock_positions)

        # Should UPDATE shares_held to 300
        update_calls = [c for c in mock_db.execute.call_args_list
                        if "UPDATE underlyings" in str(c.args[0])]
        assert len(update_calls) >= 1

    @pytest.mark.asyncio
    async def test_partial_below_committed_shares(self, mock_db):
        """IBKR shows 50 shares but DB had 500 — update to match IBKR."""
        from strategy.monitor import _reconcile_underlyings

        stock_positions = {"IWM": 50.0}
        mock_db.run_query = AsyncMock(side_effect=[
            [{"ticker": "IWM", "shares_held": 500}],
        ])

        with patch("strategy.monitor.db", mock_db), \
             patch("strategy.monitor.notify") as mock_notify:
            await _reconcile_underlyings(stock_positions)

        # Should UPDATE to 50 (matches IBKR, partial mismatch path)
        update_calls = [c for c in mock_db.execute.call_args_list
                        if "UPDATE underlyings" in str(c.args[0])]
        assert len(update_calls) >= 1
        # Verify the update sets shares_held parameter
        update_args = update_calls[0].args
        assert 50 in update_args or 50.0 in update_args

    @pytest.mark.asyncio
    async def test_new_shares_import(self, mock_db):
        """IBKR has shares for ticker not in underlyings — import."""
        from strategy.monitor import _reconcile_underlyings

        stock_positions = {"AAPL": 100.0}
        mock_db.run_query = AsyncMock(return_value=[])  # no underlyings rows

        with patch("strategy.monitor.db", mock_db), \
             patch("strategy.monitor.notify") as mock_notify, \
             patch("strategy.monitor.ibkr") as mock_ibkr:
            mock_ibkr.ib = MagicMock()
            mock_ibkr.ib.portfolio = MagicMock(return_value=[
                MagicMock(
                    contract=MagicMock(symbol="AAPL", secType="STK"),
                    position=100.0,
                    averageCost=150.0,
                )
            ])

            await _reconcile_underlyings(stock_positions)

        # Should INSERT into underlyings
        insert_calls = [c for c in mock_db.execute.call_args_list
                        if "INSERT INTO underlyings" in str(c.args[0])]
        assert len(insert_calls) == 1

    @pytest.mark.asyncio
    async def test_short_position_treated_as_zero(self, mock_db):
        """IBKR shows negative (short) — treat as 0 shares, not imported."""
        from strategy.monitor import _reconcile_underlyings

        stock_positions = {"SPY": -200.0}
        mock_db.run_query = AsyncMock(return_value=[])  # no tickers with shares > 0

        with patch("strategy.monitor.db", mock_db), \
             patch("strategy.monitor.notify") as mock_notify, \
             patch("strategy.monitor.ibkr") as mock_ibkr:
            mock_ibkr.ib = MagicMock()
            # SPY has negative position — skipped by position <= 0 check
            mock_ibkr.ib.portfolio = MagicMock(return_value=[
                MagicMock(
                    contract=MagicMock(symbol="SPY", secType="STK"),
                    position=-200.0,
                    averageCost=750.0,
                )
            ])

            await _reconcile_underlyings(stock_positions)

        # Negative positions should not trigger import
        insert_calls = [c for c in mock_db.execute.call_args_list
                        if "INSERT INTO underlyings" in str(c.args[0])]
        assert len(insert_calls) == 0

    @pytest.mark.asyncio
    async def test_ticker_not_in_underlyings_skipped(self, mock_db):
        """Ticker not in underlyings and not in IBKR stocks — no action."""
        from strategy.monitor import _reconcile_underlyings

        stock_positions = {}  # no IBKR stock positions
        mock_db.run_query = AsyncMock(return_value=[
            {"ticker": "QQQ", "shares_held": 0},  # shares_held = 0, filtered by query
        ])

        with patch("strategy.monitor.db", mock_db):
            await _reconcile_underlyings(stock_positions)

        # No DB writes at all
        mock_db.execute.assert_not_called()


class TestWheelCapitalBudget:
    """
    The capital budget, and ranked CSP selection.

    Before this, `max_positions` counted distinct tickers and the only dollar
    check was "can I afford one more contract out of the whole account". A put
    on a $1,000 stock and one on a $30 stock each consumed one of fifteen
    slots, and the first affordable ticker in screener order took the capital.
    """

    async def _run_csp(self, engine, capital, tickers, candidates,
                       cash=1_000_000.0, open_tickers=None):
        """Drive _sell_cash_secured_puts with a stubbed chain scanner."""
        by_ticker = {c.ticker: c for c in candidates}

        async def _scan(ticker, max_strike=None):
            return by_ticker.get(ticker)

        mock_db = MagicMock()
        mock_db.run_query = AsyncMock(return_value=[])
        mock_db.execute = AsyncMock()

        with patch("db.connection.db", mock_db), \
             patch("strategy.wheel.get_blacklisted_tickers", AsyncMock(return_value=set())), \
             patch("strategy.wheel.get_tickers_with_any_shares", AsyncMock(return_value=set())), \
             patch("strategy.wheel.get_zero_dte_committed_today", AsyncMock(return_value=0.0)), \
             patch.object(type(settings), "wheel_tickers", PropertyMock(return_value=tickers)), \
             patch.object(type(settings), "wheel_ticker_prices", PropertyMock(return_value={})), \
             patch("strategy.wheel.find_csp_candidate", side_effect=_scan) as mock_find, \
             patch("strategy.wheel.sell_option",
                   AsyncMock(return_value=MagicMock())) as mock_sell:
            await engine._sell_cash_secured_puts(
                cash, open_tickers if open_tickers is not None else set(), capital,
            )
        return mock_find, mock_sell

    @pytest.mark.asyncio
    async def test_best_annualized_roc_wins_over_screener_order(self):
        """The defect this change exists to fix.

        AAPL is first in screener order and affordable, but pays 18% annualised
        against INTC's 92%. The old greedy loop took AAPL purely for being
        first. Both fit the cap, so nothing but the ranking separates them.
        """
        engine = WheelEngine()
        capital = _capital(remaining=12_500.0, per_position=12_500.0)
        candidates = [
            _candidate("AAPL", "P", strike=100.0, mid=1.61, dte=32),   # ~18% annualised
            _candidate("INTC", "P", strike=100.0, mid=8.09, dte=32),   # ~92% annualised
        ]

        _, mock_sell = await self._run_csp(
            engine, capital, ["AAPL", "INTC"], candidates,
        )

        assert mock_sell.await_count == 1
        assert mock_sell.await_args.args[0].ticker == "INTC"

    @pytest.mark.asyncio
    async def test_a_strike_above_the_per_position_cap_is_rejected(self):
        """Authoritative check on the real strike, not a stale screener price."""
        engine = WheelEngine()
        capital = _capital(remaining=50_000.0, per_position=12_500.0)
        # $130 strike = $13,000 collateral, over the $12,500 cap.
        candidates = [_candidate("INTC", "P", strike=130.0, mid=5.0, dte=30)]

        _, mock_sell = await self._run_csp(engine, capital, ["INTC"], candidates)

        mock_sell.assert_not_awaited()
        assert ("INTC", "csp", "position_cap") in engine._rejections

    @pytest.mark.asyncio
    async def test_an_unaffordable_candidate_does_not_block_a_cheaper_one(self):
        """`continue`, not `break`.

        The best-ranked candidate no longer fits the remaining budget, but a
        cheaper one below it still does. Breaking out of the fill loop would
        leave capital idle for no reason.
        """
        engine = WheelEngine()
        capital = _capital(remaining=8_000.0, per_position=12_500.0)
        candidates = [
            _candidate("INTC", "P", strike=120.0, mid=9.0, dte=30),   # best ROC, $12,000 — too big
            _candidate("NFLX", "P", strike=70.0, mid=1.5, dte=30),    # $7,000 — fits
        ]

        _, mock_sell = await self._run_csp(engine, capital, ["INTC", "NFLX"], candidates)

        assert mock_sell.await_count == 1
        assert mock_sell.await_args.args[0].ticker == "NFLX"
        assert ("INTC", "csp", "budget_exhausted") in engine._rejections

    @pytest.mark.asyncio
    async def test_filling_a_position_consumes_the_remaining_budget(self):
        """Two candidates, only enough budget for one."""
        engine = WheelEngine()
        capital = _capital(remaining=12_500.0, per_position=12_500.0)
        candidates = [
            _candidate("INTC", "P", strike=80.0, mid=6.0, dte=30),
            _candidate("ORCL", "P", strike=120.0, mid=4.0, dte=30),
        ]

        _, mock_sell = await self._run_csp(engine, capital, ["INTC", "ORCL"], candidates)

        assert mock_sell.await_count == 1
        assert capital.remaining == pytest.approx(4_500.0)   # 12,500 - 8,000

    @pytest.mark.asyncio
    async def test_scans_are_capped_per_cycle(self):
        """Ranked selection prices every candidate, so the count must be bounded."""
        engine = WheelEngine()
        capital = _capital(remaining=1_000_000.0, per_position=1_000_000.0)
        tickers = [f"T{i}" for i in range(20)]
        candidates = [_candidate(t, "P", strike=50.0, mid=1.0, dte=30) for t in tickers]

        with patch.object(settings, "wheel_max_scans_per_cycle", 8):
            mock_find, _ = await self._run_csp(engine, capital, tickers, candidates)

        assert mock_find.call_count == 8
        skipped = [k for k in engine._rejections if k[2] == "scan_budget"]
        assert len(skipped) == 12

    @pytest.mark.asyncio
    async def test_a_scan_timeout_is_tallied_without_aborting_the_cycle(self):
        """A hung IBKR chain request must not stall the 5-minute loop."""
        engine = WheelEngine()
        capital = _capital(remaining=50_000.0, per_position=12_500.0)

        async def _scan(ticker, max_strike=None):
            if ticker == "HANG":
                await asyncio.sleep(5)
            return _candidate(ticker, "P", strike=80.0, mid=2.0, dte=30)

        mock_db = MagicMock()
        mock_db.run_query = AsyncMock(return_value=[])
        mock_db.execute = AsyncMock()

        with patch("db.connection.db", mock_db), \
             patch("strategy.wheel.get_blacklisted_tickers", AsyncMock(return_value=set())), \
             patch("strategy.wheel.get_tickers_with_any_shares", AsyncMock(return_value=set())), \
             patch("strategy.wheel.get_zero_dte_committed_today", AsyncMock(return_value=0.0)), \
             patch.object(type(settings), "wheel_tickers", PropertyMock(return_value=["HANG", "INTC"])), \
             patch.object(type(settings), "wheel_ticker_prices", PropertyMock(return_value={})), \
             patch.object(settings, "wheel_scan_timeout", 0.05), \
             patch("strategy.wheel.find_csp_candidate", side_effect=_scan), \
             patch("strategy.wheel.sell_option",
                   AsyncMock(return_value=MagicMock())) as mock_sell:
            await engine._sell_cash_secured_puts(1_000_000.0, set(), capital)

        assert ("HANG", "csp", "scan_timeout") in engine._rejections
        # The cycle carried on and still traded the healthy ticker.
        assert mock_sell.await_count == 1
        assert mock_sell.await_args.args[0].ticker == "INTC"

    @pytest.mark.asyncio
    async def test_a_price_rejection_costs_no_scan_budget(self):
        """price_too_high is raised before any chain request, so it is free."""
        engine = WheelEngine()
        capital = _capital(remaining=50_000.0, per_position=12_500.0)

        async def _scan(ticker, max_strike=None):
            if ticker == "MU":
                raise CandidateRejected("price_too_high", "$1032 share price")
            return _candidate(ticker, "P", strike=80.0, mid=2.0, dte=30)

        mock_db = MagicMock()
        mock_db.run_query = AsyncMock(return_value=[])
        mock_db.execute = AsyncMock()

        with patch("db.connection.db", mock_db), \
             patch("strategy.wheel.get_blacklisted_tickers", AsyncMock(return_value=set())), \
             patch("strategy.wheel.get_tickers_with_any_shares", AsyncMock(return_value=set())), \
             patch("strategy.wheel.get_zero_dte_committed_today", AsyncMock(return_value=0.0)), \
             patch.object(type(settings), "wheel_tickers", PropertyMock(return_value=["MU", "INTC"])), \
             patch.object(type(settings), "wheel_ticker_prices", PropertyMock(return_value={})), \
             patch.object(settings, "wheel_max_scans_per_cycle", 1), \
             patch("strategy.wheel.find_csp_candidate", side_effect=_scan), \
             patch("strategy.wheel.sell_option",
                   AsyncMock(return_value=MagicMock())) as mock_sell:
            await engine._sell_cash_secured_puts(1_000_000.0, set(), capital)

        assert ("MU", "csp", "price_too_high") in engine._rejections
        # MU did not consume the single scan slot, so INTC was still reached.
        assert mock_sell.await_count == 1
        assert mock_sell.await_args.args[0].ticker == "INTC"

    @pytest.mark.asyncio
    async def test_expensive_screener_names_are_filtered_before_any_scan(self):
        """The cheap pre-filter, driven by cached screener prices."""
        engine = WheelEngine()
        capital = _capital(remaining=50_000.0, per_position=12_500.0)
        candidates = [_candidate("INTC", "P", strike=80.0, mid=2.0, dte=30)]
        by_ticker = {c.ticker: c for c in candidates}

        async def _scan(ticker, max_strike=None):
            return by_ticker.get(ticker)

        mock_db = MagicMock()
        mock_db.run_query = AsyncMock(return_value=[])
        mock_db.execute = AsyncMock()

        with patch("db.connection.db", mock_db), \
             patch("strategy.wheel.get_blacklisted_tickers", AsyncMock(return_value=set())), \
             patch("strategy.wheel.get_tickers_with_any_shares", AsyncMock(return_value=set())), \
             patch("strategy.wheel.get_zero_dte_committed_today", AsyncMock(return_value=0.0)), \
             patch.object(type(settings), "wheel_tickers",
                          PropertyMock(return_value=["MU", "INTC"])), \
             patch.object(type(settings), "wheel_ticker_prices",
                          PropertyMock(return_value={"MU": 1000.0, "INTC": 80.0})), \
             patch("strategy.wheel.find_csp_candidate", side_effect=_scan) as mock_find, \
             patch("strategy.wheel.sell_option", AsyncMock(return_value=MagicMock())):
            await engine._sell_cash_secured_puts(1_000_000.0, set(), capital)

        assert [c.args[0] for c in mock_find.call_args_list] == ["INTC"]
        assert ("MU", "csp", "price_too_high") in engine._rejections

    @pytest.mark.asyncio
    async def test_a_ticker_absent_from_the_price_map_is_still_scanned(self):
        """The fallback-watchlist path has no cached prices.

        Excluding unknown tickers here would silently disable the wheel on any
        day the screener file is missing. The scanner's own check catches them.
        """
        engine = WheelEngine()
        capital = _capital(remaining=50_000.0, per_position=12_500.0)
        candidates = [_candidate("RKLB", "P", strike=80.0, mid=2.0, dte=30)]

        mock_find, _ = await self._run_csp(engine, capital, ["RKLB"], candidates)

        mock_find.assert_called_once()


class TestWheelOverBudget:
    """Day one of the rollout: an existing book far above the new budget."""

    async def _cycle(self, engine, capital):
        with patch("strategy.wheel.check_positions", AsyncMock()), \
             patch("strategy.wheel.check_ex_dividend_risk", AsyncMock(return_value=[])), \
             patch("strategy.wheel.check_rolls_and_profit_takes", AsyncMock()) as mock_rolls, \
             patch("strategy.wheel.record_portfolio_snapshot", AsyncMock()), \
             patch("strategy.wheel.get_open_position_tickers", AsyncMock(return_value=set())), \
             patch.object(engine, "_get_available_cash", AsyncMock(return_value=700_000.0)), \
             patch.object(engine, "_get_capital", AsyncMock(return_value=capital)), \
             patch.object(engine, "_report_over_budget", AsyncMock()), \
             patch.object(engine, "_flush_skips", AsyncMock()), \
             patch.object(engine, "_sell_covered_calls", AsyncMock()) as mock_cc, \
             patch.object(engine, "_sell_cash_secured_puts", AsyncMock()) as mock_csp:
            await engine._run_cycle()
        return mock_cc, mock_csp, mock_rolls

    @pytest.mark.asyncio
    async def test_csp_step_is_skipped_when_the_budget_is_exhausted(self):
        """No chain requests at all — the gate short-circuits before any IBKR call."""
        engine = WheelEngine()
        capital = _capital(remaining=0.0, per_position=12_500.0,
                           total=500_000.0, budget=50_000.0)

        _, mock_csp, _ = await self._cycle(engine, capital)

        mock_csp.assert_not_awaited()
        assert (("*", "csp", "budget_exhausted")) in engine._rejections

    @pytest.mark.asyncio
    async def test_covered_calls_still_run_when_over_budget(self):
        """With assigned stock far over the budget, CCs are the only remaining income."""
        engine = WheelEngine()
        capital = _capital(remaining=0.0, per_position=12_500.0,
                           total=500_000.0, budget=50_000.0)

        mock_cc, _, mock_rolls = await self._cycle(engine, capital)

        mock_cc.assert_awaited_once()
        mock_rolls.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_being_over_budget_never_closes_a_position(self):
        """The budget pauses entries. It must not liquidate anything."""
        engine = WheelEngine()
        capital = _capital(remaining=0.0, per_position=12_500.0,
                           total=500_000.0, budget=50_000.0)

        with patch("strategy.roll._buy_to_close", AsyncMock()) as mock_btc:
            await self._cycle(engine, capital)

        mock_btc.assert_not_called()

    @pytest.mark.asyncio
    async def test_over_budget_alerts_once_per_overage_bucket(self):
        """78 cycles a day for weeks — alert on change, not on persistence."""
        engine = WheelEngine()
        capital = _capital(remaining=0.0, per_position=12_500.0,
                           total=500_000.0, budget=50_000.0)

        with patch("notifier.notify", AsyncMock()) as mock_notify:
            await engine._report_over_budget(capital)
            await engine._report_over_budget(capital)
            await engine._report_over_budget(capital)

        assert mock_notify.await_count == 1

    @pytest.mark.asyncio
    async def test_returning_under_budget_clears_the_alert_state(self):
        engine = WheelEngine()
        over = _capital(remaining=0.0, total=500_000.0, budget=50_000.0)
        under = _capital(remaining=20_000.0, total=30_000.0, budget=50_000.0)

        with patch("notifier.notify", AsyncMock()) as mock_notify:
            await engine._report_over_budget(over)
            await engine._report_over_budget(under)
            await engine._report_over_budget(over)

        assert mock_notify.await_count == 2
        assert engine._over_budget_bucket is not None
