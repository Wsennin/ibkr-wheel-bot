"""
Integration tests for 0DTE CC engine in strategy/zero_dte_cc.py.

Tests cover:
- _reconcile_daily share inventory cross-check against IBKR portfolio
- Stale underlyings detection (Bug: no reconciliation of existing tickers)
"""
from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch, call

import pandas as pd
import pytest

from strategy.zero_dte_cc import ZeroDTECCEngine, TickerState


class TestZeroDTECCReconciliation:
    """Test _reconcile_daily — cross-check underlyings against IBKR portfolio."""

    @pytest.fixture
    def engine(self) -> ZeroDTECCEngine:
        """Create a fresh CC engine for each test."""
        eng = ZeroDTECCEngine()
        eng._share_inventory = {}
        eng._daily_state = {}
        return eng

    def _setup_mock_db(self, mock_db, underlyings_rows, wheel_cc_rows=None):
        """Configure mock_db.run_query for the 5 sequential queries in _reconcile_daily.

        The cross-check code (new) may add extra run_query/execute calls between
        queries #1 and #2. We return_empty for those unexpected calls.
        """
        if wheel_cc_rows is None:
            wheel_cc_rows = []

        expected = [
            underlyings_rows,
            wheel_cc_rows,
            [],  # terminal status
            [],  # open tickers
            [],  # open positions
        ]
        idx = [0]

        async def run_query_side_effect(*args, **kwargs):
            sql = str(args[0]) if args else ""
            # Underlyings query → index 0
            if "FROM underlyings" in sql and idx[0] == 0:
                result = expected[0]
                idx[0] += 1
                return result
            # Wheel CC check → index 1
            if "GROUP BY ticker" in sql and idx[0] == 1:
                result = expected[1]
                idx[0] += 1
                return result
            # CC check from cross-check (SELECT COALESCE(SUM(contracts)...)
            if "COALESCE(SUM(contracts)" in sql:
                return [{"committed": wheel_cc_rows[0]["committed_contracts"] if wheel_cc_rows else 0}] if wheel_cc_rows else [{"committed": 0}]
            # Terminal status / open tickers / open positions → indices 2-4
            if idx[0] < len(expected):
                result = expected[idx[0]]
                idx[0] += 1
                return result
            return []

        mock_db.run_query.side_effect = run_query_side_effect
        mock_db.execute = AsyncMock(return_value=None)

    @pytest.mark.asyncio
    async def test_ticker_in_db_matches_ibkr(self, engine, mock_db):
        """Underlyings says 500 IWM, IBKR shows 500 → no DB update, inventory loads correctly."""
        self._setup_mock_db(mock_db, [{"ticker": "IWM", "shares_held": 500, "avg_cost_basis": 300.0}])

        with patch("strategy.zero_dte_cc.db", mock_db), \
             patch("strategy.zero_dte_cc.settings") as mock_settings, \
             patch("strategy.zero_dte_cc.ibkr") as mock_ibkr:
            mock_settings.zero_dte_ticker_list = ["SPY", "QQQ", "IWM"]
            mock_ibkr.ib = MagicMock()
            mock_ibkr.ib.portfolio = MagicMock(return_value=[
                MagicMock(
                    contract=MagicMock(symbol="IWM", secType="STK"),
                    position=500.0,
                    averageCost=300.0,
                )
            ])

            await engine._reconcile_daily()

        assert "IWM" in engine._share_inventory
        assert engine._share_inventory["IWM"]["shares"] == 500

        update_calls = [c for c in mock_db.execute.call_args_list
                        if isinstance(c.args[0], str) and "UPDATE underlyings" in c.args[0]]
        assert len(update_calls) == 0

    @pytest.mark.asyncio
    async def test_ticker_in_db_ibkr_shows_fewer_shares(self, engine, mock_db):
        """Underlyings says 700 IWM, IBKR shows 500 → update underlyings and inventory."""
        self._setup_mock_db(mock_db, [{"ticker": "IWM", "shares_held": 700, "avg_cost_basis": 300.0}])

        with patch("strategy.zero_dte_cc.db", mock_db), \
             patch("strategy.zero_dte_cc.settings") as mock_settings, \
             patch("strategy.zero_dte_cc.ibkr") as mock_ibkr, \
             patch("strategy.zero_dte_cc.notify") as mock_notify:
            mock_settings.zero_dte_ticker_list = ["SPY", "QQQ", "IWM"]
            mock_ibkr.ib = MagicMock()
            mock_ibkr.ib.portfolio = MagicMock(return_value=[
                MagicMock(
                    contract=MagicMock(symbol="IWM", secType="STK"),
                    position=500.0,
                    averageCost=300.0,
                )
            ])

            await engine._reconcile_daily()

        assert engine._share_inventory["IWM"]["shares"] == 500

        update_calls = [c for c in mock_db.execute.call_args_list
                        if isinstance(c.args[0], str) and "UPDATE underlyings" in c.args[0]]
        assert len(update_calls) >= 1

    @pytest.mark.asyncio
    async def test_ticker_in_db_ibkr_shows_zero_shares(self, engine, mock_db):
        """Underlyings says 200 QQQ, IBKR shows 0 → clear inventory, delete underlyings row."""
        self._setup_mock_db(mock_db, [{"ticker": "QQQ", "shares_held": 200, "avg_cost_basis": 700.0}])

        with patch("strategy.zero_dte_cc.db", mock_db), \
             patch("strategy.zero_dte_cc.settings") as mock_settings, \
             patch("strategy.zero_dte_cc.ibkr") as mock_ibkr, \
             patch("strategy.zero_dte_cc.notify") as mock_notify:
            mock_settings.zero_dte_ticker_list = ["SPY", "QQQ", "IWM"]
            mock_ibkr.ib = MagicMock()
            mock_ibkr.ib.portfolio = MagicMock(return_value=[
                MagicMock(
                    contract=MagicMock(symbol="IWM", secType="STK"),
                    position=500.0,
                    averageCost=300.0,
                )
            ])

            await engine._reconcile_daily()

        assert "QQQ" not in engine._share_inventory

        delete_calls = [c for c in mock_db.execute.call_args_list
                        if isinstance(c.args[0], str) and "DELETE FROM underlyings" in c.args[0]]
        assert len(delete_calls) >= 1
        assert mock_notify.called

    @pytest.mark.asyncio
    async def test_ticker_in_db_zero_ibkr_but_active_cc(self, engine, mock_db):
        """Underlyings says 500 IWM, IBKR shows 0 but wheel has open CC → keep committed count."""
        self._setup_mock_db(
            mock_db,
            [{"ticker": "IWM", "shares_held": 500, "avg_cost_basis": 300.0}],
            wheel_cc_rows=[{"ticker": "IWM", "committed_contracts": 1}],
        )

        with patch("strategy.zero_dte_cc.db", mock_db), \
             patch("strategy.zero_dte_cc.settings") as mock_settings, \
             patch("strategy.zero_dte_cc.ibkr") as mock_ibkr, \
             patch("strategy.zero_dte_cc.notify") as mock_notify:
            mock_settings.zero_dte_ticker_list = ["SPY", "QQQ", "IWM"]
            mock_ibkr.ib = MagicMock()
            mock_ibkr.ib.portfolio = MagicMock(return_value=[])

            await engine._reconcile_daily()

        assert "IWM" in engine._share_inventory
        assert engine._share_inventory["IWM"]["shares"] == 100
        assert engine._share_inventory["IWM"]["committed"] == 100

        delete_calls = [c for c in mock_db.execute.call_args_list
                        if isinstance(c.args[0], str) and "DELETE FROM underlyings" in c.args[0]]
        assert len(delete_calls) == 0

    @pytest.mark.asyncio
    async def test_ticker_not_in_db_ibkr_has_shares(self, engine, mock_db):
        """Underlyings has no QQQ, IBKR shows 200 → import into underlyings and inventory."""
        self._setup_mock_db(mock_db, [{"ticker": "IWM", "shares_held": 500, "avg_cost_basis": 300.0}])

        with patch("strategy.zero_dte_cc.db", mock_db), \
             patch("strategy.zero_dte_cc.settings") as mock_settings, \
             patch("strategy.zero_dte_cc.ibkr") as mock_ibkr:
            mock_settings.zero_dte_ticker_list = ["SPY", "QQQ", "IWM"]
            mock_ibkr.ib = MagicMock()
            mock_ibkr.ib.portfolio = MagicMock(return_value=[
                MagicMock(
                    contract=MagicMock(symbol="IWM", secType="STK"),
                    position=500.0,
                    averageCost=300.0,
                ),
                MagicMock(
                    contract=MagicMock(symbol="QQQ", secType="STK"),
                    position=200.0,
                    averageCost=700.0,
                ),
            ])

            await engine._reconcile_daily()

        assert "QQQ" in engine._share_inventory
        assert engine._share_inventory["QQQ"]["shares"] == 200
        assert engine._share_inventory["QQQ"]["cost_basis"] == 700.0

        insert_calls = [c for c in mock_db.execute.call_args_list
                        if isinstance(c.args[0], str) and "INSERT INTO underlyings" in c.args[0]]
        assert len(insert_calls) >= 1

    @pytest.mark.asyncio
    async def test_ticker_in_db_ibkr_portfolio_query_fails(self, engine, mock_db):
        """IBKR portfolio query crashes → graceful degradation, still load from underlyings."""
        self._setup_mock_db(mock_db, [{"ticker": "IWM", "shares_held": 500, "avg_cost_basis": 300.0}])

        with patch("strategy.zero_dte_cc.db", mock_db), \
             patch("strategy.zero_dte_cc.settings") as mock_settings, \
             patch("strategy.zero_dte_cc.ibkr") as mock_ibkr:
            mock_settings.zero_dte_ticker_list = ["SPY", "QQQ", "IWM"]
            mock_ibkr.ib = MagicMock()
            mock_ibkr.ib.portfolio = MagicMock(side_effect=ConnectionError("disconnected"))

            await engine._reconcile_daily()

        assert "IWM" in engine._share_inventory
        assert engine._share_inventory["IWM"]["shares"] == 500

    @pytest.mark.asyncio
    async def test_wheel_cc_commitment_deducted(self, engine, mock_db):
        """Shares minus committed = available for 0DTE CC."""
        self._setup_mock_db(
            mock_db,
            [{"ticker": "IWM", "shares_held": 500, "avg_cost_basis": 300.0}],
            wheel_cc_rows=[{"ticker": "IWM", "committed_contracts": 2}],
        )

        with patch("strategy.zero_dte_cc.db", mock_db), \
             patch("strategy.zero_dte_cc.settings") as mock_settings, \
             patch("strategy.zero_dte_cc.ibkr") as mock_ibkr:
            mock_settings.zero_dte_ticker_list = ["SPY", "QQQ", "IWM"]
            mock_ibkr.ib = MagicMock()
            mock_ibkr.ib.portfolio = MagicMock(return_value=[
                MagicMock(
                    contract=MagicMock(symbol="IWM", secType="STK"),
                    position=500.0,
                    averageCost=300.0,
                )
            ])

            await engine._reconcile_daily()

        assert engine._share_inventory["IWM"]["shares"] == 500
        assert engine._share_inventory["IWM"]["committed"] == 200


class TestSweepExpiredRows:
    """
    The CC engine had no counterpart to the PUT engine's
    _sweep_expired_rows(), so a CC row that missed its close detection stayed
    OPEN forever.
    """

    @pytest.fixture
    def engine(self) -> ZeroDTECCEngine:
        return ZeroDTECCEngine()

    @staticmethod
    def _row(**kw):
        base = {
            "id": 1, "ticker": "IWM", "trade_date": date(2026, 6, 15),
            "strike_price": 295.0, "entry_premium": 0.75, "cost_basis": 290.0,
            "quantity": 3, "commission": 0.0,
        }
        base.update(kw)
        return base

    def _yf_frame(self, close: float):
        return pd.DataFrame({"Close": [close]}, index=[date(2026, 6, 15)])

    @pytest.mark.asyncio
    async def test_an_otm_call_keeps_the_full_premium(self, engine, mock_db):
        mock_db.run_query = AsyncMock(return_value=[self._row()])
        mock_db.execute = AsyncMock(return_value=None)

        # IWM closed at 285.0 — below the 295 strike, so the calls expired.
        with patch("strategy.zero_dte_cc.db", mock_db), \
             patch("yfinance.download", return_value=self._yf_frame(285.0)):
            await engine._sweep_expired_rows()

        sql, *params = mock_db.execute.call_args[0]
        assert "EOD_CLOSED" in sql
        # 0.75 × 100 × 3 contracts, no commission.
        assert params[0] == pytest.approx(225.00)

    @pytest.mark.asyncio
    async def test_a_called_away_call_books_the_share_gain_not_a_phantom_loss(
        self, engine, mock_db
    ):
        mock_db.run_query = AsyncMock(return_value=[self._row()])
        mock_db.execute = AsyncMock(return_value=None)

        # Closed at 300 — above the 295 strike, so the shares were called away.
        with patch("strategy.zero_dte_cc.db", mock_db), \
             patch("yfinance.download", return_value=self._yf_frame(300.0)):
            await engine._sweep_expired_rows()

        sql, *params = mock_db.execute.call_args[0]
        assert "EXERCISED" in sql
        # premium 225.00 + share gain (295 − 290) × 100 × 3 = 1500.00.
        # Booking the option's intrinsic alone would report −$1,275 on a
        # position the scanner only opens when strike >= cost_basis.
        assert params[1] == pytest.approx(225.00 + 1500.00)
        assert params[1] > 0

    @pytest.mark.asyncio
    async def test_a_today_dated_row_is_left_alone(self, engine, mock_db):
        # The WHERE clause filters on trade_date < today; an empty result must
        # not fall through into a yfinance call.
        mock_db.run_query = AsyncMock(return_value=[])
        mock_db.execute = AsyncMock(return_value=None)

        with patch("strategy.zero_dte_cc.db", mock_db), \
             patch("yfinance.download") as mock_dl:
            await engine._sweep_expired_rows()

        mock_dl.assert_not_called()
        mock_db.execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_yfinance_failure_leaves_the_row_open(self, engine, mock_db):
        # Better a row that stays OPEN and gets swept tomorrow than one closed
        # at a price nobody could verify.
        mock_db.run_query = AsyncMock(return_value=[self._row()])
        mock_db.execute = AsyncMock(return_value=None)

        with patch("strategy.zero_dte_cc.db", mock_db), \
             patch("yfinance.download", side_effect=RuntimeError("no network")):
            await engine._sweep_expired_rows()

        mock_db.execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_closed_at_is_the_expiry_date_not_the_sweep_date(self, engine, mock_db):
        mock_db.run_query = AsyncMock(return_value=[self._row()])
        mock_db.execute = AsyncMock(return_value=None)

        with patch("strategy.zero_dte_cc.db", mock_db), \
             patch("yfinance.download", return_value=self._yf_frame(285.0)):
            await engine._sweep_expired_rows()

        _, _, closed_at, *_ = mock_db.execute.call_args[0]
        assert closed_at.date() == date(2026, 6, 15)
