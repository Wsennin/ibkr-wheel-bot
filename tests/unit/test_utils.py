"""
Unit tests for shared utilities in strategy/utils.py.

Tests cover:
- wait_for_fill() with various order statuses
- wait_for_greeks() timeout behavior
- create_ssl_session() SSL context creation
"""
import asyncio
import ssl
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from strategy.utils import (
    wait_for_fill, wait_for_greeks, create_ssl_session, _get_ssl_context,
    upsert_heartbeat,
)


class TestWaitForFill:
    """Test wait_for_fill order fill detection."""

    @pytest.mark.asyncio
    async def test_immediate_fill_by_status(self):
        """Order filled immediately by status check."""
        trade = MagicMock()
        trade.orderStatus.status = "Filled"
        trade.orderStatus.filled = 0
        
        result = await wait_for_fill(trade, timeout=1.0)
        
        assert result is True

    @pytest.mark.asyncio
    async def test_immediate_fill_by_quantity(self):
        """Order filled by quantity check (status string broken)."""
        trade = MagicMock()
        trade.orderStatus.status = "Submitted"  # IBKR didn't parse status
        trade.orderStatus.filled = 1
        
        result = await wait_for_fill(trade, timeout=1.0)
        
        assert result is True

    @pytest.mark.asyncio
    async def test_fill_during_polling(self):
        """Order fills during polling loop."""
        trade = MagicMock()
        # First call: not filled, Second call: filled
        trade.orderStatus.status = "Submitted"
        trade.orderStatus.filled = 0
        
        call_count = 0
        
        def side_effect():
            nonlocal call_count
            call_count += 1
            if call_count >= 2:
                return "Filled"
            return "Submitted"
        
        # Mock the status property to return different values on each access
        class MockOrderStatus:
            def __init__(self):
                self._call_count = 0
            
            @property
            def status(self):
                self._call_count += 1
                if self._call_count >= 2:
                    return "Filled"
                return "Submitted"
            
            @property
            def filled(self):
                return 0
        
        trade.orderStatus = MockOrderStatus()
        
        # Mock asyncio.sleep to avoid actual delay
        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await wait_for_fill(trade, timeout=5.0)
        
        # Should return True after status changes
        assert result is True

    @pytest.mark.asyncio
    async def test_order_cancelled(self):
        """Order cancelled - return False."""
        trade = MagicMock()
        trade.orderStatus.status = "Cancelled"
        trade.orderStatus.filled = 0
        
        result = await wait_for_fill(trade, timeout=1.0)
        
        assert result is False

    @pytest.mark.asyncio
    async def test_order_inactive(self):
        """Order inactive (rejected) - return False."""
        trade = MagicMock()
        trade.orderStatus.status = "Inactive"
        trade.orderStatus.filled = 0
        
        result = await wait_for_fill(trade, timeout=1.0)
        
        assert result is False

    @pytest.mark.asyncio
    async def test_timeout_with_fill(self):
        """Timeout but order was filled - return True."""
        trade = MagicMock()
        trade.orderStatus.status = "Submitted"
        trade.orderStatus.filled = 1  # Filled but status not updated
        
        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await wait_for_fill(trade, timeout=0.01)
        
        assert result is True

    @pytest.mark.asyncio
    async def test_timeout_without_fill(self):
        """Timeout without fill - return False."""
        trade = MagicMock()
        trade.orderStatus.status = "Submitted"
        trade.orderStatus.filled = 0
        
        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await wait_for_fill(trade, timeout=0.01)
        
        assert result is False


class TestWaitForGreeks:
    """Test wait_for_greeks timeout behavior."""

    @pytest.mark.asyncio
    async def test_greeks_already_present(self):
        """Return immediately if greeks already present."""
        tickers = [
            MagicMock(bid=1.0, modelGreeks=MagicMock(delta=-0.25)),
            MagicMock(bid=0.5, bidGreeks=MagicMock(delta=-0.15)),
        ]
        
        await wait_for_greeks(tickers, timeout=1.0)
        # No exception means success

    @pytest.mark.asyncio
    async def test_greeks_populate_during_wait(self):
        """Wait for greeks to populate."""
        class MockTicker:
            def __init__(self):
                self._call_count = 0
                self.bid = 1.0
            
            @property
            def modelGreeks(self):
                self._call_count += 1
                if self._call_count >= 2:
                    return MagicMock(delta=-0.25)
                return None
            
            @property
            def bidGreeks(self):
                return None
        
        tickers = [MockTicker()]
        
        with patch("asyncio.sleep", new_callable=AsyncMock):
            await wait_for_greeks(tickers, timeout=1.0)
        
        # Should complete without timeout
        assert tickers[0]._call_count >= 2

    @pytest.mark.asyncio
    async def test_timeout_without_greeks(self):
        """Timeout without greeks - should return without error."""
        tickers = [MagicMock(bid=1.0, modelGreeks=None, bidGreeks=None)]
        
        with patch("asyncio.sleep", new_callable=AsyncMock):
            # Should not raise
            await wait_for_greeks(tickers, timeout=0.01)


class TestSSLSession:
    """Test SSL session creation."""

    def test_ssl_context_with_certifi(self):
        """Create SSL context with certifi CA bundle."""
        import sys
        
        # Reset cached context
        import strategy.utils
        strategy.utils._ssl_ctx = None
        
        # Mock certifi module
        mock_certifi = MagicMock()
        mock_certifi.where.return_value = "/path/to/cert.pem"
        
        # Mock SSL context creation
        with patch.dict(sys.modules, {"certifi": mock_certifi}):
            with patch("ssl.create_default_context") as mock_ssl:
                mock_ssl.return_value = MagicMock(spec=ssl.SSLContext)
                ctx = _get_ssl_context()
                
                assert isinstance(ctx, MagicMock)
                mock_ssl.assert_called_once_with(cafile="/path/to/cert.pem")

    def test_ssl_context_fallback_without_certifi(self):
        """Fallback to default SSL context without certifi."""
        with patch.dict("sys.modules", {"certifi": None}):
            # Reset cached context
            import strategy.utils
            strategy.utils._ssl_ctx = None
            
            ctx = _get_ssl_context()
            
            assert isinstance(ctx, ssl.SSLContext)

    @pytest.mark.asyncio
    async def test_create_ssl_session(self):
        """Create aiohttp session with SSL context."""
        with patch("aiohttp.TCPConnector") as mock_connector:
            with patch("aiohttp.ClientSession") as mock_session:
                session = await create_ssl_session()
                
                # Should create session with connector
                mock_session.assert_called_once()
                assert session == mock_session.return_value


class TestBuildChainMap:
    """Test build_chain_map function."""

    @pytest.mark.asyncio
    async def test_build_chain_map_with_chains(self, mock_ibkr):
        """Build chain map from IBKR data."""
        from strategy.utils import build_chain_map
        
        # Mock chain data
        mock_ibkr.ib.reqSecDefOptParamsAsync = AsyncMock(return_value=[
            MagicMock(
                exchange="SMART",
                expirations=["2026-06-20", "2026-07-18"],
                strikes=[145.0, 150.0, 155.0],
            )
        ])
        
        stock, exp_strikes_map, sorted_expirations = await build_chain_map("SPY")
        
        assert stock is not None
        assert "2026-06-20" in exp_strikes_map
        assert 150.0 in exp_strikes_map["2026-06-20"]
        assert len(sorted_expirations) == 2

    @pytest.mark.asyncio
    async def test_build_chain_map_no_chains(self, mock_ibkr):
        """Handle no chains returned."""
        from strategy.utils import build_chain_map

        mock_ibkr.ib.reqSecDefOptParamsAsync = AsyncMock(return_value=[])

        stock, exp_strikes_map, sorted_expirations = await build_chain_map("SPY")

        assert exp_strikes_map == {}
        assert sorted_expirations == []


class TestUpsertHeartbeat:
    """Test the engine heartbeat helper — must never raise."""

    @pytest.mark.asyncio
    async def test_upserts_with_engine_and_default_status(self, mock_db):
        await upsert_heartbeat("wheel")

        mock_db.execute.assert_awaited_once()
        args = mock_db.execute.call_args.args
        assert "INSERT INTO heartbeat" in args[0]
        assert args[1] == "wheel"
        assert args[2] == "OK"

    @pytest.mark.asyncio
    async def test_upserts_with_custom_status(self, mock_db):
        await upsert_heartbeat("zero_dte_put", status="DEGRADED")

        args = mock_db.execute.call_args.args
        assert args[1] == "zero_dte_put"
        assert args[2] == "DEGRADED"

    @pytest.mark.asyncio
    async def test_swallows_db_errors(self, mock_db):
        """A heartbeat failure must never break a trading cycle."""
        mock_db.execute = AsyncMock(side_effect=RuntimeError("db down"))

        # Should not raise
        await upsert_heartbeat("wheel")
