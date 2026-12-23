"""
Pytest configuration and fixtures for IBKR Wheel Trading Bot tests.
"""
import asyncio
from datetime import date, datetime
from typing import AsyncGenerator, Generator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from pydantic_settings import BaseSettings


# ── Mock Settings ────────────────────────────────────────────────────────────


class MockSettings(BaseSettings):
    """Mock settings for testing."""
    # General
    db_host: str = "localhost"
    db_port: int = 5432
    db_name: str = "test_wheel_state"
    db_user: str = "test_user"
    db_password: str = "test_password"
    
    # IBKR
    ib_host: str = "127.0.0.1"
    ib_port: int = 4002
    ib_client_id: int = 1
    
    # Wheel Strategy
    target_dte_min: int = 25
    target_dte_max: int = 45
    target_delta_csp: float = -0.30
    target_delta_cc: float = 0.20
    min_premium: float = 0.10
    
    # 0DTE Strategy
    zero_dte_enabled: bool = True
    zero_dte_ticker_list: list[str] = ["SPY", "QQQ", "IWM"]
    zero_dte_delta: float = -0.10
    zero_dte_max_gap_pct: float = 0.75
    zero_dte_gap_check_enabled: bool = False
    zero_dte_cash_buffer_pct: float = 0.10
    zero_dte_cash_buffer_min: float = 1000.0
    zero_dte_available_pct: float = 0.75
    zero_dte_hard_exit_time: str = "15:45"
    zero_dte_loop_interval_seconds: int = 60
    zero_dte_entry_delay_minutes: int = 5
    zero_dte_latest_entry_time: str = "10:00"
    zero_dte_profit_target_pct: float = 0.75
    zero_dte_stop_loss_pct: float = 0.75
    zero_dte_entry_max_attempts: int = 3
    zero_dte_entry_slippage_step: float = 0.01
    zero_dte_min_premium: float = 0.02


@pytest.fixture
def mock_settings() -> MockSettings:
    """Return mock settings for testing."""
    return MockSettings()


# ── Mock IBKR Client ─────────────────────────────────────────────────────────


@pytest_asyncio.fixture
async def mock_ibkr() -> AsyncGenerator[MagicMock, None]:
    """Mock IBKR client with common methods."""
    with patch("ibkr.client.ibkr") as mock:
        mock.ib = MagicMock()
        mock.ib.qualifyContractsAsync = AsyncMock(return_value=[MagicMock(conId=12345)])
        mock.ib.reqTickersAsync = AsyncMock(return_value=[MagicMock(
            marketPrice=lambda: 150.0,
            close=150.0,
            last=150.0,
            bid=0.5,
            ask=0.6,
            modelGreeks=MagicMock(delta=-0.25),
            bidGreeks=None,
            contract=MagicMock(strike=150.0, lastTradeDateOrContractMonth="2026-06-20"),
        )])
        mock.ib.reqSecDefOptParamsAsync = AsyncMock(return_value=[
            MagicMock(
                exchange="SMART",
                expirations=["2026-06-20", "2026-07-18"],
                strikes=[145.0, 150.0, 155.0],
            )
        ])
        mock.ib.placeOrder = MagicMock(return_value=MagicMock(
            orderStatus=MagicMock(status="Filled", filled=1, avgFillPrice=0.55),
            fills=[MagicMock(execution=MagicMock(execId="exec123"))],
            order=MagicMock(),
        ))
        mock.ib.cancelOrder = MagicMock()
        mock.ib.portfolio = MagicMock(return_value=[])
        mock.ib.positions = MagicMock(return_value=[])
        mock.get_settled_cash = AsyncMock(return_value=100000.0)
        mock.get_commission = AsyncMock(return_value=0.65)
        yield mock


# ── Mock Database ─────────────────────────────────────────────────────────────


@pytest_asyncio.fixture
async def mock_db() -> AsyncGenerator[AsyncMock, None]:
    """Mock database connection."""
    with patch("db.connection.db") as mock:
        mock.run_query = AsyncMock(return_value=[])
        mock.run_insert = AsyncMock(return_value="test_id")
        mock.execute = AsyncMock(return_value=None)
        yield mock


# ── Mock yfinance ─────────────────────────────────────────────────────────────


@pytest.fixture
def mock_yfinance() -> Generator[MagicMock, None, None]:
    """Mock yfinance for earnings and gap checks."""
    with patch("yfinance.download") as mock_download:
        mock_download.return_value = MagicMock()
        yield mock_download


# ── Mock IBKR Stock Positions ──────────────────────────────────────────────────


@pytest.fixture
def mock_ibkr_stock_positions() -> list[MagicMock]:
    """Mock IBKR positions() returning stock positions."""
    def _make(symbol: str, position: float, avg_cost: float = 0.0) -> MagicMock:
        return MagicMock(
            contract=MagicMock(symbol=symbol, secType="STK", conId=hash(symbol) % 100000),
            position=position,
            averageCost=avg_cost,
        )
    return _make


@pytest.fixture
def mock_ibkr_portfolio_items() -> list[MagicMock]:
    """Mock IBKR portfolio() returning portfolio items."""
    def _make(symbol: str, sec_type: str, position: float, avg_cost: float = 0.0,
              strike: float = 0.0, right: str = "", expiry: str = "") -> MagicMock:
        con_fields = {"symbol": symbol, "secType": sec_type, "conId": hash(f"{symbol}{sec_type}") % 100000}
        if sec_type == "OPT":
            con_fields["strike"] = strike
            con_fields["right"] = right
            con_fields["lastTradeDateOrContractMonth"] = expiry
        return MagicMock(
            contract=MagicMock(**con_fields),
            position=position,
            averageCost=avg_cost,
        )
    return _make


# ── Test Data Fixtures ────────────────────────────────────────────────────────


@pytest.fixture
def sample_campaign_row() -> dict:
    """Sample campaign row from database."""
    return {
        "id": "campaign_123",
        "ticker": "SPY",
        "total_premium_received": 500.0,
        "close_cost": 0.0,
        "total_roll_debits": 0.0,
        "total_commissions": 1.30,
        "assigned_strike": None,
        "started_at": datetime(2026, 6, 1),
        "completed_at": datetime(2026, 6, 15),
    }


@pytest.fixture
def sample_assigned_campaign_row() -> dict:
    """Sample assigned campaign row with capital gain."""
    return {
        "id": "campaign_456",
        "ticker": "QQQ",
        "total_premium_received": 300.0,
        "close_cost": 0.0,
        "total_roll_debits": 50.0,
        "total_commissions": 1.95,
        "assigned_strike": 450.0,
        "started_at": datetime(2026, 6, 1),
        "completed_at": datetime(2026, 6, 20),
    }


@pytest.fixture
def sample_cc_rows() -> list[dict]:
    """Sample CC rows for capital gain calculation."""
    return [
        {"strike_price": 455.0},
    ]


@pytest.fixture
def sample_active_campaigns() -> list[dict]:
    """Sample active campaigns for premium calculation."""
    return [
        {
            "id": "active_1",
            "ticker": "SPY",
            "total_premium_received": 1000.0,
            "total_roll_debits": 100.0,
            "total_commissions": 2.60,
            "status": "ACTIVE",
        },
        {
            "id": "active_2",
            "ticker": "QQQ",
            "total_premium_received": 800.0,
            "total_roll_debits": 0.0,
            "total_commissions": 1.30,
            "status": "ACTIVE",
        },
    ]


# ── Async Test Utilities ──────────────────────────────────────────────────────


@pytest.fixture
def event_loop() -> Generator[asyncio.AbstractEventLoop, None, None]:
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


# ── Mock Notifier ─────────────────────────────────────────────────────────────


@pytest_asyncio.fixture
async def mock_notifier() -> AsyncGenerator[AsyncMock, None]:
    """Mock Telegram notifier."""
    with patch("notifier.notify") as mock:
        mock.return_value = None
        yield mock


# ── Strategy Engine Fixtures ─────────────────────────────────────────────────


@pytest_asyncio.fixture
async def mock_zero_dte_engine() -> AsyncGenerator[MagicMock, None]:
    """Mock ZeroDTEEngine for testing state machine."""
    with patch("strategy.zero_dte.ZeroDTEEngine") as MockEngine:
        engine = MockEngine.return_value
        engine._daily_state = {}
        engine._positions = {}
        engine._get_committed_cash = MagicMock(return_value=0.0)
        engine._get_aggregate = MagicMock(return_value=([], 0, 0.0, 0.0))
        yield engine


# ── Sample 0DTE Position ─────────────────────────────────────────────────────


@pytest.fixture
def sample_zero_dte_position():
    """Sample ZeroDTEPosition for testing."""
    from strategy.zero_dte import ZeroDTEPosition
    from ib_insync import Option
    
    contract = Option("SPY", "20260620", 550.0, "P", "SMART")
    return ZeroDTEPosition(
        ticker="SPY",
        contract=contract,
        strike=550.0,
        entry_premium=1.20,
        delta=-0.10,
        quantity=2,
    )


# ── Multi-Strike Position List ────────────────────────────────────────────────


@pytest.fixture
def sample_multi_strike_positions():
    """Sample list of positions at different strikes (Bug #38 scenario)."""
    from strategy.zero_dte import ZeroDTEPosition
    from ib_insync import Option
    
    positions = []
    for strike in [550.0, 551.0, 552.0]:
        contract = Option("SPY", "20260620", strike, "P", "SMART")
        pos = ZeroDTEPosition(
            ticker="SPY",
            contract=contract,
            strike=strike,
            entry_premium=1.00 + (strike - 550.0) * 0.10,  # Varying premiums
            delta=-0.10,
            quantity=1,
        )
        positions.append(pos)
    return positions
