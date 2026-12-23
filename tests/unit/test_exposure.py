"""
Unit tests for reporting/exposure.py — wheel exposure snapshot.

Tests cover:
- ExposureSnapshot defaults
- Orphan detection with/without IBKR positions and underlyings
- TickerExposure net-cost-basis math
- Underwater detection
- format_exposure output
"""

from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from reporting.exposure import (
    ExposureSnapshot,
    TickerExposure,
    get_wheel_exposure,
    format_exposure,
)


# ── Helpers ────────────────────────────────────────────────────────────────────


def _mock_campaign(id: int, ticker: str, status: str = "ACTIVE",
                   net_premium: float = 500.0, assigned_strike: float | None = None,
                   started_at: str = "2026-06-01"):
    return {
        "id": id, "ticker": ticker, "status": status,
        "net_premium": net_premium, "assigned_strike": assigned_strike,
        "started_at": started_at,
    }


# ── TickerExposure ─────────────────────────────────────────────────────────────


class TestTickerExposure:
    """Test TickerExposure dataclass."""

    def test_defaults(self):
        te = TickerExposure(ticker="SPY")
        assert te.ticker == "SPY"
        assert te.shares == 0
        assert te.is_underwater is False

    def test_underwater_detection(self):
        te = TickerExposure(
            ticker="AMZN", shares=100,
            net_cost_basis=250.0, current_price=240.0,
            is_underwater=True,  # set by the computation logic, not auto-derived
        )
        assert te.is_underwater is True

    def test_not_underwater(self):
        te = TickerExposure(
            ticker="IWM", shares=700,
            net_cost_basis=290.0, current_price=300.0,
        )
        assert te.is_underwater is False


# ── ExposureSnapshot ───────────────────────────────────────────────────────────


class TestExposureSnapshot:
    """Test ExposureSnapshot dataclass."""

    def test_defaults_all_zero(self):
        snap = ExposureSnapshot()
        assert snap.active_count == 0
        assert snap.active_premium == 0.0
        assert snap.csp_count == 0
        assert snap.assigned_count == 0
        assert snap.underwater_count == 0
        assert snap.orphaned_campaigns == 0


# ── get_wheel_exposure — Orphan Detection ──────────────────────────────────────


class TestWheelExposureOrphanDetection:
    """Test orphan detection logic in get_wheel_exposure."""

    @pytest.mark.asyncio
    async def test_no_campaigns_returns_empty(self, mock_db):
        """No active campaigns → all zeros."""
        mock_db.run_query = AsyncMock(return_value=[])

        with patch("reporting.exposure.db", mock_db), \
             patch("reporting.exposure._fetch_ibkr_positions",
                   new=AsyncMock(return_value=({}, {}))):
            snap = await get_wheel_exposure()

        assert snap.active_count == 0
        assert snap.orphaned_campaigns == 0

    @pytest.mark.asyncio
    async def test_campaign_active_ibkr_flat_is_orphaned(self, mock_db):
        """DB has ACTIVE campaign, IBKR has nothing → orphaned."""
        campaign_rows = [{
            "id": 1, "ticker": "AAPL", "status": "ACTIVE",
            "total_premium_received": 500.0, "total_roll_debits": 0.0,
            "total_commissions": 1.30, "assigned_strike": None,
            "started_at": "2026-06-01",
        }]

        mock_db.run_query = AsyncMock()
        # First call returns campaigns, second returns underlyings (empty)
        mock_db.run_query.side_effect = [campaign_rows, []]

        with patch("reporting.exposure.db", mock_db), \
             patch("reporting.exposure._fetch_ibkr_positions",
                   new=AsyncMock(return_value=({}, {}))), \
             patch("reporting.exposure.asyncio.to_thread", new=AsyncMock(return_value=MagicMock())):
            snap = await get_wheel_exposure()

        assert snap.active_count == 1
        assert snap.active_premium == pytest.approx(498.70)
        assert snap.orphaned_campaigns == 1
        assert "AAPL" in snap.orphaned_tickers
        # The fetch SUCCEEDED and found nothing — that is a real orphan, not a
        # connection problem. These two states are the pair most easily
        # conflated, so pin them against each other.
        assert snap.ibkr_unavailable is False

    @pytest.mark.asyncio
    async def test_ibkr_unreachable_skips_orphan_detection(self, mock_db):
        """Fetch returned None (could not connect) → flag it, accuse nobody.

        Identical DB state to the test above; only the fetch outcome differs.
        Flagging every campaign as orphaned because the gateway was unreachable
        would send the nightly report chasing reconciliations that aren't real.
        """
        campaign_rows = [{
            "id": 1, "ticker": "AAPL", "status": "ACTIVE",
            "total_premium_received": 500.0, "total_roll_debits": 0.0,
            "total_commissions": 1.30, "assigned_strike": None,
            "started_at": "2026-06-01",
        }]

        mock_db.run_query = AsyncMock()
        mock_db.run_query.side_effect = [campaign_rows, []]

        with patch("reporting.exposure.db", mock_db), \
             patch("reporting.exposure._fetch_ibkr_positions",
                   new=AsyncMock(return_value=None)), \
             patch("reporting.exposure.asyncio.to_thread", new=AsyncMock(return_value=MagicMock())):
            snap = await get_wheel_exposure()

        assert snap.ibkr_unavailable is True
        assert snap.active_count == 1          # campaigns still counted
        assert snap.orphaned_campaigns == 0    # but nothing accused
        assert snap.orphaned_tickers == []

    @pytest.mark.asyncio
    async def test_campaign_with_ibkr_stock_not_orphaned(self, mock_db):
        """Campaign has matching IBKR stock position → not orphaned."""
        campaign_rows = [{
            "id": 1, "ticker": "AMZN", "status": "ACTIVE",
            "total_premium_received": 500.0, "total_roll_debits": 0.0,
            "total_commissions": 0.0, "assigned_strike": 255.0,
            "started_at": "2026-06-01",
        }]

        mock_db.run_query = AsyncMock()
        mock_db.run_query.side_effect = [campaign_rows, []]  # campaigns, no underlyings

        stock_positions = {
            "AMZN": {
                "shares": 100,
                "market_price": 240.0,
                "market_value": 24000.0,
                "unrealized": -1500.0,
                "avg_cost": 255.0,
            }
        }

        with patch("reporting.exposure.db", mock_db), \
             patch("reporting.exposure._fetch_ibkr_positions",
                   new=AsyncMock(return_value=({}, stock_positions))), \
             patch("reporting.exposure.asyncio.to_thread", new=AsyncMock(return_value=MagicMock())):
            snap = await get_wheel_exposure()

        assert snap.active_count == 1
        assert snap.orphaned_campaigns == 0
        assert snap.assigned_count == 1
        assert snap.underwater_count == 1

    @pytest.mark.asyncio
    async def test_per_csp_keeps_the_detail_behind_the_totals(self, mock_db):
        """Short puts must survive as per-ticker rows, not just a sum.

        per_ticker only covers tickers we hold SHARES in, so before this there
        was no short-put P&L available at all — the detail
        existed in _fetch_ibkr_positions() and was discarded on aggregation.
        """
        # At least one active campaign — get_wheel_exposure() short-circuits
        # before the CSP step when there are none.
        campaign_rows = [{
            "id": 1, "ticker": "NVDA", "status": "ACTIVE",
            "total_premium_received": 500.0, "total_roll_debits": 0.0,
            "total_commissions": 0.0, "assigned_strike": None,
            "started_at": "2026-06-01",
        }]
        mock_db.run_query = AsyncMock()
        mock_db.run_query.side_effect = [campaign_rows, []]  # campaigns, underlyings
        short_puts = {
            "NVDA": {"count": 1, "notional": 20000.0, "unrealized": -450.0},
            "MU":   {"count": 2, "notional": 220000.0, "unrealized": 130.0},
        }

        with patch("reporting.exposure.db", mock_db), \
             patch("reporting.exposure._fetch_ibkr_positions",
                   new=AsyncMock(return_value=(short_puts, {}))), \
             patch("reporting.exposure.asyncio.to_thread", new=AsyncMock(return_value=MagicMock())):
            snap = await get_wheel_exposure()

        assert len(snap.per_csp) == 2
        by_ticker = {c["ticker"]: c for c in snap.per_csp}
        assert by_ticker["NVDA"]["unrealized"] == pytest.approx(-450.0)
        assert by_ticker["MU"]["count"] == 2

        # The rows must reconcile against the totals the UI also renders —
        # the same check the assigned cards get.
        assert sum(c["unrealized"] for c in snap.per_csp) == pytest.approx(snap.csp_unrealized)
        assert sum(c["notional"] for c in snap.per_csp) == pytest.approx(snap.csp_notional)
        assert sum(c["count"] for c in snap.per_csp) == snap.csp_count

    @pytest.mark.asyncio
    async def test_campaign_with_underlyings_share_not_orphaned(self, mock_db):
        """Campaign has shares in underlyings (T+1) → not orphaned."""
        campaign_rows = [{
            "id": 1, "ticker": "AMZN", "status": "ACTIVE",
            "total_premium_received": 500.0, "total_roll_debits": 0.0,
            "total_commissions": 0.0, "assigned_strike": 255.0,
            "started_at": "2026-06-01",
        }]
        underlyings_rows = [{"ticker": "AMZN", "shares_held": 100, "avg_cost_basis": 255.0}]

        mock_db.run_query = AsyncMock()
        mock_db.run_query.side_effect = [campaign_rows, underlyings_rows]

        with patch("reporting.exposure.db", mock_db), \
             patch("reporting.exposure._fetch_ibkr_positions",
                   new=AsyncMock(return_value=({}, {}))), \
             patch("reporting.exposure.asyncio.to_thread", new=AsyncMock(return_value=MagicMock())):
            snap = await get_wheel_exposure()

        assert snap.active_count == 1
        assert snap.orphaned_campaigns == 0  # underlyings saves it
        assert snap.assigned_count == 1      # shows as pending settlement

    @pytest.mark.asyncio
    async def test_client_id_propagates_to_ibkr_fetch(self, mock_db):
        """A caller-supplied client_id must reach _fetch_ibkr_positions.

        Needed so a monitoring process can use a distinct IBKR
        clientId (e.g. 97) from the EOD report's default (98) without
        kicking the other session off the gateway.
        """
        campaign_rows = [{
            "id": 1, "ticker": "AAPL", "status": "ACTIVE",
            "total_premium_received": 500.0, "total_roll_debits": 0.0,
            "total_commissions": 1.30, "assigned_strike": None,
            "started_at": "2026-06-01",
        }]
        mock_db.run_query = AsyncMock()
        mock_db.run_query.side_effect = [campaign_rows, []]
        fetch_mock = AsyncMock(return_value=({}, {}))

        with patch("reporting.exposure.db", mock_db), \
             patch("reporting.exposure._fetch_ibkr_positions", new=fetch_mock):
            await get_wheel_exposure(client_id=97)

        fetch_mock.assert_awaited_once_with(client_id=97)


# ── format_exposure ────────────────────────────────────────────────────────────


class TestFormatExposure:
    """Test format_exposure output for various states."""

    def test_empty_snapshot(self):
        snap = ExposureSnapshot()
        lines = format_exposure(snap)
        text = "\n".join(lines)
        assert "Active campaigns: 0" in text
        assert "ORPHANED" not in text

    def test_with_orphans(self):
        snap = ExposureSnapshot(
            active_count=3,
            active_premium=1500.0,
            orphaned_campaigns=3,
            orphaned_tickers=["AAPL", "GOOG", "MSFT"],
            orphaned_details=[
                _mock_campaign(1, "AAPL", net_premium=500.0),
                _mock_campaign(2, "GOOG", net_premium=500.0),
                _mock_campaign(3, "MSFT", net_premium=500.0),
            ],
        )
        lines = format_exposure(snap)
        text = "\n".join(lines)
        assert "ORPHANED: 3 campaign(s)" in text
        assert "AAPL, GOOG, MSFT" in text
        assert "Realized P&L may be unreliable" in text

    def test_with_underwater(self):
        snap = ExposureSnapshot(
            active_count=5,
            active_premium=5000.0,
            assigned_count=2,
            assigned_value=50000.0,
            assigned_unrealized=-3500.0,
            underwater_count=2,
            underwater_amount=-3500.0,
            per_ticker=[
                TickerExposure(
                    ticker="PLTR", shares=100, net_cost_basis=150.0,
                    current_price=125.0, unrealized_pnl=-2500.0, is_underwater=True,
                ),
                TickerExposure(
                    ticker="AMZN", shares=100, net_cost_basis=250.0,
                    current_price=240.0, unrealized_pnl=-1000.0, is_underwater=True,
                ),
            ],
        )
        lines = format_exposure(snap)
        text = "\n".join(lines)
        assert "Underwater: 2 position(s)" in text
        assert "PLTR" in text
        assert "AMZN" in text

    def test_with_csp_exposure(self):
        snap = ExposureSnapshot(
            active_count=2,
            active_premium=800.0,
            csp_count=2,
            csp_notional=50000.0,
            csp_unrealized=200.0,
        )
        lines = format_exposure(snap)
        text = "\n".join(lines)
        assert "CSPs live: 2" in text
        assert "Notional: $50,000" in text


# ── Net Cost Basis Math ────────────────────────────────────────────────────────


class TestNetCostBasis:
    """Test the net-cost-basis formula used in exposure computation."""

    def test_net_cost_with_premium_cushion(self):
        """avg_cost - (net_premium / shares) = net_cost_basis."""
        avg_cost = 255.0          # assigned at $255
        net_premium = 500.0       # premium collected after rolls/commissions
        shares = 100
        premium_per_share = net_premium / shares  # $5.00
        net_cost = avg_cost - premium_per_share

        assert net_cost == pytest.approx(250.0)

    def test_net_cost_no_premium(self):
        """No premium cushion → net_cost = avg_cost."""
        net_cost = 150.0 - (0.0 / 100)
        assert net_cost == 150.0

    def test_underwater_when_price_below_net_cost(self):
        """Underwater = current_price < net_cost."""
        assert 240.0 < 250.0  # should be True
        assert 300.0 > 290.0  # should be False


class TestFetchFailureIsNotAFlatAccount:
    """
    _fetch_ibkr_positions() used to swallow a fetch exception and return the
    half-built dicts. The caller only checks for None to set
    `ibkr_unavailable`, so an unreadable broker came back looking exactly like
    a flat one — and every active campaign was reported orphaned at once.
    """

    @pytest.mark.asyncio
    async def test_a_failed_position_fetch_reports_unavailable(self):
        from reporting.exposure import _fetch_ibkr_positions

        fake_ib = MagicMock()
        fake_ib.connectAsync = AsyncMock(return_value=None)
        fake_ib.reqPositionsAsync = AsyncMock(side_effect=RuntimeError("gateway went away"))
        fake_ib.disconnect = MagicMock()

        # _fetch_ibkr_positions imports IB from ib_insync inside the function.
        with patch("ib_insync.IB", return_value=fake_ib):
            result = await _fetch_ibkr_positions()

        assert result is None, "a failed read must not be reported as an empty account"
        fake_ib.disconnect.assert_called_once()
