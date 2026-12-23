"""
Tests for the two ways the 0DTE engines used to go silent.

Both failures shared a shape: something went wrong, nothing crashed, and the
engine carried on looking healthy while a safety mechanism was no longer
running. Neither produced a traceback, so neither was noticed until positions
were already unmonitored or entries were already being taken in a blocked
regime. These tests pin the specific silence, not just the happy path.
"""
import asyncio
from unittest.mock import AsyncMock, patch

import pandas as pd
import pytest

from strategy.utils import ibkr_request
from strategy.zero_dte import ZeroDTEEngine


# ── unbounded IBKR requests ──────────────────────────────────────────


class TestIbkrRequestDeadline:
    @pytest.mark.asyncio
    async def test_passes_the_result_through_when_fast(self):
        async def quick():
            return "chain"

        assert await ibkr_request(quick(), "test", timeout=5) == "chain"

    @pytest.mark.asyncio
    async def test_raises_rather_than_hanging_forever(self):
        """The whole point: an await that never returns must become an error.

        ib_insync has no client-side timeout, so before this the coroutine
        below would simply never finish — and because the engines are asyncio
        tasks watched by add_done_callback, a task that never finishes never
        reports. The engine went quiet holding open positions.
        """
        async def never():
            await asyncio.sleep(3600)

        with pytest.raises(asyncio.TimeoutError):
            await ibkr_request(never(), "hung request", timeout=0.05)

    @pytest.mark.asyncio
    async def test_timeout_actually_bounds_the_wait(self):
        async def slow():
            await asyncio.sleep(3600)

        loop = asyncio.get_event_loop()
        start = loop.time()
        with pytest.raises(asyncio.TimeoutError):
            await ibkr_request(slow(), "slow", timeout=0.1)
        assert loop.time() - start < 1.0


class TestScannerSurvivesTimeout:
    @pytest.mark.asyncio
    async def test_put_scan_returns_none_instead_of_propagating(self):
        """A timed-out scan costs one skipped entry; a raised one kills the cycle."""
        from strategy import zero_dte_scanner

        with patch.object(zero_dte_scanner, "_scan_zero_dte_put",
                          new=AsyncMock(side_effect=asyncio.TimeoutError)):
            assert await zero_dte_scanner.find_zero_dte_put("IWM") is None

    @pytest.mark.asyncio
    async def test_call_scan_returns_none_instead_of_propagating(self):
        from strategy import zero_dte_cc_scanner

        with patch.object(zero_dte_cc_scanner, "_scan_zero_dte_call",
                          new=AsyncMock(side_effect=asyncio.TimeoutError)):
            assert await zero_dte_cc_scanner.find_zero_dte_call("IWM", 100.0) is None


# ── trend gate silently failing open ─────────────────────────────────


def _yf_frame(closes: list[float], multiindex: bool) -> pd.DataFrame:
    """Mimic yf.download() output, with or without MultiIndex columns."""
    data = {"Close": closes, "Open": closes, "High": closes, "Low": closes}
    df = pd.DataFrame(data)
    if multiindex:
        # What yfinance >= 1.x actually returns, even for one ticker.
        df.columns = pd.MultiIndex.from_product([df.columns, ["SPY"]])
    return df


class TestTrendGate:
    @pytest.mark.asyncio
    async def test_handles_multiindex_columns(self):
        """The exact shape that broke it: data["Close"] is a DataFrame, not a
        Series, so float() on a row raised TypeError and the gate failed open.
        """
        engine = ZeroDTEEngine()
        engine._trend_cache = None
        rising = [100.0] * 19 + [200.0]      # last close far above the SMA

        with patch("strategy.zero_dte.yf.download",
                   return_value=_yf_frame(rising, multiindex=True)):
            result = await engine._check_trend_gate()

        assert result["price"] == pytest.approx(200.0)
        assert result["sma"] > 0                      # actually computed
        assert result["bullish"] is True

    @pytest.mark.asyncio
    async def test_flat_columns_still_work(self):
        """Must not break if yfinance goes back to flat columns."""
        engine = ZeroDTEEngine()
        engine._trend_cache = None
        falling = [200.0] * 19 + [100.0]

        with patch("strategy.zero_dte.yf.download",
                   return_value=_yf_frame(falling, multiindex=False)):
            result = await engine._check_trend_gate()

        assert result["price"] == pytest.approx(100.0)
        assert result["bullish"] is False              # below SMA → blocks PUTs

    @pytest.mark.asyncio
    async def test_a_failure_is_not_cached(self):
        """A transient error must not disable the filter for the whole session.

        The day-long cache is correct for a real verdict — trend does not change
        intraday — but an exception is not a verdict. Caching it meant one
        yfinance blip silently switched the risk filter off until restart.
        """
        engine = ZeroDTEEngine()
        engine._trend_cache = None

        with patch("strategy.zero_dte.yf.download", side_effect=RuntimeError("boom")):
            failed = await engine._check_trend_gate()

        assert failed["bullish"] is True          # fails open, by design
        assert engine._trend_cache is None, (
            "a failed lookup was cached — the gate would stay off all day"
        )

        # Next cycle recovers on its own.
        with patch("strategy.zero_dte.yf.download",
                   return_value=_yf_frame([200.0] * 19 + [100.0], multiindex=True)):
            recovered = await engine._check_trend_gate()

        assert recovered["bullish"] is False
        assert engine._trend_cache is not None     # a real verdict IS cached

    @pytest.mark.asyncio
    async def test_a_real_verdict_is_cached(self):
        engine = ZeroDTEEngine()
        engine._trend_cache = None
        frame = _yf_frame([100.0] * 19 + [200.0], multiindex=True)

        with patch("strategy.zero_dte.yf.download", return_value=frame) as dl:
            await engine._check_trend_gate()
            await engine._check_trend_gate()

        assert dl.call_count == 1


# ── watchdog false positive ──────────────────────────────────────────


class TestWatchdogProgressStamping:
    """
    The watchdog measures time since `_last_loop_at`. Stamping it only at the
    top of the loop turned it into a cycle-duration limit, so a legitimately
    slow cycle — a 7-rung BTC escalation ladder at ~30 s per rung — read as a
    hang. That cancels a healthy engine and spends its restart budget.
    """

    @pytest.mark.asyncio
    async def test_a_slow_ladder_keeps_the_clock_moving(self):
        engine = ZeroDTEEngine()
        engine._last_loop_at = asyncio.get_event_loop().time()
        start = engine._last_loop_at

        # Three sequential waits, each slower than a single rung.
        async def slow_fill(trade, timeout):
            await asyncio.sleep(0.05)
            return False

        with patch("strategy.zero_dte.wait_for_fill", side_effect=slow_fill):
            for _ in range(3):
                await engine._wait_for_fill(object(), timeout=1)

        # Each attempt re-stamps, so the watchdog never sees the ladder's
        # total duration — only the gap between two consecutive rungs.
        assert engine._last_loop_at > start

    @pytest.mark.asyncio
    async def test_the_clock_advances_even_when_the_wait_raises(self):
        engine = ZeroDTEEngine()
        engine._last_loop_at = asyncio.get_event_loop().time()
        start = engine._last_loop_at

        async def timing_out(trade, timeout):
            await asyncio.sleep(0.05)
            raise asyncio.TimeoutError

        with patch("strategy.zero_dte.wait_for_fill", side_effect=timing_out):
            with pytest.raises(asyncio.TimeoutError):
                await engine._wait_for_fill(object(), timeout=1)

        # A rung that times out is still forward progress; the engine goes on
        # to the next one, so the watchdog must not count it as a stall.
        assert engine._last_loop_at > start

    @pytest.mark.asyncio
    async def test_mark_progress_is_callable_outside_the_fill_path(self):
        # Also called at the top of each per-ticker phase loop, so that a cycle
        # spent scanning three chains is not mistaken for a wedged task.
        engine = ZeroDTEEngine()
        engine._last_loop_at = 0.0
        engine._mark_progress()
        assert engine._last_loop_at > 0.0


def _import_main():
    """
    Import main.py without letting it configure logging.

    main.py calls configure_logging() at module scope, which opens the log
    files the container created as root — importing it in a local test run
    would fail on permissions before reaching any of the code under test.
    """
    with patch("logging_config.configure_logging"):
        import main
    return main


class TestRestartBudgetIsPerDay:
    """
    `_restart_count` had no reset path, making the '3 restarts' budget
    per-process rather than per-day. A container that stays up for days
    accumulates unrelated stalls until a first stall is refused a restart.
    """

    def test_a_new_day_restores_the_budget(self):
        main = _import_main()
        from datetime import date, timedelta

        main._restart_count["0dte_put"] = 3
        main._restart_day["0dte_put"] = date.today() - timedelta(days=1)

        main._reset_restart_budget_if_new_day("0dte_put")

        assert main._restart_count["0dte_put"] == 0
        assert main._restart_day["0dte_put"] == date.today()

    def test_the_same_day_does_not_restore_it(self):
        main = _import_main()
        from datetime import date

        main._restart_count["0dte_put"] = 2
        main._restart_day["0dte_put"] = date.today()

        main._reset_restart_budget_if_new_day("0dte_put")

        assert main._restart_count["0dte_put"] == 2
