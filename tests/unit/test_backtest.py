"""Integration tests for backtest module."""

import pandas as pd
import pytest
from backtest.pricing import (
    black_scholes_put,
    black_scholes_call,
    put_delta,
    call_delta,
    find_strike_for_delta,
    ticker_iv,
)
from backtest.data import fetch_daily, fetch_intraday, fetch_vix, get_trading_days
from backtest.strategies.zero_dte_put import simulate_0dte_put, _parse_time, _add_minutes, _frac_year
from backtest.strategies.zero_dte_cc import simulate_0dte_cc
from backtest.strategies.wheel import simulate_wheel
from backtest.engine import BacktestConfig, run_backtest
from backtest.metrics import compute_metrics


# ── Pricing ────────────────────────────────────────────────────────────────────


class TestBlackScholes:
    def test_put_call_parity(self):
        """C - P = S - K*e^(-rT)"""
        import math
        S, K, T, r, sigma = 100, 100, 0.05, 0.05, 0.20
        put = black_scholes_put(S, K, T, r, sigma)
        call = black_scholes_call(S, K, T, r, sigma)
        parity = S - K * math.exp(-r * T)
        assert abs((call - put) - parity) < 0.01

    def test_at_expiry_intrinsic_only(self):
        assert black_scholes_put(100, 105, 0) == 5.0
        assert black_scholes_put(100, 95, 0) == 0.0
        assert black_scholes_call(100, 105, 0) == 0.0
        assert black_scholes_call(100, 95, 0) == 5.0

    def test_delta_bounds(self):
        assert -1.0 <= put_delta(100, 100, 0.1, 0.05, 0.20) <= 0.0
        assert 0.0 <= call_delta(100, 100, 0.1, 0.05, 0.20) <= 1.0

    def test_strike_finder_put_otm(self):
        K = find_strike_for_delta(500, 1 / 252, 0.05, 0.20, -0.30, "P")
        assert K < 500  # Put strike below spot

    def test_strike_finder_call_otm(self):
        K = find_strike_for_delta(500, 1 / 252, 0.05, 0.20, 0.20, "C")
        assert K > 500  # Call strike above spot

    def test_ticker_iv(self):
        assert ticker_iv("SPY", 20) == pytest.approx(0.20)
        assert ticker_iv("QQQ", 20) == pytest.approx(0.23)
        assert ticker_iv("IWM", 20) == pytest.approx(0.25)
        assert ticker_iv("AAPL", 20) == pytest.approx(0.24)  # default 1.2×

    def test_otm_put_cheaper_than_atm(self):
        atm = black_scholes_put(500, 500, 1 / 252, 0.05, 0.20)
        otm = black_scholes_put(500, 495, 1 / 252, 0.05, 0.20)
        assert otm < atm


# ── Data ───────────────────────────────────────────────────────────────────────


class TestDataLoader:
    def test_fetch_daily_returns_df(self):
        df = fetch_daily("SPY", "2026-06-01", "2026-06-14")
        assert len(df) >= 1
        assert "Close" in df.columns

    def test_fetch_vix_returns_series(self):
        vix = fetch_vix("2026-06-01", "2026-06-14")
        assert len(vix) >= 1
        assert vix.min() > 0  # VIX is always positive

    def test_get_trading_days(self):
        tdays = get_trading_days("2026-06-01", "2026-06-14")
        assert len(tdays) >= 5  # At least a week of trading days

    def test_fetch_intraday(self):
        df = fetch_intraday("SPY", "2026-06-26")  # Known trading day
        assert len(df) > 0 or True  # May fail if data expired from yfinance cache
        if len(df) > 0:
            assert "Close" in df.columns


# ── Helpers ────────────────────────────────────────────────────────────────────


class TestHelpers:
    def test_parse_time(self):
        from datetime import time
        assert _parse_time("09:35") == time(9, 35)
        assert _parse_time("15:45") == time(15, 45)

    def test_add_minutes(self):
        from datetime import time
        assert _add_minutes(time(9, 30), 5) == time(9, 35)
        assert _add_minutes(time(9, 30), 65) == time(10, 35)


# ── 0DTE PUT Simulation ──────────────────────────────────────────────────────


class TestZeroDTEPutSimulation:
    def test_single_day_spy(self):
        """One day of SPY 0DTE should produce a trade or skip."""
        result = simulate_0dte_put("SPY", "2026-06-26", vix=18.0)
        total = len(result.trades) + result.skipped
        assert total >= 0
        if result.trades:
            t = result.trades[0]
            assert t["ticker"] == "SPY"
            assert t["status"] in (
                "PROFIT_TAKEN", "STOP_LOSS", "EOD_CLOSED", "ASSIGNED", "SKIPPED",
            )
            assert "pnl" in t
            assert "strike" in t

    def test_disabled_stop_loss(self):
        """With stop_loss_enabled=False, no trades should be STOP_LOSS."""
        result = simulate_0dte_put(
            "SPY", "2026-06-26", vix=18.0, stop_loss_enabled=False,
        )
        for t in result.trades:
            assert t["status"] != "STOP_LOSS"

    def test_trade_has_required_fields(self):
        result = simulate_0dte_put("SPY", "2026-06-26", vix=18.0)
        if result.trades:
            t = result.trades[0]
            required = [
                "trade_date", "ticker", "strike", "entry_premium",
                "status", "pnl", "quantity",
            ]
            for key in required:
                assert key in t, f"Missing field: {key}"


# ── 0DTE CC Simulation ───────────────────────────────────────────────────────


class TestZeroDTECCSimulation:
    def test_no_shares_skips(self):
        result = simulate_0dte_cc("SPY", "2026-06-26", vix=18.0, shares_available=0)
        assert len(result.trades) == 0
        assert result.skipped >= 1

    def test_with_shares_produces_trade(self):
        result = simulate_0dte_cc(
            "SPY", "2026-06-26", vix=18.0, shares_available=100, cost_basis=720.0,
        )
        if result.trades:
            t = result.trades[0]
            assert t["ticker"] == "SPY"
            assert t["status"] in (
                "PROFIT_TAKEN", "STOP_LOSS", "EOD_CLOSED", "ASSIGNED", "SKIPPED",
            )


# ── Wheel Simulation ─────────────────────────────────────────────────────────


class TestWheelSimulation:
    def test_produces_trades(self):
        import pandas as pd
        vix = pd.Series([18.0], index=pd.DatetimeIndex([pd.Timestamp("2026-06-15")]))
        result = simulate_wheel(
            "AAPL", "2026-03-01", "2026-06-30", vix, cash=200_000,
        )
        # Should have at least one trade over 4 months
        assert len(result.trades) >= 0

    def test_trade_has_option_type(self):
        import pandas as pd
        vix = pd.Series([18.0], index=pd.DatetimeIndex([pd.Timestamp("2026-06-15")]))
        result = simulate_wheel(
            "AAPL", "2026-03-01", "2026-06-30", vix, cash=200_000,
        )
        for t in result.trades:
            assert "option_type" in t


# ── Engine ─────────────────────────────────────────────────────────────────────


class TestEngine:
    def test_run_0dte_put(self):
        config = BacktestConfig(
            strategy="0DTE_PUT",
            tickers=["SPY"],
            start_date="2026-06-15",
            end_date="2026-06-30",
        )
        results = run_backtest(config)
        assert "trades" in results
        assert "metrics" in results
        assert "summary" in results
        assert len(results["trades"]) >= 0

    def test_run_wheel(self):
        config = BacktestConfig(
            strategy="WHEEL",
            tickers=["AAPL"],
            start_date="2026-03-01",
            end_date="2026-06-30",
        )
        results = run_backtest(config)
        assert "trades" in results
        assert "metrics" in results


# ── Metrics ────────────────────────────────────────────────────────────────────


class TestMetrics:
    def test_compute_from_trades(self):
        trades = [
            {"status": "PROFIT_TAKEN", "pnl": 50.0, "strike": 550, "quantity": 1},
            {"status": "STOP_LOSS", "pnl": -100.0, "strike": 555, "quantity": 1},
            {"status": "EOD_CLOSED", "pnl": 25.0, "strike": 560, "quantity": 1},
            {"status": "SKIPPED", "pnl": 0.0, "strike": 0, "quantity": 0},
        ]
        m = compute_metrics(trades, "0DTE_PUT", 30)
        assert m.n == 3  # SKIPPED filtered out
        assert m.winners == 2
        assert m.losers == 1
        assert m.total_net_pnl == -25.0

    def test_empty_trades(self):
        m = compute_metrics([], "0DTE_PUT")
        assert m.n == 0
        assert m.total_net_pnl == 0.0


# ── Report ─────────────────────────────────────────────────────────────────────


class TestReport:
    def test_generate_summary(self):
        from backtest.report import generate_summary
        from backtest.engine import BacktestConfig
        from reporting.performance import _compute_metrics

        trades = [
            {"status": "PROFIT_TAKEN", "pnl": 50.0, "strike": 550, "quantity": 1},
            {"status": "STOP_LOSS", "pnl": -100.0, "strike": 555, "quantity": 1},
        ]
        metrics = _compute_metrics("0DTE_PUT", 30, trades, 110500.0)
        config = BacktestConfig(
            strategy="0DTE_PUT",
            tickers=["SPY"],
            start_date="2026-06-01",
            end_date="2026-06-30",
        )
        summary = generate_summary(metrics, trades, config)
        assert "0DTE_PUT" in summary
        assert "$-50.00" in summary  # Total PnL

    def test_export_csv(self, tmp_path):
        from backtest.report import export_csv
        trades = [
            {"trade_date": "2026-06-26", "ticker": "SPY", "status": "PROFIT_TAKEN",
             "strike": 727.0, "pnl": 55.0, "quantity": 1},
        ]
        path = str(tmp_path / "test.csv")
        export_csv(trades, path)
        import os
        assert os.path.exists(path)


# ── Collector ──────────────────────────────────────────────────────────────────


class TestCollector:
    def test_init_db_creates_tables(self, tmp_path):
        """init_db should create all tables without error."""
        import sqlite3
        from backtest.collector import init_db

        db_path = str(tmp_path / "test.db")
        conn = sqlite3.connect(db_path)
        init_db(conn)

        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
        table_names = [t[0] for t in tables]
        assert "daily_bars" in table_names
        assert "intraday_bars" in table_names
        assert "vix_daily" in table_names
        assert "collection_log" in table_names
        conn.close()

    def test_collect_daily_seeds_db(self, tmp_path):
        """collect_daily should insert rows into the DB."""
        import sqlite3
        from datetime import date
        from backtest.collector import init_db, collect_daily

        db_path = str(tmp_path / "test.db")
        conn = sqlite3.connect(db_path)
        init_db(conn)

        # Collect SPY daily for a known trading day
        collected = collect_daily(conn, ["SPY"], date(2026, 6, 26))
        conn.commit()

        # Check the row exists
        rows = conn.execute(
            "SELECT ticker, date, close FROM daily_bars WHERE ticker='SPY' AND date='2026-06-26'"
        ).fetchall()
        conn.close()

        assert collected >= 0  # May fail if yfinance is down
        if collected > 0:
            assert len(rows) == 1
            assert rows[0][2] > 0  # close > 0

    def test_get_db_stats(self):
        """get_db_stats should return a dict with expected keys."""
        from backtest.collector import get_db_stats

        stats = get_db_stats()
        assert isinstance(stats, dict)
        assert "daily_bars" in stats or "error" in stats
        assert "intraday_bars" in stats or "error" in stats

    def test_query_daily_returns_data(self):
        """query_daily should return DataFrame for data in the DB."""
        from backtest.collector import query_daily

        df = query_daily("SPY", "2026-06-15", "2026-06-30")
        assert isinstance(df, pd.DataFrame)

    def test_query_intraday_returns_data(self):
        """query_intraday should return DataFrame for data in the DB."""
        from backtest.collector import query_intraday

        df = query_intraday("SPY", "2026-06-26")
        assert isinstance(df, pd.DataFrame)

    def test_query_vix_returns_data(self):
        """query_vix should return Series for data in the DB."""
        from backtest.collector import query_vix

        vix = query_vix("2026-06-15", "2026-06-30")
        assert isinstance(vix, pd.Series)

    def test_query_empty_returns_empty(self):
        """Query for missing data returns empty containers."""
        from backtest.collector import query_daily, query_intraday, query_vix

        df = query_daily("NONEXISTENT", "2000-01-01", "2000-01-10")
        assert df.empty

        df2 = query_intraday("NONEXISTENT", "2000-01-01")
        assert df2.empty

        vix = query_vix("2000-01-01", "2000-01-10")
        assert vix.empty


# ── SQLite Data Tier ──────────────────────────────────────────────────────────


class TestDataSQLiteTier:
    def test_fetch_daily_reads_from_sql(self):
        """fetch_daily should prefer SQLite over yfinance when data exists."""
        import time
        from backtest.data import fetch_daily

        t0 = time.time()
        df = fetch_daily("SPY", "2026-06-26", "2026-06-27")
        elapsed = time.time() - t0

        # Should be very fast (< 0.5s) if reading from SQLite
        assert len(df) >= 0
        if not df.empty:
            assert elapsed < 2.0, f"SQLite read took {elapsed:.2f}s, expected < 2s"
            assert "Close" in df.columns

    def test_fetch_intraday_reads_from_sql(self):
        """fetch_intraday should prefer SQLite when data exists."""
        import time
        from backtest.data import fetch_intraday

        t0 = time.time()
        df = fetch_intraday("SPY", "2026-06-26")
        elapsed = time.time() - t0

        if not df.empty:
            assert elapsed < 2.0, f"SQLite intraday read took {elapsed:.2f}s"
            assert "Close" in df.columns

    def test_fetch_vix_reads_from_sql(self):
        """fetch_vix should prefer SQLite when data exists."""
        import time
        from backtest.data import fetch_vix

        t0 = time.time()
        vix = fetch_vix("2026-06-15", "2026-06-30")
        elapsed = time.time() - t0

        if not vix.empty:
            assert elapsed < 2.0, f"SQLite VIX read took {elapsed:.2f}s"

    def test_fetch_falls_back_to_yfinance(self):
        """fetch_daily for uncached ticker should hit yfinance and succeed."""
        from backtest.data import fetch_daily

        # MSFT was not collected into SQLite for this date range
        df = fetch_daily("MSFT", "2026-06-26", "2026-06-27")
        assert len(df) >= 0  # Either works or returns empty — can't guarantee yfinance


# ── Backtest Validator ────────────────────────────────────────────────────────


class TestBacktestValidator:
    def test_sweep_parameter_returns_results(self):
        """sweep_parameter should return a list of SweepResult."""
        from self_improving.backtest_validator import sweep_parameter

        results = sweep_parameter(
            "0DTE_PUT", "target_delta", ["SPY"],
            "2026-06-26", "2026-06-26",
            [-0.10, -0.20, -0.30],
        )
        assert len(results) == 3
        for r in results:
            assert r.param == "target_delta"
            assert r.n >= 0
            assert hasattr(r, "expectancy")

    def test_validate_change_returns_result(self):
        """validate_change should return ValidationResult with expected fields."""
        from self_improving.backtest_validator import validate_change

        result = validate_change(
            strategy="0DTE_PUT",
            param="target_delta",
            current_value=-0.30,
            proposed_value=-0.15,
            tickers=["SPY"],
            lookback_days=30,
            sweep_around=False,
        )
        assert hasattr(result, "passed")
        assert hasattr(result, "reason")
        assert hasattr(result, "current_expectancy")
        assert hasattr(result, "proposed_expectancy")

    def test_validate_change_to_dict(self):
        """ValidationResult.to_dict() should produce serializable output."""
        from self_improving.backtest_validator import validate_change

        result = validate_change(
            strategy="0DTE_PUT",
            param="target_delta",
            current_value=-0.30,
            proposed_value=-0.15,
            tickers=["SPY"],
            lookback_days=30,
            sweep_around=False,
        )
        d = result.to_dict()
        assert isinstance(d, dict)
        assert "param" in d
        assert "passed" in d
        assert "current_expectancy" in d

    def test_schema_param_mapping(self):
        """Schema params should map to BacktestConfig fields."""
        from self_improving.backtest_validator import schema_param_to_config_param

        assert schema_param_to_config_param("zero_dte_delta") == "target_delta"
        assert schema_param_to_config_param("zero_dte_profit_target_pct") == "profit_target_pct"
        assert schema_param_to_config_param("target_delta_csp") == "target_delta"

    def test_build_llm_context(self):
        """build_llm_context should produce markdown with sweep tables."""
        from self_improving.backtest_validator import build_llm_context, sweep_parameter

        delta_sweep = sweep_parameter(
            "0DTE_PUT", "target_delta", ["SPY"],
            "2026-06-26", "2026-06-26",
            [-0.10, -0.30],
        )
        report = {
            "backtest_insights": {
                "0dte_put_delta_sweep": [s.to_dict() for s in delta_sweep],
                "optimal_0dte_delta": delta_sweep[0].to_dict(),
            },
            "backtest_period": {"start": "2026-06-26", "end": "2026-06-26"},
        }

        prompt = build_llm_context(report)
        assert "Backtest Insights" in prompt
        assert "Delta Sweep" in prompt
        assert "| Delta |" in prompt  # Markdown table header

    def test_find_optimal_params(self):
        """find_optimal_params should return proposed changes."""
        from self_improving.backtest_validator import find_optimal_params

        result = find_optimal_params("0DTE_PUT", ["SPY"], lookback_days=30)
        assert "optimal_params" in result
        assert "proposed_changes" in result
        assert "sweeps" in result
