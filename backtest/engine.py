"""Core backtest engine — orchestrates strategy simulations across dates and tickers.

Handles:
  - Loading VIX and price data
  - Determining trading days
  - Running per-strategy, per-ticker, per-day simulations
  - Aggregating results
  - Computing performance metrics
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, timedelta

import pandas as pd

from backtest.data import fetch_vix, get_trading_days
from backtest.strategies.zero_dte_put import simulate_0dte_put
from backtest.strategies.zero_dte_cc import simulate_0dte_cc
from backtest.strategies.wheel import simulate_wheel
from backtest.metrics import compute_metrics
from backtest.report import generate_summary, export_csv, export_json

logger = logging.getLogger(__name__)


# ── Configuration ──────────────────────────────────────────────────────────────


@dataclass
class BacktestConfig:
    """Configuration for a backtest run."""

    strategy: str  # "0DTE_PUT", "0DTE_CC", "WHEEL"
    tickers: list[str]
    start_date: str  # "YYYY-MM-DD"
    end_date: str

    # Strategy overrides (None = use defaults)
    target_delta: float | None = None
    min_premium: float | None = None
    profit_target_pct: float | None = None
    stop_loss_enabled: bool | None = None
    stop_loss_pct: float | None = None

    # Wheel-specific
    dte_min: int = 25
    dte_max: int = 45
    dte_target: int = 35
    initial_cash: float = 200_000.0
    max_positions: int = 10

    # Output
    output_dir: str = "backtest/output"
    output_format: str = "csv"  # "csv", "json", "both"


# ── Engine ─────────────────────────────────────────────────────────────────────


def run_backtest(config: BacktestConfig) -> dict:
    """Run a backtest and return results with metrics.

    Returns dict with keys: config, trades, metrics, summary
    """
    strategy = config.strategy.upper()

    if strategy == "0DTE_PUT":
        return _run_0dte_put(config)
    elif strategy == "0DTE_CC":
        return _run_0dte_cc(config)
    elif strategy == "WHEEL":
        return _run_wheel(config)
    else:
        raise ValueError(f"Unknown strategy: {config.strategy}")


def _resolve_params(config: BacktestConfig, defaults: dict) -> dict:
    """Merge config overrides with defaults, None = use default."""
    params = dict(defaults)
    for key in defaults:
        val = getattr(config, key, None)
        if val is not None:
            params[key] = val
    return params


# ── 0DTE PUT ───────────────────────────────────────────────────────────────────


_0DTE_PUT_DEFAULTS = {
    "target_delta": -0.30,
    "min_premium": 0.10,
    "profit_target_pct": 0.75,
    "stop_loss_enabled": False,
    "stop_loss_pct": 0.75,
}


def _run_0dte_put(config: BacktestConfig) -> dict:
    """Run 0DTE PUT backtest across all tickers and trading days."""
    params = _resolve_params(config, _0DTE_PUT_DEFAULTS)

    # Load VIX
    vix = fetch_vix(config.start_date, config.end_date)
    vix_mean = float(vix.mean()) if len(vix) > 0 else 20.0

    # Trading days
    tdays = get_trading_days(config.start_date, config.end_date)

    all_trades: list[dict] = []
    total_skipped = 0

    for d in tdays:
        ds = d.strftime("%Y-%m-%d")
        vix_val = _get_vix(vix, ds, vix_mean)

        for ticker in config.tickers:
            result = simulate_0dte_put(
                ticker=ticker,
                date_str=ds,
                vix=vix_val,
                **params,
            )
            all_trades.extend(result.trades)
            total_skipped += result.skipped

    metrics = compute_metrics(all_trades, "0DTE_PUT")
    summary = generate_summary(metrics, all_trades, config)

    return {
        "config": config,
        "trades": all_trades,
        "metrics": metrics,
        "summary": summary,
        "trading_days": len(tdays),
        "skipped": total_skipped,
    }


# ── 0DTE CC ────────────────────────────────────────────────────────────────────


_0DTE_CC_DEFAULTS = {
    "target_delta": 0.20,
    "min_premium": 0.10,
    "profit_target_pct": 0.75,
    "stop_loss_enabled": False,
    "stop_loss_pct": 0.75,
}


def _run_0dte_cc(config: BacktestConfig) -> dict:
    """Run 0DTE CC backtest."""
    params = _resolve_params(config, _0DTE_CC_DEFAULTS)

    vix = fetch_vix(config.start_date, config.end_date)
    vix_mean = float(vix.mean()) if len(vix) > 0 else 20.0

    tdays = get_trading_days(config.start_date, config.end_date)

    all_trades: list[dict] = []
    total_skipped = 0

    from backtest.data import fetch_daily
    ref_df = fetch_daily(config.tickers[0], config.start_date, config.start_date)

    for d in tdays:
        ds = d.strftime("%Y-%m-%d")
        vix_val = _get_vix(vix, ds, vix_mean)

        for ticker in config.tickers:
            if not ref_df.empty:
                cost_basis = float(ref_df.iloc[-1]["Close"]) * 0.95
            else:
                cost_basis = 500.0

            result = simulate_0dte_cc(
                ticker=ticker,
                date_str=ds,
                vix=vix_val,
                shares_available=100,
                cost_basis=cost_basis,
                **params,
            )
            all_trades.extend(result.trades)
            total_skipped += result.skipped

    metrics = compute_metrics(all_trades, "0DTE_CC")
    summary = generate_summary(metrics, all_trades, config)

    return {
        "config": config,
        "trades": all_trades,
        "metrics": metrics,
        "summary": summary,
        "trading_days": len(tdays),
        "skipped": total_skipped,
    }


# ── Wheel ──────────────────────────────────────────────────────────────────────


_WHEEL_DEFAULTS = {
    "target_delta_csp": -0.30,
    "target_delta_cc": 0.20,
    "min_premium": 0.50,
}


def _run_wheel(config: BacktestConfig) -> dict:
    """Run Wheel backtest."""
    params = _resolve_params(config, _WHEEL_DEFAULTS)

    vix = fetch_vix(config.start_date, config.end_date)

    all_trades: list[dict] = []
    total_campaigns = 0

    # Map config.target_delta → target_delta_csp for wheel
    csp_delta = config.target_delta if config.target_delta is not None else params["target_delta_csp"]
    min_prem = config.min_premium if config.min_premium is not None else params["min_premium"]

    for ticker in config.tickers:
        result = simulate_wheel(
            ticker=ticker,
            start_date=config.start_date,
            end_date=config.end_date,
            vix_series=vix,
            dte_min=config.dte_min,
            dte_max=config.dte_max,
            dte_target=config.dte_target,
            cash=config.initial_cash,
            max_positions=config.max_positions,
            target_delta_csp=csp_delta,
            target_delta_cc=params["target_delta_cc"],
            min_premium=min_prem,
            profit_close_pct=config.profit_target_pct if config.profit_target_pct is not None else 0.50,
        )
        all_trades.extend(result.trades)
        total_campaigns += len(result.campaigns)

    metrics = compute_metrics(all_trades, "WHEEL")
    summary = generate_summary(metrics, all_trades, config)

    return {
        "config": config,
        "trades": all_trades,
        "metrics": metrics,
        "summary": summary,
        "campaigns_completed": total_campaigns,
    }


# ── Save Results ───────────────────────────────────────────────────────────────


def save_results(results: dict, config: BacktestConfig) -> list[str]:
    """Save backtest results to disk. Returns list of file paths."""
    import os
    saved = []

    os.makedirs(config.output_dir, exist_ok=True)

    prefix = f"{config.strategy}_{config.start_date}_{config.end_date}"

    if config.output_format in ("csv", "both"):
        csv_path = os.path.join(config.output_dir, f"{prefix}.csv")
        export_csv(results["trades"], csv_path)
        saved.append(csv_path)

    if config.output_format in ("json", "both"):
        json_path = os.path.join(config.output_dir, f"{prefix}.json")
        export_json(results, json_path)
        saved.append(json_path)

    return saved


# ── Helpers ────────────────────────────────────────────────────────────────────


def _get_vix(vix_series: pd.Series, date_str: str, fallback: float) -> float:
    """Get VIX for a date, with fallback."""
    val = vix_series.get(date_str)
    if val is None or pd.isna(val):
        return fallback
    return float(val)
