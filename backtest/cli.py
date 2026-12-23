"""Command-line interface for running backtests.

Usage:
    python -m backtest --strategy 0DTE_PUT --tickers SPY --start 2026-06-01 --end 2026-06-30
    python -m backtest --strategy WHEEL --tickers AAPL,MSFT --start 2026-01-01 --end 2026-06-30
    python -m backtest --strategy 0DTE_PUT --tickers SPY,QQQ,IWM --sweep delta=-0.10,-0.20,-0.30
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path for imports
_project_root = Path(__file__).parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from backtest.engine import BacktestConfig, run_backtest, save_results

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    """Entry point for CLI backtest runs."""
    parser = _build_parser()

    # argparse help formatting can crash on complex defaults.
    # If --help is requested, just print usage manually.
    if argv is None:
        argv = sys.argv[1:]
    if not argv or "--help" in argv or "-h" in argv:
        parser.print_usage()
        print()
        print("Backtest IBKR options trading strategies using historical data.")
        print()
        print("Required:")
        print("  --strategy, -s   Strategy: 0DTE_PUT, 0DTE_CC, or WHEEL")
        print("  --tickers, -t    Comma-separated tickers (e.g., SPY,QQQ,IWM)")
        print("  --start          Start date (YYYY-MM-DD)")
        print("  --end            End date (YYYY-MM-DD)")
        print()
        print("Optional:")
        print("  --target-delta       Option delta target")
        print("  --min-premium        Minimum premium to enter")
        print("  --profit-target-pct  Profit target % of max profit")
        print("  --stop-loss          Enable stop loss")
        print("  --no-stop-loss       Disable stop loss")
        print("  --stop-loss-pct      Stop loss % of entry premium")
        print("  --dte-min N          Min DTE for CSP (wheel, default 25)")
        print("  --dte-max N          Max DTE for CSP (wheel, default 45)")
        print("  --dte-target N       Target DTE for CSP/CC (wheel, default 35)")
        print("  --sweep key=v1,v2    Parameter sweep (e.g., delta=-0.10,-0.20)")
        print("  --output-dir DIR     Output directory (default: backtest/output)")
        print("  --output-format FMT  csv, json, both, or none (default: csv)")
        print("  --verbose, -v        Verbose logging")
        print()
        print("Examples:")
        print("  python -m backtest -s 0DTE_PUT -t SPY --start 2026-06-01 --end 2026-06-30")
        print("  python -m backtest -s WHEEL -t AAPL,MSFT --start 2026-01-01 --end 2026-07-03")
        print("  python -m backtest -s 0DTE_PUT -t SPY --start 2026-06-01 --end 2026-06-30 --sweep delta=-0.10,-0.20,-0.30")
        return 0

    args = parser.parse_args(argv)

    _setup_logging(args.verbose)

    # Normalize strategy name
    strategy_map = {
        "0DTE_PUT": "0DTE_PUT", "put": "0DTE_PUT", "0dte_put": "0DTE_PUT",
        "0DTE_CC": "0DTE_CC", "cc": "0DTE_CC", "0dte_cc": "0DTE_CC",
        "WHEEL": "WHEEL", "wheel": "WHEEL",
    }
    strategy = strategy_map.get(args.strategy, args.strategy.upper())
    if strategy is None:
        strategy = args.strategy.upper()

    # Parse tickers
    tickers = [t.strip().upper() for t in args.tickers.split(",")]

    # Handle parameter sweep
    if args.sweep:
        return _run_sweep(args, strategy, tickers)

    # Single run
    config = BacktestConfig(
        strategy=strategy,
        tickers=tickers,
        start_date=args.start,
        end_date=args.end,
        target_delta=args.target_delta,
        min_premium=args.min_premium,
        profit_target_pct=args.profit_target_pct,
        stop_loss_enabled=args.stop_loss_enabled,
        stop_loss_pct=args.stop_loss_pct,
        dte_min=args.dte_min,
        dte_max=args.dte_max,
        dte_target=args.dte_target,
        output_dir=args.output_dir,
        output_format=args.output_format,
    )

    print(f"Running {strategy} backtest on {tickers} [{args.start} → {args.end}] ...")
    results = run_backtest(config)

    # Print summary
    print()
    print(results["summary"])

    # Save
    if args.output_format != "none":
        saved = save_results(results, config)
        for path in saved:
            print(f"Saved: {path}")

    return 0


def _run_sweep(args, strategy: str, tickers: list[str]) -> int:
    """Run a parameter sweep across multiple values."""
    sweep_key = args.sweep.split("=")[0]
    sweep_values = [v.strip() for v in args.sweep.split("=")[1].split(",")]

    print(f"Parameter sweep: {sweep_key} = {sweep_values}")
    print(f"Strategy: {strategy}, Tickers: {tickers}, {args.start} → {args.end}")
    print()

    best_config = None
    best_expectancy = float("-inf")

    for val_str in sweep_values:
        try:
            val = float(val_str)
        except ValueError:
            print(f"  Skipping invalid value: {val_str}")
            continue

        config = BacktestConfig(
            strategy=strategy,
            tickers=tickers,
            start_date=args.start,
            end_date=args.end,
            target_delta=val if sweep_key == "delta" else None,
            min_premium=val if sweep_key == "min_premium" else None,
            profit_target_pct=val if sweep_key == "profit_target" else None,
            stop_loss_enabled=args.stop_loss_enabled,
            stop_loss_pct=val if sweep_key == "stop_loss" else None,
            dte_min=args.dte_min,
            dte_max=args.dte_max,
            dte_target=args.dte_target,
            output_dir=args.output_dir,
            output_format=args.output_format,
        )

        results = run_backtest(config)
        m = results["metrics"]

        print(
            f"  {sweep_key}={val_str:>6s}: "
            f"trades={m.n:3d}  win={m.win_rate:.1%}  "
            f"expectancy=${m.expectancy:+,.2f}  total=${m.total_net_pnl:+,.2f}"
        )

        if m.expectancy > best_expectancy:
            best_expectancy = m.expectancy
            best_config = config

    if best_config and args.output_format != "none":
        # Save best run
        best_results = run_backtest(best_config)
        saved = save_results(best_results, best_config)
        for path in saved:
            print(f"\nBest result saved: {path}")

    return 0


def _build_parser() -> argparse.ArgumentParser:
    """Build argument parser."""
    p = argparse.ArgumentParser(
        prog="backtest",
        description="Backtest IBKR options trading strategies using historical data.",
    )

    p.add_argument(
        "--strategy", "-s",
        required=True,
        help="Strategy: 0DTE_PUT, 0DTE_CC, or WHEEL",
    )
    p.add_argument(
        "--tickers", "-t",
        required=True,
        help="Comma-separated tickers (e.g., SPY,QQQ,IWM)",
    )
    p.add_argument(
        "--start",
        required=True,
        help="Start date (YYYY-MM-DD)",
    )
    p.add_argument(
        "--end",
        required=True,
        help="End date (YYYY-MM-DD)",
    )

    # Strategy overrides
    p.add_argument("--target-delta", type=float, help="Option delta target")
    p.add_argument("--min-premium", type=float, help="Minimum premium to enter")
    p.add_argument("--profit-target-pct", type=float, help="Profit target % of max profit")
    p.add_argument("--stop-loss", dest="stop_loss_enabled", action="store_true",
                   help="Enable stop loss")
    p.add_argument("--no-stop-loss", dest="stop_loss_enabled", action="store_false",
                   help="Disable stop loss")
    p.add_argument("--stop-loss-pct", type=float, help="Stop loss % of entry premium")

    # Wheel-specific
    p.add_argument("--dte-min", type=int, default=25, help="Min DTE for CSP (wheel)")
    p.add_argument("--dte-max", type=int, default=45, help="Max DTE for CSP (wheel)")
    p.add_argument("--dte-target", type=int, default=35, help="Target DTE for CSP/CC (wheel)")

    # Sweep
    p.add_argument(
        "--sweep",
        help="Parameter sweep: key=val1,val2,val3 (e.g., delta=-0.10,-0.20,-0.30)",
    )

    # Output
    p.add_argument("--output-dir", default="backtest/output", help="Output directory")
    p.add_argument(
        "--output-format", "--output",
        dest="output_format",
        default="csv",
        choices=["csv", "json", "both", "none"],
        help="Output format",
    )
    p.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")

    return p


def _setup_logging(verbose: bool) -> None:
    """Configure logging for CLI runs."""
    level = logging.DEBUG if verbose else logging.INFO
    fmt = "%(asctime)s [%(name)s] %(levelname)s: %(message)s"
    logging.basicConfig(level=level, format=fmt, datefmt="%H:%M:%S")
    # Quiet yfinance debug spam
    logging.getLogger("yfinance").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


if __name__ == "__main__":
    sys.exit(main())
