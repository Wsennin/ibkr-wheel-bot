"""
Local report generator — CSV and HTML.

Generates persistent daily reports saved to the /reports directory.
Two report types:
1. Wheel EOD report (positions, campaigns, P&L)
2. 0DTE daily report (entries, exits, gap filters, stats)

Reports are written to:
  reports/wheel/YYYY-MM-DD.csv / .html
  reports/zero_dte/YYYY-MM-DD.csv / .html
"""

import csv
import logging
import os
from datetime import datetime, date
from pathlib import Path
from zoneinfo import ZoneInfo

from db.connection import db

logger = logging.getLogger("reporting")

EASTERN = ZoneInfo("America/New_York")
REPORTS_DIR = Path("/app/reports") if os.path.exists("/app") else Path("reports")


def _ensure_dirs() -> None:
    """Create report directories if they don't exist."""
    (REPORTS_DIR / "wheel").mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "zero_dte").mkdir(parents=True, exist_ok=True)


# ─── Wheel Reports ────────────────────────────────────────────────────────────


async def generate_wheel_csv(report_data: dict) -> Path:
    """
    Generate a CSV report for the wheel strategy.

    report_data should contain:
    - nlv_data, cash_data, positions, completed, all_time_pnl
    """
    _ensure_dirs()
    today_str = datetime.now(EASTERN).strftime("%Y-%m-%d")
    filepath = REPORTS_DIR / "wheel" / f"{today_str}.csv"

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        # Summary section
        writer.writerow(["WHEEL DAILY REPORT", today_str])
        writer.writerow([])
        writer.writerow(["ACCOUNT SUMMARY"])
        writer.writerow(["Metric", "Value"])
        writer.writerow(["NLV", f"${report_data['nlv_data']['today_nlv']:,.2f}"])
        writer.writerow(["Daily Change", f"${report_data['nlv_data']['change']:+,.2f}"])
        writer.writerow(["Change %", f"{report_data['nlv_data']['change_pct']:+.2f}%"])
        writer.writerow(["Settled Cash", f"${report_data['cash_data']['settled_cash']:,.2f}"])
        writer.writerow(["Collateral Tied", f"${report_data['cash_data']['collateral_tied']:,.2f}"])
        writer.writerow(["Utilization", f"{report_data['cash_data']['utilization_pct']:.1f}%"])
        writer.writerow(["All-Time Realized P&L", f"${report_data['all_time_pnl']:+,.2f}"])
        if report_data.get("active_campaign_count", 0) > 0:
            # NOT unrealized P&L — this only ever goes up. See get_active_premium().
            writer.writerow(["Premium Collected (not mark-to-market)",
                             f"${report_data['active_premium']:+,.2f}"])
        if report_data.get("csp_mark") is not None:
            mark = report_data["csp_mark"]
            writer.writerow(["Open CSP Mark (intrinsic)", f"${mark['mark']:+,.2f}"])
            if mark["unpriced"]:
                writer.writerow(["  — unpriced (premium only)", ", ".join(mark["unpriced"])])
        writer.writerow([])

        # Active positions
        writer.writerow(["ACTIVE POSITIONS"])
        writer.writerow(["Ticker", "Type", "Strike", "Expiration", "DTE", "Premium"])
        for p in report_data.get("positions", []):
            writer.writerow([
                p["ticker"], p["option_type"], f"${p['strike']:.2f}",
                str(p["expiration"]), p["dte"], f"${p['premium_received']:.2f}",
            ])
        writer.writerow([])

        # Completed campaigns
        writer.writerow(["COMPLETED TODAY"])
        writer.writerow(["Campaign ID", "Ticker", "Realized P&L"])
        for c in report_data.get("completed", []):
            writer.writerow([c["id"], c["ticker"], f"${c['realized_pnl']:+,.2f}"])

    logger.info("Wheel CSV report written: %s", filepath)
    return filepath


async def generate_wheel_html(report_data: dict) -> Path:
    """Generate an HTML report for the wheel strategy."""
    _ensure_dirs()
    today_str = datetime.now(EASTERN).strftime("%Y-%m-%d")
    filepath = REPORTS_DIR / "wheel" / f"{today_str}.html"

    nlv = report_data["nlv_data"]
    cash = report_data["cash_data"]
    active_premium = report_data.get("active_premium", 0)
    active_count = report_data.get("active_campaign_count", 0)
    csp_mark = report_data.get("csp_mark")
    positions = report_data.get("positions", [])
    completed = report_data.get("completed", [])

    change_color = "green" if nlv["change"] >= 0 else "red"

    # Built here rather than inline in the template below. The card used to be a
    # conditional expression inside the big f-string, and the string it selected
    # was a plain literal — so it rendered the characters "${active_premium:+,.2f}"
    # into every report instead of a number.
    summary_cards = ""
    if active_count > 0:
        summary_cards += (
            "<div class='card'><div class='label'>Premium Collected</div>"
            f"<div class='value'>${active_premium:+,.2f}</div></div>"
        )
    if csp_mark is not None:
        colour = "positive" if csp_mark["mark"] >= 0 else "negative"
        summary_cards += (
            "<div class='card'><div class='label'>Open CSP Mark</div>"
            f"<div class='value {colour}'>${csp_mark['mark']:+,.2f}</div></div>"
        )

    positions_rows = ""
    for p in positions:
        positions_rows += f"""<tr>
            <td>{p['ticker']}</td>
            <td>{p['option_type']}</td>
            <td>${p['strike']:.2f}</td>
            <td>{p['expiration']}</td>
            <td>{p['dte']}</td>
            <td>${p['premium_received']:.2f}</td>
        </tr>"""

    completed_rows = ""
    for c in completed:
        pnl_color = "green" if c["realized_pnl"] >= 0 else "red"
        completed_rows += f"""<tr>
            <td>#{c['id']}</td>
            <td>{c['ticker']}</td>
            <td style="color:{pnl_color}">${c['realized_pnl']:+,.2f}</td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Wheel Report — {today_str}</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; margin: 2rem; background: #f8f9fa; }}
        h1 {{ color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 0.5rem; }}
        h2 {{ color: #34495e; margin-top: 2rem; }}
        table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
        th, td {{ padding: 8px 12px; text-align: left; border: 1px solid #ddd; }}
        th {{ background: #3498db; color: white; }}
        tr:nth-child(even) {{ background: #f2f2f2; }}
        .summary {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; margin: 1rem 0; }}
        .card {{ background: white; padding: 1rem; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        .card .label {{ font-size: 0.85rem; color: #7f8c8d; }}
        .card .value {{ font-size: 1.4rem; font-weight: bold; color: #2c3e50; }}
        .positive {{ color: green; }}
        .negative {{ color: red; }}
    </style>
</head>
<body>
    <h1>Wheel Strategy Report — {today_str}</h1>

    <div class="summary">
        <div class="card">
            <div class="label">Net Liquidation</div>
            <div class="value">${nlv['today_nlv']:,.2f}</div>
        </div>
        <div class="card">
            <div class="label">Daily Change</div>
            <div class="value" style="color:{change_color}">${nlv['change']:+,.2f} ({nlv['change_pct']:+.2f}%)</div>
        </div>
        <div class="card">
            <div class="label">Settled Cash</div>
            <div class="value">${cash['settled_cash']:,.2f}</div>
        </div>
        <div class="card">
            <div class="label">Utilization</div>
            <div class="value">{cash['utilization_pct']:.1f}%</div>
        </div>
        <div class="card">
            <div class="label">All-Time Realized P&L</div>
            <div class="value">${report_data['all_time_pnl']:+,.2f}</div>
        </div>
        {summary_cards}
    </div>

    <h2>Active Positions</h2>
    <table>
        <tr><th>Ticker</th><th>Type</th><th>Strike</th><th>Expiration</th><th>DTE</th><th>Premium</th></tr>
        {positions_rows if positions_rows else '<tr><td colspan="6">No active positions</td></tr>'}
    </table>

    <h2>Completed Today</h2>
    <table>
        <tr><th>Campaign</th><th>Ticker</th><th>Realized P&L</th></tr>
        {completed_rows if completed_rows else '<tr><td colspan="3">None completed today</td></tr>'}
    </table>

    <footer style="margin-top:2rem; color:#95a5a6; font-size:0.8rem;">
        Generated {datetime.now(EASTERN).strftime('%Y-%m-%d %H:%M:%S ET')}
    </footer>
</body>
</html>"""

    filepath.write_text(html, encoding="utf-8")
    logger.info("Wheel HTML report written: %s", filepath)
    return filepath


# ─── 0DTE Reports ─────────────────────────────────────────────────────────────


async def generate_zero_dte_csv(summary: dict, stats: dict) -> Path:
    """
    Generate a CSV report for the 0DTE strategy.

    summary: today's trades from get_zero_dte_summary_today()
    stats: aggregate stats from get_zero_dte_stats()
    """
    _ensure_dirs()
    today_str = datetime.now(EASTERN).strftime("%Y-%m-%d")
    filepath = REPORTS_DIR / "zero_dte" / f"{today_str}.csv"

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        # Summary
        writer.writerow(["0DTE DAILY REPORT", today_str])
        writer.writerow([])
        writer.writerow(["TODAY'S SUMMARY"])
        writer.writerow(["Metric", "Value"])
        writer.writerow(["Trades Opened", summary["trades_opened"]])
        writer.writerow(["Trades Closed", summary["trades_closed"]])
        writer.writerow(["Total P&L", f"${summary['total_pnl']:,.2f}"])
        writer.writerow([])

        # Trade details
        writer.writerow(["TRADE DETAILS"])
        writer.writerow(["Ticker", "Status", "Entry Premium", "Exit Premium", "P&L"])
        for d in summary.get("details", []):
            writer.writerow([
                d["ticker"], d["status"],
                f"${d['entry']:.2f}", f"${d['exit']:.2f}", f"${d['pnl']:.2f}",
            ])
        writer.writerow([])

        # Restricted tickers
        writer.writerow(["RESTRICTED (GAP FILTER)"])
        writer.writerow(["Ticker", "Gap %"])
        for r in summary.get("restricted", []):
            writer.writerow([r["ticker"], f"{r['gap_pct']:.3f}%"])
        writer.writerow([])

        # Skipped tickers
        writer.writerow(["SKIPPED"])
        writer.writerow(["Ticker", "Reason"])
        for s in summary.get("skipped", []):
            writer.writerow([s["ticker"], s["status"]])
        writer.writerow([])

        # 30-day stats
        writer.writerow(["30-DAY STATISTICS"])
        writer.writerow(["Metric", "Value"])
        writer.writerow(["Total Trades", stats["total_trades"]])
        writer.writerow(["Winners", stats["winners"]])
        writer.writerow(["Losers", stats["losers"]])
        writer.writerow(["Win Rate", f"{stats['win_rate']:.1f}%"])
        writer.writerow(["Total P&L", f"${stats['total_pnl']:,.2f}"])
        writer.writerow(["Avg P&L/Trade", f"${stats['avg_pnl']:,.2f}"])
        writer.writerow(["Best Trade", f"${stats['best_trade']:,.2f}"])
        writer.writerow(["Worst Trade", f"${stats['worst_trade']:,.2f}"])

    logger.info("0DTE CSV report written: %s", filepath)
    return filepath


async def generate_zero_dte_html(summary: dict, stats: dict) -> Path:
    """Generate an HTML report for the 0DTE strategy."""
    _ensure_dirs()
    today_str = datetime.now(EASTERN).strftime("%Y-%m-%d")
    filepath = REPORTS_DIR / "zero_dte" / f"{today_str}.html"

    pnl_color = "green" if summary["total_pnl"] >= 0 else "red"

    # Trade detail rows
    detail_rows = ""
    for d in summary.get("details", []):
        row_color = "green" if d["pnl"] > 0 else ("red" if d["pnl"] < 0 else "inherit")
        detail_rows += f"""<tr>
            <td>{d['ticker']}</td>
            <td>{d['status']}</td>
            <td>${d['entry']:.2f}</td>
            <td>${d['exit']:.2f}</td>
            <td style="color:{row_color}">${d['pnl']:.2f}</td>
        </tr>"""

    # Restricted rows
    restricted_rows = ""
    for r in summary.get("restricted", []):
        restricted_rows += f"<tr><td>{r['ticker']}</td><td>{r['gap_pct']:.3f}%</td></tr>"

    # Skipped rows
    skipped_rows = ""
    for s in summary.get("skipped", []):
        skipped_rows += f"<tr><td>{s['ticker']}</td><td>{s['status']}</td></tr>"

    # Win rate color
    wr_color = "green" if stats["win_rate"] >= 60 else ("orange" if stats["win_rate"] >= 40 else "red")
    stats_pnl_color = "green" if stats["total_pnl"] >= 0 else "red"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>0DTE Report — {today_str}</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; margin: 2rem; background: #f8f9fa; }}
        h1 {{ color: #2c3e50; border-bottom: 2px solid #e74c3c; padding-bottom: 0.5rem; }}
        h2 {{ color: #34495e; margin-top: 2rem; }}
        table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
        th, td {{ padding: 8px 12px; text-align: left; border: 1px solid #ddd; }}
        th {{ background: #e74c3c; color: white; }}
        tr:nth-child(even) {{ background: #f2f2f2; }}
        .summary {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 1rem; margin: 1rem 0; }}
        .card {{ background: white; padding: 1rem; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        .card .label {{ font-size: 0.85rem; color: #7f8c8d; }}
        .card .value {{ font-size: 1.4rem; font-weight: bold; color: #2c3e50; }}
        .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 1rem; margin: 1rem 0; }}
    </style>
</head>
<body>
    <h1>0DTE Strategy Report — {today_str}</h1>

    <div class="summary">
        <div class="card">
            <div class="label">Trades Today</div>
            <div class="value">{summary['trades_opened']}</div>
        </div>
        <div class="card">
            <div class="label">Closed</div>
            <div class="value">{summary['trades_closed']}</div>
        </div>
        <div class="card">
            <div class="label">Today's P&L</div>
            <div class="value" style="color:{pnl_color}">${summary['total_pnl']:+,.2f}</div>
        </div>
        <div class="card">
            <div class="label">Restricted</div>
            <div class="value">{len(summary['restricted'])}</div>
        </div>
    </div>

    <h2>Trade Details</h2>
    <table>
        <tr><th>Ticker</th><th>Status</th><th>Entry</th><th>Exit</th><th>P&L</th></tr>
        {detail_rows if detail_rows else '<tr><td colspan="5">No trades today</td></tr>'}
    </table>

    {"<h2>Restricted (Gap Filter)</h2><table><tr><th>Ticker</th><th>Gap %</th></tr>" + restricted_rows + "</table>" if restricted_rows else ""}

    {"<h2>Skipped</h2><table><tr><th>Ticker</th><th>Reason</th></tr>" + skipped_rows + "</table>" if skipped_rows else ""}

    <h2>30-Day Statistics</h2>
    <div class="stats-grid">
        <div class="card">
            <div class="label">Total Trades</div>
            <div class="value">{stats['total_trades']}</div>
        </div>
        <div class="card">
            <div class="label">Win Rate</div>
            <div class="value" style="color:{wr_color}">{stats['win_rate']:.1f}%</div>
        </div>
        <div class="card">
            <div class="label">Total P&L (30d)</div>
            <div class="value" style="color:{stats_pnl_color}">${stats['total_pnl']:+,.2f}</div>
        </div>
        <div class="card">
            <div class="label">Avg P&L/Trade</div>
            <div class="value">${stats['avg_pnl']:+,.2f}</div>
        </div>
        <div class="card">
            <div class="label">Best Trade</div>
            <div class="value" style="color:green">${stats['best_trade']:+,.2f}</div>
        </div>
        <div class="card">
            <div class="label">Worst Trade</div>
            <div class="value" style="color:red">${stats['worst_trade']:+,.2f}</div>
        </div>
    </div>

    <footer style="margin-top:2rem; color:#95a5a6; font-size:0.8rem;">
        Generated {datetime.now(EASTERN).strftime('%Y-%m-%d %H:%M:%S ET')}
    </footer>
</body>
</html>"""

    filepath.write_text(html, encoding="utf-8")
    logger.info("0DTE HTML report written: %s", filepath)
    return filepath
