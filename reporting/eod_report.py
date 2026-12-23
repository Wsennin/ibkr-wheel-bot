"""
End-of-Day (EOD) report scheduler.

Sends daily summaries via Telegram at 4:15 PM Eastern (after US market close):
1. Wheel strategy report (positions, campaigns, P&L)
2. 0DTE strategy report (entries, exits, gap filters, 30-day stats)

Also generates local CSV and HTML reports for persistent record-keeping.
"""

import asyncio
import logging
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

from config import settings
from notifier import notify, AlertLevel
from reporting.pnl import (
    get_daily_nlv_change,
    get_cash_utilization,
    get_active_positions_summary,
    get_campaigns_completed_today,
    get_realized_pnl,
    get_active_premium,
    get_open_csp_mark,
)
from reporting.zero_dte_report import get_zero_dte_summary_today, get_zero_dte_stats
from reporting.zero_dte_cc_report import get_zero_dte_cc_summary_today, get_zero_dte_cc_stats
from reporting.local_report import (
    generate_wheel_csv,
    generate_wheel_html,
    generate_zero_dte_csv,
    generate_zero_dte_html,
)
from strategy.market_hours import US_HOLIDAYS

logger = logging.getLogger("reporting")

EASTERN = ZoneInfo("America/New_York")
EOD_TIME = time(16, 15)  # 4:15 PM ET


async def run_eod_scheduler() -> None:
    """
    Background task that sleeps until 4:15 PM ET, generates the report,
    sends it, then schedules the next one for tomorrow.
    """
    logger.info("EOD report scheduler started. Will fire daily at %s ET.", EOD_TIME)

    while True:
        try:
            seconds_until = _seconds_until_eod()
            logger.info("EOD report: next run in %.0f minutes.", seconds_until / 60)
            await asyncio.sleep(seconds_until)

            # Generate and send the Wheel report
            report = await _generate_wheel_report()
            await notify(report, AlertLevel.INFO)
            logger.info("Wheel EOD report sent.")

            # Permanent orphan alert — if > 0, DB/IBKR are out of sync
            from reporting.exposure import get_wheel_exposure
            exposure = await get_wheel_exposure()
            if exposure.orphaned_campaigns > 0:
                orphan_tickers = ", ".join(exposure.orphaned_tickers[:10])
                if len(exposure.orphaned_tickers) > 10:
                    orphan_tickers += f" +{len(exposure.orphaned_tickers) - 10} more"
                await notify(
                    f"🚨 <b>EOD ORPHAN ALERT</b>: {exposure.orphaned_campaigns} wheel "
                    f"campaign(s) ACTIVE in DB but missing from IBKR.\n"
                    f"Tickers: {orphan_tickers}\n"
                    f"⚠️ Realized P&L is unreliable until reconciled. "
                    f"Reconstruct from logs/trades.log.",
                    AlertLevel.CRITICAL,
                )
                logger.critical(
                    "EOD orphan alert: %d campaigns (%s). DB/IBKR reconciliation gap.",
                    exposure.orphaned_campaigns, orphan_tickers,
                )

            # Generate and send the 0DTE report (if enabled)
            if settings.zero_dte_enabled:
                zero_dte_report = await _generate_zero_dte_report()
                await notify(zero_dte_report, AlertLevel.INFO)
                logger.info("0DTE PUT EOD report sent.")
                cc_report = await _generate_zero_dte_cc_report()
                await notify(cc_report, AlertLevel.INFO)
                logger.info("0DTE CC EOD report sent.")

            # Generate local CSV/HTML reports
            await _generate_local_reports()
            logger.info("Local reports (CSV/HTML) generated.")

        except asyncio.CancelledError:
            logger.info("EOD scheduler cancelled.")
            break
        except Exception as exc:
            logger.error("EOD report error: %s", exc, exc_info=True)
            # Wait 5 minutes before retrying
            await asyncio.sleep(300)


def _seconds_until_eod() -> float:
    """Calculate seconds until next 4:15 PM Eastern."""
    now = datetime.now(EASTERN)
    target = datetime.combine(now.date(), EOD_TIME, tzinfo=EASTERN)

    # If we've already passed today's EOD time, schedule for tomorrow
    if now >= target:
        target += timedelta(days=1)

    # Skip weekends and US holidays
    while target.weekday() >= 5 or target.date() in US_HOLIDAYS:
        target += timedelta(days=1)

    delta = target - now
    return max(delta.total_seconds(), 60)  # Minimum 60 seconds


# ─── Wheel Report ─────────────────────────────────────────────────────────────


async def _generate_wheel_report() -> str:
    """Compile the daily Wheel EOD report text."""
    today_str = datetime.now(EASTERN).strftime("%Y-%m-%d")

    # NLV change
    nlv_data = await get_daily_nlv_change()
    nlv_line = (
        f"\U0001f4b0 NLV: ${nlv_data['today_nlv']:,.2f} "
        f"(${nlv_data['change']:+,.2f} / "
        f"{nlv_data['change_pct']:+.2f}%)"
    )

    # Cash utilization
    cash_data = await get_cash_utilization()
    cash_line = (
        f"\U0001f4b5 Settled Cash: ${cash_data['settled_cash']:,.0f} / "
        f"${cash_data['total_capital']:,.0f} "
        f"({100 - cash_data['utilization_pct']:.1f}% available)"
    )

    # Active positions
    positions = await get_active_positions_summary()
    if positions:
        pos_lines = ["\U0001f4cc ACTIVE POSITIONS:"]
        for p in positions:
            opt_label = "PUT" if p["option_type"] == "PUT" else "CALL"
            pos_lines.append(
                f"  {p['ticker']} {opt_label} ${p['strike']:.0f} | "
                f"{p['dte']} DTE | premium=${p['premium_received']:.0f}"
            )
        positions_section = "\n".join(pos_lines)
    else:
        positions_section = "\U0001f4cc ACTIVE POSITIONS: None"

    # Completed campaigns today
    completed = await get_campaigns_completed_today()
    if completed:
        comp_lines = ["\u2705 COMPLETED TODAY:"]
        for c in completed:
            comp_lines.append(
                f"  {c['ticker']} \u2014 Campaign #{c['id']} \u2014 "
                f"Realized P&L: ${c['realized_pnl']:+,.2f}"
            )
        completed_section = "\n".join(comp_lines)
    else:
        completed_section = ""

    # All-time realized P&L
    all_time = await get_realized_pnl()
    alltime_line = (
        f"\U0001f4c8 All-Time Realized P&L: "
        f"${all_time['total_realized_pnl']:+,.2f}"
    )

    # Premium collected, and what the open book is actually worth. Both, always:
    # premium alone only ever rises and reads as profit even when the positions
    # behind it are deeply ITM.
    active = await get_active_premium()
    active_line = ""
    if active["campaign_count"] > 0:
        active_line = (
            f"\U0001f4ca Premium Collected: ${active['active_premium']:+,.2f} "
            f"({active['campaign_count']} active)"
        )
        try:
            mark = await get_open_csp_mark()
            if mark["position_count"]:
                active_line += (
                    f"\n\U0001f4c9 Open CSP Mark: ${mark['mark']:+,.2f} (intrinsic)"
                )
                if mark["unpriced"]:
                    active_line += f" — {len(mark['unpriced'])} unpriced"
        except Exception as exc:
            logger.warning("Could not mark open CSPs: %s", exc)

    # Assemble
    parts = [
        f"\U0001f4ca WHEEL REPORT \u2014 {today_str}",
        "",
        nlv_line,
        cash_line,
        "",
        positions_section,
    ]

    if completed_section:
        parts.append("")
        parts.append(completed_section)

    parts.append("")
    parts.append(alltime_line)

    # Wheel performance metrics (all-time + 30-day)
    from reporting.performance import get_wheel_performance
    wheel_all = await get_wheel_performance(None)
    wheel_30d = await get_wheel_performance(30)
    if wheel_all.n > 0:
        def _wheel_block(m, label: str) -> list[str]:
            window = f"{label} ({m.period_days}d)" if m.period_days else f"{label} (All-Time)"
            out = [f"<b>{window}</b>"]
            if m.n == 0:
                out.append("  No completed campaigns.")
                return out
            exp_s = "+" if m.expectancy >= 0 else ""
            pnl_s = "+" if m.total_net_pnl >= 0 else ""
            wl = f"W/L: {m.win_loss_ratio:.2f}" if m.win_loss_ratio > 0 else "W/L: N/A"
            out.append(
                f"  {m.winners}W/{m.losers}L/{m.scratches}S | "
                f"Win: {m.win_rate:.1%} | {wl}"
            )
            out.append(
                f"  Expectancy: {exp_s}${m.expectancy:,.2f}/trade | "
                f"Total: {pnl_s}${m.total_net_pnl:,.2f} | "
                f"BE: {m.breakeven_win_rate:.1%}"
            )
            out.append(f"  Avg Win: ${m.avg_win:+,.2f} | Avg Loss: ${m.avg_loss_magnitude:,.2f} | Largest Loss: ${m.largest_loss:,.2f}")
            if m.low_confidence:
                out.append(f"  <i>⚠️ {m.low_confidence_reason}</i>")
            return out

        perf_lines: list[str] = ["\U0001f4ca <b>Performance</b>"]
        perf_lines.extend(_wheel_block(wheel_all, "All-Time"))
        perf_lines.append("")
        perf_lines.extend(_wheel_block(wheel_30d, "30-Day"))
        parts.append("")
        parts.extend(perf_lines)

    # Wheel exposure (live risk + orphan detection)
    from reporting.exposure import get_wheel_exposure, format_exposure
    exposure = await get_wheel_exposure()
    parts.append("")
    parts.extend(format_exposure(exposure))

    if active_line:
        parts.append(active_line)

    return "\n".join(parts)


# ─── 0DTE Report ──────────────────────────────────────────────────────────────


async def _generate_zero_dte_report() -> str:
    """Compile the daily 0DTE summary for Telegram."""
    today_str = datetime.now(EASTERN).strftime("%Y-%m-%d")

    summary = await get_zero_dte_summary_today()

    # Performance metrics (all-time + 30-day)
    from reporting.performance import get_put_performance
    put_all = await get_put_performance(None)
    put_30d = await get_put_performance(30)

    # Header
    pnl_sign = "+" if summary["total_pnl"] >= 0 else ""
    header = f"\u26a1 0DTE REPORT \u2014 {today_str}"

    # Today's summary
    today_line = (
        f"\U0001f4b0 Today: {summary['trades_opened']} opened, "
        f"{summary['trades_closed']} closed | "
        f"P&L: {pnl_sign}${summary['total_pnl']:,.2f}"
    )

    # Trade details
    detail_lines = []
    for d in summary.get("details", []):
        pnl_str = f"${d['pnl']:+,.2f}" if d["status"] != "OPEN" else "OPEN"
        detail_lines.append(f"  {d['ticker']} — {d['status']} | {pnl_str}")

    # Restricted
    restricted_lines = []
    for r in summary.get("restricted", []):
        restricted_lines.append(f"  {r['ticker']} — gap {r['gap_pct']:.2f}%")

    # 30-day performance
    def _metric_block(m, label: str) -> list[str]:
        window = f"{label} ({m.period_days}d)" if m.period_days else f"{label} (All-Time)"
        out = [f"<b>{window}</b>"]
        if m.n == 0:
            out.append("  No completed trades.")
            return out
        exp_s = "+" if m.expectancy >= 0 else ""
        pnl_s = "+" if m.total_net_pnl >= 0 else ""
        wl = f"W/L: {m.win_loss_ratio:.2f}" if m.win_loss_ratio > 0 else "W/L: N/A"
        out.append(
            f"  {m.winners}W/{m.losers}L/{m.scratches}S | "
            f"Win: {m.win_rate:.1%} | {wl}"
        )
        out.append(
            f"  Expectancy: {exp_s}${m.expectancy:,.2f}/trade | "
            f"Total: {pnl_s}${m.total_net_pnl:,.2f} | "
            f"BE: {m.breakeven_win_rate:.1%}"
        )
        out.append(f"  Avg Win: ${m.avg_win:+,.2f} | Avg Loss: ${m.avg_loss_magnitude:,.2f} | Largest Loss: ${m.largest_loss:,.2f}")
        if m.roc_annualized > 0:
            out.append(f"  ROC (ann.): {m.roc_annualized:.1%}")
        if m.low_confidence:
            out.append(f"  <i>⚠️ {m.low_confidence_reason}</i>")
        if m.assignments_excluded > 0:
            out.append(f"  <i>📌 {m.assignments_excluded} assignment(s) excluded — not re-priced</i>")
        return out

    perf_lines: list[str] = ["\U0001f4ca <b>Performance</b>"]
    perf_lines.extend(_metric_block(put_all, "All-Time"))
    perf_lines.append("")
    perf_lines.extend(_metric_block(put_30d, "30-Day"))

    # Assemble
    parts = [header, "", today_line]

    if detail_lines:
        parts.append("")
        parts.extend(detail_lines)

    if restricted_lines:
        parts.append("")
        parts.append("\U0001f6ab RESTRICTED (gap filter):")
        parts.extend(restricted_lines)

    if summary.get("skipped"):
        parts.append("")
        skipped_tickers = ", ".join(s["ticker"] for s in summary["skipped"])
        parts.append(f"\u23ed SKIPPED: {skipped_tickers}")

    parts.append("")
    parts.extend(perf_lines)

    return "\n".join(parts)


# ─── 0DTE CC Report ───────────────────────────────────────────────────────────

async def _generate_zero_dte_cc_report() -> str:
    """Compile the daily 0DTE CC summary for Telegram."""
    today_str = datetime.now(EASTERN).strftime("%Y-%m-%d")

    summary = await get_zero_dte_cc_summary_today()

    # Performance metrics (all-time + 30-day)
    from reporting.performance import get_cc_performance
    cc_all = await get_cc_performance(None)
    cc_30d = await get_cc_performance(30)

    if summary["trades_opened"] == 0 and summary["trades_closed"] == 0:
        return f"\U0001f4c8 0DTE CC REPORT — {today_str}\n\nNo CC activity today."

    pnl_sign = "+" if summary["total_pnl"] >= 0 else ""
    header = f"\U0001f4c8 0DTE CC REPORT — {today_str}"

    today_line = (
        f"\U0001f4b0 Today: {summary['trades_opened']} opened, "
        f"{summary['trades_closed']} closed | "
        f"P&L: {pnl_sign}${summary['total_pnl']:,.2f}"
    )

    detail_lines = []
    for d in summary.get("details", []):
        pnl_str = f"${d['pnl']:+,.2f}" if d["status"] != "OPEN" else "OPEN"
        detail_lines.append(f"  {d['ticker']} — {d['status']} | {pnl_str}")

    # Performance block
    def _metric_block(m, label: str) -> list[str]:
        window = f"{label} ({m.period_days}d)" if m.period_days else f"{label} (All-Time)"
        out = [f"<b>{window}</b>"]
        if m.n == 0:
            out.append("  No completed trades.")
            return out
        exp_s = "+" if m.expectancy >= 0 else ""
        pnl_s = "+" if m.total_net_pnl >= 0 else ""
        wl = f"W/L: {m.win_loss_ratio:.2f}" if m.win_loss_ratio > 0 else "W/L: N/A"
        out.append(
            f"  {m.winners}W/{m.losers}L/{m.scratches}S | "
            f"Win: {m.win_rate:.1%} | {wl}"
        )
        out.append(
            f"  Expectancy: {exp_s}${m.expectancy:,.2f}/trade | "
            f"Total: {pnl_s}${m.total_net_pnl:,.2f} | "
            f"BE: {m.breakeven_win_rate:.1%}"
        )
        out.append(f"  Avg Win: ${m.avg_win:+,.2f} | Avg Loss: ${m.avg_loss_magnitude:,.2f} | Largest Loss: ${m.largest_loss:,.2f}")
        if m.roc_annualized > 0:
            out.append(f"  ROC (ann.): {m.roc_annualized:.1%}")
        if m.low_confidence:
            out.append(f"  <i>⚠️ {m.low_confidence_reason}</i>")
        if m.assignments_excluded > 0:
            out.append(f"  <i>📌 {m.assignments_excluded} assignment(s) excluded — not re-priced</i>")
        return out

    perf_lines: list[str] = ["\U0001f4ca <b>Performance</b>"]
    perf_lines.extend(_metric_block(cc_all, "All-Time"))
    perf_lines.append("")
    perf_lines.extend(_metric_block(cc_30d, "30-Day"))

    skipped_tickers = [s["ticker"] for s in summary.get("skipped", [])]
    parts = [header, "", today_line]

    if detail_lines:
        parts.append("")
        parts.extend(detail_lines)

    if skipped_tickers:
        parts.append("")
        parts.append(f"\u23ed SKIPPED: {', '.join(skipped_tickers)}")

    parts.append("")
    parts.extend(perf_lines)

    return "\n".join(parts)


# ─── Local Report Generation ──────────────────────────────────────────────────


async def _generate_local_reports() -> None:
    """Generate local CSV and HTML reports for both strategies."""
    try:
        # Wheel local reports
        nlv_data = await get_daily_nlv_change()
        cash_data = await get_cash_utilization()
        positions = await get_active_positions_summary()
        completed = await get_campaigns_completed_today()
        all_time = await get_realized_pnl()
        active = await get_active_premium()
        try:
            csp_mark = await get_open_csp_mark()
        except Exception as exc:
            # A price-fetch failure must not cost us the whole report.
            logger.warning("Could not mark open CSPs: %s", exc)
            csp_mark = None

        wheel_data = {
            "nlv_data": nlv_data,
            "cash_data": cash_data,
            "positions": positions,
            "completed": completed,
            "all_time_pnl": all_time["total_realized_pnl"],
            "active_premium": active["active_premium"],
            "active_campaign_count": active["campaign_count"],
            "csp_mark": csp_mark,
        }

        await generate_wheel_csv(wheel_data)
        await generate_wheel_html(wheel_data)

    except Exception as exc:
        logger.error("Failed to generate wheel local reports: %s", exc)

    try:
        # 0DTE local reports (if enabled)
        if settings.zero_dte_enabled:
            summary = await get_zero_dte_summary_today()
            stats = await get_zero_dte_stats(days=30)

            await generate_zero_dte_csv(summary, stats)
            await generate_zero_dte_html(summary, stats)

    except Exception as exc:
        logger.error("Failed to generate 0DTE local reports: %s", exc)
