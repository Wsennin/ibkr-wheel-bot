"""
Telegram bot command handler.

Listens for inbound commands via long-polling (getUpdates) and replies
with account/position/P&L data. Runs as a parallel asyncio task.
Only responds to messages from the configured chat_id.
"""

import asyncio
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

import aiohttp

from config import settings
from strategy.utils import create_ssl_session

logger = logging.getLogger("telegram")

LOCAL_TZ = ZoneInfo(settings.local_timezone)
TELEGRAM_API = "https://api.telegram.org/bot{token}"


class TelegramCommandHandler:
    """Long-polling Telegram command handler."""

    def __init__(self) -> None:
        self._running = False
        self._session: aiohttp.ClientSession | None = None
        self._offset: int = 0  # getUpdates offset to avoid reprocessing
        self._enabled = bool(settings.telegram_bot_token and settings.telegram_chat_id)

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = await create_ssl_session()
        return self._session

    async def run(self) -> None:
        """Main polling loop. Call as asyncio.create_task(handler.run())."""
        if not self._enabled:
            logger.info("Telegram commands DISABLED (no token/chat_id).")
            return

        self._running = True
        logger.info("Telegram command handler started (long-polling).")

        while self._running:
            try:
                updates = await self._get_updates()
                for update in updates:
                    await self._handle_update(update)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("Telegram polling error: %s", exc)
                await asyncio.sleep(5)

        logger.info("Telegram command handler stopped.")

    async def stop(self) -> None:
        """Signal the handler to stop."""
        self._running = False
        if self._session and not self._session.closed:
            await self._session.close()

    async def _get_updates(self) -> list[dict]:
        """Long-poll for new messages (30s timeout)."""
        session = await self._get_session()
        url = f"{TELEGRAM_API.format(token=settings.telegram_bot_token)}/getUpdates"
        params = {
            "offset": self._offset,
            "timeout": 30,
            "allowed_updates": '["message"]',
        }
        async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=40)) as resp:
            if resp.status != 200:
                return []
            data = await resp.json()
            return data.get("result", [])

    async def _handle_update(self, update: dict) -> None:
        """Process a single update from Telegram."""
        update_id = update.get("update_id", 0)
        self._offset = max(self._offset, update_id + 1)

        message = update.get("message")
        if not message:
            return

        chat_id = str(message.get("chat", {}).get("id", ""))
        if chat_id != str(settings.telegram_chat_id):
            return  # Ignore messages from unknown senders

        text = (message.get("text") or "").strip().lower()
        if not text.startswith("/"):
            return

        # Strip @botname suffix (e.g. /positions@MyBot)
        command = text.split("@")[0].split()[0]

        response = await self._dispatch(command)
        if response:
            await self._reply(chat_id, response)

    async def _dispatch(self, command: str) -> str | None:
        """Route command to handler."""
        handlers = {
            "/positions": self._cmd_positions,
            "/status": self._cmd_status,
            "/pnl": self._cmd_pnl,
            "/performance": self._cmd_performance,
            "/budget": self._cmd_budget,
            "/help": self._cmd_help,
            "/start": self._cmd_help,
        }
        handler = handlers.get(command)
        if handler:
            try:
                return await handler()
            except Exception as exc:
                logger.error("Command %s error: %s", command, exc, exc_info=True)
                return f"\u26a0\ufe0f Error processing {command}: {type(exc).__name__}"
        return None

    async def _reply(self, chat_id: str, text: str) -> None:
        """Send a reply message."""
        session = await self._get_session()
        url = f"{TELEGRAM_API.format(token=settings.telegram_bot_token)}/sendMessage"
        payload = {
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        try:
            async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    logger.warning("Telegram reply failed (HTTP %d): %s", resp.status, body[:200])
        except Exception as exc:
            logger.warning("Telegram reply error: %s", exc)

    # ─── Command Handlers ─────────────────────────────────────────────────────

    async def _cmd_positions(self) -> str:
        """List all open positions — wheel + 0DTE with live P&L from IBKR."""
        from reporting.pnl import get_active_positions_summary, get_zero_dte_positions_summary, get_zero_dte_cc_positions_summary
        from ibkr.client import ibkr
        from datetime import date

        wheel_positions = await get_active_positions_summary()
        zero_dte_positions = await get_zero_dte_positions_summary()
        zero_dte_cc_positions = await get_zero_dte_cc_positions_summary()

        if not wheel_positions and not zero_dte_positions and not zero_dte_cc_positions:
            return "\U0001f4cb <b>Open Positions</b>\n\nNo open positions."

        # Build IBKR portfolio maps for unrealized P&L
        con_pnl_map: dict[int, float] = {}
        strike_pnl_map: dict[tuple[str, str, float], float] = {}
        for item in ibkr.ib.portfolio():
            if item.contract.secType == "OPT":
                con_pnl_map[item.contract.conId] = item.unrealizedPNL or 0.0
                strike_pnl_map[(item.contract.symbol, item.contract.right, item.contract.strike)] = item.unrealizedPNL or 0.0

        lines = ["\U0001f4cb <b>Open Positions</b>\n"]

        # ── Wheel positions ────────────────────────────────────────────
        if wheel_positions:
            lines.append("<b>Wheel</b>")
            for p in wheel_positions:
                opt = "PUT" if p["option_type"] == "PUT" else "CALL"
                upnl = con_pnl_map.get(p.get("con_id", 0), 0)
                upnl_sign = "+" if upnl >= 0 else ""
                lines.append(
                    f"  <b>{p['ticker']}</b> {opt} ${p['strike']:.0f} | "
                    f"{p['dte']} DTE | ${p['premium_received']:.0f} | "
                    f"P&L {upnl_sign}${upnl:.0f}"
                )
            lines.append(f"  <i>{len(wheel_positions)} wheel position(s)</i>")

        # ── 0DTE positions ─────────────────────────────────────────────
        if zero_dte_positions:
            lines.append(f"\n<b>0DTE</b>")
            for p in zero_dte_positions:
                upnl = strike_pnl_map.get((p["ticker"], "P", p["strike"]), 0)
                upnl_sign = "+" if upnl >= 0 else ""
                lines.append(
                    f"  \u26a1 <b>{p['ticker']}</b> PUT ${p['strike']:.0f} x{p.get('quantity',1)} | "
                    f"\u0394={p['delta']:.3f} | ${p['entry_premium']:.2f} | "
                    f"P&L {upnl_sign}${upnl:.2f}"
                )
            lines.append(f"  <i>{len(zero_dte_positions)} 0DTE put position(s)</i>")

        # ── 0DTE CC positions ───────────────────────────────────────────
        if zero_dte_cc_positions:
            lines.append(f"\n<b>0DTE CC</b>")
            for p in zero_dte_cc_positions:
                upnl = strike_pnl_map.get((p["ticker"], "C", p["strike"]), 0)
                upnl_sign = "+" if upnl >= 0 else ""
                lines.append(
                    f"  \u26a1 <b>{p['ticker']}</b> CALL ${p['strike']:.0f} x{p.get('quantity',1)} | "
                    f"\u0394={p['delta']:.3f} | ${p['entry_premium']:.2f} | "
                    f"cost=${p.get('cost_basis',0):.0f} | P&L {upnl_sign}${upnl:.2f}"
                )
            lines.append(f"  <i>{len(zero_dte_cc_positions)} 0DTE call position(s)</i>")

        total = len(wheel_positions) + len(zero_dte_positions) + len(zero_dte_cc_positions)
        lines.append(f"\n<i>Total: {total} position(s)</i>")
        return "\n".join(lines)

    async def _cmd_status(self) -> str:
        """Engine status, account state, 0DTE ticker states."""
        from reporting.pnl import get_daily_nlv_change, get_cash_utilization, get_realized_pnl, get_active_premium
        from reporting.zero_dte_report import get_zero_dte_stats
        from strategy.wheel import engine as wheel_engine
        from strategy.zero_dte import zero_dte_engine, TickerState
        from strategy.zero_dte_cc import zero_dte_cc_engine
        from ibkr.client import ibkr

        now = datetime.now(LOCAL_TZ).strftime("%H:%M")

        # Account — prefer snapshot, fall back to IBKR live data
        nlv = await get_daily_nlv_change()
        cash = await get_cash_utilization()

        today_nlv = nlv['today_nlv']
        if not today_nlv:
            # No snapshot yet — query IBKR directly
            acct_vals = ibkr.ib.accountValues()
            for av in acct_vals:
                if av.currency in ("USD", "BASE", "") and av.tag == "NetLiquidation":
                    today_nlv = float(av.value)
                    if today_nlv:
                        break
            if not today_nlv:
                # Last resort: accountSummaryAsync
                summary = await ibkr.ib.accountSummaryAsync()
                today_nlv = ibkr._get_account_value(summary, "NetLiquidation")

        available = cash['settled_cash'] - cash['collateral_tied']

        lines = [
            f"\U0001f4ca <b>Bot Status</b> — {now} {settings.local_timezone}\n",
            f"\U0001f4b0 NLV: ${today_nlv:,.0f}",
            f"\U0001f4b5 Settled Cash: ${cash['settled_cash']:,.0f}",
            f"\U0001f4e6 Collateral: ${cash['collateral_tied']:,.0f}",
            f"\u2705 Available: ${available:,.0f}",
            f"\U0001f4c8 Utilization: {cash['utilization_pct']:.1f}%",
        ]

        # P&L
        try:
            wheel_pnl = await get_realized_pnl()
            lines.append(f"\n\U0001f4c8 Wheel P&L: ${wheel_pnl['total_realized_pnl']:+,.2f} ({len(wheel_pnl['campaigns'])} campaigns)")

            active = await get_active_premium()
            if active["campaign_count"] > 0:
                lines.append(f"\U0001f4ca Premium Collected: ${active['active_premium']:+,.2f} ({active['campaign_count']} active)")
                from reporting.pnl import get_open_csp_mark
                mark = await get_open_csp_mark()
                if mark["position_count"]:
                    lines.append(f"\U0001f4c9 Open CSP Mark: ${mark['mark']:+,.2f} (intrinsic)")
        except Exception:
            pass

        if settings.zero_dte_enabled:
            from reporting.zero_dte_report import get_zero_dte_stats
            from reporting.zero_dte_cc_report import get_zero_dte_cc_stats
            from reporting.performance import get_put_performance, get_cc_performance
            zero_stats = await get_zero_dte_stats(days=30)
            cc_stats = await get_zero_dte_cc_stats(days=30)
            put_perf = await get_put_performance(days=30)
            cc_perf = await get_cc_performance(days=30)

            exp_sign = "+" if put_perf.expectancy >= 0 else ""
            conf = " ⚠️" if put_perf.low_confidence else ""
            lines.append(
                f"\u26a1 0DTE PUT (30d): Exp {exp_sign}${put_perf.expectancy:,.2f}/trade{conf} | "
                f"Win {put_perf.win_rate:.0%} ({put_perf.winners}W/{put_perf.losers}L/{put_perf.n}) | "
                f"P&L ${put_perf.total_net_pnl:+,.2f}"
            )
            if cc_perf.n > 0 or cc_perf.assignments_excluded > 0:
                exp_sign = "+" if cc_perf.expectancy >= 0 else ""
                conf = " ⚠️" if cc_perf.low_confidence else ""
                lines.append(
                    f"\U0001f4c8 0DTE CC (30d):  Exp {exp_sign}${cc_perf.expectancy:,.2f}/trade{conf} | "
                    f"Win {cc_perf.win_rate:.0%} ({cc_perf.winners}W/{cc_perf.losers}L/{cc_perf.n}) | "
                    f"P&L ${cc_perf.total_net_pnl:+,.2f}"
                )

        # Engine states
        lines.append(f"\n\u2699\ufe0f <b>Engines</b>")
        lines.append(f"  Wheel: {'RUNNING' if wheel_engine._running else 'STOPPED'}")
        if settings.zero_dte_enabled:
            lines.append(f"  0DTE PUT: {'RUNNING' if zero_dte_engine._running else 'STOPPED'}")
            lines.append(f"  0DTE CC:  {'RUNNING' if zero_dte_cc_engine._running else 'STOPPED'}")
            # Per-ticker states for PUT engine
            states = zero_dte_engine._daily_state
            if states:
                lines.append(f"\n\u26a1 <b>0DTE Tickers</b>")
                for ticker in settings.zero_dte_ticker_list:
                    state = states.get(ticker, TickerState.WAITING)
                    emoji = _state_emoji(state)
                    lines.append(f"  {emoji} {ticker}: {state.value}")
        else:
            lines.append(f"  0DTE:  DISABLED")

        return "\n".join(lines)

    async def _cmd_pnl(self) -> str:
        """Today's P&L and all-time stats."""
        from reporting.pnl import (
            get_daily_nlv_change,
            get_campaigns_completed_today,
            get_realized_pnl,
            get_active_premium,
        )

        nlv = await get_daily_nlv_change()
        completed = await get_campaigns_completed_today()
        all_time = await get_realized_pnl()
        active = await get_active_premium()

        lines = [
            "\U0001f4b0 <b>P&L Summary</b>\n",
            f"Today: ${nlv['change']:+,.2f} ({nlv['change_pct']:+.2f}%)",
        ]

        if completed:
            lines.append(f"\n\u2705 <b>Completed Today</b>")
            for c in completed:
                lines.append(
                    f"  {c['ticker']} — ${c['realized_pnl']:+,.2f}"
                )

        lines.append(
            f"\n\U0001f4c8 All-Time Realized: "
            f"${all_time['total_realized_pnl']:+,.2f} "
            f"({len(all_time['campaigns'])} campaigns)"
        )

        if active["campaign_count"] > 0:
            lines.append(
                f"\U0001f4ca Premium Collected: ${active['active_premium']:+,.2f} "
                f"({active['campaign_count']} active)"
            )
            try:
                from reporting.pnl import get_open_csp_mark
                mark = await get_open_csp_mark()
                if mark["position_count"]:
                    lines.append(
                        f"\U0001f4c9 Open CSP Mark: ${mark['mark']:+,.2f} (intrinsic)"
                    )
            except Exception:
                pass

        return "\n".join(lines)

    async def _cmd_budget(self) -> str:
        """Show wheel capital against its budget.

        The primary instrument while an over-budget book decays: it is the only
        place that says *why* the engine is opening nothing, and roughly how
        much has to expire before it resumes.
        """
        from strategy.wheel_capital import (
            get_wheel_capital, max_affordable_strike, max_affordable_spot,
        )

        capital = await get_wheel_capital()
        pct = (capital.total / capital.budget * 100) if capital.budget else 0.0

        lines = [
            "\U0001f4b0 WHEEL CAPITAL BUDGET",
            "",
            f"Committed:  ${capital.total:,.0f} of ${capital.budget:,.0f} ({pct:.0f}%)",
            f"  CSP collateral: ${capital.csp_collateral:,.0f}",
            f"  Assigned stock: ${capital.assigned_cost:,.0f}",
        ]

        if capital.over_budget:
            lines += [
                "",
                f"⚠️ OVER BUDGET by ${capital.overage:,.0f}",
                "New CSPs are paused. Covered calls, rolls and profit-takes",
                "continue as normal, and nothing will be force-closed — the",
                "book decays as positions expire or close.",
            ]
        else:
            lines.append(f"Available:  ${capital.remaining:,.0f}")

        lines += [
            "",
            f"Per position: ${capital.per_position_cap:,.0f} max "
            f"(strike ≤ ${max_affordable_strike(capital.per_position_cap):,.0f}, "
            f"spot ≤ ${max_affordable_spot(capital.per_position_cap):,.0f})",
        ]

        if capital.per_ticker:
            lines.append("")
            lines.append("By ticker:")
            for ticker, amount in sorted(
                capital.per_ticker.items(), key=lambda kv: -kv[1]
            )[:12]:
                lines.append(f"  {ticker:6} ${amount:>10,.0f}")

        return "\n".join(lines)

    async def _cmd_performance(self) -> str:
        """Show performance metrics — all-time + 30-day, PUT / CC / WHEEL."""
        from reporting.performance import (
            get_put_performance,
            get_cc_performance,
            get_wheel_performance,
        )

        put_all = await get_put_performance(None)
        put_30d = await get_put_performance(30)
        cc_all = await get_cc_performance(None)
        cc_30d = await get_cc_performance(30)

        def _block(m, label: str) -> list[str]:
            window = f"{label} ({m.period_days}d)" if m.period_days else f"{label} (All-Time)"
            out = [f"<b>{window}</b>"]
            if m.n == 0 and m.assignments_excluded == 0 and m.scratches == 0:
                out.append("  No completed trades.")
                return out

            exp_s = "+" if m.expectancy >= 0 else ""
            pnl_s = "+" if m.total_net_pnl >= 0 else ""
            out.append(
                f"  Trades: {m.winners}W / {m.losers}L / {m.scratches}S  "
                f"(Win: {m.win_rate:.1%})"
            )
            wl = f"W/L Ratio: {m.win_loss_ratio:.2f}" if m.win_loss_ratio > 0 else "W/L Ratio: N/A"
            out.append(
                f"  Avg Win: ${m.avg_win:+,.2f} | Avg Loss: ${m.avg_loss_magnitude:,.2f}  {wl}"
            )
            out.append(
                f"  Expectancy: {exp_s}${m.expectancy:,.2f}/trade | "
                f"Total P&L: {pnl_s}${m.total_net_pnl:,.2f}"
            )
            out.append(
                f"  Breakeven WR: {m.breakeven_win_rate:.1%} | "
                f"Largest Loss: ${m.largest_loss:,.2f}"
            )
            if m.roc_annualized > 0:
                out.append(f"  ROC (ann. est.): {m.roc_annualized:.1%}")
            if m.low_confidence:
                out.append(f"  <i>⚠️ {m.low_confidence_reason}</i>")
            if m.assignments_excluded > 0:
                out.append(
                    f"  <i>📌 {m.assignments_excluded} assignment(s) excluded — not re-priced</i>"
                )
            return out

        parts: list[str] = ["📊 <b>Performance</b>\n"]

        parts.append("─── PUT ───")
        parts.extend(_block(put_all, "All-Time"))
        parts.append("")
        parts.extend(_block(put_30d, "30-Day"))

        if cc_all.n > 0 or cc_all.assignments_excluded > 0 or cc_all.scratches > 0:
            parts.append("")
            parts.append("─── CC ───")
            parts.extend(_block(cc_all, "All-Time"))
            parts.append("")
            parts.extend(_block(cc_30d, "30-Day"))
        else:
            parts.append("")
            parts.append("─── CC ───")
            parts.append("  No completed trades.")

        # 0DTE ETF share exposure (SPY, QQQ, IWM)
        from reporting.exposure import get_0dte_exposure, format_0dte_exposure
        oexp = await get_0dte_exposure()
        parts.append("")
        parts.extend(format_0dte_exposure(oexp))

        # Wheel section
        wheel_all = await get_wheel_performance(None)
        wheel_30d = await get_wheel_performance(30)
        if wheel_all.n > 0:
            parts.append("")
            parts.append("─── WHEEL ───")
            parts.extend(_block(wheel_all, "All-Time"))
            parts.append("")
            parts.extend(_block(wheel_30d, "30-Day"))
        else:
            parts.append("")
            parts.append("─── WHEEL ───")
            parts.append("  No completed campaigns.")

        # Wheel exposure (live risk + orphan detection)
        from reporting.exposure import get_wheel_exposure, format_exposure
        snap = await get_wheel_exposure()
        parts.append("")
        parts.extend(format_exposure(snap))

        return "\n".join(parts)

    async def _cmd_help(self) -> str:
        """List available commands."""
        return (
            "\U0001f916 <b>IBKR Bot Commands</b>\n\n"
            "/positions — Open positions (ticker, strike, DTE)\n"
            "/status — Engine state, NLV, cash, 0DTE tickers\n"
            "/pnl — Today's P&L, completed campaigns, all-time\n"
            "/performance — Strategy metrics (expectancy, win rate, breakeven)\n"
            "/budget — Wheel capital vs its budget, and why CSPs may be paused\n"
            "/help — Show this message"
        )


def _state_emoji(state) -> str:
    """Map 0DTE ticker state to an emoji."""
    from strategy.zero_dte import TickerState
    return {
        TickerState.WAITING: "\u23f3",
        TickerState.ENTRY: "\U0001f7e1",
        TickerState.MONITORING: "\U0001f7e2",
        TickerState.EXITING: "\U0001f7e0",
        TickerState.DONE_FOR_DAY: "\u2705",
        TickerState.RESTRICTED_FOR_DAY: "\U0001f6ab",
        TickerState.SKIPPED: "\u23ed\ufe0f",
    }.get(state, "\u2753")


# Singleton
command_handler = TelegramCommandHandler()
