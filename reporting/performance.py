"""
0DTE Performance Tracking & Evaluation Module.

Computes metrics from the existing zero_dte_log and zero_dte_cc_log tables.
No new data capture — all inputs are already stored (pnl is net of commissions).

Metrics computed per strategy (PUT, CC), per window (all-time, 30-day):
  Raw inputs: N, winners, losers, scratches, winners_pnl, losers_pnl, largest_loss,
              capital_deployed
  Derived:    total_net_pnl, avg_win, avg_loss_magnitude, win_rate, expectancy,
              win_loss_ratio, breakeven_win_rate, roc_annualized

Key design decisions:
  - ASSIGNED rows whose pnl is not yet re-priced (still = entry × 100 × qty − comm)
    are detected and excluded from all buckets, counted in assignments_excluded.
  - Scratches (pnl == 0) are tracked separately and excluded from the win-rate
    denominator.
  - Loser count < 20 triggers a low_confidence flag.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, timedelta

from db.connection import db

logger = logging.getLogger("reporting")

# ── Thresholds ─────────────────────────────────────────────────────────────────

LOW_CONFIDENCE_LOSER_THRESHOLD = 20  # fewer losers ⇒ flag low confidence
LOW_CONFIDENCE_N_THRESHOLD = 30      # fewer total trades ⇒ flag early stage
TRADING_DAYS_PER_YEAR = 252

# ASSIGNED rows are re-priced at next-day reconciliation. Until then, their
# stored pnl is the flawed "full premium capture" value. We detect these by
# looking for ASSIGNED rows where pnl ≈ entry_premium × 100 × qty − commission
# (no intrinsic loss deduction). Any ASSIGNED row whose pnl is >= 0 is suspect
# and excluded from metrics. (A correctly re-priced assignment pnl is always < 0
# because intrinsic exists.)
ASSIGNED_PNL_POSITIVE = True  # heuristic: positive pnl on ASSIGNED = not re-priced


# ── Data Structures ────────────────────────────────────────────────────────────


@dataclass
class PerformanceMetrics:
    """Immutable metrics for one strategy (PUT or CC) over one window."""

    strategy: str          # "0DTE_PUT" | "0DTE_CC"
    period_days: int | None  # None = all-time, e.g. 30 = 30-day rolling

    # Raw inputs (from trade log, after filtering)
    n: int = 0             # total completed trades in window (excluding scratches and unre-priced assignments)
    winners: int = 0       # pnl > 0
    losers: int = 0        # pnl < 0
    scratches: int = 0     # pnl == 0 (tracked separately, excluded from win rate)
    winners_pnl: float = 0.0
    losers_pnl: float = 0.0   # negative (sum of loser P&Ls)
    largest_loss: float = 0.0  # most negative individual trade pnl
    capital_deployed: float = 0.0  # sum(strike × 100 × qty) for all trades in window

    # Derived
    total_net_pnl: float = 0.0
    avg_win: float = 0.0          # positive (0 if no winners)
    avg_loss_magnitude: float = 0.0  # positive (0 if no losers)
    win_rate: float = 0.0         # 0.0–1.0, winners / (winners + losers)
    expectancy: float = 0.0
    win_loss_ratio: float = 0.0   # 0 if avg_loss == 0; caller displays "N/A"
    breakeven_win_rate: float = 0.0  # 0.0–1.0
    roc_annualized: float = 0.0   # return on collateral, annualized (conservative)

    # Meta
    low_confidence: bool = True   # True if loser count < threshold or total N < threshold
    low_confidence_reason: str = ""
    assignments_excluded: int = 0  # ASSIGNED rows dropped because not yet re-priced
    total_rows_scanned: int = 0    # all rows before filtering (for debugging)


# ── Query Helpers ──────────────────────────────────────────────────────────────


def _compute_metrics(
    strategy: str,
    period_days: int | None,
    rows: list[dict],
    capital_deployed_raw: float,
) -> PerformanceMetrics:
    """Derive all metrics from raw trade rows (already filtered to terminal statuses)."""

    m = PerformanceMetrics(strategy=strategy, period_days=period_days)
    m.capital_deployed = capital_deployed_raw
    m.total_rows_scanned = len(rows)

    losers_pnl_list: list[float] = []

    for row in rows:
        status = row.get("status", "")
        pnl_val = float(row["pnl"]) if row.get("pnl") is not None else 0.0

        # ── Filter: unre-priced ASSIGNED rows ──
        # An ASSIGNED row whose pnl is ≥ 0 has not been re-priced (the true
        # intrinsic loss is missing). Exclude it from all buckets and count it
        # so reports can warn.
        if status == "ASSIGNED" and pnl_val >= 0:
            # Only exclude if NOT re-priced — check notes for re-pricing markers
            notes = (row.get("notes") or "").lower()
            if not any(m in notes for m in ("re-priced", "sweep", "otm expiry", "otm (audit)")):
                m.assignments_excluded += 1
                continue

        # Exclude FROZEN — these are failed hard exits, not real trade outcomes
        if status == "FROZEN":
            continue

        if pnl_val > 0:
            m.winners += 1
            m.winners_pnl += pnl_val
        elif pnl_val < 0:
            m.losers += 1
            m.losers_pnl += pnl_val
            losers_pnl_list.append(pnl_val)
        else:
            m.scratches += 1

    m.n = m.winners + m.losers  # decisive trades only

    # ── Derived metrics ────────────────────────────────────────────────

    m.total_net_pnl = m.winners_pnl + m.losers_pnl  # losers_pnl is negative
    m.largest_loss = min(losers_pnl_list) if losers_pnl_list else 0.0

    if m.winners > 0:
        m.avg_win = round(m.winners_pnl / m.winners, 2)
    if m.losers > 0:
        m.avg_loss_magnitude = round(abs(m.losers_pnl / m.losers), 2)

    if m.n > 0:
        m.win_rate = m.winners / m.n
        m.expectancy = round(
            (m.win_rate * m.avg_win) - ((1.0 - m.win_rate) * m.avg_loss_magnitude), 2,
        )

    if m.avg_loss_magnitude > 0 and m.avg_win > 0:
        m.win_loss_ratio = round(m.avg_win / m.avg_loss_magnitude, 2)
        m.breakeven_win_rate = round(1.0 / (1.0 + m.win_loss_ratio), 4)

    if m.capital_deployed > 0 and m.n > 0 and m.period_days is not None:
        roc_window = m.total_net_pnl / m.capital_deployed
        m.roc_annualized = round(roc_window * (TRADING_DAYS_PER_YEAR / m.period_days), 4)

    # ── Confidence flags ───────────────────────────────────────────────

    reasons: list[str] = []
    if m.losers < LOW_CONFIDENCE_LOSER_THRESHOLD:
        reasons.append(f"only {m.losers} losing trades (need ≥{LOW_CONFIDENCE_LOSER_THRESHOLD})")
    if m.n < LOW_CONFIDENCE_N_THRESHOLD:
        reasons.append(f"only {m.n} completed trades (need ≥{LOW_CONFIDENCE_N_THRESHOLD})")

    m.low_confidence = len(reasons) > 0
    m.low_confidence_reason = "; ".join(reasons)

    return m


# ── SQL Builder ────────────────────────────────────────────────────────────────


_SQL_TEMPLATE = """
    SELECT
        COUNT(*)                                                         AS n,
        COUNT(*) FILTER (WHERE pnl > 0)                                  AS winners,
        COALESCE(SUM(pnl) FILTER (WHERE pnl > 0), 0)                     AS winners_pnl,
        COUNT(*) FILTER (WHERE pnl < 0)                                  AS losers,
        COALESCE(SUM(pnl) FILTER (WHERE pnl < 0), 0)                     AS losers_pnl,
        COUNT(*) FILTER (WHERE pnl = 0)                                   AS scratches,
        COALESCE(MIN(pnl), 0)                                            AS largest_loss,
        COALESCE(SUM(pnl), 0)                                            AS total_net_pnl,
        COALESCE(SUM(strike_price * 100 * quantity), 0)                  AS capital_deployed
    FROM {table}
    WHERE trade_date >= $1
      AND status IN ('PROFIT_TAKEN', 'EOD_CLOSED', 'STOP_LOSS', 'ASSIGNED', 'FROZEN')
      AND pnl IS NOT NULL
"""


async def _get_performance(
    table: str,
    strategy: str,
    days: int | None = None,
) -> PerformanceMetrics:
    """
    Core aggregation query. Fetches one aggregate row, then pulls all
    individual trade rows for accurate per-row filtering (ASSIGNED/FROZEN
    detection requires row-level inspection).
    """
    since = date.today() - timedelta(days=days) if days is not None else date(1970, 1, 1)
    period_days = days or (date.today() - date(2026, 4, 1)).days  # rough inception estimate

    # Fetch individual rows for accurate filtering
    rows = await db.run_query(
        f"""
        SELECT status, pnl, notes
        FROM {table}
        WHERE trade_date >= $1
          AND status IN ('PROFIT_TAKEN', 'EOD_CLOSED', 'STOP_LOSS', 'ASSIGNED', 'FROZEN')
          AND pnl IS NOT NULL
        ORDER BY trade_date
        """,
        since,
    )

    # Fetch capital_deployed via aggregate
    cap_row = await db.run_query(
        f"""
        SELECT COALESCE(SUM(strike_price * 100 * quantity), 0) AS capital_deployed
        FROM {table}
        WHERE trade_date >= $1
          AND status IN ('PROFIT_TAKEN', 'EOD_CLOSED', 'STOP_LOSS', 'ASSIGNED', 'FROZEN')
          AND pnl IS NOT NULL
        """,
        since,
    )
    capital_deployed = float(cap_row[0]["capital_deployed"]) if cap_row else 0.0

    row_dicts = [dict(r) for r in rows] if rows else []
    return _compute_metrics(strategy, period_days, row_dicts, capital_deployed)


# ── Public API ─────────────────────────────────────────────────────────────────


async def get_put_performance(days: int | None = None) -> PerformanceMetrics:
    """Aggregate 0DTE PUT performance from zero_dte_log.

    Args:
        days: None = all-time, 30 = 30-day rolling.
    """
    return await _get_performance("zero_dte_log", "0DTE_PUT", days)


async def get_cc_performance(days: int | None = None) -> PerformanceMetrics:
    """Aggregate 0DTE CC performance from zero_dte_cc_log.

    Args:
        days: None = all-time, 30 = 30-day rolling.
    """
    return await _get_performance("zero_dte_cc_log", "0DTE_CC", days)


async def get_combined_performance(
    days: int | None = None,
) -> tuple[PerformanceMetrics, PerformanceMetrics, PerformanceMetrics, PerformanceMetrics]:
    """Return (put_alltime, put_30d, cc_alltime, cc_30d) for a complete status view."""
    put_all = await get_put_performance(None)
    put_30d = await get_put_performance(30)
    cc_all = await get_cc_performance(None)
    cc_30d = await get_cc_performance(30)
    return put_all, put_30d, cc_all, cc_30d


# ── Formatting Helpers ─────────────────────────────────────────────────────────


def _format_metric_block(m: PerformanceMetrics, label: str) -> list[str]:
    """Render a single PerformanceMetrics to human-readable lines."""

    window_label = f"{label} ({m.period_days}d)" if m.period_days else f"{label} (All-Time)"
    lines = [f"<b>{window_label}</b>"]

    if m.n == 0 and m.assignments_excluded == 0 and m.scratches == 0:
        lines.append("  No completed trades.")
        return lines

    exp_sign = "+" if m.expectancy >= 0 else ""
    pnl_sign = "+" if m.total_net_pnl >= 0 else ""

    lines.append(
        f"  Trades: {m.n}W / {m.losers}L / {m.scratches}S  "
        f"(Win: {m.win_rate:.1%})"
    )
    lines.append(
        f"  Avg Win: ${m.avg_win:+,.2f} | Avg Loss: ${m.avg_loss_magnitude:,.2f}  "
        f"W/L Ratio: {m.win_loss_ratio:.2f}" if m.win_loss_ratio > 0
        else f"  Avg Win: ${m.avg_win:+,.2f} | Avg Loss: ${m.avg_loss_magnitude:,.2f}  "
             f"W/L Ratio: N/A"
    )
    lines.append(
        f"  Expectancy: {exp_sign}${m.expectancy:,.2f}/trade | "
        f"Total P&L: {pnl_sign}${m.total_net_pnl:,.2f}"
    )
    lines.append(
        f"  Breakeven WR: {m.breakeven_win_rate:.1%} | "
        f"Largest Loss: ${m.largest_loss:,.2f}"
    )

    if m.roc_annualized > 0:
        lines.append(f"  ROC (ann. est.): {m.roc_annualized:.1%}")

    if m.low_confidence:
        lines.append(f"  <i>⚠️ LOW CONFIDENCE — {m.low_confidence_reason}</i>")

    if m.assignments_excluded > 0:
        lines.append(
            f"  <i>📌 {m.assignments_excluded} assignment(s) excluded — not yet re-priced</i>"
        )

    return lines


def format_performance_summary(
    put_all: PerformanceMetrics,
    put_30d: PerformanceMetrics,
    cc_all: PerformanceMetrics,
    cc_30d: PerformanceMetrics,
) -> str:
    """Build a full Telegram-formatted performance summary with all four blocks."""

    lines: list[str] = ["⚡ <b>0DTE Performance</b>\n"]

    # PUT section
    lines.append("─── PUT ───")
    lines.extend(_format_metric_block(put_all, "All-Time"))
    lines.append("")
    lines.extend(_format_metric_block(put_30d, "30-Day"))
    lines.append("")

    # CC section (only if there are trades)
    if cc_all.n > 0 or cc_all.assignments_excluded > 0 or cc_all.scratches > 0:
        lines.append("─── CC ───")
        lines.extend(_format_metric_block(cc_all, "All-Time"))
        lines.append("")
        lines.extend(_format_metric_block(cc_30d, "30-Day"))
    else:
        lines.append("─── CC ───")
        lines.append("  No completed trades.")

    return "\n".join(lines)


# ── Wheel Performance ─────────────────────────────────────────────────────────


async def get_wheel_performance(days: int | None = None) -> PerformanceMetrics:
    """Aggregate Wheel (CSP→CC) performance from campaigns + positions.

    Uses bulk queries instead of the N+1 _calculate_campaign_pnl() pattern.

    P&L formula (same as reporting/pnl.py):
      net_premium = total_premium_received − close_cost − total_roll_debits − total_commissions
      capital_gain = (call_strike − put_strike) × 100  [if assigned AND exercised]
      realized_pnl = net_premium + capital_gain

    Capital deployed: SUM(put_strike × 100) — conservative; real capital is
    tied up for days-held duration, but we use the notional as the
    pessimistic upper bound.
    """
    since = date.today() - timedelta(days=days) if days is not None else date(1970, 1, 1)
    period_days = days or (date.today() - date(2026, 4, 1)).days

    # ── Query 1: All COMPLETED campaigns with their put strikes ──
    rows = await db.run_query(
        """
        SELECT
            c.id, c.ticker, c.total_premium_received, c.total_roll_debits,
            c.close_cost, c.total_commissions, c.assigned_strike,
            c.started_at, c.completed_at,
            COALESCE(c.assigned_strike,
                (SELECT p.strike_price FROM positions p
                 WHERE p.campaign_id = c.id AND p.option_type = 'PUT'
                   AND p.action = 'SELL_TO_OPEN'
                 ORDER BY p.opened_at LIMIT 1)) AS put_strike
        FROM campaigns c
        WHERE c.status = 'COMPLETED'
          AND c.completed_at::date >= $1
        ORDER BY c.completed_at DESC
        """,
        since,
    )

    if not rows:
        return PerformanceMetrics(strategy="WHEEL", period_days=period_days)

    campaign_ids = [r["id"] for r in rows]

    # ── Query 2: Exercised CC strikes (for capital gain) ──
    cc_rows = await db.run_query(
        """
        SELECT campaign_id, strike_price
        FROM positions
        WHERE campaign_id = ANY($1::int[])
          AND option_type = 'CALL' AND status = 'EXERCISED'
        ORDER BY closed_at DESC
        """,
        campaign_ids,
    )
    cc_strike_map: dict[int, float] = {}
    for cr in cc_rows:
        cid = cr["campaign_id"]
        if cid not in cc_strike_map:
            cc_strike_map[cid] = float(cr["strike_price"])

    # ── Compute P&L per campaign ──
    pnl_list: list[float] = []
    capital_deployed = 0.0

    for row in rows:
        campaign_id = row["id"]
        premium = float(row["total_premium_received"] or 0)
        close_cost = float(row["close_cost"] or 0)
        debits = float(row["total_roll_debits"] or 0)
        commissions = float(row["total_commissions"] or 0)
        put_strike = float(row["put_strike"]) if row["put_strike"] else 0.0

        net_premium = premium - close_cost - debits - commissions

        capital_gain = 0.0
        if row["assigned_strike"] and campaign_id in cc_strike_map:
            call_strike = cc_strike_map[campaign_id]
            capital_gain = (call_strike - float(row["assigned_strike"])) * 100

        realized_pnl = round(net_premium + capital_gain, 2)
        pnl_list.append(realized_pnl)
        capital_deployed += put_strike * 100

    # ── Build synthetic rows for _compute_metrics ──
    synthetic_rows: list[dict] = [
        {"status": "COMPLETED", "pnl": p} for p in pnl_list
    ]

    m = _compute_metrics("WHEEL", period_days, synthetic_rows, capital_deployed)
    return m
