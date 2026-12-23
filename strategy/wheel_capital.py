"""
Wheel capital ledger — how much money the wheel is currently consuming.

The wheel used to have no concept of capital. `max_positions` counted distinct
tickers, so a put on a $1,000 stock ($100,000 of collateral) and one on a $30 stock ($3,000)
each consumed exactly one of fifteen slots, and the only dollar check was
"can I afford one more contract out of the whole account's settled cash".
That is incoherent on a small budget, where the first affordable
ticker in screener order would simply take the capital.

This module is the single answer to "what does the wheel consume right now",
against which `wheel_max_capital` is enforced.

Deliberately DB-only and cheap. `reporting/exposure.py::get_wheel_exposure()`
answers a related question, but it opens a fresh one-shot IBKR connection with
its own clientId and does a yfinance batch price fetch — 10-30s, and a
connection-slot collision risk if called from the 5-minute wheel loop. This runs
two indexed queries.

Structured like `wheel_rejections.py`: no heavy module-scope imports, `db`
imported inside the functions, so the screener and the reporting code can use
the pure arithmetic without dragging in asyncpg or ib_insync.
"""

import logging
import math
from dataclasses import dataclass, field

logger = logging.getLogger("wheel.capital")

#: Lower bound of the CSP moneyness band: strikes from 93% of spot up to spot.
#: Authoritative here rather than inline in `scanner.py:93`, because the screener
#: and `_csp_eligibility` both need it to convert a collateral cap into a share
#: price ceiling, and three copies of 0.93 would drift.
CSP_MONEYNESS_FLOOR = 0.93

#: Strike grid for underlyings over $25. Monthlies only list $5 increments, and
#: asking for a $2.50 weekly-only strike raises IBKR Error 200 — see
#: `scanner._standard_strikes`. Rounding the affordable strike DOWN to this grid
#: is what keeps `max_affordable_strike` honest: a $12,500 cap does not buy a
#: $127.50 strike if no such strike is listed.
STRIKE_INCREMENT = 5.0

#: Price below which the $5 grid does not apply (all listed strikes are valid).
STRIKE_INCREMENT_FLOOR = 25.0

#: Tickers owned by the 0DTE engines. The wheel is fenced out of these
#: (`wheel.py` excludes them from CSP eligibility and from the CC step), so
#: their collateral and their assigned shares are not wheel capital. Left
#: in, 0DTE assignments would swamp the wheel's budget.
DEFAULT_ZERO_DTE_TICKERS = frozenset({"SPY", "QQQ", "IWM"})


def fenced_zero_dte_tickers() -> frozenset[str]:
    """The tickers the wheel must never trade, whatever `zero_dte_enabled` says.

    The 0DTE engines are off by default, which leaves the three ETFs owned by
    nobody. That is deliberately *not* the same as
    releasing them to the wheel. Reading the fence off `zero_dte_enabled` — as
    three call sites in `wheel.py` used to — meant parking 0DTE silently handed
    the wheel a mandate it has never been backtested on, and counted
    any leftover ETF shares against the wheel budget in the same move.

    So the fence is the floor, not the flag: `DEFAULT_ZERO_DTE_TICKERS` always
    applies, and the config list is unioned on top while the engines run. A
    manual ETF buy in the same account would otherwise reappear
    as wheel capital or collect unexpected covered calls.
    """
    from config import settings

    fence = set(DEFAULT_ZERO_DTE_TICKERS)
    if settings.zero_dte_enabled:
        fence |= {t.upper() for t in settings.zero_dte_ticker_list}
    return frozenset(fence)


@dataclass
class WheelCapital:
    """A point-in-time snapshot of wheel capital against its budget."""

    csp_collateral: float          # SUM(strike * 100 * contracts) over OPEN PUTs
    assigned_cost: float           # SUM(shares_held * avg_cost_basis)
    total: float                   # csp_collateral + assigned_cost
    budget: float                  # settings.wheel_max_capital
    remaining: float               # max(0.0, budget - total) — never negative
    per_position_cap: float        # budget * settings.wheel_max_position_pct
    over_budget: bool
    overage: float                 # max(0.0, total - budget)
    per_ticker: dict[str, float] = field(default_factory=dict)

    def __str__(self) -> str:
        state = f"OVER by ${self.overage:,.0f}" if self.over_budget else f"${self.remaining:,.0f} free"
        return (
            f"Wheel capital: ${self.total:,.0f} / ${self.budget:,.0f} ({state}) — "
            f"CSP collateral ${self.csp_collateral:,.0f}, assigned stock ${self.assigned_cost:,.0f}, "
            f"per-position cap ${self.per_position_cap:,.0f}"
        )


# ── Pure arithmetic (importable without a DB) ─────────────────────────────

def per_position_cap(budget: float, pct: float) -> float:
    """Maximum collateral a single CSP may consume.

    `pct` is a fraction of the wheel's own budget, NOT of Net Liquidation Value.
    The distinction matters: when the wheel is one slice of a larger account, NLV
    sizing would silently scale the position cap with money the wheel is not
    allowed to touch.
    """
    return max(0.0, budget * pct)


def max_affordable_strike(cap: float) -> float:
    """Highest strike whose collateral (strike x 100) fits inside `cap`.

    Rounded DOWN to `STRIKE_INCREMENT` above `STRIKE_INCREMENT_FLOOR`, because
    the scanner will not consider off-grid strikes there — reporting an
    unroundeded ceiling would promise strikes that are never offered.
    """
    if cap <= 0:
        return 0.0
    raw = cap / 100.0
    if raw <= STRIKE_INCREMENT_FLOOR:
        return raw
    return math.floor(raw / STRIKE_INCREMENT) * STRIKE_INCREMENT


def max_affordable_spot(cap: float) -> float:
    """Highest share price that can still yield an affordable CSP strike.

    The scanner only considers strikes in [spot * CSP_MONEYNESS_FLOOR, spot), so
    a stock priced above `max_affordable_strike / CSP_MONEYNESS_FLOOR` cannot
    produce a single strike inside the cap. Used as a pre-filter by the screener
    and by `_csp_eligibility` to avoid burning an option-chain fetch on a name
    that provably cannot fit.
    """
    strike = max_affordable_strike(cap)
    if strike <= 0:
        return 0.0
    return strike / CSP_MONEYNESS_FLOOR


def check_affordable(
    capital: WheelCapital,
    strike: float,
    contracts: int,
    cash_ceiling: float,
) -> tuple[bool, str | None, str | None]:
    """Can we open this CSP? Returns (ok, skip_category, human_reason).

    Three independent limits, checked most-structural first so the recorded
    reason is the most informative one:
      1. per-position cap  — this trade is too big regardless of what is free
      2. remaining budget  — the wheel's own $50k slice is spent
      3. settled cash      — a cash account cannot secure it, budget or not

    (3) can bind before (2) even under budget: settled cash is real money and
    lags T+1 behind closes.
    """
    need = strike * 100 * contracts

    if need > capital.per_position_cap:
        return False, "position_cap", (
            f"${need:,.0f} collateral exceeds the ${capital.per_position_cap:,.0f} per-position cap"
        )

    if need > capital.remaining:
        return False, "budget_exhausted", (
            f"${need:,.0f} collateral exceeds ${capital.remaining:,.0f} left "
            f"of the ${capital.budget:,.0f} wheel budget"
        )

    if need > cash_ceiling:
        return False, "insufficient_cash", (
            f"${need:,.0f} collateral exceeds ${cash_ceiling:,.0f} of usable settled cash"
        )

    return True, None, None


# ── Ledger (DB) ───────────────────────────────────────────────────────────

async def get_wheel_capital(
    zero_dte_tickers: set[str] | frozenset[str] | None = None,
    budget: float | None = None,
    position_pct: float | None = None,
) -> WheelCapital:
    """Snapshot what the wheel currently consumes, against its budget.

    Two components:

    - **Open CSP collateral.** `strike * 100 * contracts` over OPEN PUTs. This is
      cash that IBKR has set aside and we cannot spend.
    - **Assigned stock, at GROSS cost basis.** `shares_held * avg_cost_basis`.

    The gross basis is deliberate and differs from `reporting/exposure.py`, which
    reports a *net* basis with the collected premium subtracted. Both are
    correct answers to different questions. Exposure asks "where is my
    breakeven" — premium legitimately lowers it. This asks "how much of the budget
    is unavailable" — and the full strike left the account at assignment. Netting
    the premium here would understate consumed capital and let the engine
    over-allocate. If you are about to make these two agree, don't.

    Assignment does not double-count: `positions.status` moves OPEN -> ASSIGNED
    at the same time the `underlyings` row appears, so the collateral leaves the
    first query exactly as the stock enters the second.

    Known over-count: mid-roll, a ticker can briefly hold two OPEN puts, so the
    ledger reads high for that window. Conservative in the safe direction —
    left alone rather than special-cased.
    """
    from config import settings
    from db.connection import db

    if zero_dte_tickers is None:
        zero_dte_tickers = (
            set(settings.zero_dte_ticker_list)
            if settings.zero_dte_enabled
            else set(DEFAULT_ZERO_DTE_TICKERS)
        )
    excluded = {t.upper() for t in zero_dte_tickers}

    if budget is None:
        budget = float(settings.wheel_max_capital)
    if position_pct is None:
        position_pct = float(settings.wheel_max_position_pct)

    csp_rows = await db.run_query(
        """
        SELECT ticker, COALESCE(SUM(strike_price * 100 * contracts), 0) AS collateral
        FROM positions
        WHERE status = 'OPEN' AND option_type = 'PUT'
        GROUP BY ticker
        """
    )
    share_rows = await db.run_query(
        "SELECT ticker, shares_held, avg_cost_basis FROM underlyings WHERE shares_held > 0"
    )

    # Filtering in Python rather than SQL: the exclusion set is three elements,
    # and keeping it out of the query means these stay parameter-free and
    # trivially cacheable.
    per_ticker: dict[str, float] = {}
    csp_collateral = 0.0
    for row in csp_rows or []:
        ticker = row["ticker"].upper()
        if ticker in excluded:
            continue
        amount = float(row["collateral"] or 0.0)
        csp_collateral += amount
        per_ticker[ticker] = per_ticker.get(ticker, 0.0) + amount

    assigned_cost = 0.0
    for row in share_rows or []:
        ticker = row["ticker"].upper()
        if ticker in excluded:
            continue
        amount = int(row["shares_held"]) * float(row["avg_cost_basis"] or 0.0)
        assigned_cost += amount
        per_ticker[ticker] = per_ticker.get(ticker, 0.0) + amount

    total = csp_collateral + assigned_cost

    return WheelCapital(
        csp_collateral=csp_collateral,
        assigned_cost=assigned_cost,
        total=total,
        budget=budget,
        remaining=max(0.0, budget - total),
        per_position_cap=per_position_cap(budget, position_pct),
        over_budget=total > budget,
        overage=max(0.0, total - budget),
        per_ticker=per_ticker,
    )


async def get_zero_dte_committed_today() -> float:
    """Collateral the 0DTE PUT engine has committed today.

    The wheel takes `SettledCash * 0.90` and 0DTE takes
    `(SettledCash - buffer) * 0.75` (`zero_dte.py:751-756`), each computed over
    the *full* balance with no knowledge of the other — together they claim more
    than the whole account. Nothing but timing and the SPY/QQQ/IWM ticker fence has
    been keeping them apart.

    Subtracting this from the wheel's cash ceiling makes the ceiling honest for
    the price of one indexed query. The budget is normally the
    binding constraint anyway, so this is belt-and-braces rather than the fix.
    """
    from datetime import date
    from db.connection import db

    rows = await db.run_query(
        """
        SELECT COALESCE(SUM(strike_price * 100 * quantity), 0) AS committed
        FROM zero_dte_log
        WHERE trade_date = $1 AND status = 'OPEN'
        """,
        date.today(),
    )
    return float(rows[0]["committed"]) if rows else 0.0
