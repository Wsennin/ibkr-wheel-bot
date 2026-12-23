"""
Shared utility functions for the trading strategy.

Consolidates duplicated patterns:
- _wait_for_fill — order fill polling with dual-check (status + filled quantity)
- _wait_for_greeks — wait for greeks to populate on ticker data
- ibkr_request — bound an ib_insync call that would otherwise hang forever
- create_ssl_session — HTTP session factory with certifi SSL context
"""

import asyncio
import logging
import ssl

import aiohttp

from config import settings

logger = logging.getLogger("wheel.utils")

ORDER_FILL_TIMEOUT = 60  # seconds

# ── Cached SSL Context ────────────────────────────────────────────────────────

_ssl_ctx: ssl.SSLContext | None = None


def _get_ssl_context() -> ssl.SSLContext:
    """
    Create or retrieve a cached SSL context with certifi CA bundle.
    Falls back to default SSL context if certifi is unavailable.
    """
    global _ssl_ctx
    if _ssl_ctx is None:
        try:
            import certifi
            _ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            _ssl_ctx = ssl.create_default_context()
    return _ssl_ctx


async def create_ssl_session() -> aiohttp.ClientSession:
    """Create an aiohttp ClientSession with SSL context configured."""
    connector = aiohttp.TCPConnector(ssl=_get_ssl_context())
    return aiohttp.ClientSession(connector=connector)


# ── Option Chain Building ─────────────────────────────────────────────────────


async def build_chain_map(ticker: str):
    """
    Qualify a stock and fetch its option chains from IBKR.

    Returns a tuple of (stock, exp_strikes_map, sorted_expirations) where:
    - stock: qualified Stock contract
    - exp_strikes_map: dict[str, set[float]] — expiration -> valid strikes
    - sorted_expirations: sorted list of all available expiration strings

    Uses SMART exchange first for standard strike increments, falling back
    to other exchanges for expirations not present on SMART.
    """
    from ib_insync import Stock
    from ibkr.client import ibkr

    stock = Stock(ticker, "SMART", "USD")
    await ibkr.ib.qualifyContractsAsync(stock)

    chains = await ibkr.ib.reqSecDefOptParamsAsync(stock.symbol, "", stock.secType, stock.conId)
    if not chains:
        return stock, {}, []

    exp_strikes_map: dict[str, set[float]] = {}
    all_expirations: set[str] = set()

    smart_chains = [c for c in chains if c.exchange == "SMART"]
    other_chains = [c for c in chains if c.exchange != "SMART"]

    # First pass: SMART chain strikes (standard increments)
    for c in smart_chains:
        for exp in c.expirations:
            all_expirations.add(exp)
            if exp not in exp_strikes_map:
                exp_strikes_map[exp] = set()
            exp_strikes_map[exp].update(c.strikes)

    # Second pass: other exchanges only for expirations not on SMART
    for c in other_chains:
        for exp in c.expirations:
            all_expirations.add(exp)
            if exp not in exp_strikes_map:
                exp_strikes_map[exp] = set()
                exp_strikes_map[exp].update(c.strikes)

    return stock, exp_strikes_map, sorted(all_expirations)


# ── Order Fill Helpers ────────────────────────────────────────────────────────


async def wait_for_fill(trade, timeout: float = ORDER_FILL_TIMEOUT) -> bool:
    """
    Wait for an order to fill, with timeout.

    Uses a dual-check pattern:
    1. trade.orderStatus.status == "Filled"
    2. trade.orderStatus.filled > 0

    ib_insync can fail to parse order status callbacks from IBKR,
    leaving the status string as "Submitted" while filled quantity
    increments. Both conditions independently indicate a fill.

    Returns True if filled, False if cancelled/inactive/timed out.
    """
    elapsed = 0.0
    step = 1.0
    while elapsed < timeout:
        if trade.orderStatus.status == "Filled":
            return True
        if trade.orderStatus.filled > 0:
            return True
        if trade.orderStatus.status in ("Cancelled", "Inactive", "ApiCancelled"):
            return False
        await asyncio.sleep(step)
        elapsed += step
    return trade.orderStatus.status == "Filled" or trade.orderStatus.filled > 0


async def wait_for_greeks(tickers, timeout: float = 3.0) -> None:
    """Wait briefly for greeks to populate on ticker data."""
    elapsed = 0.0
    step = 0.2
    while elapsed < timeout:
        if all((t.modelGreeks or t.bidGreeks) for t in tickers if t.bid and t.bid > 0):
            return
        await asyncio.sleep(step)
        elapsed += step


async def ibkr_request(awaitable, what: str, timeout: float | None = None):
    """Await an IBKR request under a hard deadline.

    ib_insync's ``*Async`` methods carry no client-side timeout. If the gateway
    accepts a request and then never answers, the await simply never returns.
    That is worse here than a crash: the 0DTE engines run as asyncio tasks
    supervised by ``add_done_callback``, and a task that hangs never *finishes*,
    so the callback never fires and the auto-restart never triggers. The engine
    goes silent while holding open positions — no profit target, no stop loss,
    no hard exit.

    Raises ``asyncio.TimeoutError`` on expiry. Scanners catch it at their top
    level and skip that ticker for the cycle, which is the safe outcome: a
    missed entry costs nothing, an unmonitored position can cost a lot.
    """
    if timeout is None:
        timeout = getattr(settings, "zero_dte_ibkr_request_timeout", 30.0)
    try:
        return await asyncio.wait_for(awaitable, timeout=timeout)
    except asyncio.TimeoutError:
        logger.error(
            "IBKR request timed out after %.0fs: %s — abandoning it so the "
            "engine keeps cycling instead of hanging silently.",
            timeout, what,
        )
        raise


# ── Sandbox Execution Helpers ─────────────────────────────────────────────────

def sandbox_sell_price(bid: float, mid: float, sandbox: bool) -> float:
    """Return the starting limit price for a SELL order.

    Paper trading (sandbox=True): cross the spread → sell at the bid.
    Live trading (sandbox=False): use mid for price improvement.

    This avoids unfilled limit orders that sit at the midpoint waiting
    for the market to move to our price — the IBKR paper simulator has
    no market makers to step in and meet us halfway.
    """
    return bid if sandbox else mid


def sandbox_buy_price(ask: float, mid: float, sandbox: bool) -> float:
    """Return the starting limit price for a BUY order.

    Paper trading (sandbox=True): cross the spread → buy at the ask.
    Live trading (sandbox=False): use mid for price improvement.
    """
    return ask if sandbox else mid


# ── Engine Heartbeat ──────────────────────────────────────────────────────────


async def upsert_heartbeat(engine: str, status: str = "OK") -> None:
    """Record a liveness beat for `engine` (the only
    per-engine liveness signal — see db/schema.sql `heartbeat` table).

    Must never raise: a heartbeat write failing is not allowed to break a
    trading cycle, so any error is swallowed and logged at debug level.
    """
    try:
        from db.connection import db
        await db.execute(
            """
            INSERT INTO heartbeat (engine, last_beat, status)
            VALUES ($1, NOW(), $2)
            ON CONFLICT (engine) DO UPDATE
                SET last_beat = NOW(), status = EXCLUDED.status
            """,
            engine, status,
        )
    except Exception:
        logger.debug("Heartbeat upsert failed for engine=%s", engine, exc_info=True)
