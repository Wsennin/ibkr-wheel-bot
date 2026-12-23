"""
IBKR Gateway connection management using ib_insync.

Provides connection, disconnection, and a health-check method.

KEY INSIGHT: ib_insync.IB.connect() is a SYNCHRONOUS wrapper that
internally calls connectAsync() (a coroutine). When called from inside
an asyncio event loop, ib.connect() fails with "Cannot run event loop
while another loop is running" because it tries run_until_complete().

We WORK AROUND this by making connect() async and awaiting the
underlying connectAsync() coroutine directly. This lets asyncio
properly schedule the coroutine on the current event loop.
"""

import asyncio
import logging
from collections import deque

from ib_insync import IB

from config import settings

logger = logging.getLogger("system")

# Connection retry settings
IB_CONNECT_TIMEOUT = 120  # total seconds to keep trying (gateway auth can take 30s+)
IB_RETRY_BASE_DELAY = 2.0  # seconds

# Reconnect settings (for auto-recovery after unexpected disconnect)
IB_RECONNECT_BASE_DELAY = 5.0   # seconds — start slower than startup
IB_RECONNECT_MAX_DELAY = 120.0  # seconds — cap between reconnect attempts

# ── IBKR error-code classification ────────────────────────────────────────────
#
# Everything IBKR has to say about a rejected order or an unserviceable market
# data request arrives on `errorEvent` and nowhere else. Nothing subscribed to
# it, so `orderStatus.whyHeld` — which is empty for an outright rejection — was
# the only thing orders.py could report, and every rejection logged "unknown
# reason". A NaN spot price had no explanation at all.
#
# IBKR sends routine status chatter down the same channel as real errors, so it
# has to be classified or the log fills with "Market data farm connection is OK".
IB_STATUS_CODES = frozenset({
    1100, 1101, 1102,                     # connectivity lost / restored
    2103, 2104, 2105, 2106, 2107, 2108,   # market data farm status
    2119, 2158,                           # sec-def farm status
    2100, 2110, 2137,                     # account data replaced, connectivity, cancel warning
})

#: Market data problems — the reason a spot price comes back NaN.
IB_MARKET_DATA_CODES = frozenset({
    354,    # requested market data is not subscribed
    10089,  # requires additional market data subscription
    10090,  # part of requested market data is not subscribed
    10091,  # requires live market data subscription
    10197,  # no market data during competing live session
    162,    # historical market data service error
    200,    # no security definition found / ambiguous contract
})

#: Order-level failures worth surfacing as a rejection reason.
IB_ORDER_CODES = frozenset({
    201,    # order rejected — reason is in the message text
    202,    # order cancelled
    203,    # security not available or allowed for this account
    321,    # server error validating the order
    399,    # order message / warning
    10082,  # no trading permission for this instrument
    10147,  # order to cancel is not found
})

#: How many recent errors to retain for post-hoc diagnosis.
IB_ERROR_HISTORY = 200


class IBKRClient:
    """Wraps an ib_insync IB connection to the IB Gateway container.

    Usage from an async context:
        connected = await ibkr.connect()
        healthy = ibkr.health_check()  # sync
        ibkr.disconnect()              # sync
    """

    def __init__(self) -> None:
        self.ib = IB()
        self.ib.disconnectedEvent += self._on_disconnect
        self.ib.commissionReportEvent += self._on_commission_report
        self.ib.errorEvent += self._on_error
        self._reconnecting = False
        self._reconnect_count = 0
        self._commissions: dict[str, float] = {}  # execId → commission
        # reqId → (code, message, symbol). For an order, reqId IS the orderId,
        # which is how orders.py turns "unknown reason" into IBKR's own words.
        self._errors: dict[int, tuple[int, str, str]] = {}
        self._error_history: deque = deque(maxlen=IB_ERROR_HISTORY)

    def _on_disconnect(self) -> None:
        """Fired by ib_insync when the gateway connection drops."""
        logger.error("IBKR Gateway DISCONNECTED unexpectedly!")
        try:
            from notifier import notify, AlertLevel
            loop = asyncio.get_running_loop()
            loop.create_task(notify(
                "\U0001f534 IBKR Gateway DISCONNECTED \u2014 auto-reconnecting \u2026",
                AlertLevel.CRITICAL,
            ))
        except (RuntimeError, Exception):
            pass  # If notifier itself fails or no running loop, don't crash

        if not self._reconnecting:
            self._reconnecting = True
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(self._reconnect_loop())
            except RuntimeError:
                logger.error("No running event loop for reconnect — will not auto-reconnect.")

    async def _reconnect_loop(self) -> None:
        """
        Persistent reconnect loop with exponential backoff.

        Runs until the gateway accepts the connection. Never gives up —
        IBKR's daily reset window can last several minutes and the bot
        must survive multi-hour outages (e.g., weekend maintenance).
        """
        host = settings.ib_host
        port = settings.ib_port
        client_id = settings.effective_client_id
        delay = IB_RECONNECT_BASE_DELAY
        attempt = 0

        logger.info("Reconnect loop started — will retry until gateway is reachable.")

        while True:
            attempt += 1
            try:
                await self.ib.connectAsync(host, port, clientId=client_id, timeout=10)
                logger.info("Reconnected to IB Gateway successfully (attempt %d).", attempt)
                self.ib.reqMarketDataType(1)
                self._reconnect_count += 1
                self._reconnecting = False
                try:
                    from notifier import notify, AlertLevel
                    await notify(
                        f"\u2705 IBKR Gateway RECONNECTED (attempt {attempt}, "
                        f"reconnect #{self._reconnect_count})",
                        AlertLevel.INFO,
                    )
                except Exception:
                    pass
                return
            except ConnectionRefusedError:
                logger.warning(
                    "Reconnect attempt %d: connection refused. Retrying in %.0fs \u2026",
                    attempt, delay,
                )
            except TimeoutError:
                logger.warning(
                    "Reconnect attempt %d: timed out. Retrying in %.0fs \u2026",
                    attempt, delay,
                )
            except OSError as exc:
                logger.warning(
                    "Reconnect attempt %d: %s. Retrying in %.0fs \u2026",
                    attempt, exc, delay,
                )
            except Exception as exc:
                logger.error(
                    "Reconnect attempt %d failed: %s. Retrying in %.0fs \u2026",
                    attempt, exc, delay,
                )

            await asyncio.sleep(delay)
            delay = min(delay * 1.5, IB_RECONNECT_MAX_DELAY)

    async def connect(self) -> bool:
        """
        Connect to the IB Gateway asynchronously.

        Retries with exponential backoff if the gateway is not yet
        ready (it takes ~5 seconds after container start to log in).

        Returns True on success, False on failure.
        """
        host = settings.ib_host
        port = settings.ib_port
        client_id = settings.effective_client_id

        logger.info(
            "Connecting to IB Gateway at %s:%s (clientId=%d, timeout=%ds) ...",
            host, port, client_id, IB_CONNECT_TIMEOUT,
        )

        if not settings.ib_credentials_configured:
            logger.warning(
                "IBKR credentials not configured (IB_USER_ID/IB_PASSWORD are placeholders). "
                "Connection will likely fail."
            )

        deadline = asyncio.get_event_loop().time() + IB_CONNECT_TIMEOUT
        delay = IB_RETRY_BASE_DELAY
        attempt = 0

        while asyncio.get_event_loop().time() < deadline:
            attempt += 1
            try:
                await self.ib.connectAsync(host, port, clientId=client_id, timeout=10)
                logger.info("Connected to IB Gateway successfully (attempt %d).", attempt)
                # Market data type 1 = live streaming (subscription active).
                self.ib.reqMarketDataType(1)
                logger.info("Market data type set to LIVE (type 1).")
                return True
            except ConnectionRefusedError:
                logger.warning(
                    "IB Gateway not ready yet (attempt %d): connection refused. "
                    "Retrying in %.1fs ...", attempt, delay,
                )
            except TimeoutError:
                logger.warning(
                    "IB Gateway not ready yet (attempt %d): timed out. "
                    "Retrying in %.1fs ...", attempt, delay,
                )
            except OSError as exc:
                logger.warning(
                    "IB Gateway not ready yet (attempt %d): %s. "
                    "Retrying in %.1fs ...", attempt, exc, delay,
                )
            except Exception as exc:
                # Non-retryable error — log and give up
                logger.error("Failed to connect to IB Gateway: %s", exc)
                return False

            await asyncio.sleep(delay)
            delay = min(delay * 2, 15)  # exponential backoff, cap at 15s

        logger.error(
            "IB Gateway did not accept the connection within %d seconds. "
            "Check that the ib-gateway container is running and credentials are valid.",
            IB_CONNECT_TIMEOUT,
        )
        return False

    async def health_check(self) -> bool:
        """
        Verify the IB connection is alive by checking connected state
        and requesting managed accounts (async-safe).

        Returns True if the connection is healthy.
        """
        if not self.ib.isConnected():
            logger.error("IBKR health check: not connected.")
            return False
        try:
            accounts = self.ib.managedAccounts()
            logger.info("IBKR health check: OK (accounts: %s).", accounts)
            return True
        except Exception as exc:
            logger.error("IBKR health check FAILED: %s", exc)
            return False

    def _on_error(self, req_id, error_code, error_string, contract) -> None:
        """Record and log everything IBKR reports on `errorEvent`.

        Must never raise: this runs on the event loop's callback path, and an
        exception here would propagate into ib_insync's message dispatch.
        """
        try:
            symbol = getattr(contract, "symbol", "") or ""
            code = int(error_code) if error_code is not None else 0
            message = str(error_string or "").strip()

            if code in IB_STATUS_CODES:
                logger.debug("IBKR status %d: %s", code, message)
                return

            if not code and not message:
                return  # nothing to report; don't emit an empty warning

            # Keyed by reqId so the caller that made the request can resolve it.
            # Order errors arrive with reqId == orderId.
            if req_id is not None and req_id > 0:
                self._errors[req_id] = (code, message, symbol)
            self._error_history.append((req_id, code, message, symbol))

            where = f" [{symbol}]" if symbol else ""
            ref = f" reqId={req_id}" if req_id and req_id > 0 else ""

            if code in IB_MARKET_DATA_CODES:
                # The direct cause of "Cannot get price for X — skipping".
                logger.warning(
                    "IBKR market data error %d%s%s: %s", code, where, ref, message,
                )
            elif code in IB_ORDER_CODES:
                logger.error(
                    "IBKR order error %d%s%s: %s", code, where, ref, message,
                )
            else:
                logger.warning(
                    "IBKR error %d%s%s: %s", code, where, ref, message,
                )
        except Exception:  # pragma: no cover — defensive, never break dispatch
            logger.debug("errorEvent handler failed", exc_info=True)

    def get_error(self, req_id: int, consume: bool = True) -> tuple[int, str, str] | None:
        """Return `(code, message, symbol)` IBKR reported for `req_id`, if any.

        `consume=True` removes it, so a later unrelated failure on a recycled
        orderId cannot be misreported as the reason for this one.
        """
        if consume:
            return self._errors.pop(req_id, None)
        return self._errors.get(req_id)

    def describe_error(self, req_id: int, consume: bool = True) -> str | None:
        """Human-readable rejection reason for `req_id`, or None if IBKR was silent."""
        err = self.get_error(req_id, consume=consume)
        if not err:
            return None
        code, message, _ = err
        return f"[{code}] {message}" if message else f"IBKR error {code}"

    def recent_errors(self, limit: int = 20) -> list[tuple]:
        """Last `limit` errors as `(req_id, code, message, symbol)`, newest last."""
        return list(self._error_history)[-limit:]

    def last_market_data_error(self, symbol: str) -> str | None:
        """Most recent market-data complaint for `symbol`, newest first.

        `reqTickersAsync` owns its reqIds internally, so a NaN spot price cannot
        be joined back to an error by id — the symbol is the only handle the
        caller has. Read-only: the entry stays for any other caller that also
        failed on this symbol in the same cycle.
        """
        for _, code, message, sym in reversed(self._error_history):
            if sym == symbol and code in IB_MARKET_DATA_CODES:
                return f"[{code}] {message}" if message else f"IBKR error {code}"
        return None

    def _on_commission_report(self, trade, fill, commission) -> None:
        """Capture IBKR commission from CommissionReport event."""
        self._commissions[commission.execId] = float(commission.commission)

    async def get_commission(self, exec_id: str, timeout: float = 2.0) -> float:
        """
        Wait briefly for the commission report to arrive after a fill.
        Returns the commission amount, or 0.0 if not received within timeout.
        """
        deadline = asyncio.get_event_loop().time() + timeout
        while asyncio.get_event_loop().time() < deadline:
            if exec_id in self._commissions:
                return self._commissions.pop(exec_id)
            await asyncio.sleep(0.1)
        return 0.0

    @staticmethod
    def _get_account_value(account_values, tag: str, currencies=("USD", "BASE")) -> float:
        """
        Find an account value tag across multiple currencies.

        Tries each currency in order (default: USD first, then BASE for paper accounts).
        Returns the first non-zero value found, or 0.0 if not found.
        """
        for currency in currencies:
            for av in account_values:
                if av.tag == tag and av.currency == currency:
                    value = float(av.value)
                    if value > 0:
                        return value
        return 0.0

    async def get_settled_cash(self) -> float:
        """
        Get settled cash available for new trades (T+1 aware).
        Uses 'SettledCash' from account summary, NOT NetLiquidation or BuyingPower.
        """
        account_values = await self.ib.accountSummaryAsync()

        # Tier 1: SettledCash (T+1 aware) — first USD, then BASE
        settled = self._get_account_value(account_values, "SettledCash")
        if settled > 0:
            logger.info("Settled cash (T+1 aware): $%.2f", settled)
            return settled

        # Tier 2: FullAvailableFunds fallback
        available = self._get_account_value(account_values, "FullAvailableFunds")
        if available > 0:
            logger.info("FullAvailableFunds (fallback): $%.2f", available)
            return available

        # Tier 3: CashBalance (may include unsettled funds)
        cash = self._get_account_value(account_values, "CashBalance")
        if cash > 0:
            logger.warning("Using CashBalance (may include unsettled): $%.2f", cash)
            return cash

        logger.error("Could not determine settled cash.")
        return 0.0

    def disconnect(self) -> None:
        """Disconnect from the IB Gateway."""
        if self.ib.isConnected():
            self.ib.disconnect()
            logger.info("Disconnected from IB Gateway.")
        else:
            logger.info("IB Gateway was already disconnected.")


# Singleton instance
ibkr = IBKRClient()
