"""
Configuration loader using pydantic-settings.

Reads all configuration from environment variables
(set via docker-compose or .env file).
"""

import json
import logging
import re
from datetime import date
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import field_validator

logger = logging.getLogger(__name__)

_TIME_RE = re.compile(r"^\d{1,2}:\d{2}$")

#: Today's parsed screener output, keyed by ISO date. `[]` records a miss so a
#: absent or unparseable file is not re-read every cycle. Keyed by date so it
#: self-expires when the screener writes tomorrow's file.
_SCREENING_CACHE: dict[str, list[dict]] = {}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        # .env is shared with docker-compose, which has keys of its own.
        extra="ignore",
    )

    # --- Interactive Brokers ---
    ib_user_id: str = ""
    ib_password: str = ""
    ib_host: str = "ib-gateway"
    ib_port: int = 4004
    ib_client_id: int = 1

    @property
    def effective_client_id(self) -> int:
        """
        Fixed client ID so that reconnections properly replace stale sessions.
        Using a random ID causes 'competing live session' errors because IBKR
        sees the old (stale) and new (random) IDs as two different clients.
        """
        return self.ib_client_id

    # --- PostgreSQL ---
    db_host: str = "postgres-db"
    db_port: int = 5432
    db_user: str = "wheel_admin"
    db_password: str = ""
    db_name: str = "wheel_state"

    # --- Wheel Strategy Parameters ---
    watchlist: str = "AAPL,MSFT,AMD,NVDA,SPY"
    dynamic_tickers_enabled: bool = True  # False = fall back to hardcoded watchlist
    target_dte_min: int = 25
    target_dte_max: int = 45
    target_delta_csp: float = 0.27
    target_delta_cc: float = 0.20
    min_premium: float = 0.50
    max_positions: int = 6
    earnings_blackout_days: int = 21
    loop_interval_seconds: int = 300
    cash_reserve_pct: float = 0.10
    roll_dte_threshold: int = 7
    profit_close_pct: float = 0.50
    order_max_retries: int = 3
    order_slippage_step: float = 0.01   # absolute floor per retry ($)
    order_slippage_pct: float = 0.005     # percentage of mid per retry (0.5%)
    # Total concession across the whole retry ladder, as max(absolute, % of base).
    # These MUST be paired: `order_slippage_step` scales with the premium
    # (0.5% of base), so an absolute-only cap silently disables retries on
    # expensive contracts — a $100 premium steps $0.50 and blows a $0.10 cap on
    # the first retry, leaving one attempt at the bid. The percentage arm
    # keeps the ladder proportional to what the step actually costs.
    order_max_slippage: float = 0.10      # absolute floor for the total ladder ($)
    order_max_slippage_pct: float = 0.02  # or 2% of base price, whichever is larger
    etf_list: str = "SPY,QQQ,IWM,DIA,XLF,XLE,XLK,GLD,SLV,TLT,HYG,EEM,VXX"

    # --- Wheel capital budget ---
    #
    # The wheel's hard capital allocation: open CSP collateral plus assigned
    # stock may not exceed `wheel_max_capital`. See strategy/wheel_capital.py.
    #
    # `wheel_max_capital` lives HERE AND ONLY HERE — deliberately not in
    # self_improving/params_schema.json. The screener reads that schema directly
    # and the bridge applies it over settings at startup, so a param present in
    # the schema silently overrides .env; putting a risk boundary there would let
    # the optimizer raise the account's hard cap. `_schema_param` falls through
    # to getattr(settings, ...), so the screener still reads this correctly.
    # Mirrors of self_improving/params_schema.json entries the engine reads
    # directly. The bridge overwrites these at startup; they exist here so the
    # attribute is present BEFORE the bridge runs and so the screener's
    # `_schema_param` fallback cannot silently disagree with the engine.
    # Keep the values in step with the schema — tests/unit/test_param_consistency.py
    # pins the risk-critical ones.
    wheel_min_stock_price: float = 10.0
    wheel_max_stock_price: float = 134.0
    # Contract-level liquidity, enforced in scanner.py at the real strike.
    # These were in the schema but read by no code; the screener's ticker-level
    # leaderboard filter stood in for them, which is a popularity rank rather
    # than a measure of whether one contract can be entered and exited cheaply.
    wheel_max_bid_ask_spread_pct: float = 0.10
    wheel_min_open_interest: int = 100

    wheel_max_capital: float = 50_000.0
    # Fraction of `wheel_max_capital` (NOT of NLV) any single CSP may consume.
    # 0.25 => $12,500 => max strike $125 => ~4 concurrent positions.
    wheel_max_position_pct: float = 0.25
    # Bounds the option-chain fetches the ranked CSP selection may issue per
    # cycle. Ranked selection must price every eligible candidate before it can
    # choose, unlike the old greedy loop which stopped at the first affordable
    # one; this is what keeps that affordable.
    wheel_max_scans_per_cycle: int = 8
    # Per-ticker ceiling on a chain scan. Mirrors zero_dte_ibkr_request_timeout:
    # a hung IBKR chain request must not stall the 5-minute cycle.
    wheel_scan_timeout: float = 45.0
    # Kill switch: False restores pre-budget behaviour without a code change.
    wheel_budget_enforced: bool = True
    # Accept a CSP strike only if its delta is within this of target_delta_csp.
    # The scanner picks the strike nearest the target with no floor or ceiling,
    # which was tolerable on mega-caps but is not on the sub-$134 names a $50k
    # budget forces: the $5 strike grid over a 7%-wide moneyness band often
    # leaves a single eligible strike, whose delta can be far off target.
    wheel_delta_tolerance: float = 0.12

    # --- 0DTE Strategy Parameters ---
    # Off by default: both 0DTE engines lost their case in paper trading (the
    # PUT engine showed a negative edge, and the CC engine exists only to work
    # off its assignments). The code, tests and tables are kept for reference.
    # This flag is the whole switch: ZERO_DTE_ENABLED=true and a restart.
    zero_dte_enabled: bool = False
    zero_dte_tickers: str = "SPY,QQQ,IWM"
    zero_dte_delta: float = 0.10
    zero_dte_max_gap_pct: float = 0.75
    zero_dte_gap_check_enabled: bool = False
    zero_dte_hard_exit_time: str = "15:45"
    zero_dte_entry_delay_minutes: int = 5
    zero_dte_profit_target_pct: float = 0.75
    zero_dte_stop_loss_enabled: bool = False
    zero_dte_stop_loss_pct: float = 0.75     # Ignored when stop_loss_enabled=False
    zero_dte_loop_interval_seconds: int = 60
    zero_dte_min_premium: float = 0.10
    zero_dte_latest_entry_time: str = "11:00"  # Skip entry if bot starts after this ET
    zero_dte_exit_slippage_step: float = 0.05
    zero_dte_exit_wait_seconds: int = 15
    zero_dte_entry_max_attempts: int = 3
    zero_dte_entry_slippage_step: float = 0.01
    zero_dte_stop_loss_market_fallback: bool = True
    zero_dte_cash_buffer_pct: float = 0.10
    zero_dte_cash_buffer_min: int = 5000
    zero_dte_available_pct: float = 0.75
    zero_dte_trend_filter_enabled: bool = True  # skip PUT entries when SPY < SMA
    zero_dte_trend_filter_sma_period: int = 20   # SMA period for trend filter
    # Hard deadline on any single IBKR request made while scanning a chain.
    # ib_insync's *Async calls have no client-side timeout — if the gateway
    # accepts a request and never answers, the await never returns and the
    # engine task hangs forever. Generous enough
    # that a slow-but-alive gateway still completes; short enough that a cycle
    # cannot stall past its own interval.
    zero_dte_ibkr_request_timeout: float = 30.0
    # Watchdog: restart a 0DTE engine that has not advanced its loop in this
    # long. Must stay well above zero_dte_loop_interval_seconds (60) — the
    # market-closed branch also sleeps 60s per pass, so anything near that
    # would restart a perfectly healthy idle engine.
    zero_dte_watchdog_stall_seconds: int = 300

    # --- Display ---
    # IANA timezone for log timestamps and Telegram messages. Trading logic
    # always uses US/Eastern regardless of this setting.
    local_timezone: str = "America/New_York"

    # --- Execution Mode ---
    sandbox_mode: bool = True  # True = paper trading: cross spread for fills

    # --- Telegram Notifications ---
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    @property
    def watchlist_tickers(self) -> list[str]:
        """Parse comma-separated watchlist into a list."""
        return [t.strip().upper() for t in self.watchlist.split(",") if t.strip()]

    def _load_screening(self) -> list[dict] | None:
        """Today's screener `selected` entries, or None to use the fallback.

        Memoised per day. Both `wheel_tickers` and `wheel_ticker_prices` are
        properties read once per 5-minute cycle; without the memo the same JSON
        would be opened and parsed twice a cycle for no benefit.
        """
        today = date.today().isoformat()
        cached = _SCREENING_CACHE.get(today)
        if cached is not None:
            return cached or None

        screening_dir = Path(__file__).parent / "screening_logs"
        screening_file = screening_dir / f"ticker_screening_{today}.json"

        if not screening_file.exists():
            logger.warning(
                "No screener output for today (%s) — falling back to hardcoded watchlist.",
                today,
            )
            _SCREENING_CACHE[today] = []
            return None

        try:
            data = json.loads(screening_file.read_text())
            selected = data.get("selected", [])
            if not selected:
                raise ValueError("Empty selected list in screener output")
            logger.info(
                "Dynamic watchlist loaded: %d tickers from %s.",
                len(selected), screening_file.name,
            )
            _SCREENING_CACHE[today] = selected
            return selected
        except Exception as exc:
            logger.error(
                "Failed to load screener output (%s): %s — falling back to hardcoded watchlist.",
                screening_file, exc,
            )
            _SCREENING_CACHE[today] = []
            return None

    @property
    def wheel_tickers(self) -> list[str]:
        """
        Active watchlist for the wheel engine.

        When dynamic_tickers_enabled=True, loads today's screener output
        from screening_logs/. Falls back to the hardcoded watchlist if:
        - Dynamic tickers are disabled
        - Today's screener file doesn't exist or is empty
        - The file can't be parsed
        """
        if not self.dynamic_tickers_enabled:
            return self.watchlist_tickers

        selected = self._load_screening()
        if selected is None:
            return self.watchlist_tickers
        return [s["ticker"] for s in selected]

    @property
    def wheel_ticker_prices(self) -> dict[str, float]:
        """Last known share price per screener ticker, `{TICKER: price}`.

        Lets `_csp_eligibility` reject a name that provably cannot fit the
        per-position cap BEFORE the scanner spends an option-chain fetch on it.

        Advisory only. It is yesterday-or-older yfinance data and has been seen
        to disagree sharply with IBKR, so the authoritative affordability check
        stays on the actual strike the scanner returns. Tickers missing from this
        map are NOT excluded — including everything on the fallback-watchlist
        path, so they still reach the check on the real strike.
        """
        if not self.dynamic_tickers_enabled:
            return {}

        selected = self._load_screening()
        if selected is None:
            return {}

        prices: dict[str, float] = {}
        for entry in selected:
            price = entry.get("price")
            if price:
                prices[entry["ticker"].upper()] = float(price)
        return prices

    @property
    def zero_dte_ticker_list(self) -> list[str]:
        """Parse comma-separated 0DTE tickers into a list."""
        return [t.strip().upper() for t in self.zero_dte_tickers.split(",") if t.strip()]

    @property
    def etf_tickers(self) -> set[str]:
        """Parse ETF list into a set for fast lookup."""
        return {t.strip().upper() for t in self.etf_list.split(",") if t.strip()}

    @property
    def database_url(self) -> str:
        """Build asyncpg-compatible DSN."""
        return (
            f"postgresql://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )

    @property
    def ib_credentials_configured(self) -> bool:
        """Check if IBKR credentials have been set (not placeholder)."""
        return bool(self.ib_user_id) and self.ib_user_id != "your_paper_username"

    @field_validator("zero_dte_hard_exit_time", "zero_dte_latest_entry_time",
                     mode="before")
    @classmethod
    def _validate_time_format(cls, v: str) -> str:
        if not v or not _TIME_RE.match(v):
            raise ValueError(
                f"Invalid time format '{v}' — expected HH:MM (e.g., '15:45')"
            )
        return v


settings = Settings()
