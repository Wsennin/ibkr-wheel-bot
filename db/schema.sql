-- ============================================================================
-- Wheel Trading Bot — PostgreSQL Schema
-- ============================================================================

-- Positions: tracks every option position opened by the bot
CREATE TABLE IF NOT EXISTS positions (
    id              SERIAL PRIMARY KEY,
    ticker          VARCHAR(10)     NOT NULL,
    option_type     VARCHAR(4)      NOT NULL CHECK (option_type IN ('PUT', 'CALL')),
    action          VARCHAR(20)     NOT NULL CHECK (action IN ('SELL_TO_OPEN', 'BUY_TO_CLOSE', 'BUY_TO_OPEN', 'SELL_TO_CLOSE')),
    strike_price    NUMERIC(10, 2)  NOT NULL,
    expiration      DATE            NOT NULL,
    contracts       INTEGER         NOT NULL DEFAULT 1,
    premium_received NUMERIC(10, 2) NOT NULL DEFAULT 0,
    premium_paid    NUMERIC(10, 2)  NOT NULL DEFAULT 0,
    status          VARCHAR(20)     NOT NULL DEFAULT 'OPEN'
                        CHECK (status IN ('OPEN', 'CLOSED', 'EXPIRED', 'ASSIGNED', 'EXERCISED')),
    ib_contract_id  INTEGER,
    opened_at       TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    closed_at       TIMESTAMPTZ,
    notes           TEXT
);

-- Underlying holdings: tracks shares acquired via assignment
CREATE TABLE IF NOT EXISTS underlyings (
    id              SERIAL PRIMARY KEY,
    ticker          VARCHAR(10)     NOT NULL UNIQUE,
    shares_held     INTEGER         NOT NULL DEFAULT 0,
    avg_cost_basis  NUMERIC(10, 2)  NOT NULL DEFAULT 0,
    last_updated    TIMESTAMPTZ     NOT NULL DEFAULT NOW()
);

-- Trade log: every event in the wheel lifecycle
CREATE TABLE IF NOT EXISTS trade_log (
    id              SERIAL PRIMARY KEY,
    position_id     INTEGER REFERENCES positions(id) ON DELETE SET NULL,
    ticker          VARCHAR(10)     NOT NULL,
    event_type      VARCHAR(20)     NOT NULL
                        CHECK (event_type IN (
                            'CSP_SOLD', 'CSP_CLOSED', 'CSP_EXPIRED', 'CSP_ASSIGNED',
                            'CC_SOLD', 'CC_CLOSED', 'CC_EXPIRED', 'CC_EXERCISED',
                            'ORDER_FILLED', 'ORDER_REJECTED', 'ORDER_CANCELLED',
                            'ERROR', 'INFO'
                        )),
    details         JSONB,
    created_at      TIMESTAMPTZ     NOT NULL DEFAULT NOW()
);

-- Portfolio snapshots: periodic account value records
CREATE TABLE IF NOT EXISTS portfolio_snapshots (
    id              SERIAL PRIMARY KEY,
    cash_balance    NUMERIC(12, 2)  NOT NULL,
    net_liquidation NUMERIC(12, 2)  NOT NULL,
    buying_power    NUMERIC(12, 2)  NOT NULL,
    total_premium_collected NUMERIC(12, 2) NOT NULL DEFAULT 0,
    recorded_at     TIMESTAMPTZ     NOT NULL DEFAULT NOW()
);

-- Earnings blacklist: tickers with upcoming earnings (21-day window)
CREATE TABLE IF NOT EXISTS earnings_blacklist (
    id              SERIAL PRIMARY KEY,
    ticker          VARCHAR(10)     NOT NULL,
    earnings_date   DATE            NOT NULL,
    created_at      TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    UNIQUE (ticker, earnings_date)
);

-- Campaigns: tracks the full wheel cycle for a ticker including roll debits
CREATE TABLE IF NOT EXISTS campaigns (
    id              SERIAL PRIMARY KEY,
    ticker          VARCHAR(10)     NOT NULL,
    status          VARCHAR(20)     NOT NULL DEFAULT 'ACTIVE'
                        CHECK (status IN ('ACTIVE', 'ROLL_IN_PROGRESS', 'COMPLETED', 'ABANDONED')),
    total_premium_received NUMERIC(10, 2) NOT NULL DEFAULT 0,
    total_roll_debits      NUMERIC(10, 2) NOT NULL DEFAULT 0,
    total_commissions      NUMERIC(10, 2) NOT NULL DEFAULT 0,
    assigned_strike NUMERIC(10, 2),
    pending_roll_type VARCHAR(4),
    pending_roll_ticker VARCHAR(10),
    started_at      TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    completed_at    TIMESTAMPTZ,
    notes           TEXT
);

-- Link positions to campaigns
-- (ALTER TABLE to add column if it doesn't exist is not idempotent in plain SQL,
--  so we use a DO block)
DO $$ BEGIN
    ALTER TABLE positions ADD COLUMN campaign_id INTEGER REFERENCES campaigns(id);
EXCEPTION
    WHEN duplicate_column THEN NULL;
END $$;

-- close_cost tracks the total BTC cost when a campaign is closed via profit-take
-- (as opposed to defensive roll debits tracked in total_roll_debits)
DO $$ BEGIN
    ALTER TABLE campaigns ADD COLUMN close_cost NUMERIC(10, 2) NOT NULL DEFAULT 0;
EXCEPTION
    WHEN duplicate_column THEN NULL;
END $$;

DO $$ BEGIN
    ALTER TABLE campaigns ADD COLUMN total_commissions NUMERIC(10, 2) NOT NULL DEFAULT 0;
EXCEPTION
    WHEN duplicate_column THEN NULL;
END $$;

-- Indexes for common queries
CREATE INDEX IF NOT EXISTS idx_positions_status      ON positions(status);
CREATE INDEX IF NOT EXISTS idx_positions_ticker       ON positions(ticker);
CREATE INDEX IF NOT EXISTS idx_trade_log_event_type   ON trade_log(event_type);
CREATE INDEX IF NOT EXISTS idx_trade_log_created_at   ON trade_log(created_at);
CREATE INDEX IF NOT EXISTS idx_blacklist_ticker       ON earnings_blacklist(ticker);
CREATE INDEX IF NOT EXISTS idx_underlyings_ticker     ON underlyings(ticker);
CREATE INDEX IF NOT EXISTS idx_campaigns_ticker        ON campaigns(ticker);
CREATE INDEX IF NOT EXISTS idx_campaigns_status        ON campaigns(status);
CREATE INDEX IF NOT EXISTS idx_positions_campaign_id   ON positions(campaign_id);

-- 0DTE trading log: tracks daily zero-DTE trades separately from wheel campaigns
CREATE TABLE IF NOT EXISTS zero_dte_log (
    id              SERIAL PRIMARY KEY,
    trade_date      DATE            NOT NULL,
    ticker          VARCHAR(10)     NOT NULL,
    gap_percent     NUMERIC(6, 3),
    status          VARCHAR(20)     NOT NULL
                        CHECK (status IN ('SKIPPED', 'RESTRICTED', 'OPEN', 'PROFIT_TAKEN', 'EOD_CLOSED', 'FAILED', 'STOP_LOSS', 'ASSIGNED')),
    entry_premium   NUMERIC(8, 4),
    exit_premium    NUMERIC(8, 4),
    strike_price    NUMERIC(10, 2),
    delta_at_entry  NUMERIC(6, 4),
    pnl             NUMERIC(10, 2),
    opened_at       TIMESTAMPTZ,
    closed_at       TIMESTAMPTZ,
    notes           TEXT,
    UNIQUE (trade_date, ticker, strike_price)
);

-- Track contract quantity per ticker (default 1, shared contract across legs)
DO $$ BEGIN
    ALTER TABLE zero_dte_log ADD COLUMN quantity INT NOT NULL DEFAULT 1;
EXCEPTION
    WHEN duplicate_column THEN NULL;
END $$;

CREATE INDEX IF NOT EXISTS idx_zero_dte_log_date   ON zero_dte_log(trade_date);
CREATE INDEX IF NOT EXISTS idx_zero_dte_log_ticker ON zero_dte_log(ticker);
CREATE INDEX IF NOT EXISTS idx_zero_dte_log_status ON zero_dte_log(status);

-- 0DTE Covered Call log: tracks daily zero-DTE covered call trades
CREATE TABLE IF NOT EXISTS zero_dte_cc_log (
    id              SERIAL PRIMARY KEY,
    trade_date      DATE            NOT NULL,
    ticker          VARCHAR(10)     NOT NULL,
    status          VARCHAR(20)     NOT NULL
                        CHECK (status IN ('SKIPPED', 'RESTRICTED', 'OPEN', 'PROFIT_TAKEN', 'EOD_CLOSED', 'FAILED', 'FROZEN', 'STOP_LOSS', 'ASSIGNED', 'EXERCISED')),
    entry_premium   NUMERIC(8, 4),
    exit_premium    NUMERIC(8, 4),
    strike_price    NUMERIC(10, 2),
    delta_at_entry  NUMERIC(6, 4),
    cost_basis      NUMERIC(10, 2),
    pnl             NUMERIC(10, 2),
    opened_at       TIMESTAMPTZ,
    closed_at       TIMESTAMPTZ,
    notes           TEXT,
    commission      NUMERIC(10, 2) NOT NULL DEFAULT 0,
    quantity        INT NOT NULL DEFAULT 1,
    UNIQUE (trade_date, ticker, strike_price)
);

-- Add FROZEN status for 0DTE ghost positions that require manual intervention
DO $$ BEGIN
    ALTER TABLE zero_dte_log DROP CONSTRAINT IF EXISTS zero_dte_log_status_check;
    ALTER TABLE zero_dte_log ADD CONSTRAINT zero_dte_log_status_check
        CHECK (status IN ('SKIPPED', 'RESTRICTED', 'OPEN', 'PROFIT_TAKEN', 'EOD_CLOSED', 'FAILED', 'FROZEN', 'STOP_LOSS', 'ASSIGNED'));
EXCEPTION
    WHEN undefined_table THEN NULL;
END $$;

-- Track IBKR commissions per 0DTE trade
DO $$ BEGIN
    ALTER TABLE zero_dte_log ADD COLUMN commission NUMERIC(10, 2) NOT NULL DEFAULT 0;
EXCEPTION
    WHEN duplicate_column THEN NULL;
END $$;

-- Migration: change unique constraint from (trade_date, ticker) to (trade_date, ticker, strike_price)
-- so multi-strike entries per ticker per day are supported.
DO $$ BEGIN
    ALTER TABLE zero_dte_log DROP CONSTRAINT IF EXISTS zero_dte_log_trade_date_ticker_key;
END $$;
DO $$ BEGIN
    ALTER TABLE zero_dte_log ADD CONSTRAINT zero_dte_log_trade_date_ticker_strike_price_key
        UNIQUE (trade_date, ticker, strike_price);
EXCEPTION
    WHEN duplicate_table THEN NULL;
    WHEN duplicate_object THEN NULL;
END $$;

-- Ex-dividend lockout: prevents immediately re-selling CC after defensive close
DO $$ BEGIN
    ALTER TABLE underlyings ADD COLUMN ex_div_lockout DATE;
EXCEPTION
    WHEN duplicate_column THEN NULL;
END $$;

-- Add FROZEN status for 0DTE CC ghost positions that require manual intervention
DO $$ BEGIN
    ALTER TABLE zero_dte_cc_log DROP CONSTRAINT IF EXISTS zero_dte_cc_log_status_check;
    ALTER TABLE zero_dte_cc_log ADD CONSTRAINT zero_dte_cc_log_status_check
        CHECK (status IN ('SKIPPED', 'RESTRICTED', 'OPEN', 'PROFIT_TAKEN', 'EOD_CLOSED', 'FAILED', 'FROZEN', 'STOP_LOSS', 'ASSIGNED', 'EXERCISED'));
EXCEPTION
    WHEN undefined_table THEN NULL;
END $$;

-- T+1 settlement cooldown: prevents repeated CSP attempts while cash is unsettled
DO $$ BEGIN
    ALTER TABLE campaigns ADD COLUMN cooldown_until DATE;
EXCEPTION
    WHEN duplicate_column THEN NULL;
END $$;

-- ============================================================================
-- External monitoring support: engine liveness + updated_at watermarks
-- ============================================================================

-- Heartbeat: one row per trading engine, upserted every cycle. This is the
-- liveness signal for any read-only monitoring consumer — there is no other
-- per-engine "is it alive" marker (portfolio_snapshots only covers the wheel
-- engine and only during market hours).
CREATE TABLE IF NOT EXISTS heartbeat (
    engine          VARCHAR(20)     PRIMARY KEY,
    last_beat       TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    status          VARCHAR(20)     NOT NULL DEFAULT 'OK'
);

-- Generic trigger function: stamps updated_at on any UPDATE.
CREATE OR REPLACE FUNCTION set_updated_at() RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- updated_at watermarks let a consumer do incremental sync and
-- correctly pick up rows that are mutated after the fact — e.g. next-day
-- ASSIGNED P&L repricing in zero_dte.py's _reprice_assignment_pnl(), which
-- rewrites a zero_dte_log row's pnl/status without a "recorded_at" changing.
-- underlyings already has a reliably-maintained last_updated column and is
-- deliberately left alone here.
DO $$ BEGIN
    ALTER TABLE zero_dte_log ADD COLUMN updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW();
EXCEPTION
    WHEN duplicate_column THEN NULL;
END $$;
DROP TRIGGER IF EXISTS trg_zero_dte_log_updated_at ON zero_dte_log;
CREATE TRIGGER trg_zero_dte_log_updated_at
    BEFORE UPDATE ON zero_dte_log
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

DO $$ BEGIN
    ALTER TABLE zero_dte_cc_log ADD COLUMN updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW();
EXCEPTION
    WHEN duplicate_column THEN NULL;
END $$;
DROP TRIGGER IF EXISTS trg_zero_dte_cc_log_updated_at ON zero_dte_cc_log;
CREATE TRIGGER trg_zero_dte_cc_log_updated_at
    BEFORE UPDATE ON zero_dte_cc_log
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

DO $$ BEGIN
    ALTER TABLE campaigns ADD COLUMN updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW();
EXCEPTION
    WHEN duplicate_column THEN NULL;
END $$;
DROP TRIGGER IF EXISTS trg_campaigns_updated_at ON campaigns;
CREATE TRIGGER trg_campaigns_updated_at
    BEFORE UPDATE ON campaigns
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

DO $$ BEGIN
    ALTER TABLE positions ADD COLUMN updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW();
EXCEPTION
    WHEN duplicate_column THEN NULL;
END $$;
DROP TRIGGER IF EXISTS trg_positions_updated_at ON positions;
CREATE TRIGGER trg_positions_updated_at
    BEFORE UPDATE ON positions
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- Wheel skip accounting: every reason a CC or CSP did NOT happen.
--
-- Without this, a day with no wheel trades reads the same whether the market
-- offered nothing, every ticker sat in earnings blackout, or a bug blocked the
-- lot. Those reasons were logger.info() only, so they died with the log buffer.
--
-- The composite key is what keeps this small. The wheel cycles every 5 minutes,
-- so ~10 tickers x 2 engines x ~78 cycles would write ~780 rows/day naively;
-- tallying into (date, ticker, engine, category) collapses that to a few dozen
-- rows that grow a counter instead.
CREATE TABLE IF NOT EXISTS wheel_rejections (
    trade_date   DATE            NOT NULL,
    ticker       VARCHAR(10)     NOT NULL,
    engine       VARCHAR(4)      NOT NULL
                     CHECK (engine IN ('cc', 'csp')),
    category     VARCHAR(32)     NOT NULL,
    count        INTEGER         NOT NULL DEFAULT 0,
    last_reason  TEXT,
    updated_at   TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    PRIMARY KEY (trade_date, ticker, engine, category)
);

CREATE INDEX IF NOT EXISTS idx_wheel_rejections_date ON wheel_rejections(trade_date);

DROP TRIGGER IF EXISTS trg_wheel_rejections_updated_at ON wheel_rejections;
CREATE TRIGGER trg_wheel_rejections_updated_at
    BEFORE UPDATE ON wheel_rejections
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();
