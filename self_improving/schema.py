"""
Self-Improving Module — SQLite Database Layer

Isolated SQLite database for meta-analytical data:
  - Parameter version history (who changed what, when, why)
  - Daily performance reviews (LLM analysis of trading results)
  - Parameter change proposals (pending, applied, rejected)

Completely separate from the main PostgreSQL trading database.
Zero risk to production data.
"""

import sqlite3
from contextlib import contextmanager
from pathlib import Path

DB_FILE = Path(__file__).parent / "self_improving.db"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_FILE))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


@contextmanager
def db():
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    """Create all tables if they don't exist."""
    with db() as conn:
        conn.executescript("""
        -- ========================================
        -- PARAMETER VERSION HISTORY
        -- Every change to strategy_params is logged here.
        -- ========================================
        CREATE TABLE IF NOT EXISTS param_versions (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            version         INTEGER NOT NULL,
            strategy        TEXT NOT NULL,           -- 'zero_dte' or 'wheel'
            params_json     TEXT NOT NULL,           -- full JSON of the changed params
            applied_at      TEXT NOT NULL,           -- ISO8601 timestamp
            applied_by      TEXT NOT NULL DEFAULT 'llm-optimizer',
            reason          TEXT NOT NULL,           -- LLM's reasoning for the change
            parent_version  INTEGER,                -- which version this mutated from
            diff_summary    TEXT                     -- human-readable summary of what changed
        );

        CREATE INDEX IF NOT EXISTS idx_param_versions_strategy
            ON param_versions(strategy, applied_at);

        CREATE INDEX IF NOT EXISTS idx_param_versions_version
            ON param_versions(version);

        -- ========================================
        -- DAILY PERFORMANCE REVIEWS
        -- One row per trading day — LLM analysis of results.
        -- ========================================
        CREATE TABLE IF NOT EXISTS daily_reviews (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            review_date     TEXT NOT NULL UNIQUE,    -- 'YYYY-MM-DD'
            strategy        TEXT NOT NULL,           -- 'zero_dte', 'wheel', or 'all'

            -- Performance metrics (strategy-specific)
            total_trades    INTEGER,
            winning_trades  INTEGER,
            losing_trades   INTEGER,
            total_pnl       REAL,
            win_rate        REAL,
            avg_win         REAL,
            avg_loss        REAL,
            profit_factor   REAL,
            expectancy      REAL,

            -- Context
            param_version   INTEGER,                -- which param version was active
            llm_analysis    TEXT,                    -- full LLM analysis output
            params_before   TEXT,                    -- JSON snapshot before changes
            params_after    TEXT,                    -- JSON snapshot after changes

            -- Meta
            created_at      TEXT DEFAULT (datetime('now')),
            FOREIGN KEY (param_version) REFERENCES param_versions(version)
        );

        CREATE INDEX IF NOT EXISTS idx_daily_reviews_date
            ON daily_reviews(review_date, strategy);

        -- ========================================
        -- PARAMETER CHANGE LOG
        -- Records every individual parameter tweak for audit trail.
        -- ========================================
        CREATE TABLE IF NOT EXISTS param_changes (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            change_at       TEXT NOT NULL,           -- ISO8601
            strategy        TEXT NOT NULL,
            param_name      TEXT NOT NULL,
            old_value       TEXT NOT NULL,           -- stored as text for type flexibility
            new_value       TEXT NOT NULL,
            boundaries      TEXT,                    -- JSON: {min, max} at time of change
            reason          TEXT,
            llm_session     TEXT,                    -- which LLM session proposed it
            review_id       INTEGER,
            FOREIGN KEY (review_id) REFERENCES daily_reviews(id)
        );

        CREATE INDEX IF NOT EXISTS idx_param_changes_strat
            ON param_changes(strategy, change_at);
        """)


if __name__ == "__main__":
    init_db()
    print(f"Database initialized at {DB_FILE}")
