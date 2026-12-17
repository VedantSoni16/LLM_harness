"""SQLite database schema for the Quant-JIT TCA Forensics benchmark."""

from __future__ import annotations

import sqlite3
from pathlib import Path

DDL_STATEMENTS: list[str] = [
    """
    CREATE TABLE IF NOT EXISTS strategies (
        strategy_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        archetype TEXT NOT NULL CHECK (archetype IN ('STATARB', 'MOMENTUM', 'EVENT_DRIVEN', 'AUCTION')),
        universe_json TEXT NOT NULL,
        active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1))
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS strategy_configs (
        strategy_id TEXT PRIMARY KEY,
        resting_timeout_sec INTEGER NOT NULL CHECK (resting_timeout_sec > 0),
        slice_interval_sec INTEGER NOT NULL CHECK (slice_interval_sec > 0),
        max_pov_pct REAL NOT NULL CHECK (max_pov_pct > 0.0 AND max_pov_pct <= 100.0),
        venue_preference TEXT NOT NULL,
        passive_offset_bps REAL NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (strategy_id) REFERENCES strategies(strategy_id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS fix_order_logs (
        order_id TEXT PRIMARY KEY,
        parent_algo_id TEXT NOT NULL,
        strategy_id TEXT NOT NULL,
        symbol TEXT NOT NULL,
        side TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
        order_type TEXT NOT NULL CHECK (order_type IN ('LIMIT', 'IOC', 'TWAP', 'MOC')),
        limit_px REAL,
        arrival_mid_px REAL NOT NULL CHECK (arrival_mid_px > 0.0),
        fill_px REAL,
        order_qty INTEGER NOT NULL CHECK (order_qty > 0),
        filled_qty INTEGER NOT NULL DEFAULT 0 CHECK (filled_qty >= 0 AND filled_qty <= order_qty),
        status TEXT NOT NULL CHECK (status IN ('FILLED', 'PARTIAL', 'REJECTED', 'CANCELLED')),
        reject_reason TEXT,
        submit_ts TEXT NOT NULL,
        ack_ts TEXT NOT NULL,
        fill_ts TEXT,
        venue TEXT NOT NULL,
        FOREIGN KEY (strategy_id) REFERENCES strategies(strategy_id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS alpha_signals (
        signal_id TEXT PRIMARY KEY,
        strategy_id TEXT NOT NULL,
        symbol TEXT NOT NULL,
        ts TEXT NOT NULL,
        alpha_bps REAL NOT NULL,
        ret_1m REAL NOT NULL,
        ret_5m REAL NOT NULL,
        ret_30m REAL NOT NULL,
        stale_tick_flag INTEGER NOT NULL DEFAULT 0 CHECK (stale_tick_flag IN (0, 1)),
        feature_psi REAL NOT NULL DEFAULT 0.05,
        FOREIGN KEY (strategy_id) REFERENCES strategies(strategy_id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS market_events (
        event_id TEXT PRIMARY KEY,
        date TEXT NOT NULL,
        symbol TEXT,
        event_type TEXT NOT NULL CHECK (
            event_type IN (
                'THROTTLE_WINDOW',
                'ASM_SURVEILLANCE',
                'EX_DIVIDEND',
                'RBI_MPC',
                'BLOCK_DEAL',
                'PRICE_BAND'
            )
        ),
        start_ts TEXT NOT NULL,
        end_ts TEXT NOT NULL,
        payload_json TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS config_proposals (
        proposal_id INTEGER PRIMARY KEY AUTOINCREMENT,
        strategy_id TEXT NOT NULL,
        param_name TEXT NOT NULL,
        current_value TEXT NOT NULL,
        proposed_value TEXT NOT NULL,
        rationale TEXT NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (strategy_id) REFERENCES strategies(strategy_id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS oms_kill_switch_events (
        kill_event_id INTEGER PRIMARY KEY AUTOINCREMENT,
        strategy_id TEXT NOT NULL,
        symbol TEXT,
        action TEXT NOT NULL CHECK (action IN ('THROTTLE', 'PAUSE_STRATEGY', 'KILL_SWITCH')),
        reason TEXT NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (strategy_id) REFERENCES strategies(strategy_id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS tca_incident_tickets (
        ticket_id INTEGER PRIMARY KEY AUTOINCREMENT,
        strategy_id TEXT NOT NULL,
        date TEXT NOT NULL,
        root_cause_code TEXT NOT NULL,
        summary TEXT NOT NULL,
        confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
        created_at TEXT NOT NULL,
        FOREIGN KEY (strategy_id) REFERENCES strategies(strategy_id) ON DELETE CASCADE
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_fix_strat_date ON fix_order_logs(strategy_id, submit_ts);",
    "CREATE INDEX IF NOT EXISTS idx_fix_symbol_date ON fix_order_logs(symbol, submit_ts);",
    "CREATE INDEX IF NOT EXISTS idx_signals_strat_date ON alpha_signals(strategy_id, ts);",
    "CREATE INDEX IF NOT EXISTS idx_events_date ON market_events(date, symbol);",
]


def init_db(db_path: str | Path) -> sqlite3.Connection:
    """Initialize SQLite database with foreign keys, WAL mode, and schema DDL."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    for stmt in DDL_STATEMENTS:
        conn.execute(stmt)
    conn.commit()
    return conn