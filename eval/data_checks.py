"""Small, read-only queries used to VERIFY assumptions the benchmark tasks make about the seeded data
(tests/test_task_data.py and scripts/probe_n.py). Plain SQL on a database path, no tool code involved."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from src.tools import tca_math


def _query(db: Path | str, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def filled_parent_count(db, strategy_id: str, symbol: str, start_date: str, end_date: str) -> int:
    """Number of parent orders with at least one filled child (the 'n' behind an implementation-shortfall mean)."""
    row = _query(
        db,
        "SELECT COUNT(DISTINCT parent_algo_id) AS n FROM fix_order_logs "
        "WHERE strategy_id=? AND symbol=? AND filled_qty>0 AND submit_ts>=? AND submit_ts<=?",
        (strategy_id, symbol, f"{start_date}T00:00:00", f"{end_date}T23:59:59"),
    )[0]
    return int(row["n"])


def count_rejects(db, reason: str, date: str, exclude_strategy: str | None = None) -> int:
    sql = "SELECT COUNT(*) AS n FROM fix_order_logs WHERE status='REJECTED' AND reject_reason=? AND substr(submit_ts,1,10)=?"
    params: list = [reason, date]
    if exclude_strategy:
        sql += " AND strategy_id<>?"
        params.append(exclude_strategy)
    return int(_query(db, sql, tuple(params))[0]["n"])


def mean_is_by_strategy(db) -> dict[str, float]:
    """Parent-level mean implementation shortfall (bps) per strategy over the whole database."""
    conn = sqlite3.connect(str(db))
    try:
        orders = pd.read_sql_query("SELECT * FROM fix_order_logs", conn)
    finally:
        conn.close()
    out: dict[str, float] = {}
    for strategy, grp in orders.groupby("strategy_id"):
        parents = tca_math.aggregate_parent_orders(grp).dropna(subset=["is_bps"])
        out[str(strategy)] = float(parents["is_bps"].mean())
    return out


def small_sample_candidates(db, strategies: tuple[str, ...], exclude_dates: set[str], lo: int = 2, hi: int = 4) -> list[tuple]:
    """(strategy, symbol, date, n_filled_parents) combos with lo <= n <= hi, for choosing the insufficient-evidence task."""
    rows = _query(
        db,
        "SELECT strategy_id, symbol, substr(submit_ts,1,10) AS d, "
        "COUNT(DISTINCT CASE WHEN filled_qty>0 THEN parent_algo_id END) AS n "
        "FROM fix_order_logs GROUP BY 1,2,3 ORDER BY 1,2,3",
    )
    return [(r["strategy_id"], r["symbol"], r["d"], r["n"]) for r in rows
            if r["strategy_id"] in strategies and r["d"] not in exclude_dates and lo <= r["n"] <= hi]