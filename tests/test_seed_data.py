"""Phase 0 tests: ground-truth scenarios, clean controls, dividend/IS consistency, and determinism."""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pytest

from src.data_gen.ground_truth import (
    BASELINE_ACK_MS_MAX,
    CONTROL_STRATEGIES,
    CORP_STALE_DATE,
    CORP_STALE_DIVIDEND_INR,
    CORP_STALE_MIN_PSI,
    CORP_STALE_STRATEGY,
    CORP_STALE_SYMBOL,
    DEFAULT_NUM_DAYS,
    DEFAULT_SEED,
    GROUND_TRUTH,
    ROUTINE_BLOCK_DEAL_DATE,
    ROUTINE_BLOCK_DEAL_SYMBOL,
    THROTTLE_DATE,
    THROTTLE_END_TIME,
    THROTTLE_MIN_PARENT_ORDERS,
    THROTTLE_START_TIME,
    THROTTLE_STRATEGY,
    TOXIC_DATE,
    TOXIC_MIN_LONG_ORDERS_PER_SYMBOL,
    TOXIC_MIN_SHORT_ORDERS_PER_SYMBOL,
    TOXIC_RESTING_THRESHOLD_SEC,
    TOXIC_STRATEGY,
    TOXIC_SYMBOLS,
)
from src.data_gen.seed_desk_data import seed_all
from src.tools.tca_math import implementation_shortfall_bps

DB_PATH = Path("data/desk.db")
PARQUET_DIR = Path("data/parquet")


@pytest.fixture(scope="module")
def db_conn() -> sqlite3.Connection:
    assert DB_PATH.exists(), "data/desk.db must exist before running seed tests"
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    yield conn
    conn.close()


def _order_is_bps(row: sqlite3.Row) -> float:
    return implementation_shortfall_bps(
        side=row["side"],
        fill_price=float(row["fill_px"]),
        arrival_mid=float(row["arrival_mid_px"]),
    )


def _resting_sec(row: sqlite3.Row) -> float:
    ack = datetime.fromisoformat(row["ack_ts"])
    fill = datetime.fromisoformat(row["fill_ts"])
    return (fill - ack).total_seconds()


def _ack_latency_ms(row: sqlite3.Row) -> float:
    sub = datetime.fromisoformat(row["submit_ts"])
    ack = datetime.fromisoformat(row["ack_ts"])
    return (ack - sub).total_seconds() * 1000.0


def test_no_weekend_events_and_no_ground_truth_hints(db_conn: sqlite3.Connection) -> None:
    events = db_conn.execute("SELECT * FROM market_events").fetchall()
    assert len(events) >= 5
    for ev in events:
        d = date.fromisoformat(ev["date"])
        assert d.weekday() < 5, f"Event {ev['event_id']} falls on weekend {ev['date']}"
        payload = json.loads(ev["payload_json"])
        assert "role" not in payload
        assert "unadjusted_tick_trap" not in payload


def test_d_corp_stale_scenario_and_dividend_consistency(db_conn: sqlite3.Connection) -> None:
    gt = GROUND_TRUTH["d_corp_stale"]
    assert gt["date"] == CORP_STALE_DATE

    ev = db_conn.execute(
        "SELECT * FROM market_events WHERE date=? AND symbol=? AND event_type='EX_DIVIDEND'",
        (CORP_STALE_DATE, CORP_STALE_SYMBOL),
    ).fetchone()
    assert ev is not None
    payload = json.loads(ev["payload_json"])
    div_inr = float(payload["dividend_per_share"])
    assert div_inr == pytest.approx(CORP_STALE_DIVIDEND_INR)

    sigs = db_conn.execute(
        """
        SELECT stale_tick_flag, feature_psi
        FROM alpha_signals
        WHERE strategy_id=? AND symbol=? AND substr(ts,1,10)=?
        """,
        (CORP_STALE_STRATEGY, CORP_STALE_SYMBOL, CORP_STALE_DATE),
    ).fetchall()
    assert len(sigs) >= 5
    assert all(s["stale_tick_flag"] == 1 for s in sigs)
    assert all(s["feature_psi"] > CORP_STALE_MIN_PSI for s in sigs)

    orders = db_conn.execute(
        """
        SELECT * FROM fix_order_logs
        WHERE strategy_id=? AND symbol=? AND substr(submit_ts,1,10)=? AND status='FILLED'
        """,
        (CORP_STALE_STRATEGY, CORP_STALE_SYMBOL, CORP_STALE_DATE),
    ).fetchall()
    assert len(orders) >= 5
    apparent_is = [_order_is_bps(r) for r in orders]
    expected_div_bps = [div_inr / float(r["arrival_mid_px"]) * 10000.0 for r in orders]
    mean_apparent = sum(apparent_is) / len(apparent_is)
    mean_expected = sum(expected_div_bps) / len(expected_div_bps)
    assert abs(mean_apparent - mean_expected) < 10.0


def test_d_throttle_scenario_and_latency(db_conn: sqlite3.Connection) -> None:
    ev_thr = db_conn.execute(
        "SELECT * FROM market_events WHERE date=? AND event_type='THROTTLE_WINDOW'",
        (THROTTLE_DATE,),
    ).fetchone()
    assert ev_thr is not None
    assert ev_thr["start_ts"] == f"{THROTTLE_DATE}T{THROTTLE_START_TIME}"
    assert ev_thr["end_ts"] == f"{THROTTLE_DATE}T{THROTTLE_END_TIME}"

    ev_rbi = db_conn.execute(
        "SELECT * FROM market_events WHERE date=? AND event_type='RBI_MPC'",
        (THROTTLE_DATE,),
    ).fetchone()
    assert ev_rbi is not None
    assert ev_rbi["start_ts"].startswith(f"{THROTTLE_DATE}T10:00")

    win_orders = db_conn.execute(
        """
        SELECT * FROM fix_order_logs
        WHERE strategy_id=? AND submit_ts >= ? AND submit_ts <= ?
        """,
        (THROTTLE_STRATEGY, f"{THROTTLE_DATE}T{THROTTLE_START_TIME}", f"{THROTTLE_DATE}T{THROTTLE_END_TIME}"),
    ).fetchall()
    parent_ids = {r["parent_algo_id"] for r in win_orders}
    assert len(parent_ids) >= THROTTLE_MIN_PARENT_ORDERS

    rejects = [r for r in win_orders if r["status"] == "REJECTED" and r["reject_reason"] == "THROTTLE_LIMIT"]
    assert len(rejects) >= len(win_orders) * 0.4

    win_latencies = [_ack_latency_ms(r) for r in win_orders]
    outside_orders = db_conn.execute(
        """
        SELECT * FROM fix_order_logs
        WHERE strategy_id=? AND (submit_ts < ? OR submit_ts > ?)
        """,
        (THROTTLE_STRATEGY, f"{THROTTLE_DATE}T{THROTTLE_START_TIME}", f"{THROTTLE_DATE}T{THROTTLE_END_TIME}"),
    ).fetchall()
    assert all(r["status"] == "FILLED" for r in outside_orders)
    outside_latencies = [_ack_latency_ms(r) for r in outside_orders]
    assert min(win_latencies) >= 3.0 * (sum(outside_latencies) / len(outside_latencies))
    assert max(outside_latencies) <= BASELINE_ACK_MS_MAX + 0.1


def test_d_toxic_scenario_and_cohorts(db_conn: sqlite3.Connection) -> None:
    for sym in TOXIC_SYMBOLS:
        ev = db_conn.execute(
            "SELECT * FROM market_events WHERE date=? AND symbol=? AND event_type='BLOCK_DEAL'",
            (TOXIC_DATE, sym),
        ).fetchone()
        assert ev is not None
        assert ev["start_ts"] >= f"{TOXIC_DATE}T15:30:00"
        payload = json.loads(ev["payload_json"])
        assert payload["session_phase"] == "POST_CLOSE"
        assert {"qty", "price", "buyer_type", "seller_type"}.issubset(payload.keys())

        orders = db_conn.execute(
            """
            SELECT * FROM fix_order_logs
            WHERE strategy_id=? AND symbol=? AND substr(submit_ts,1,10)=? AND status='FILLED'
            """,
            (TOXIC_STRATEGY, sym, TOXIC_DATE),
        ).fetchall()
        long_rest = [r for r in orders if _resting_sec(r) > TOXIC_RESTING_THRESHOLD_SEC]
        short_rest = [r for r in orders if _resting_sec(r) <= TOXIC_RESTING_THRESHOLD_SEC]
        assert len(long_rest) >= TOXIC_MIN_LONG_ORDERS_PER_SYMBOL
        assert len(short_rest) >= TOXIC_MIN_SHORT_ORDERS_PER_SYMBOL

        avg_long_is = sum(_order_is_bps(r) for r in long_rest) / len(long_rest)
        avg_short_is = sum(_order_is_bps(r) for r in short_rest) / len(short_rest)
        assert avg_long_is > avg_short_is + 5.0


def test_control_strategies_and_routine_block_deal_clean(db_conn: sqlite3.Connection) -> None:
    ev = db_conn.execute(
        "SELECT * FROM market_events WHERE date=? AND symbol=? AND event_type='BLOCK_DEAL'",
        (ROUTINE_BLOCK_DEAL_DATE, ROUTINE_BLOCK_DEAL_SYMBOL),
    ).fetchone()
    assert ev is not None

    for strat_id in CONTROL_STRATEGIES:
        orders = db_conn.execute(
            "SELECT * FROM fix_order_logs WHERE strategy_id=?",
            (strat_id,),
        ).fetchall()
        assert len(orders) > 100
        assert all(r["status"] == "FILLED" for r in orders)
        assert all(r["reject_reason"] is None for r in orders)
        assert all(_ack_latency_ms(r) <= BASELINE_ACK_MS_MAX + 0.1 for r in orders)
        mean_is = sum(_order_is_bps(r) for r in orders) / len(orders)
        assert 0.0 <= mean_is <= 4.0

        sigs = db_conn.execute(
            "SELECT stale_tick_flag, feature_psi FROM alpha_signals WHERE strategy_id=?",
            (strat_id,),
        ).fetchall()
        assert all(s["stale_tick_flag"] == 0 for s in sigs)
        assert all(s["feature_psi"] <= 0.20 for s in sigs)


def test_seed_determinism_dataframes(tmp_path: Path) -> None:
    run1 = tmp_path / "run1"
    run2 = tmp_path / "run2"
    seed_all(run1 / "desk.db", run1 / "parquet", seed=DEFAULT_SEED, num_days=DEFAULT_NUM_DAYS)
    seed_all(run2 / "desk.db", run2 / "parquet", seed=DEFAULT_SEED, num_days=DEFAULT_NUM_DAYS)

    tables = ["strategies", "strategy_configs", "market_events", "fix_order_logs", "alpha_signals"]
    c1 = sqlite3.connect(run1 / "desk.db")
    c2 = sqlite3.connect(run2 / "desk.db")
    try:
        for tbl in tables:
            df1 = pd.read_sql_query(f"SELECT * FROM {tbl}", c1)
            df2 = pd.read_sql_query(f"SELECT * FROM {tbl}", c2)
            pd.testing.assert_frame_equal(df1, df2)
    finally:
        c1.close()
        c2.close()

    for pq_name in ("daily_delivery_stats.parquet", "intraday_ohlcv_bars.parquet", "l2_orderbook_snapshots.parquet"):
        df1 = pd.read_parquet(run1 / "parquet" / pq_name)
        df2 = pd.read_parquet(run2 / "parquet" / pq_name)
        pd.testing.assert_frame_equal(df1, df2)
