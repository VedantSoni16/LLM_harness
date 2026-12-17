"""Phase 2b tests: L2 microstructure & markout tools."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data_gen.schema import init_db
from src.tools import l2_tools  # noqa: F401
from src.tools.db import set_db_path, set_parquet_dir
from src.tools.registry import default_registry


@pytest.fixture()
def hand_l2_env(tmp_path: Path):
    db_file = tmp_path / "hand_l2.db"
    pq_dir = tmp_path / "parquet"
    pq_dir.mkdir(parents=True, exist_ok=True)

    conn = init_db(db_file)
    with conn:
        conn.execute("INSERT INTO strategies VALUES ('S_L2', 'L2 Strat', 'STATARB', '[\"BALAMINES.NS\"]', 1)")
        conn.execute("INSERT INTO strategy_configs VALUES ('S_L2', 45, 30, 12.0, 'NSE_MAIN', 1.5, '2026-11-18T09:00:00')")
        # Long-resting BUY @ 100.0 (40s) -> +5m mid = 99.5 => -50 bps markout
        # Short-resting BUY @ 100.0 (5s) -> +5m mid = 100.2 => +20 bps markout
        orders = [
            ("L_LONG", "P1", "S_L2", "BALAMINES.NS", "BUY", "LIMIT", 100.0, 100.0, 100.0, 100, 100, "FILLED", None, "2026-12-01T10:00:00", "2026-12-01T10:00:00.005000", "2026-12-01T10:00:40.005000", "NSE_MAIN"),
            ("L_SHORT", "P2", "S_L2", "BALAMINES.NS", "BUY", "LIMIT", 100.0, 100.0, 100.0, 100, 100, "FILLED", None, "2026-12-01T10:10:00", "2026-12-01T10:10:00.005000", "2026-12-01T10:10:05.005000", "NSE_MAIN"),
        ]
        conn.executemany("INSERT INTO fix_order_logs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", orders)
    conn.close()

    l2_rows = [
        {"date": "2026-12-01", "ts": "2026-12-01T10:00:00", "symbol": "BALAMINES.NS", "mid_px": 100.0, "spread_bps": 4.0, "bid1_px": 99.98, "bid1_sz": 500, "ask1_px": 100.02, "ask1_sz": 500},
        {"date": "2026-12-01", "ts": "2026-12-01T10:05:00", "symbol": "BALAMINES.NS", "mid_px": 99.5, "spread_bps": 12.0, "bid1_px": 99.44, "bid1_sz": 200, "ask1_px": 99.56, "ask1_sz": 800},
        {"date": "2026-12-01", "ts": "2026-12-01T10:10:00", "symbol": "BALAMINES.NS", "mid_px": 100.0, "spread_bps": 4.0, "bid1_px": 99.98, "bid1_sz": 600, "ask1_px": 100.02, "ask1_sz": 400},
        {"date": "2026-12-01", "ts": "2026-12-01T10:15:00", "symbol": "BALAMINES.NS", "mid_px": 100.2, "spread_bps": 4.0, "bid1_px": 100.18, "bid1_sz": 700, "ask1_px": 100.22, "ask1_sz": 300},
    ]
    pd.DataFrame(l2_rows).to_parquet(pq_dir / "l2_orderbook_snapshots.parquet", index=False)

    bars_rows = [
        {"date": "2026-12-01", "bar_ts": "2026-12-01T10:00:00", "symbol": "BALAMINES.NS", "open": 99.8, "high": 100.1, "low": 99.7, "close": 100.0, "volume": 10000},
    ]
    pd.DataFrame(bars_rows).to_parquet(pq_dir / "intraday_ohlcv_bars.parquet", index=False)

    set_db_path(db_file)
    set_parquet_dir(pq_dir)
    try:
        yield db_file
    finally:
        set_db_path(None)
        set_parquet_dir(None)


def test_hand_markout_spread_and_thin_l2(hand_l2_env: Path) -> None:
    mk = default_registry.execute(
        "compute_post_fill_markout_curve",
        {"strategy_id": "S_L2", "start_date": "2026-12-01", "end_date": "2026-12-01"},
    )
    h5 = mk["data"]["horizons_min"]["5m"]
    assert h5["n"] == 2
    comp = h5["baseline_comparison"]
    assert comp["long_resting"]["mean"] == pytest.approx(-50.0)
    assert comp["short_resting"]["mean"] == pytest.approx(20.0)
    assert comp["adverse_selection_spread_bps"] == pytest.approx(-70.0)

    sp = default_registry.execute(
        "get_bid_ask_spread_regime",
        {"start_date": "2026-12-01", "end_date": "2026-12-01", "symbol": "BALAMINES"},
    )
    assert sp["n"] == 4
    assert sp["data"]["mean_spread_bps"] == pytest.approx(6.0)
    assert sp["data"]["median_spread_bps"] == pytest.approx(4.0)

    for tool, args in (
        ("get_l2_orderbook_imbalance_at_fills", {"strategy_id": "S_L2", "start_date": "2026-12-01", "end_date": "2026-12-01"}),
        ("detect_quote_stuffing_or_book_flicker", {"start_date": "2026-12-01", "end_date": "2026-12-01"}),
        ("estimate_temporary_vs_permanent_impact", {"strategy_id": "S_L2", "start_date": "2026-12-01", "end_date": "2026-12-01"}),
        ("check_queue_position_starvation", {"strategy_id": "S_L2", "start_date": "2026-12-01", "end_date": "2026-12-01"}),
        ("compute_intraday_vwap_slippage_by_bucket", {"strategy_id": "S_L2", "start_date": "2026-12-01", "end_date": "2026-12-01"}),
    ):
        res = default_registry.execute(tool, args)
        assert res.get("ok") is not False
        assert "n" in res


def test_seeded_block_deals_and_toxic_markout() -> None:
    if not Path("data/desk.db").exists():
        pytest.skip("data/desk.db not present")

    deals = default_registry.execute(
        "fetch_institutional_block_bulk_deals",
        {"start_date": "2026-12-14", "end_date": "2026-12-14"},
    )
    assert deals["n"] == 2
    assert {d["symbol"] for d in deals["data"]} == {"BALAMINES.NS", "SIGACHI.NS"}

    mk = default_registry.execute(
        "compute_post_fill_markout_curve",
        {"strategy_id": "STATARB_MIDCAP_V1", "start_date": "2026-12-14", "end_date": "2026-12-14"},
    )
    assert mk["n"] > 0


@pytest.mark.parametrize(
    ("tool_name", "args"),
    [
        ("compute_post_fill_markout_curve", {"strategy_id": "STATARB_MIDCAP_V1", "start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("get_bid_ask_spread_regime", {"start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("fetch_institutional_block_bulk_deals", {"start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("get_l2_orderbook_imbalance_at_fills", {"strategy_id": "STATARB_MIDCAP_V1", "start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("detect_quote_stuffing_or_book_flicker", {"start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("estimate_temporary_vs_permanent_impact", {"strategy_id": "STATARB_MIDCAP_V1", "start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("check_queue_position_starvation", {"strategy_id": "STATARB_MIDCAP_V1", "start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("compute_intraday_vwap_slippage_by_bucket", {"strategy_id": "STATARB_MIDCAP_V1", "start_date": "2099-01-01", "end_date": "2099-01-02"}),
    ],
)
def test_l2_empty_window_does_not_raise(hand_l2_env: Path, tool_name: str, args: dict) -> None:
    res = default_registry.execute(tool_name, args)
    assert res.get("ok") is not False
    assert res["n"] == 0
