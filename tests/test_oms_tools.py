"""Phase 2a-i tests: OMS & Execution tools (hand-built DB formulas, seeded scenarios, empty windows)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from src.data_gen.schema import init_db
from src.tools import oms_tools  # noqa: F401  # registers OMS tools
from src.tools.db import get_db_path, set_db_path
from src.tools.registry import default_registry


@pytest.fixture()
def hand_db(tmp_path: Path):
    """Small hand-built DB with exact hand-computed TCA values."""
    db_file = tmp_path / "hand_oms.db"
    conn = init_db(db_file)
    with conn:
        conn.execute(
            "INSERT INTO strategies VALUES ('S_A', 'Strat A', 'STATARB', '[\"BALAMINES.NS\"]', 1)"
        )
        conn.execute(
            "INSERT INTO strategies VALUES ('S_B', 'Strat B', 'MOMENTUM', '[\"TRENT.NS\"]', 1)"
        )
        conn.execute(
            "INSERT INTO strategies VALUES ('S_OFF', 'Strat Off', 'AUCTION', '[\"HDFCBANK.NS\"]', 0)"
        )
        for sid in ("S_A", "S_B", "S_OFF"):
            conn.execute(
                "INSERT INTO strategy_configs VALUES (?, 30, 15, 10.0, 'NSE_MAIN', 1.0, '2026-11-18T09:00:00')",
                (sid,),
            )

        # S_A Parent P1: BUY 100 @ 100.20 + 300 @ 100.40 => vw_fill = 100.35, arrival=100.0 => +35.0 bps
        # S_A Parent P2: SELL 200 @ 199.50, arrival=200.0 => +25.0 bps
        # S_A mean parent IS = (35.0 + 25.0)/2 = 30.0 bps
        orders = [
            ("O1", "P1", "S_A", "BALAMINES.NS", "BUY", "LIMIT", 100.0, 100.0, 100.20, 100, 100, "FILLED", None, "2026-12-01T10:00:00", "2026-12-01T10:00:00.010000", "2026-12-01T10:00:05.010000", "NSE_MAIN"),
            ("O2", "P1", "S_A", "BALAMINES.NS", "BUY", "LIMIT", 100.0, 100.0, 100.40, 300, 300, "FILLED", None, "2026-12-01T10:01:00", "2026-12-01T10:01:00.020000", "2026-12-01T10:01:20.020000", "NSE_MAIN"),
            ("O3", "P2", "S_A", "BALAMINES.NS", "SELL", "IOC", None, 200.0, 199.50, 200, 200, "FILLED", None, "2026-12-01T10:05:00", "2026-12-01T10:05:00.005000", "2026-12-01T10:05:01.005000", "BSE_SOR"),
            ("O4", "P3", "S_A", "BALAMINES.NS", "BUY", "TWAP", None, 100.0, None, 100, 0, "REJECTED", "THROTTLE_LIMIT", "2026-12-01T14:16:00", "2026-12-01T14:16:00.100000", None, "NSE_MAIN"),
            # S_B Parent P4: BUY 100 @ 500.50, arrival=500.0 => +10.0 bps
            ("O5", "P4", "S_B", "TRENT.NS", "BUY", "MOC", None, 500.0, 500.50, 100, 100, "FILLED", None, "2026-12-01T15:20:00", "2026-12-01T15:20:00.004000", "2026-12-01T15:20:02.004000", "NSE_MAIN"),
        ]
        conn.executemany(
            "INSERT INTO fix_order_logs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            orders,
        )
    conn.close()

    set_db_path(db_file)
    try:
        yield db_file
    finally:
        set_db_path(None)


def test_list_active_strategies_and_hand_is(hand_db: Path) -> None:
    res_list = default_registry.execute("list_active_strategies", {})
    assert res_list["n"] == 2
    assert [r["strategy_id"] for r in res_list["data"]] == ["S_A", "S_B"]

    res_is = default_registry.execute(
        "compute_implementation_shortfall",
        {"strategy_id": "S_A", "start_date": "2026-12-01", "end_date": "2026-12-01"},
    )
    assert res_is["n"] == 2
    assert res_is["data"]["mean_is_bps"] == pytest.approx(30.0)
    assert res_is["data"]["insufficient_evidence"] is True

    res_rank = default_registry.execute(
        "rank_strategies_by_slippage",
        {"start_date": "2026-12-01", "end_date": "2026-12-01"},
    )
    assert res_rank["n"] == 2
    assert res_rank["data"][0]["strategy_id"] == "S_A"
    assert res_rank["data"][0]["mean_is_bps"] == pytest.approx(res_is["data"]["mean_is_bps"])
    assert res_rank["data"][1]["strategy_id"] == "S_B"
    assert res_rank["data"][1]["mean_is_bps"] == pytest.approx(10.0)


def test_query_drop_copies_rejects_and_fill_split(hand_db: Path) -> None:
    dc = default_registry.execute(
        "query_fix_drop_copies",
        {"strategy_id": "S_A", "limit": 2},
    )
    assert dc["data"]["total_matching"] == 4
    assert dc["data"]["returned"] == 2
    assert [r["order_id"] for r in dc["data"]["rows"]] == ["O1", "O2"]
    assert dc["data"]["rows"][0]["ack_latency_ms"] == pytest.approx(10.0)
    assert dc["data"]["rows"][0]["resting_sec"] == pytest.approx(5.0)

    # Limit > 500 must fail arg validation
    bad_lim = default_registry.execute("query_fix_drop_copies", {"limit": 501})
    assert bad_lim["ok"] is False and bad_lim["error"]["type"] == "arg_validation"

    brk = default_registry.execute(
        "get_order_reject_and_cancel_breakdown",
        {"strategy_id": "S_A", "bucket_minutes": 30},
    )
    assert brk["n"] == 4
    assert brk["data"]["reject_reasons"][0]["reject_reason"] == "THROTTLE_LIMIT"
    assert len(brk["data"]["time_buckets"]) >= 2

    split = default_registry.execute(
        "analyze_passive_vs_aggressive_fill_split",
        {"strategy_id": "S_A", "start_date": "2026-12-01", "end_date": "2026-12-01"},
    )
    assert split["data"]["grain"] == "child_order"
    assert set(split["data"]["buckets"].keys()) == {"passive_LIMIT", "aggressive_IOC", "other_TWAP"}
    assert split["data"]["buckets"]["passive_LIMIT"]["n_orders"] == 2
    # Child-order mean of O1 (+20 bps) and O2 (+40 bps) = +30 bps
    assert split["data"]["buckets"]["passive_LIMIT"]["mean_is_bps"] == pytest.approx(30.0)
    assert split["data"]["buckets"]["other_TWAP"]["fill_rate"] == pytest.approx(0.0)


def test_thin_oms_tools_smoke(hand_db: Path) -> None:
    lat = default_registry.execute("compute_ack_to_fill_latency_percentiles", {"strategy_id": "S_A"})
    assert lat["n"] == 4
    assert lat["data"]["ack_latency_ms"]["p50"] > 0

    ven = default_registry.execute("get_venue_routing_distribution", {"strategy_id": "S_A"})
    assert ven["n"] == 4
    assert {r["venue"] for r in ven["data"]} == {"NSE_MAIN", "BSE_SOR"}


def test_seeded_db_oms_consistency_and_scenarios() -> None:
    if not Path("data/desk.db").exists():
        pytest.skip("data/desk.db not present")

    rank = default_registry.execute(
        "rank_strategies_by_slippage",
        {"start_date": "2026-11-18", "end_date": "2026-12-15"},
    )
    assert rank["n"] == 6
    for row in rank["data"]:
        single = default_registry.execute(
            "compute_implementation_shortfall",
            {"strategy_id": row["strategy_id"], "start_date": "2026-11-18", "end_date": "2026-12-15"},
        )
        assert row["mean_is_bps"] == pytest.approx(single["data"]["mean_is_bps"])
        assert row["n_filled_parents"] == single["n"]

    # Qualitative scenario check: MOMENTUM_INTRADAY_V2 on 2026-12-11 has THROTTLE_LIMIT rejects in 14:15-14:45
    brk = default_registry.execute(
        "get_order_reject_and_cancel_breakdown",
        {
            "strategy_id": "MOMENTUM_INTRADAY_V2",
            "start_date": "2026-12-11",
            "end_date": "2026-12-11",
            "bucket_minutes": 30,
        },
    )
    assert any(r["reject_reason"] == "THROTTLE_LIMIT" and r["count"] > 0 for r in brk["data"]["reject_reasons"])
    assert any(b["throttle_limit_rejects"] > 0 for b in brk["data"]["time_buckets"])


@pytest.mark.parametrize(
    ("tool_name", "args"),
    [
        ("compute_implementation_shortfall", {"strategy_id": "STATARB_MIDCAP_V1", "start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("rank_strategies_by_slippage", {"start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("query_fix_drop_copies", {"start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("get_order_reject_and_cancel_breakdown", {"start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("analyze_passive_vs_aggressive_fill_split", {"strategy_id": "STATARB_MIDCAP_V1", "start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("compute_ack_to_fill_latency_percentiles", {"start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("get_venue_routing_distribution", {"start_date": "2099-01-01", "end_date": "2099-01-02"}),
    ],
)
def test_empty_date_window_does_not_raise(hand_db: Path, tool_name: str, args: dict) -> None:
    res = default_registry.execute(tool_name, args)
    assert res.get("ok") is not False
    assert "data" in res


def test_oms_read_tools_leave_write_tables_unchanged(hand_db: Path) -> None:
    conn = sqlite3.connect(str(get_db_path()))
    before = {
        t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        for t in ("config_proposals", "oms_kill_switch_events", "tca_incident_tickets")
    }
    conn.close()

    default_registry.execute("list_active_strategies", {})
    default_registry.execute("compute_implementation_shortfall", {"strategy_id": "S_A", "start_date": "2026-12-01", "end_date": "2026-12-01"})
    default_registry.execute("rank_strategies_by_slippage", {"start_date": "2026-12-01", "end_date": "2026-12-01"})
    default_registry.execute("query_fix_drop_copies", {"strategy_id": "S_A"})
    default_registry.execute("get_order_reject_and_cancel_breakdown", {"strategy_id": "S_A"})
    default_registry.execute("analyze_passive_vs_aggressive_fill_split", {"strategy_id": "S_A", "start_date": "2026-12-01", "end_date": "2026-12-01"})
    default_registry.execute("compute_ack_to_fill_latency_percentiles", {"strategy_id": "S_A"})
    default_registry.execute("get_venue_routing_distribution", {"strategy_id": "S_A"})

    conn = sqlite3.connect(str(get_db_path()))
    after = {
        t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        for t in ("config_proposals", "oms_kill_switch_events", "tca_incident_tickets")
    }
    conn.close()
    assert before == after
