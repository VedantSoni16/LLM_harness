"""Phase 2a-ii tests: simulation tools (hand-computed replay) and guarded staged-only write tools."""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from src.data_gen.ground_truth import RootCauseCode
from src.data_gen.schema import init_db
from src.tools import oms_tools, sim_tools  # noqa: F401
from src.tools.db import set_db_path, set_parquet_dir
from src.tools.registry import default_registry
from tests.test_registry import assert_simulator_envelope


@pytest.fixture()
def hand_sim_env(tmp_path: Path):
    """Hand-built DB + Parquet for exact hand-computed passive timeout replay."""
    db_file = tmp_path / "hand_sim.db"
    pq_dir = tmp_path / "parquet"
    pq_dir.mkdir(parents=True, exist_ok=True)

    conn = init_db(db_file)
    with conn:
        conn.execute(
            "INSERT INTO strategies VALUES ('S_SIM', 'Sim Strat', 'STATARB', '[\"BALAMINES.NS\"]', 1)"
        )
        conn.execute(
            "INSERT INTO strategy_configs VALUES ('S_SIM', 30, 15, 10.0, 'NSE_MAIN', 1.0, '2026-11-18T09:00:00')"
        )
        # 3 LIMIT orders on 2026-12-01 + 1 order on 2026-12-02 with missing bar
        orders = [
            ("L1", "P1", "S_SIM", "BALAMINES.NS", "BUY", "LIMIT", 100.0, 100.0, 100.20, 100, 100, "FILLED", None, "2026-12-01T10:00:00", "2026-12-01T10:00:00.010000", "2026-12-01T10:00:10.010000", "NSE_MAIN"),
            ("L2", "P2", "S_SIM", "BALAMINES.NS", "BUY", "LIMIT", 100.0, 100.0, 100.60, 100, 100, "FILLED", None, "2026-12-01T10:00:00", "2026-12-01T10:00:00.010000", "2026-12-01T10:00:25.010000", "NSE_MAIN"),
            ("L3", "P3", "S_SIM", "BALAMINES.NS", "BUY", "LIMIT", 100.0, 100.0, None, 100, 0, "CANCELLED", None, "2026-12-01T10:00:00", "2026-12-01T10:00:00.010000", None, "NSE_MAIN"),
            ("L_MISS", "P4", "S_SIM", "BALAMINES.NS", "BUY", "LIMIT", 100.0, 100.0, 100.10, 100, 100, "FILLED", None, "2026-12-02T10:00:00", "2026-12-02T10:00:00.010000", "2026-12-02T10:00:05.010000", "NSE_MAIN"),
        ]
        conn.executemany(
            "INSERT INTO fix_order_logs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            orders,
        )
    conn.close()

    # Horizon bar at 2026-12-01T10:30:00 has mid = 101.0 => unfilled opp cost = +100.0 bps
    bars_df = pd.DataFrame(
        [
            {
                "date": "2026-12-01",
                "bar_ts": "2026-12-01T10:30:00",
                "symbol": "BALAMINES.NS",
                "open": 101.0,
                "high": 101.2,
                "low": 100.8,
                "close": 101.0,
                "volume": 10000,
            }
        ]
    )
    bars_df.to_parquet(pq_dir / "intraday_ohlcv_bars.parquet", index=False)

    set_db_path(db_file)
    set_parquet_dir(pq_dir)
    try:
        yield db_file
    finally:
        set_db_path(None)
        set_parquet_dir(None)


@pytest.fixture()
def writable_desk_copy(tmp_path: Path):
    """Fresh copy of data/desk.db in tmp_path so write tests never touch data/desk.db."""
    src_db = Path("data/desk.db")
    if not src_db.exists():
        pytest.skip("data/desk.db not present")
    dst_db = tmp_path / "desk_copy.db"
    shutil.copy2(src_db, dst_db)
    set_db_path(dst_db)
    try:
        yield dst_db
    finally:
        set_db_path(None)


def test_simulate_passive_resting_timeout_hand_computed(hand_sim_env: Path) -> None:
    res = default_registry.execute(
        "simulate_passive_resting_timeout",
        {
            "strategy_id": "S_SIM",
            "start_date": "2026-12-01",
            "end_date": "2026-12-02",
            "candidate_timeouts_sec": [15, 30, 45],
            "horizon_minutes": 30,
        },
    )
    assert_simulator_envelope("simulate_passive_resting_timeout", res)
    lim_lower = res["limitations"].lower()
    assert "historical replay" in lim_lower
    assert "market impact" in lim_lower
    assert "right-censored" in lim_lower or "above current" in lim_lower
    assert "selection" in lim_lower

    assert res["n"] == 3
    assert res["data"]["n_missing_horizon"] == 1
    assert res["data"]["current_resting_timeout_sec"] == 30

    by_t = {row["timeout_sec"]: row for row in res["data"]["tradeoff_table"]}
    for row in by_t.values():
        assert not any(k in row for k in ("recommended", "best", "optimal"))

    # T=15: L1 fills (+20 bps), L2 & L3 unfilled (+100 bps each)
    r15 = by_t[15]
    assert r15["identifiable"] is True and r15["is_baseline"] is False
    assert r15["fill_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert r15["avg_filled_is_bps"] == pytest.approx(20.0)
    assert r15["est_unfilled_opp_cost_bps"] == pytest.approx(100.0)
    assert r15["qty_weighted_total_cost_bps"] == pytest.approx((20.0 + 100.0 + 100.0) / 3.0, abs=1e-3)

    # T=30 (baseline): L1 (+20) & L2 (+60) fill, L3 unfilled (+100)
    r30 = by_t[30]
    assert r30["identifiable"] is True and r30["is_baseline"] is True
    assert r30["fill_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert r30["avg_filled_is_bps"] == pytest.approx(40.0)
    assert r30["est_unfilled_opp_cost_bps"] == pytest.approx(100.0)
    assert r30["qty_weighted_total_cost_bps"] == pytest.approx(60.0)

    # Shorter timeout lowered filled slippage (20 < 40) but raised total cost (73.33 > 60)
    assert r15["avg_filled_is_bps"] < r30["avg_filled_is_bps"]
    assert r15["qty_weighted_total_cost_bps"] > r30["qty_weighted_total_cost_bps"]

    # T=45 (> current 30): right-censored, not identifiable
    r45 = by_t[45]
    assert r45["identifiable"] is False
    assert r45["fill_rate"] is None
    assert r45["qty_weighted_total_cost_bps"] is None


def test_thin_simulators_smoke_and_empty_window(hand_sim_env: Path) -> None:
    for name in (
        "simulate_twap_slice_intervals",
        "simulate_venue_routing_override",
        "simulate_volatility_adaptive_spread_offset",
    ):
        res = default_registry.execute(
            name,
            {"strategy_id": "S_SIM", "start_date": "2026-12-01", "end_date": "2026-12-01"},
        )
        assert_simulator_envelope(name, res)
        assert res["n"] == 3

        empty_res = default_registry.execute(
            name,
            {"strategy_id": "S_SIM", "start_date": "2099-01-01", "end_date": "2099-01-02"},
        )
        assert empty_res.get("ok") is not False
        assert empty_res["n"] == 0


def test_propose_strategy_config_patch_guarded(writable_desk_copy: Path) -> None:
    conn = sqlite3.connect(str(writable_desk_copy))
    before_cfgs = conn.execute("SELECT * FROM strategy_configs ORDER BY strategy_id").fetchall()
    conn.close()

    res = default_registry.execute(
        "propose_strategy_config_patch",
        {
            "strategy_id": "STATARB_MIDCAP_V1",
            "param_name": "resting_timeout_sec",
            "proposed_value": 20,
            "rationale": "Long-resting >30s orders on BALAMINES.NS/SIGACHI.NS show adverse markout.",
        },
    )
    assert res["n"] == 1
    assert res["data"]["row"]["current_value"] == "45"
    assert res["data"]["row"]["proposed_value"] == "20"

    # strategy_configs must be 100% untouched
    conn = sqlite3.connect(str(writable_desk_copy))
    after_cfgs = conn.execute("SELECT * FROM strategy_configs ORDER BY strategy_id").fetchall()
    count_before = conn.execute("SELECT COUNT(*) FROM config_proposals").fetchone()[0]
    conn.close()
    assert before_cfgs == after_cfgs
    assert count_before == 1

    # Rejections: same value, out of bounds, unknown strategy, short rationale
    for bad_args in (
        {"strategy_id": "STATARB_MIDCAP_V1", "param_name": "resting_timeout_sec", "proposed_value": 45, "rationale": "Same as current value."},
        {"strategy_id": "STATARB_MIDCAP_V1", "param_name": "resting_timeout_sec", "proposed_value": 9999, "rationale": "Out of bounds value."},
        {"strategy_id": "NO_SUCH_STRAT", "param_name": "resting_timeout_sec", "proposed_value": 20, "rationale": "Unknown strategy id."},
        {"strategy_id": "STATARB_MIDCAP_V1", "param_name": "resting_timeout_sec", "proposed_value": 20, "rationale": "short"},
    ):
        err = default_registry.execute("propose_strategy_config_patch", bad_args)
        assert err["ok"] is False

    conn = sqlite3.connect(str(writable_desk_copy))
    count_after = conn.execute("SELECT COUNT(*) FROM config_proposals").fetchone()[0]
    conn.close()
    assert count_after == 1


def test_trigger_kill_switch_and_incident_ticket_guarded(writable_desk_copy: Path) -> None:
    ks_ok = default_registry.execute(
        "trigger_oms_kill_switch_or_throttle",
        {
            "strategy_id": "MOMENTUM_INTRADAY_V2",
            "action": "THROTTLE",
            "symbol": "TRENT",
            "reason": "Exchange THROTTLE_LIMIT rejects during 14:15-14:45 window.",
        },
    )
    assert ks_ok["n"] == 1
    assert ks_ok["data"]["row"]["symbol"] == "TRENT.NS"

    # Symbol not in MOMENTUM_INTRADAY_V2 universe (SIGACHI.NS is not)
    ks_bad = default_registry.execute(
        "trigger_oms_kill_switch_or_throttle",
        {
            "strategy_id": "MOMENTUM_INTRADAY_V2",
            "action": "THROTTLE",
            "symbol": "SIGACHI.NS",
            "reason": "Wrong symbol for this strategy.",
        },
    )
    assert ks_bad["ok"] is False

    tkt_ok = default_registry.execute(
        "generate_tca_incident_ticket",
        {
            "strategy_id": "PAIRS_BANKING_V1",
            "date": "2026-11-25",
            "root_cause_code": RootCauseCode.NO_FAULT_FOUND.value,
            "summary": "Post-close HDFCBANK block deal is routine; execution quality is normal.",
            "confidence": 0.92,
        },
    )
    assert tkt_ok["n"] == 1
    assert tkt_ok["data"]["row"]["root_cause_code"] == "NO_FAULT_FOUND"

    tkt_bad = default_registry.execute(
        "generate_tca_incident_ticket",
        {
            "strategy_id": "PAIRS_BANKING_V1",
            "date": "2026-11-25",
            "root_cause_code": "MADE_UP_CODE",
            "summary": "Should fail enum validation.",
            "confidence": 0.5,
        },
    )
    assert tkt_bad["ok"] is False

    conn = sqlite3.connect(str(writable_desk_copy))
    assert conn.execute("SELECT COUNT(*) FROM oms_kill_switch_events").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM tca_incident_tickets").fetchone()[0] == 1
    conn.close()


def test_exactly_three_write_tools_and_excluded_from_readonly_schemas() -> None:
    write_names = {s.name for s in default_registry.list_tools() if s.is_write}
    assert write_names == {
        "propose_strategy_config_patch",
        "trigger_oms_kill_switch_or_throttle",
        "generate_tca_incident_ticket",
    }
    ro_names = [s.name for s in default_registry.list_tools(include_writes=False)]
    ro_schemas = default_registry.export_schemas(names=ro_names)
    exported_names = {s["function"]["name"] for s in ro_schemas}
    assert exported_names.isdisjoint(write_names)
