"""Phase 2b tests: Exchange Rules & Calendar tools."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.tools import rules_tools  # noqa: F401
from src.tools.registry import default_registry


def test_seeded_rules_core_and_thin_tools() -> None:
    if not Path("data/desk.db").exists():
        pytest.skip("data/desk.db not present")

    thr = default_registry.execute(
        "check_exchange_throttle_events",
        {"start_date": "2026-12-11", "end_date": "2026-12-11"},
    )
    assert thr["n"] == 1
    assert thr["data"][0]["start_ts"].endswith("14:15:00")

    corp = default_registry.execute(
        "check_corporate_action_calendar",
        {"symbol": "PERSISTENT", "start_date": "2026-12-01", "end_date": "2026-12-15"},
    )
    assert corp["n"] == 1
    assert corp["data"][0]["date"] == "2026-12-10"
    assert corp["data"][0]["payload"]["dividend_per_share"] == pytest.approx(20.0)
    assert corp["data"][0]["ex_div_adjustment_inr"] == pytest.approx(20.0)

    rbi = default_registry.execute(
        "get_macro_and_rbi_event_timestamps",
        {"start_date": "2026-12-11", "end_date": "2026-12-11"},
    )
    assert rbi["n"] == 1
    assert rbi["data"][0]["start_ts"].endswith("10:00:00")

    # Thin tools smoke
    asm = default_registry.execute("check_sebi_surveillance_status", {"symbol": "BALAMINES"})
    assert asm["n"] == 0
    pb = default_registry.execute("check_price_band_or_circuit_hits", {"symbol": "BALAMINES"})
    assert pb["n"] == 0
    mgn = default_registry.execute(
        "audit_margin_and_collateral_utilization",
        {"strategy_id": "STATARB_MIDCAP_V1", "start_date": "2026-12-14", "end_date": "2026-12-14"},
    )
    assert mgn["n"] > 0
    assert mgn["data"]["gross_notional_inr"] > 0


@pytest.mark.parametrize(
    ("tool_name", "args"),
    [
        ("check_exchange_throttle_events", {"start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("check_corporate_action_calendar", {"start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("get_macro_and_rbi_event_timestamps", {"start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("check_sebi_surveillance_status", {"start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("check_price_band_or_circuit_hits", {"start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("audit_margin_and_collateral_utilization", {"strategy_id": "STATARB_MIDCAP_V1", "start_date": "2099-01-01", "end_date": "2099-01-02"}),
    ],
)
def test_rules_empty_window_does_not_raise(tool_name: str, args: dict) -> None:
    if not Path("data/desk.db").exists():
        pytest.skip("data/desk.db not present")
    res = default_registry.execute(tool_name, args)
    assert res.get("ok") is not False
    assert res["n"] == 0
