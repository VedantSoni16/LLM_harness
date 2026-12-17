"""Phase 2b tests: Alpha Signal & Market Data Health tools."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.tools import alpha_tools  # noqa: F401
from src.tools.registry import default_registry


def test_seeded_alpha_core_and_thin_tools() -> None:
    if not Path("data/desk.db").exists():
        pytest.skip("data/desk.db not present")

    stale = default_registry.execute(
        "check_stale_market_data_ticks",
        {"strategy_id": "PEAD_EARNINGS_V1", "symbol": "PERSISTENT", "start_date": "2026-12-10", "end_date": "2026-12-10"},
    )
    assert stale["n"] > 0
    assert stale["data"]["n_stale"] == stale["n"]
    assert stale["data"]["affected"][0]["date"] == "2026-12-10"

    psi = default_registry.execute(
        "get_feature_drift_psi",
        {"strategy_id": "PEAD_EARNINGS_V1", "symbol": "PERSISTENT", "start_date": "2026-12-10", "end_date": "2026-12-10", "psi_threshold": 0.30},
    )
    assert psi["data"]["n_above_threshold"] == psi["n"]
    assert psi["data"]["mean_psi"] > 0.30

    # Clean control must have 0 stale ticks and 0 PSI alerts
    ctrl_stale = default_registry.execute(
        "check_stale_market_data_ticks",
        {"strategy_id": "PAIRS_BANKING_V1"},
    )
    assert ctrl_stale["data"]["n_stale"] == 0

    ic = default_registry.execute(
        "compute_signal_decay_ic",
        {"strategy_id": "STATARB_MIDCAP_V1", "start_date": "2026-11-18", "end_date": "2026-12-15"},
    )
    assert ic["n"] > 10
    assert set(ic["data"]["ic"].keys()) == {"1m", "5m", "30m"}

    # Thin alpha tools smoke
    lag = default_registry.execute(
        "check_alpha_to_execution_lag",
        {"strategy_id": "STATARB_MIDCAP_V1", "start_date": "2026-12-14", "end_date": "2026-12-14"},
    )
    assert lag["n"] > 0

    crowd = default_registry.execute(
        "analyze_signal_crowding_correlation",
        {"start_date": "2026-11-18", "end_date": "2026-12-15"},
    )
    assert crowd["n"] > 0

    dec = default_registry.execute(
        "decompose_pnl_by_alpha_decile",
        {"strategy_id": "STATARB_MIDCAP_V1", "start_date": "2026-11-18", "end_date": "2026-12-15"},
    )
    assert len(dec["data"]["buckets"]) >= 5


@pytest.mark.parametrize(
    ("tool_name", "args"),
    [
        ("check_stale_market_data_ticks", {"start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("get_feature_drift_psi", {"start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("compute_signal_decay_ic", {"strategy_id": "STATARB_MIDCAP_V1", "start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("check_alpha_to_execution_lag", {"strategy_id": "STATARB_MIDCAP_V1", "start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("analyze_signal_crowding_correlation", {"start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("decompose_pnl_by_alpha_decile", {"strategy_id": "STATARB_MIDCAP_V1", "start_date": "2099-01-01", "end_date": "2099-01-02"}),
    ],
)
def test_alpha_empty_window_does_not_raise(tool_name: str, args: dict) -> None:
    if not Path("data/desk.db").exists():
        pytest.skip("data/desk.db not present")
    res = default_registry.execute(tool_name, args)
    assert res.get("ok") is not False
    assert res["n"] == 0
