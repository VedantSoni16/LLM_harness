"""Phase 2c tests: regime tools and exact 42-tool registry verification."""

from __future__ import annotations

from pathlib import Path

import pytest

import src.tools  # noqa: F401  # registers all 42 tools
from src.tools.registry import FORBIDDEN_TOOL_ARGS, default_registry

EXPECTED_42_TOOLS: set[str] = {
    # OMS (8)
    "list_active_strategies",
    "rank_strategies_by_slippage",
    "query_fix_drop_copies",
    "compute_implementation_shortfall",
    "compute_ack_to_fill_latency_percentiles",
    "get_order_reject_and_cancel_breakdown",
    "analyze_passive_vs_aggressive_fill_split",
    "get_venue_routing_distribution",
    # L2 (8)
    "compute_post_fill_markout_curve",
    "get_l2_orderbook_imbalance_at_fills",
    "get_bid_ask_spread_regime",
    "detect_quote_stuffing_or_book_flicker",
    "estimate_temporary_vs_permanent_impact",
    "check_queue_position_starvation",
    "fetch_institutional_block_bulk_deals",
    "compute_intraday_vwap_slippage_by_bucket",
    # Regime (7)
    "get_intraday_parkinson_volatility",
    "get_volume_participation_rate",
    "check_delivery_percentage_spike",
    "get_cross_asset_beta_and_index_move",
    "detect_intraday_liquidity_droughts",
    "compute_amihud_illiquidity_ratio",
    "get_intraday_return_autocorrelation",
    # Alpha (6)
    "compute_signal_decay_ic",
    "check_alpha_to_execution_lag",
    "analyze_signal_crowding_correlation",
    "get_feature_drift_psi",
    "decompose_pnl_by_alpha_decile",
    "check_stale_market_data_ticks",
    # Rules (6)
    "check_exchange_throttle_events",
    "check_sebi_surveillance_status",
    "check_corporate_action_calendar",
    "get_macro_and_rbi_event_timestamps",
    "check_price_band_or_circuit_hits",
    "audit_margin_and_collateral_utilization",
    # Sim + writes (7)
    "simulate_passive_resting_timeout",
    "simulate_twap_slice_intervals",
    "simulate_venue_routing_override",
    "simulate_volatility_adaptive_spread_offset",
    "propose_strategy_config_patch",
    "trigger_oms_kill_switch_or_throttle",
    "generate_tca_incident_ticket",
}


def test_registry_has_exact_42_tools() -> None:
    registered = {s.name for s in default_registry.list_tools()}
    assert len(registered) == 42
    assert registered == EXPECTED_42_TOOLS

    write_tools = {s.name for s in default_registry.list_tools() if s.is_write}
    assert write_tools == {
        "propose_strategy_config_patch",
        "trigger_oms_kill_switch_or_throttle",
        "generate_tca_incident_ticket",
    }

    for schema in default_registry.export_schemas():
        props = set(schema["function"]["parameters"]["properties"].keys())
        assert props.isdisjoint(FORBIDDEN_TOOL_ARGS)


def test_seeded_regime_tools_and_rbi_vol_spike() -> None:
    if not Path("data/desk.db").exists():
        pytest.skip("data/desk.db not present")

    # RBI MPC morning shock (10:00-10:30 on 2026-12-11) should have higher Parkinson vol than midday
    vol = default_registry.execute(
        "get_intraday_parkinson_volatility",
        {"start_date": "2026-12-11", "end_date": "2026-12-11", "symbol": "TRENT", "bucket_minutes": 30},
    )
    assert vol["n"] == 375
    by_b = {b["bucket_start"]: b["parkinson_vol_bps"] for b in vol["data"]["buckets"]}
    assert by_b["2026-12-11T10:00:00"] > by_b["2026-12-11T12:00:00"]

    for tool, args in (
        ("get_volume_participation_rate", {"strategy_id": "STATARB_MIDCAP_V1", "start_date": "2026-12-14", "end_date": "2026-12-14"}),
        ("check_delivery_percentage_spike", {"start_date": "2026-11-18", "end_date": "2026-12-15"}),
        ("get_cross_asset_beta_and_index_move", {"symbol": "HDFCBANK", "start_date": "2026-12-10", "end_date": "2026-12-14"}),
        ("detect_intraday_liquidity_droughts", {"start_date": "2026-12-14", "end_date": "2026-12-14"}),
        ("compute_amihud_illiquidity_ratio", {"start_date": "2026-12-14", "end_date": "2026-12-14", "symbol": "BALAMINES"}),
        ("get_intraday_return_autocorrelation", {"symbol": "BALAMINES", "start_date": "2026-12-14", "end_date": "2026-12-14"}),
    ):
        res = default_registry.execute(tool, args)
        assert res.get("ok") is not False
        assert res["n"] > 0


@pytest.mark.parametrize(
    ("tool_name", "args"),
    [
        ("get_intraday_parkinson_volatility", {"start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("get_volume_participation_rate", {"strategy_id": "STATARB_MIDCAP_V1", "start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("check_delivery_percentage_spike", {"start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("get_cross_asset_beta_and_index_move", {"symbol": "BALAMINES", "start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("detect_intraday_liquidity_droughts", {"start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("compute_amihud_illiquidity_ratio", {"start_date": "2099-01-01", "end_date": "2099-01-02"}),
        ("get_intraday_return_autocorrelation", {"symbol": "BALAMINES", "start_date": "2099-01-01", "end_date": "2099-01-02"}),
    ],
)
def test_regime_empty_window_does_not_raise(tool_name: str, args: dict) -> None:
    if not Path("data/desk.db").exists():
        pytest.skip("data/desk.db not present")
    res = default_registry.execute(tool_name, args)
    assert res.get("ok") is not False
    assert res["n"] == 0
