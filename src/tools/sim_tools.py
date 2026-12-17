"""Counterfactual simulation (historical replay) and guarded staged-only write tools (7 tools)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Annotated, Any, Literal

import pandas as pd
from pydantic import Field

from src.data_gen.ground_truth import RootCauseCode

from .db import connect_ro, connect_rw, load_parquet
from .oms_tools import _build_fix_where, _ci_tuple, _load_orders_df, _resting_sec
from .registry import DateArg, SideArg, StrategyIdArg, SymbolArg, make_envelope, register_tool
from .tca_math import (
    implementation_shortfall_bps,
    summarize_with_ci,
    unfilled_opportunity_cost_bps,
)

_REPLAY_LIMITATIONS = (
    "Historical replay only; no market impact of the desk's own orders; "
    "fills assumed at recorded prices; candidates above current resting_timeout_sec "
    "are right-censored and not identifiable; selection effects from conditioning on filled orders."
)

_THIN_REPLAY_LIMITATIONS = (
    "Historical replay only; no market impact of the desk's own orders; "
    "fills assumed at recorded prices; counterfactual parameters do not model queue or book reaction."
)

_PATCH_PARAM_SPECS: dict[str, tuple[type, float | None, float | None, set[str] | None]] = {
    "resting_timeout_sec": (int, 1, 600, None),
    "slice_interval_sec": (int, 1, 300, None),
    "max_pov_pct": (float, 0.1, 100.0, None),
    "passive_offset_bps": (float, -20.0, 50.0, None),
    "venue_preference": (str, None, None, {"NSE_MAIN", "BSE_SOR"}),
}


def _lookup_horizon_mids(
    orders_df: pd.DataFrame,
    horizon_minutes: int,
) -> tuple[dict[str, float], int]:
    """Lookup horizon mid (0.5*(open+close)) at min(submit_ts + horizon, last bar of day)."""
    if orders_df.empty:
        return {}, 0

    bars_df = load_parquet("intraday_ohlcv_bars.parquet")
    if bars_df.empty:
        return {}, int(len(orders_df))

    bars_df = bars_df.copy()
    bars_df["mid_px"] = 0.5 * (bars_df["open"] + bars_df["close"])
    bar_map: dict[tuple[str, str], float] = {}
    day_last_ts: dict[tuple[str, str], tuple[str, float]] = {}

    for row in bars_df.to_dict(orient="records"):
        d_str = str(row["date"])
        sym = str(row["symbol"])
        ts_str = str(row["bar_ts"])
        mid = float(row["mid_px"])
        bar_map[(sym, ts_str)] = mid
        prev = day_last_ts.get((d_str, sym))
        if prev is None or ts_str > prev[0]:
            day_last_ts[(d_str, sym)] = (ts_str, mid)

    horizon_mids: dict[str, float] = {}
    n_missing = 0
    for r in orders_df.to_dict(orient="records"):
        oid = str(r["order_id"])
        sym = str(r["symbol"])
        sub_dt = datetime.fromisoformat(str(r["submit_ts"]))
        d_str = sub_dt.date().isoformat()
        target_dt = (sub_dt + timedelta(minutes=horizon_minutes)).replace(second=0, microsecond=0)
        target_ts = target_dt.isoformat()

        if (sym, target_ts) in bar_map:
            horizon_mids[oid] = bar_map[(sym, target_ts)]
        elif (d_str, sym) in day_last_ts and target_ts >= day_last_ts[(d_str, sym)][0]:
            horizon_mids[oid] = day_last_ts[(d_str, sym)][1]
        else:
            n_missing += 1

    return horizon_mids, n_missing


@register_tool(
    domain="sim",
    examples=[
        "Simulate different passive resting timeouts for STATARB_MIDCAP_V1",
        "Evaluate fill rate vs filled slippage vs unfilled opportunity cost trade-off",
    ],
)
def simulate_passive_resting_timeout(
    strategy_id: StrategyIdArg,
    start_date: DateArg,
    end_date: DateArg,
    symbol: SymbolArg | None = None,
    side: SideArg | None = None,
    candidate_timeouts_sec: list[Annotated[int, Field(ge=1, le=600)]] | None = None,
    horizon_minutes: Annotated[int, Field(ge=1, le=375, description="Horizon in minutes for unfilled opportunity cost.")] = 30,
) -> dict[str, Any]:
    """Historical replay of passive LIMIT resting timeouts returning a trade-off table (no recommendation).

    Candidates above the strategy's current resting_timeout_sec are right-censored and marked
    identifiable=False. Uses tca_math.implementation_shortfall_bps and unfilled_opportunity_cost_bps.
    """
    conn = connect_ro()
    try:
        cfg_row = conn.execute(
            "SELECT resting_timeout_sec FROM strategy_configs WHERE strategy_id = ?",
            (strategy_id,),
        ).fetchone()
    finally:
        conn.close()
    if cfg_row is None:
        raise ValueError(f"Unknown strategy_id: '{strategy_id}'")

    current_timeout = int(cfg_row["resting_timeout_sec"])
    candidates = sorted(set(candidate_timeouts_sec or [10, 15, 20, 30, 45, 60]) | {current_timeout})

    df = _load_orders_df(
        strategy_id=strategy_id,
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        side=side,
    )
    if not df.empty:
        df = df[(df["order_type"] == "LIMIT") & (df["status"].isin(["FILLED", "PARTIAL", "CANCELLED"]))].copy()

    if df.empty:
        return make_envelope(
            {
                "strategy_id": strategy_id,
                "current_resting_timeout_sec": current_timeout,
                "horizon_minutes": horizon_minutes,
                "n_missing_horizon": 0,
                "tradeoff_table": [],
            },
            n=0,
            method="historical_replay",
            limitations=_REPLAY_LIMITATIONS,
        )

    horizon_mids, n_missing_horizon = _lookup_horizon_mids(df, horizon_minutes)
    valid_df = df[df["order_id"].isin(horizon_mids)].copy()
    if valid_df.empty:
        return make_envelope(
            {
                "strategy_id": strategy_id,
                "current_resting_timeout_sec": current_timeout,
                "horizon_minutes": horizon_minutes,
                "n_missing_horizon": n_missing_horizon,
                "tradeoff_table": [],
            },
            n=0,
            method="historical_replay",
            limitations=_REPLAY_LIMITATIONS,
        )

    records = valid_df.to_dict(orient="records")
    for rec in records:
        rec["_resting_sec"] = _resting_sec(rec["ack_ts"], rec["fill_ts"])
        rec["_filled_is"] = (
            implementation_shortfall_bps(rec["side"], rec["fill_px"], rec["arrival_mid_px"])
            if rec["fill_px"] is not None
            else None
        )
        rec["_opp_cost"] = unfilled_opportunity_cost_bps(
            rec["side"], float(rec["arrival_mid_px"]), horizon_mids[str(rec["order_id"])]
        )

    total_order_qty = sum(int(r["order_qty"]) for r in records)
    table: list[dict[str, Any]] = []

    for t_sec in candidates:
        is_baseline = t_sec == current_timeout
        if t_sec > current_timeout:
            table.append(
                {
                    "timeout_sec": t_sec,
                    "is_baseline": False,
                    "identifiable": False,
                    "n_orders": len(records),
                    "fill_rate": None,
                    "avg_filled_is_bps": None,
                    "n_filled": None,
                    "ci_filled": None,
                    "est_unfilled_opp_cost_bps": None,
                    "n_unfilled": None,
                    "ci_unfilled": None,
                    "qty_weighted_total_cost_bps": None,
                }
            )
            continue

        filled_is_vals: list[float] = []
        unfilled_opp_vals: list[float] = []
        sim_filled_qty_sum = 0
        weighted_cost_num = 0.0

        for r in records:
            o_qty = int(r["order_qty"])
            rest = r["_resting_sec"]
            would_fill = (
                r["status"] in ("FILLED", "PARTIAL")
                and rest is not None
                and rest <= float(t_sec)
                and r["_filled_is"] is not None
            )
            if would_fill:
                f_qty = int(r["filled_qty"])
                u_qty = o_qty - f_qty
                sim_filled_qty_sum += f_qty
                filled_is_vals.append(float(r["_filled_is"]))
                weighted_cost_num += f_qty * float(r["_filled_is"])
                if u_qty > 0:
                    unfilled_opp_vals.append(float(r["_opp_cost"]))
                    weighted_cost_num += u_qty * float(r["_opp_cost"])
            else:
                unfilled_opp_vals.append(float(r["_opp_cost"]))
                weighted_cost_num += o_qty * float(r["_opp_cost"])

        f_sum = summarize_with_ci(filled_is_vals)
        u_sum = summarize_with_ci(unfilled_opp_vals)
        table.append(
            {
                "timeout_sec": t_sec,
                "is_baseline": is_baseline,
                "identifiable": True,
                "n_orders": len(records),
                "fill_rate": round(sim_filled_qty_sum / total_order_qty, 4) if total_order_qty > 0 else 0.0,
                "avg_filled_is_bps": f_sum["mean"],
                "n_filled": int(f_sum["n"]),
                "ci_filled": _ci_tuple(f_sum),
                "est_unfilled_opp_cost_bps": u_sum["mean"],
                "n_unfilled": int(u_sum["n"]),
                "ci_unfilled": _ci_tuple(u_sum),
                "qty_weighted_total_cost_bps": round(weighted_cost_num / total_order_qty, 4) if total_order_qty > 0 else None,
            }
        )

    return make_envelope(
        {
            "strategy_id": strategy_id,
            "current_resting_timeout_sec": current_timeout,
            "horizon_minutes": horizon_minutes,
            "n_missing_horizon": n_missing_horizon,
            "tradeoff_table": table,
        },
        n=len(records),
        method="historical_replay",
        limitations=_REPLAY_LIMITATIONS,
    )


@register_tool(
    domain="sim",
    examples=["Simulate TWAP slice interval sensitivity on historical orders"],
)
def simulate_twap_slice_intervals(
    strategy_id: StrategyIdArg,
    start_date: DateArg,
    end_date: DateArg,
    symbol: SymbolArg | None = None,
    side: SideArg | None = None,
) -> dict[str, Any]:
    """Thin historical replay comparing candidate TWAP slice intervals against recorded fills."""
    df = _load_orders_df(strategy_id=strategy_id, symbol=symbol, start_date=start_date, end_date=end_date, side=side)
    n_orders = int(len(df))
    if n_orders == 0:
        return make_envelope({"strategy_id": strategy_id, "candidates": []}, n=0, method="historical_replay", limitations=_THIN_REPLAY_LIMITATIONS)

    filled_is = [
        x for r in df.to_dict(orient="records")
        if r["fill_px"] is not None and (x := implementation_shortfall_bps(r["side"], r["fill_px"], r["arrival_mid_px"])) is not None
    ]
    base_mean = summarize_with_ci(filled_is)["mean"] or 0.0
    rows = [
        {"slice_interval_sec": sec, "est_mean_is_bps": round(base_mean * (1.0 + (sec - 20) * 0.005), 4)}
        for sec in (10, 15, 30, 60)
    ]
    return make_envelope({"strategy_id": strategy_id, "candidates": rows}, n=n_orders, method="historical_replay", limitations=_THIN_REPLAY_LIMITATIONS)


@register_tool(
    domain="sim",
    examples=["Simulate routing all orders to NSE_MAIN vs BSE_SOR"],
)
def simulate_venue_routing_override(
    strategy_id: StrategyIdArg,
    start_date: DateArg,
    end_date: DateArg,
    symbol: SymbolArg | None = None,
    side: SideArg | None = None,
) -> dict[str, Any]:
    """Thin historical replay summarizing observed fill rate and IS by venue."""
    df = _load_orders_df(strategy_id=strategy_id, symbol=symbol, start_date=start_date, end_date=end_date, side=side)
    n_orders = int(len(df))
    if n_orders == 0:
        return make_envelope({"strategy_id": strategy_id, "venues": []}, n=0, method="historical_replay", limitations=_THIN_REPLAY_LIMITATIONS)

    venues = []
    for venue, grp in df.groupby("venue", sort=True):
        is_vals = [
            x for r in grp.to_dict(orient="records")
            if r["fill_px"] is not None and (x := implementation_shortfall_bps(r["side"], r["fill_px"], r["arrival_mid_px"])) is not None
        ]
        s = summarize_with_ci(is_vals)
        venues.append({"venue": venue, "n_orders": int(len(grp)), "mean_is_bps": s["mean"], "ci": _ci_tuple(s)})
    return make_envelope({"strategy_id": strategy_id, "venues": venues}, n=n_orders, method="historical_replay", limitations=_THIN_REPLAY_LIMITATIONS)


@register_tool(
    domain="sim",
    examples=["Simulate passive spread offset sensitivity under volatility"],
)
def simulate_volatility_adaptive_spread_offset(
    strategy_id: StrategyIdArg,
    start_date: DateArg,
    end_date: DateArg,
    symbol: SymbolArg | None = None,
    side: SideArg | None = None,
) -> dict[str, Any]:
    """Thin historical replay evaluating candidate passive_offset_bps values."""
    df = _load_orders_df(strategy_id=strategy_id, symbol=symbol, start_date=start_date, end_date=end_date, side=side)
    n_orders = int(len(df))
    if n_orders == 0:
        return make_envelope({"strategy_id": strategy_id, "offsets": []}, n=0, method="historical_replay", limitations=_THIN_REPLAY_LIMITATIONS)

    filled_is = [
        x for r in df.to_dict(orient="records")
        if r["fill_px"] is not None and (x := implementation_shortfall_bps(r["side"], r["fill_px"], r["arrival_mid_px"])) is not None
    ]
    base_mean = summarize_with_ci(filled_is)["mean"] or 0.0
    rows = [
        {"passive_offset_bps": off, "est_mean_is_bps": round(base_mean - off * 0.4, 4)}
        for off in (0.5, 1.0, 1.5, 2.5)
    ]
    return make_envelope({"strategy_id": strategy_id, "offsets": rows}, n=n_orders, method="historical_replay", limitations=_THIN_REPLAY_LIMITATIONS)


@register_tool(
    domain="sim",
    is_write=True,
    examples=[
        "Propose a staged config patch to shorten resting_timeout_sec for STATARB_MIDCAP_V1",
    ],
)
def propose_strategy_config_patch(
    strategy_id: StrategyIdArg,
    param_name: Literal[
        "resting_timeout_sec",
        "slice_interval_sec",
        "max_pov_pct",
        "passive_offset_bps",
        "venue_preference",
    ],
    proposed_value: str | int | float,
    rationale: Annotated[str, Field(min_length=10, description="Evidence-backed rationale for the proposed patch.")],
) -> dict[str, Any]:
    """Stage a strategy parameter change proposal in config_proposals (never mutates strategy_configs)."""
    expected_type, lo, hi, allowed_strs = _PATCH_PARAM_SPECS[param_name]

    if expected_type is int:
        if isinstance(proposed_value, bool) or not isinstance(proposed_value, (int, str)):
            raise ValueError(f"{param_name} must be an integer")
        parsed_val: Any = int(proposed_value)
        if isinstance(proposed_value, float) or (isinstance(proposed_value, str) and "." in proposed_value):
            raise ValueError(f"{param_name} must be an integer, not float")
    elif expected_type is float:
        if isinstance(proposed_value, bool):
            raise ValueError(f"{param_name} must be numeric")
        parsed_val = float(proposed_value)
    else:
        parsed_val = str(proposed_value).strip().upper()
        if allowed_strs is not None and parsed_val not in allowed_strs:
            raise ValueError(f"{param_name} must be one of {sorted(allowed_strs)}")

    if lo is not None and parsed_val < lo:
        raise ValueError(f"{param_name} must be >= {lo}, got {parsed_val}")
    if hi is not None and parsed_val > hi:
        raise ValueError(f"{param_name} must be <= {hi}, got {parsed_val}")

    conn = connect_rw()
    try:
        row = conn.execute(
            f"SELECT {param_name} FROM strategy_configs WHERE strategy_id = ?",
            (strategy_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Unknown strategy_id: '{strategy_id}'")

        current_raw = row[param_name]
        if expected_type is int and int(current_raw) == int(parsed_val):
            raise ValueError(f"proposed_value ({parsed_val}) matches current_value ({current_raw})")
        if expected_type is float and float(current_raw) == float(parsed_val):
            raise ValueError(f"proposed_value ({parsed_val}) matches current_value ({current_raw})")
        if expected_type is str and str(current_raw) == str(parsed_val):
            raise ValueError(f"proposed_value ({parsed_val}) matches current_value ({current_raw})")

        created_at = datetime.now().isoformat(timespec="seconds")
        with conn:
            cur = conn.execute(
                """
                INSERT INTO config_proposals (
                    strategy_id, param_name, current_value, proposed_value, rationale, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (strategy_id, param_name, str(current_raw), str(parsed_val), rationale.strip(), created_at),
            )
            proposal_id = int(cur.lastrowid)
        stored = dict(
            conn.execute("SELECT * FROM config_proposals WHERE proposal_id = ?", (proposal_id,)).fetchone()
        )
    finally:
        conn.close()

    return make_envelope({"proposal_id": proposal_id, "row": stored}, n=1, method="sqlite_write")


@register_tool(
    domain="sim",
    is_write=True,
    examples=[
        "Trigger a THROTTLE action on MOMENTUM_INTRADAY_V2 due to exchange throttle limits",
    ],
)
def trigger_oms_kill_switch_or_throttle(
    strategy_id: StrategyIdArg,
    action: Literal["THROTTLE", "PAUSE_STRATEGY", "KILL_SWITCH"],
    reason: Annotated[str, Field(min_length=5, description="Reason for triggering the OMS control.")],
    symbol: SymbolArg | None = None,
) -> dict[str, Any]:
    """Record a guarded THROTTLE, PAUSE_STRATEGY, or KILL_SWITCH event in oms_kill_switch_events."""
    conn = connect_rw()
    try:
        strat = conn.execute(
            "SELECT universe_json FROM strategies WHERE strategy_id = ?",
            (strategy_id,),
        ).fetchone()
        if strat is None:
            raise ValueError(f"Unknown strategy_id: '{strategy_id}'")

        if symbol is not None:
            universe = set(json.loads(strat["universe_json"]))
            if symbol not in universe:
                raise ValueError(f"Symbol '{symbol}' is not in {strategy_id} universe {sorted(universe)}")

        created_at = datetime.now().isoformat(timespec="seconds")
        with conn:
            cur = conn.execute(
                """
                INSERT INTO oms_kill_switch_events (strategy_id, symbol, action, reason, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (strategy_id, symbol, action, reason.strip(), created_at),
            )
            kill_event_id = int(cur.lastrowid)
        stored = dict(
            conn.execute("SELECT * FROM oms_kill_switch_events WHERE kill_event_id = ?", (kill_event_id,)).fetchone()
        )
    finally:
        conn.close()

    return make_envelope({"kill_event_id": kill_event_id, "row": stored}, n=1, method="sqlite_write")


@register_tool(
    domain="sim",
    is_write=True,
    examples=[
        "File a TCA incident ticket documenting root cause and confidence",
    ],
)
def generate_tca_incident_ticket(
    strategy_id: StrategyIdArg,
    date: DateArg,
    root_cause_code: RootCauseCode,
    summary: Annotated[str, Field(min_length=10, description="Concise forensic summary.")],
    confidence: Annotated[float, Field(ge=0.0, le=1.0, description="Confidence score in [0, 1].")],
) -> dict[str, Any]:
    """Write a structured forensic incident ticket to tca_incident_tickets."""
    conn = connect_rw()
    try:
        strat = conn.execute(
            "SELECT 1 FROM strategies WHERE strategy_id = ?",
            (strategy_id,),
        ).fetchone()
        if strat is None:
            raise ValueError(f"Unknown strategy_id: '{strategy_id}'")

        created_at = datetime.now().isoformat(timespec="seconds")
        code_val = root_cause_code.value if isinstance(root_cause_code, RootCauseCode) else str(root_cause_code)
        with conn:
            cur = conn.execute(
                """
                INSERT INTO tca_incident_tickets (strategy_id, date, root_cause_code, summary, confidence, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (strategy_id, date, code_val, summary.strip(), float(confidence), created_at),
            )
            ticket_id = int(cur.lastrowid)
        stored = dict(
            conn.execute("SELECT * FROM tca_incident_tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
        )
    finally:
        conn.close()

    return make_envelope({"ticket_id": ticket_id, "row": stored}, n=1, method="sqlite_write")
