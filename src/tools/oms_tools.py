"""OMS & Execution tools (8 tools).

Primary TCA benchmark convention:
- Implementation Shortfall (IS) in bps = side_sign * (fill_price - arrival_mid) / arrival_mid * 10000
  where side_sign = +1 for BUY and -1 for SELL, and positive values represent cost.
- Parent-level IS aggregates child fills by parent_algo_id using quantity-weighted average fill price
  via ``src.tools.tca_math.aggregate_parent_orders``.
- VWAP slippage is a separate secondary metric implemented in ``compute_intraday_vwap_slippage_by_bucket``.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
from pydantic import Field

from .db import connect_ro
from .registry import DateArg, SideArg, StrategyIdArg, SymbolArg, make_envelope, register_tool
from .tca_math import (
    aggregate_parent_orders,
    implementation_shortfall_bps,
    summarize_with_ci,
)


def _build_fix_where(
    *,
    strategy_id: str | None = None,
    symbol: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    side: str | None = None,
    status: str | None = None,
) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if strategy_id is not None:
        clauses.append("strategy_id = ?")
        params.append(strategy_id)
    if symbol is not None:
        clauses.append("symbol = ?")
        params.append(symbol)
    if start_date is not None:
        clauses.append("substr(submit_ts, 1, 10) >= ?")
        params.append(start_date)
    if end_date is not None:
        clauses.append("substr(submit_ts, 1, 10) <= ?")
        params.append(end_date)
    if side is not None:
        clauses.append("side = ?")
        params.append(side)
    if status is not None:
        clauses.append("status = ?")
        params.append(status)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return where_sql, params


def _load_orders_df(
    *,
    strategy_id: str | None = None,
    symbol: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    side: str | None = None,
) -> pd.DataFrame:
    where_sql, params = _build_fix_where(
        strategy_id=strategy_id,
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        side=side,
    )
    sql = f"""
        SELECT order_id, parent_algo_id, strategy_id, symbol, side, order_type,
               arrival_mid_px, fill_px, order_qty, filled_qty, status, reject_reason,
               submit_ts, ack_ts, fill_ts, venue
        FROM fix_order_logs
        {where_sql}
        ORDER BY submit_ts ASC, order_id ASC
    """
    conn = connect_ro()
    try:
        rows = conn.execute(sql, params).fetchall()
    finally:
        conn.close()
    if not rows:
        return pd.DataFrame(
            columns=[
                "order_id", "parent_algo_id", "strategy_id", "symbol", "side", "order_type",
                "arrival_mid_px", "fill_px", "order_qty", "filled_qty", "status", "reject_reason",
                "submit_ts", "ack_ts", "fill_ts", "venue",
            ]
        )
    return pd.DataFrame([dict(r) for r in rows])


def _ci_tuple(summary: dict[str, Any]) -> tuple[float, float] | None:
    if summary["ci_lower"] is None or summary["ci_upper"] is None:
        return None
    return (summary["ci_lower"], summary["ci_upper"])


def _compute_parent_is_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Shared parent-grain IS aggregation & CI summary using tca_math."""
    if df.empty:
        summary = summarize_with_ci([])
        return {
            "n_child_orders": 0,
            "n_filled_parents": 0,
            "mean_is_bps": summary["mean"],
            "std_err_bps": summary["std_err"],
            "ci": _ci_tuple(summary),
            "insufficient_evidence": summary["insufficient_evidence"],
        }
    parents = aggregate_parent_orders(df)
    filled_is = parents["is_bps"].dropna().tolist()
    summary = summarize_with_ci(filled_is)
    return {
        "n_child_orders": int(len(df)),
        "n_filled_parents": int(summary["n"]),
        "mean_is_bps": summary["mean"],
        "std_err_bps": summary["std_err"],
        "ci": _ci_tuple(summary),
        "insufficient_evidence": summary["insufficient_evidence"],
    }


def _ack_latency_ms(submit_ts: str, ack_ts: str) -> float:
    return round((datetime.fromisoformat(ack_ts) - datetime.fromisoformat(submit_ts)).total_seconds() * 1000.0, 3)


def _resting_sec(ack_ts: str, fill_ts: str | None) -> float | None:
    if not fill_ts:
        return None
    return round((datetime.fromisoformat(fill_ts) - datetime.fromisoformat(ack_ts)).total_seconds(), 3)


@register_tool(
    domain="oms",
    examples=[
        "List all active trading strategies and their execution parameters",
        "Show strategy configurations including resting timeout and venue preference",
    ],
)
def list_active_strategies(include_inactive: bool = False) -> dict[str, Any]:
    """Return trading strategies joined with their current execution parameters from strategy_configs."""
    where_sql = "" if include_inactive else "WHERE s.active = 1"
    sql = f"""
        SELECT s.strategy_id, s.name, s.archetype, s.universe_json, s.active,
               c.resting_timeout_sec, c.slice_interval_sec, c.max_pov_pct,
               c.venue_preference, c.passive_offset_bps, c.updated_at
        FROM strategies s
        JOIN strategy_configs c ON s.strategy_id = c.strategy_id
        {where_sql}
        ORDER BY s.strategy_id ASC
    """
    conn = connect_ro()
    try:
        rows = conn.execute(sql).fetchall()
    finally:
        conn.close()

    data = []
    for r in rows:
        d = dict(r)
        d["universe"] = json.loads(d.pop("universe_json"))
        data.append(d)
    return make_envelope(data, n=len(data), method="sqlite_query")


@register_tool(
    domain="oms",
    examples=[
        "Compute implementation shortfall in bps for a strategy over a date range",
        "Measure parent-order slippage vs arrival mid for STATARB_MIDCAP_V1",
    ],
)
def compute_implementation_shortfall(
    strategy_id: StrategyIdArg,
    start_date: DateArg,
    end_date: DateArg,
    symbol: SymbolArg | None = None,
    side: SideArg | None = None,
) -> dict[str, Any]:
    """Compute parent-algo grain Implementation Shortfall (bps) vs arrival_mid_px (positive = cost).

    Uses quantity-weighted average fill price per parent_algo_id via ``tca_math.aggregate_parent_orders``.
    For VWAP slippage, use ``compute_intraday_vwap_slippage_by_bucket`` instead.
    """
    df = _load_orders_df(
        strategy_id=strategy_id,
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        side=side,
    )
    stats = _compute_parent_is_summary(df)
    payload = {
        "strategy_id": strategy_id,
        "symbol": symbol,
        "side": side,
        "start_date": start_date,
        "end_date": end_date,
        "grain": "parent_algo",
        "benchmark": "arrival_mid_px",
        **stats,
    }
    return make_envelope(payload, n=stats["n_filled_parents"], ci=stats["ci"], method="sqlite_query")


@register_tool(
    domain="oms",
    examples=[
        "Rank all active strategies by implementation shortfall slippage",
        "Which strategy has the highest execution cost over the period?",
    ],
)
def rank_strategies_by_slippage(
    start_date: DateArg,
    end_date: DateArg,
    symbol: SymbolArg | None = None,
    side: SideArg | None = None,
) -> dict[str, Any]:
    """Rank active strategies by parent-algo grain Implementation Shortfall (bps) vs arrival_mid_px (positive = cost).

    Uses the exact same loader and ``tca_math.aggregate_parent_orders`` pipeline as
    ``compute_implementation_shortfall``. For VWAP slippage, use ``compute_intraday_vwap_slippage_by_bucket``.
    """
    conn = connect_ro()
    try:
        active_ids = [
            r["strategy_id"]
            for r in conn.execute("SELECT strategy_id FROM strategies WHERE active = 1 ORDER BY strategy_id").fetchall()
        ]
    finally:
        conn.close()

    all_df = _load_orders_df(
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        side=side,
    )
    if not all_df.empty:
        all_df = all_df[all_df["strategy_id"].isin(active_ids)]

    ranked: list[dict[str, Any]] = []
    for sid in active_ids:
        sub_df = all_df[all_df["strategy_id"] == sid] if not all_df.empty else all_df
        stats = _compute_parent_is_summary(sub_df)
        ranked.append(
            {
                "strategy_id": sid,
                "grain": "parent_algo",
                "benchmark": "arrival_mid_px",
                **stats,
            }
        )

    ranked.sort(
        key=lambda r: (r["mean_is_bps"] is None, -(r["mean_is_bps"] or 0.0), r["strategy_id"])
    )
    return make_envelope(ranked, n=len(ranked), method="sqlite_query")


@register_tool(
    domain="oms",
    examples=[
        "Inspect raw FIX child order drop copies for a strategy or symbol",
        "Fetch rejected or filled child orders with timestamps and prices",
    ],
)
def query_fix_drop_copies(
    strategy_id: StrategyIdArg | None = None,
    symbol: SymbolArg | None = None,
    start_date: DateArg | None = None,
    end_date: DateArg | None = None,
    side: SideArg | None = None,
    status: Literal["FILLED", "PARTIAL", "REJECTED", "CANCELLED"] | None = None,
    limit: Annotated[int, Field(ge=1, le=500, description="Max rows to return (1..500).")] = 50,
) -> dict[str, Any]:
    """Query FIX child order drop copies with deterministic ordering and derived resting_sec / ack_latency_ms."""
    where_sql, params = _build_fix_where(
        strategy_id=strategy_id,
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        side=side,
        status=status,
    )
    conn = connect_ro()
    try:
        total_matching = int(
            conn.execute(f"SELECT COUNT(*) FROM fix_order_logs {where_sql}", params).fetchone()[0]
        )
        raw_rows = conn.execute(
            f"""
            SELECT order_id, parent_algo_id, strategy_id, symbol, side, order_type,
                   arrival_mid_px, fill_px, order_qty, filled_qty, status, reject_reason,
                   submit_ts, ack_ts, fill_ts, venue
            FROM fix_order_logs
            {where_sql}
            ORDER BY submit_ts ASC, order_id ASC
            LIMIT ?
            """,
            [*params, limit],
        ).fetchall()
    finally:
        conn.close()

    rows = []
    for r in raw_rows:
        rows.append(
            {
                "order_id": r["order_id"],
                "parent_algo_id": r["parent_algo_id"],
                "strategy_id": r["strategy_id"],
                "symbol": r["symbol"],
                "side": r["side"],
                "order_type": r["order_type"],
                "arrival_mid_px": r["arrival_mid_px"],
                "fill_px": r["fill_px"],
                "order_qty": r["order_qty"],
                "filled_qty": r["filled_qty"],
                "status": r["status"],
                "reject_reason": r["reject_reason"],
                "submit_ts": r["submit_ts"],
                "ack_latency_ms": _ack_latency_ms(r["submit_ts"], r["ack_ts"]),
                "resting_sec": _resting_sec(r["ack_ts"], r["fill_ts"]),
                "venue": r["venue"],
            }
        )

    return make_envelope(
        {"total_matching": total_matching, "returned": len(rows), "rows": rows},
        n=total_matching,
        method="sqlite_query",
    )


@register_tool(
    domain="oms",
    examples=[
        "Break down order rejections and cancellations by status and reject reason",
        "Check THROTTLE_LIMIT rejections across time buckets",
    ],
)
def get_order_reject_and_cancel_breakdown(
    strategy_id: StrategyIdArg | None = None,
    symbol: SymbolArg | None = None,
    start_date: DateArg | None = None,
    end_date: DateArg | None = None,
    side: SideArg | None = None,
    bucket_minutes: Annotated[int, Field(ge=1, le=375, description="Optional intraday bucket size in minutes.")] | None = None,
) -> dict[str, Any]:
    """Summarize order status and reject_reason counts/shares, optionally bucketed by intraday time."""
    df = _load_orders_df(
        strategy_id=strategy_id,
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        side=side,
    )
    total = int(len(df))
    if total == 0:
        return make_envelope(
            {"total_orders": 0, "by_status": [], "reject_reasons": [], "time_buckets": [] if bucket_minutes else None},
            n=0,
            method="sqlite_query",
        )

    by_status = []
    for st, grp in df.groupby("status", dropna=False):
        cnt = int(len(grp))
        by_status.append({"status": st, "count": cnt, "share": round(cnt / total, 4)})

    rej_df = df[df["reject_reason"].notna()]
    reject_reasons = []
    for reason, grp in rej_df.groupby("reject_reason"):
        cnt = int(len(grp))
        reject_reasons.append(
            {
                "reject_reason": reason,
                "count": cnt,
                "share_of_all_orders": round(cnt / total, 4),
                "share_of_rejects": round(cnt / len(rej_df), 4),
            }
        )

    time_buckets = None
    if bucket_minutes is not None:
        ts_series = pd.to_datetime(df["submit_ts"])
        df_b = df.copy()
        df_b["bucket_start"] = ts_series.dt.floor(f"{bucket_minutes}min").dt.strftime("%Y-%m-%dT%H:%M:%S")
        time_buckets = []
        for b_start, grp in df_b.groupby("bucket_start", sort=True):
            time_buckets.append(
                {
                    "bucket_start": b_start,
                    "total": int(len(grp)),
                    "filled": int((grp["status"] == "FILLED").sum()),
                    "rejected": int((grp["status"] == "REJECTED").sum()),
                    "cancelled": int((grp["status"] == "CANCELLED").sum()),
                    "throttle_limit_rejects": int((grp["reject_reason"] == "THROTTLE_LIMIT").sum()),
                }
            )

    return make_envelope(
        {
            "total_orders": total,
            "by_status": by_status,
            "reject_reasons": reject_reasons,
            "time_buckets": time_buckets,
        },
        n=total,
        method="sqlite_query",
    )


@register_tool(
    domain="oms",
    examples=[
        "Compare passive LIMIT vs aggressive IOC fill rates and child-order slippage",
        "Analyze execution quality split by order type",
    ],
)
def analyze_passive_vs_aggressive_fill_split(
    strategy_id: StrategyIdArg,
    start_date: DateArg,
    end_date: DateArg,
    symbol: SymbolArg | None = None,
    side: SideArg | None = None,
) -> dict[str, Any]:
    """Compare passive (LIMIT), aggressive (IOC), and separate TWAP/MOC buckets at child-order grain.

    Unlike ``compute_implementation_shortfall`` (which aggregates at ``parent_algo_id`` grain),
    this tool computes IS per child order via ``tca_math.implementation_shortfall_bps``.
    """
    df = _load_orders_df(
        strategy_id=strategy_id,
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        side=side,
    )
    total = int(len(df))
    bucket_map = {"LIMIT": "passive_LIMIT", "IOC": "aggressive_IOC", "TWAP": "other_TWAP", "MOC": "other_MOC"}
    buckets: dict[str, Any] = {}

    if total > 0:
        df = df.copy()
        df["bucket"] = df["order_type"].map(lambda t: bucket_map.get(t, f"other_{t}"))
        for b_name, grp in df.groupby("bucket", sort=True):
            order_qty_sum = int(grp["order_qty"].sum())
            filled_qty_sum = int(grp["filled_qty"].sum())
            fill_rate = round(filled_qty_sum / order_qty_sum, 4) if order_qty_sum > 0 else 0.0
            child_is = [
                implementation_shortfall_bps(r["side"], r["fill_px"], r["arrival_mid_px"])
                for r in grp.to_dict(orient="records")
                if r["fill_px"] is not None
            ]
            summary = summarize_with_ci([x for x in child_is if x is not None])
            buckets[b_name] = {
                "n_orders": int(len(grp)),
                "n_filled": int(summary["n"]),
                "fill_rate": fill_rate,
                "mean_is_bps": summary["mean"],
                "std_err_bps": summary["std_err"],
                "ci": _ci_tuple(summary),
                "insufficient_evidence": summary["insufficient_evidence"],
            }

    return make_envelope(
        {
            "strategy_id": strategy_id,
            "grain": "child_order",
            "total_orders": total,
            "buckets": buckets,
        },
        n=total,
        method="sqlite_query",
    )


@register_tool(
    domain="oms",
    examples=[
        "Compute ack latency and resting time percentiles (p50, p90, p99)",
    ],
)
def compute_ack_to_fill_latency_percentiles(
    strategy_id: StrategyIdArg | None = None,
    symbol: SymbolArg | None = None,
    start_date: DateArg | None = None,
    end_date: DateArg | None = None,
    side: SideArg | None = None,
) -> dict[str, Any]:
    """Compute p50/p90/p99 percentiles for ack_latency_ms and resting_sec."""
    df = _load_orders_df(
        strategy_id=strategy_id,
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        side=side,
    )
    if df.empty:
        return make_envelope({"n_ack": 0, "n_filled": 0, "ack_latency_ms": None, "resting_sec": None}, n=0, method="sqlite_query")

    ack_vals = [_ack_latency_ms(r["submit_ts"], r["ack_ts"]) for r in df.to_dict(orient="records")]
    rest_vals = [
        val
        for r in df.to_dict(orient="records")
        if (val := _resting_sec(r["ack_ts"], r["fill_ts"])) is not None
    ]

    def _pcts(vals: list[float]) -> dict[str, Any] | None:
        if not vals:
            return None
        arr = np.asarray(vals, dtype=float)
        return {
            "n": int(len(arr)),
            "p50": round(float(np.percentile(arr, 50)), 3),
            "p90": round(float(np.percentile(arr, 90)), 3),
            "p99": round(float(np.percentile(arr, 99)), 3),
        }

    return make_envelope(
        {
            "n_ack": len(ack_vals),
            "n_filled": len(rest_vals),
            "ack_latency_ms": _pcts(ack_vals),
            "resting_sec": _pcts(rest_vals),
        },
        n=len(ack_vals),
        method="sqlite_query",
    )


@register_tool(
    domain="oms",
    examples=[
        "Get order routing breakdown across NSE_MAIN and BSE_SOR venues",
    ],
)
def get_venue_routing_distribution(
    strategy_id: StrategyIdArg | None = None,
    symbol: SymbolArg | None = None,
    start_date: DateArg | None = None,
    end_date: DateArg | None = None,
    side: SideArg | None = None,
) -> dict[str, Any]:
    """Summarize order count and filled quantity share by execution venue."""
    df = _load_orders_df(
        strategy_id=strategy_id,
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        side=side,
    )
    total = int(len(df))
    if total == 0:
        return make_envelope([], n=0, method="sqlite_query")

    total_filled_qty = int(df["filled_qty"].sum())
    venues = []
    for venue, grp in df.groupby("venue", sort=True):
        f_qty = int(grp["filled_qty"].sum())
        venues.append(
            {
                "venue": venue,
                "n_orders": int(len(grp)),
                "n_filled": int((grp["status"] == "FILLED").sum()),
                "order_qty": int(grp["order_qty"].sum()),
                "filled_qty": f_qty,
                "filled_qty_share": round(f_qty / total_filled_qty, 4) if total_filled_qty > 0 else 0.0,
            }
        )
    return make_envelope(venues, n=total, method="sqlite_query")
