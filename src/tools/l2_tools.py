"""L2 Microstructure & Post-Fill Markout tools (8 tools)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Annotated, Any

import numpy as np
import pandas as pd
from pydantic import Field

from .db import connect_ro, load_parquet
from .oms_tools import _ci_tuple, _load_orders_df, _resting_sec
from .registry import DateArg, SideArg, StrategyIdArg, SymbolArg, make_envelope, register_tool
from .tca_math import (
    implementation_shortfall_bps,
    markout_baseline_comparison,
    markout_bps,
    summarize_with_ci,
    vw_avg_fill_price,
    vwap_slippage_bps,
)


def _filter_l2_df(
    *,
    symbol: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    df = load_parquet("l2_orderbook_snapshots.parquet")
    if df.empty:
        return df
    mask = pd.Series(True, index=df.index)
    if symbol is not None:
        mask &= df["symbol"] == symbol
    if start_date is not None:
        mask &= df["date"] >= start_date
    if end_date is not None:
        mask &= df["date"] <= end_date
    return df.loc[mask].copy()


def _l2_mid_lookup(l2_df: pd.DataFrame) -> dict[tuple[str, str], float]:
    if l2_df.empty:
        return {}
    return {
        (str(r["symbol"]), str(r["ts"])): float(r["mid_px"])
        for r in l2_df[["symbol", "ts", "mid_px"]].to_dict(orient="records")
    }


@register_tool(
    domain="l2",
    examples=[
        "Compute post-fill markout curve (+1m, +5m, +15m) with long vs short resting baseline",
        "Check adverse selection on STATARB_MIDCAP_V1 for BALAMINES.NS and SIGACHI.NS",
    ],
)
def compute_post_fill_markout_curve(
    strategy_id: StrategyIdArg,
    start_date: DateArg,
    end_date: DateArg,
    symbol: SymbolArg | None = None,
    side: SideArg | None = None,
    resting_threshold_sec: Annotated[float, Field(gt=0.0, le=600.0)] = 30.0,
) -> dict[str, Any]:
    """Compute side-signed post-fill markouts (+1m, +5m, +15m) and compare long vs short resting cohorts.

    Negative markout means the market moved against the fill after execution.
    Uses ``tca_math.markout_bps`` and ``tca_math.markout_baseline_comparison``.
    """
    orders = _load_orders_df(
        strategy_id=strategy_id,
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        side=side,
    )
    if not orders.empty:
        orders = orders[(orders["status"] == "FILLED") & orders["fill_px"].notna() & orders["fill_ts"].notna()].copy()

    if orders.empty:
        return make_envelope(
            {"strategy_id": strategy_id, "horizons_min": {}, "resting_threshold_sec": resting_threshold_sec},
            n=0,
            method="parquet_l2_markout",
        )

    l2_df = _filter_l2_df(symbol=symbol, start_date=start_date, end_date=end_date)
    mid_map = _l2_mid_lookup(l2_df)

    horizons = (1, 5, 15)
    horizon_results: dict[str, Any] = {}
    records = orders.to_dict(orient="records")

    for h_min in horizons:
        all_m: list[float] = []
        long_m: list[float] = []
        short_m: list[float] = []
        for r in records:
            fill_dt = datetime.fromisoformat(str(r["fill_ts"]))
            target_ts = (fill_dt + timedelta(minutes=h_min)).replace(second=0, microsecond=0).isoformat()
            fut_mid = mid_map.get((str(r["symbol"]), target_ts))
            if fut_mid is None:
                continue
            m_val = markout_bps(str(r["side"]), float(r["fill_px"]), fut_mid)
            if m_val is None:
                continue
            all_m.append(m_val)
            rest = _resting_sec(str(r["ack_ts"]), str(r["fill_ts"]))
            if rest is not None and rest > resting_threshold_sec:
                long_m.append(m_val)
            else:
                short_m.append(m_val)

        overall = summarize_with_ci(all_m)
        comp = markout_baseline_comparison(long_m, short_m)
        horizon_results[f"{h_min}m"] = {
            "n": int(overall["n"]),
            "mean_markout_bps": overall["mean"],
            "ci": _ci_tuple(overall),
            "insufficient_evidence": overall["insufficient_evidence"],
            "baseline_comparison": comp,
        }

    n_5m = horizon_results["5m"]["n"]
    return make_envelope(
        {
            "strategy_id": strategy_id,
            "symbol": symbol,
            "resting_threshold_sec": resting_threshold_sec,
            "horizons_min": horizon_results,
        },
        n=n_5m if n_5m > 0 else len(records),
        ci=horizon_results["5m"]["ci"],
        method="parquet_l2_markout",
    )


@register_tool(
    domain="l2",
    examples=[
        "Check bid-ask spread regime (mean, median, p95) for a symbol and date range",
    ],
)
def get_bid_ask_spread_regime(
    start_date: DateArg,
    end_date: DateArg,
    symbol: SymbolArg | None = None,
) -> dict[str, Any]:
    """Summarize L2 top-of-book bid-ask spread (bps) statistics from l2_orderbook_snapshots.parquet."""
    l2_df = _filter_l2_df(symbol=symbol, start_date=start_date, end_date=end_date)
    if l2_df.empty:
        return make_envelope({"symbol": symbol, "mean_spread_bps": None}, n=0, method="parquet_l2")

    spreads = l2_df["spread_bps"].astype(float).tolist()
    summary = summarize_with_ci(spreads)
    arr = np.asarray(spreads, dtype=float)
    return make_envelope(
        {
            "symbol": symbol,
            "start_date": start_date,
            "end_date": end_date,
            "mean_spread_bps": summary["mean"],
            "median_spread_bps": round(float(np.median(arr)), 4),
            "p95_spread_bps": round(float(np.percentile(arr, 95)), 4),
            "insufficient_evidence": summary["insufficient_evidence"],
        },
        n=int(summary["n"]),
        ci=_ci_tuple(summary),
        method="parquet_l2",
    )


@register_tool(
    domain="l2",
    examples=[
        "Fetch institutional block and bulk deal disclosures from market_events",
        "Check if BALAMINES or SIGACHI had a block deal on 2026-12-14",
    ],
)
def fetch_institutional_block_bulk_deals(
    symbol: SymbolArg | None = None,
    start_date: DateArg | None = None,
    end_date: DateArg | None = None,
) -> dict[str, Any]:
    """Query market_events for BLOCK_DEAL disclosures (typically published post-close)."""
    clauses = ["event_type = 'BLOCK_DEAL'"]
    params: list[Any] = []
    if symbol is not None:
        clauses.append("symbol = ?")
        params.append(symbol)
    if start_date is not None:
        clauses.append("date >= ?")
        params.append(start_date)
    if end_date is not None:
        clauses.append("date <= ?")
        params.append(end_date)

    sql = f"""
        SELECT event_id, date, symbol, event_type, start_ts, end_ts, payload_json
        FROM market_events
        WHERE {' AND '.join(clauses)}
        ORDER BY date ASC, start_ts ASC
    """
    conn = connect_ro()
    try:
        rows = conn.execute(sql, params).fetchall()
    finally:
        conn.close()

    deals = []
    for r in rows:
        d = dict(r)
        d["payload"] = json.loads(d.pop("payload_json"))
        deals.append(d)
    return make_envelope(deals, n=len(deals), method="sqlite_query")


@register_tool(
    domain="l2",
    examples=["Measure L2 orderbook size imbalance at fill timestamps"],
)
def get_l2_orderbook_imbalance_at_fills(
    strategy_id: StrategyIdArg,
    start_date: DateArg,
    end_date: DateArg,
    symbol: SymbolArg | None = None,
) -> dict[str, Any]:
    """Thin L2 tool: compute top-of-book size imbalance (bid1-ask1)/(bid1+ask1) at fill minutes."""
    orders = _load_orders_df(strategy_id=strategy_id, symbol=symbol, start_date=start_date, end_date=end_date)
    if not orders.empty:
        orders = orders[(orders["status"] == "FILLED") & orders["fill_ts"].notna()]
    if orders.empty:
        return make_envelope({"mean_imbalance": None}, n=0, method="parquet_l2")

    l2_df = _filter_l2_df(symbol=symbol, start_date=start_date, end_date=end_date)
    imb_map = {
        (str(r["symbol"]), str(r["ts"])): (float(r["bid1_sz"]) - float(r["ask1_sz"]))
        / max(1.0, float(r["bid1_sz"]) + float(r["ask1_sz"]))
        for r in l2_df[["symbol", "ts", "bid1_sz", "ask1_sz"]].to_dict(orient="records")
    }
    vals = []
    for r in orders.to_dict(orient="records"):
        ts_min = datetime.fromisoformat(str(r["fill_ts"])).replace(second=0, microsecond=0).isoformat()
        if (str(r["symbol"]), ts_min) in imb_map:
            vals.append(imb_map[(str(r["symbol"]), ts_min)])
    s = summarize_with_ci(vals)
    return make_envelope(
        {"mean_imbalance": s["mean"], "insufficient_evidence": s["insufficient_evidence"]},
        n=int(s["n"]),
        ci=_ci_tuple(s),
        method="parquet_l2",
    )


@register_tool(
    domain="l2",
    examples=["Detect quote stuffing or wide-spread book flicker episodes"],
)
def detect_quote_stuffing_or_book_flicker(
    start_date: DateArg,
    end_date: DateArg,
    symbol: SymbolArg | None = None,
    spread_threshold_bps: Annotated[float, Field(gt=0.0, le=100.0)] = 10.0,
) -> dict[str, Any]:
    """Thin L2 tool: count snapshots exceeding spread_threshold_bps."""
    l2_df = _filter_l2_df(symbol=symbol, start_date=start_date, end_date=end_date)
    if l2_df.empty:
        return make_envelope({"n_snapshots": 0, "n_flagged": 0, "flagged_share": 0.0}, n=0, method="parquet_l2")
    n_flagged = int((l2_df["spread_bps"] > spread_threshold_bps).sum())
    n_tot = int(len(l2_df))
    return make_envelope(
        {
            "n_snapshots": n_tot,
            "n_flagged": n_flagged,
            "flagged_share": round(n_flagged / n_tot, 4),
            "spread_threshold_bps": spread_threshold_bps,
        },
        n=n_tot,
        method="parquet_l2",
    )


@register_tool(
    domain="l2",
    examples=["Decompose execution impact into temporary reversion and permanent impact"],
)
def estimate_temporary_vs_permanent_impact(
    strategy_id: StrategyIdArg,
    start_date: DateArg,
    end_date: DateArg,
    symbol: SymbolArg | None = None,
) -> dict[str, Any]:
    """Thin L2 tool: decompose IS into +5m permanent impact and temporary reversion using tca_math."""
    orders = _load_orders_df(strategy_id=strategy_id, symbol=symbol, start_date=start_date, end_date=end_date)
    if not orders.empty:
        orders = orders[(orders["status"] == "FILLED") & orders["fill_px"].notna() & orders["fill_ts"].notna()]
    if orders.empty:
        return make_envelope({"mean_total_is_bps": None, "mean_5m_markout_bps": None}, n=0, method="parquet_l2")

    l2_df = _filter_l2_df(symbol=symbol, start_date=start_date, end_date=end_date)
    mid_map = _l2_mid_lookup(l2_df)
    is_vals, m_vals = [], []
    for r in orders.to_dict(orient="records"):
        is_v = implementation_shortfall_bps(r["side"], r["fill_px"], r["arrival_mid_px"])
        t5 = (datetime.fromisoformat(str(r["fill_ts"])) + timedelta(minutes=5)).replace(second=0, microsecond=0).isoformat()
        fut = mid_map.get((str(r["symbol"]), t5))
        if is_v is not None and fut is not None:
            m_v = markout_bps(r["side"], r["fill_px"], fut)
            if m_v is not None:
                is_vals.append(is_v)
                m_vals.append(m_v)
    s_is = summarize_with_ci(is_vals)
    s_m = summarize_with_ci(m_vals)
    return make_envelope(
        {
            "mean_total_is_bps": s_is["mean"],
            "mean_5m_markout_bps": s_m["mean"],
            "insufficient_evidence": s_is["insufficient_evidence"],
        },
        n=int(s_is["n"]),
        ci=_ci_tuple(s_is),
        method="parquet_l2",
    )


@register_tool(
    domain="l2",
    examples=["Check passive LIMIT queue position starvation vs top-of-book depth"],
)
def check_queue_position_starvation(
    strategy_id: StrategyIdArg,
    start_date: DateArg,
    end_date: DateArg,
    symbol: SymbolArg | None = None,
) -> dict[str, Any]:
    """Thin L2 tool: report LIMIT fill rate alongside average top-of-book depth."""
    orders = _load_orders_df(strategy_id=strategy_id, symbol=symbol, start_date=start_date, end_date=end_date)
    if not orders.empty:
        orders = orders[orders["order_type"] == "LIMIT"]
    if orders.empty:
        return make_envelope({"limit_fill_rate": None, "mean_touch_depth": None}, n=0, method="parquet_l2")

    o_qty = int(orders["order_qty"].sum())
    f_qty = int(orders["filled_qty"].sum())
    l2_df = _filter_l2_df(symbol=symbol, start_date=start_date, end_date=end_date)
    mean_depth = round(float((l2_df["bid1_sz"] + l2_df["ask1_sz"]).mean() / 2.0), 1) if not l2_df.empty else None
    return make_envelope(
        {
            "n_limit_orders": int(len(orders)),
            "limit_fill_rate": round(f_qty / o_qty, 4) if o_qty > 0 else 0.0,
            "mean_touch_depth": mean_depth,
        },
        n=int(len(orders)),
        method="parquet_l2",
    )


@register_tool(
    domain="l2",
    examples=[
        "Compute secondary intraday VWAP slippage by hour bucket",
    ],
)
def compute_intraday_vwap_slippage_by_bucket(
    strategy_id: StrategyIdArg,
    start_date: DateArg,
    end_date: DateArg,
    symbol: SymbolArg | None = None,
    side: SideArg | None = None,
) -> dict[str, Any]:
    """Secondary benchmark metric: intraday VWAP slippage (bps) by hour bucket via tca_math.vwap_slippage_bps.

    For primary Implementation Shortfall vs arrival_mid_px, use ``compute_implementation_shortfall``.
    """
    orders = _load_orders_df(
        strategy_id=strategy_id,
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        side=side,
    )
    if not orders.empty:
        orders = orders[(orders["status"] == "FILLED") & orders["fill_px"].notna()].copy()
    if orders.empty:
        return make_envelope({"benchmark": "intraday_vwap", "buckets": []}, n=0, method="parquet_ohlcv_vwap")

    bars = load_parquet("intraday_ohlcv_bars.parquet")
    if bars.empty:
        return make_envelope({"benchmark": "intraday_vwap", "buckets": []}, n=0, method="parquet_ohlcv_vwap")

    bars = bars[(bars["date"] >= start_date) & (bars["date"] <= end_date)].copy()
    if symbol is not None:
        bars = bars[bars["symbol"] == symbol]
    bars["typical_px"] = 0.5 * (bars["open"] + bars["close"])
    bars["hour"] = bars["bar_ts"].str.slice(0, 13)

    vwap_map: dict[tuple[str, str], float] = {}
    for (sym, hr), grp in bars.groupby(["symbol", "hour"]):
        vol_sum = float(grp["volume"].sum())
        if vol_sum > 0:
            vwap_map[(str(sym), str(hr))] = float((grp["typical_px"] * grp["volume"]).sum() / vol_sum)

    orders["hour"] = orders["submit_ts"].str.slice(0, 13)
    buckets = []
    all_slips: list[float] = []
    for hr, grp in orders.groupby("hour", sort=True):
        slips = []
        for (sym, sd), sub in grp.groupby(["symbol", "side"]):
            bm_vwap = vwap_map.get((str(sym), str(hr)))
            if bm_vwap is None:
                continue
            vw_px = vw_avg_fill_price(zip(sub["fill_px"].tolist(), sub["filled_qty"].tolist()))
            sl = vwap_slippage_bps(str(sd), vw_px, bm_vwap)
            if sl is not None:
                slips.append(sl)
                all_slips.append(sl)
        s = summarize_with_ci(slips)
        buckets.append({"hour_bucket": hr, "n": int(s["n"]), "mean_vwap_slip_bps": s["mean"], "ci": _ci_tuple(s)})

    overall = summarize_with_ci(all_slips)
    return make_envelope(
        {"strategy_id": strategy_id, "benchmark": "intraday_vwap", "buckets": buckets},
        n=int(overall["n"]),
        ci=_ci_tuple(overall),
        method="parquet_ohlcv_vwap",
    )
