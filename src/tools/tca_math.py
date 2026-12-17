"""Canonical Transaction Cost Analysis (TCA) math, markout baselines, and uncertainty estimators."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd

# 95% z-critical value for large-sample normal CI fallback
Z_95 = 1.959963984540054


def side_sign(side: str) -> float:
    """Return +1.0 for BUY and -1.0 for SELL so positive values mean cost/adverse move."""
    normalized = side.strip().upper()
    if normalized == "BUY":
        return 1.0
    if normalized == "SELL":
        return -1.0
    raise ValueError(f"Unsupported order side: {side!r}. Expected 'BUY' or 'SELL'.")


def implementation_shortfall_bps(
    side: str,
    fill_price: float | None,
    arrival_mid: float,
) -> float | None:
    """
    Compute implementation shortfall in basis points (bps).

    Formula:
        IS_bps = side_sign * ((fill_price - arrival_mid) / arrival_mid) * 10000

    Where:
        - BUY  -> side_sign = +1.0 (paying above arrival_mid is positive cost)
        - SELL -> side_sign = -1.0 (selling below arrival_mid is positive cost)
    """
    if fill_price is None or math.isnan(fill_price):
        return None
    if arrival_mid <= 0.0 or math.isnan(arrival_mid):
        raise ValueError(f"arrival_mid must be strictly positive, got {arrival_mid!r}.")
    return float(side_sign(side) * ((float(fill_price) - float(arrival_mid)) / float(arrival_mid)) * 10000.0)


def vw_avg_fill_price(fills: Iterable[tuple[float | None, int | float]]) -> float | None:
    """
    Compute quantity-weighted average fill price across partial fills.

    Ignores rows with null/NaN fill_price or non-positive filled_qty.
    Returns None if there is no filled quantity.
    """
    total_notional = 0.0
    total_qty = 0.0

    for px, qty in fills:
        if px is None or math.isnan(px):
            continue
        q = float(qty)
        if q <= 0.0 or math.isnan(q):
            continue
        total_notional += float(px) * q
        total_qty += q

    if total_qty <= 0.0:
        return None
    return float(total_notional / total_qty)


def aggregate_parent_orders(orders_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate child FIX order rows by parent_algo_id into parent-level TCA records.

    Preserves strategy_id, symbol, side, submit_ts, arrival_mid_px (first arrival_mid_px
    in chronological order), total order_qty, total filled_qty, vw_fill_px, and
    parent-level implementation_shortfall_bps.
    """
    required_cols = {
        "parent_algo_id",
        "strategy_id",
        "symbol",
        "side",
        "arrival_mid_px",
        "fill_px",
        "order_qty",
        "filled_qty",
        "submit_ts",
    }
    missing = required_cols - set(orders_df.columns)
    if missing:
        raise ValueError(f"Missing required columns for parent order aggregation: {sorted(missing)}")

    if orders_df.empty:
        return pd.DataFrame(
            columns=[
                "parent_algo_id",
                "strategy_id",
                "symbol",
                "side",
                "submit_ts",
                "arrival_mid_px",
                "order_qty",
                "filled_qty",
                "fill_rate",
                "vw_fill_px",
                "is_bps",
            ]
        )

    ordered = orders_df.sort_values("submit_ts").copy()
    records: list[dict] = []

    for parent_id, grp in ordered.groupby("parent_algo_id", sort=False):
        first = grp.iloc[0]
        side = str(first["side"])
        arrival_mid = float(first["arrival_mid_px"])
        total_order_qty = int(grp["order_qty"].sum())
        total_filled_qty = int(grp["filled_qty"].sum())
        fill_rate = float(total_filled_qty / total_order_qty) if total_order_qty > 0 else 0.0

        vw_px = vw_avg_fill_price(zip(grp["fill_px"].tolist(), grp["filled_qty"].tolist()))
        is_bps = implementation_shortfall_bps(side=side, fill_price=vw_px, arrival_mid=arrival_mid)

        records.append(
            {
                "parent_algo_id": parent_id,
                "strategy_id": str(first["strategy_id"]),
                "symbol": str(first["symbol"]),
                "side": side,
                "submit_ts": str(first["submit_ts"]),
                "arrival_mid_px": arrival_mid,
                "order_qty": total_order_qty,
                "filled_qty": total_filled_qty,
                "fill_rate": round(fill_rate, 6),
                "vw_fill_px": round(vw_px, 4) if vw_px is not None else None,
                "is_bps": round(is_bps, 4) if is_bps is not None else None,
            }
        )

    return pd.DataFrame(records)


def vwap_slippage_bps(
    side: str,
    vw_fill_price: float | None,
    benchmark_vwap: float,
) -> float | None:
    """
    Secondary benchmark metric: VWAP slippage in bps relative to a session/window VWAP.

    Formula:
        VWAP_slip_bps = side_sign * ((vw_fill_price - benchmark_vwap) / benchmark_vwap) * 10000
    """
    if vw_fill_price is None or math.isnan(vw_fill_price):
        return None
    if benchmark_vwap <= 0.0 or math.isnan(benchmark_vwap):
        raise ValueError(f"benchmark_vwap must be strictly positive, got {benchmark_vwap!r}.")
    return float(side_sign(side) * ((float(vw_fill_price) - float(benchmark_vwap)) / float(benchmark_vwap)) * 10000.0)


def markout_bps(
    side: str,
    fill_price: float | None,
    future_mid_price: float | None,
) -> float | None:
    """
    Post-fill markout in basis points (bps), side-signed so negative means adverse drift
    (the market moved against the fill after execution).

    Formula:
        markout_bps = side_sign * ((future_mid_price - fill_price) / fill_price) * 10000

    Examples:
        - BUY filled at 100.0; price drops to 99.7 (-30 bps):
          +1 * ((99.7 - 100.0) / 100.0) * 10000 = -30.0 bps (adverse post-fill move).
        - SELL filled at 100.0; price rises to 100.2 (+20 bps):
          -1 * ((100.2 - 100.0) / 100.0) * 10000 = -20.0 bps (adverse post-fill move).
    """
    if fill_price is None or future_mid_price is None:
        return None
    if math.isnan(fill_price) or math.isnan(future_mid_price):
        return None
    if fill_price <= 0.0:
        raise ValueError(f"fill_price must be strictly positive, got {fill_price!r}.")
    return float(side_sign(side) * ((float(future_mid_price) - float(fill_price)) / float(fill_price)) * 10000.0)


def unfilled_opportunity_cost_bps(
    side: str,
    arrival_mid: float,
    horizon_mid_price: float,
) -> float:
    """
    Opportunity cost (in bps) of unfilled/cancelled passive quantity evaluated at a reference
    horizon price (e.g., close or fixed horizon mid).

    Formula:
        opp_cost_bps = side_sign * ((horizon_mid_price - arrival_mid) / arrival_mid) * 10000

    Interpretation:
        - BUY order did not fill at arrival 100.0; price rallies to 101.0 (+100 bps):
          +1 * ((101.0 - 100.0) / 100.0) * 10000 = +100.0 bps missed-fill cost.
    """
    if arrival_mid <= 0.0 or math.isnan(arrival_mid):
        raise ValueError(f"arrival_mid must be strictly positive, got {arrival_mid!r}.")
    return float(side_sign(side) * ((float(horizon_mid_price) - float(arrival_mid)) / float(arrival_mid)) * 10000.0)


def summarize_with_ci(values: Iterable[float], confidence: float = 0.95) -> dict:
    """
    Compute sample size n, mean, standard error (ddof=1), and confidence interval.

    Uses Student-t critical value via scipy when available, falling back to z=1.96
    for 95% CI so the function never fails on minimal environments.
    """
    arr = np.asarray([float(v) for v in values if v is not None and not math.isnan(float(v))], dtype=float)
    n = int(arr.size)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "std_err": None,
            "ci_lower": None,
            "ci_upper": None,
            "confidence": confidence,
            "insufficient_evidence": True,
        }

    mean_val = float(np.mean(arr))
    if n == 1:
        return {
            "n": 1,
            "mean": round(mean_val, 4),
            "std_err": None,
            "ci_lower": None,
            "ci_upper": None,
            "confidence": confidence,
            "insufficient_evidence": True,
        }

    sample_std = float(np.std(arr, ddof=1))
    std_err = float(sample_std / math.sqrt(n))

    try:
        from scipy import stats  # type: ignore

        crit = float(stats.t.ppf(0.5 + confidence / 2.0, df=n - 1))
    except Exception:
        crit = Z_95

    margin = crit * std_err
    return {
        "n": n,
        "mean": round(mean_val, 4),
        "std_err": round(std_err, 4),
        "ci_lower": round(mean_val - margin, 4),
        "ci_upper": round(mean_val + margin, 4),
        "confidence": confidence,
        "insufficient_evidence": n < 5,
    }


def markout_baseline_comparison(
    long_resting_markouts: Iterable[float],
    short_resting_markouts: Iterable[float],
) -> dict:
    """
    Compare post-fill markout of long-resting orders (e.g., resting_sec > 30)
    against short-resting orders on the same symbol and date.

    Returns summaries for both cohorts and their spread (long_mean - short_mean).
    Negative spread indicates worse adverse selection on long-resting fills.
    """
    long_stats = summarize_with_ci(long_resting_markouts)
    short_stats = summarize_with_ci(short_resting_markouts)

    spread: float | None = None
    if long_stats["mean"] is not None and short_stats["mean"] is not None:
        spread = round(float(long_stats["mean"] - short_stats["mean"]), 4)

    return {
        "long_resting": long_stats,
        "short_resting": short_stats,
        "adverse_selection_spread_bps": spread,
        "insufficient_evidence": bool(long_stats["insufficient_evidence"] or short_stats["insufficient_evidence"]),
    }