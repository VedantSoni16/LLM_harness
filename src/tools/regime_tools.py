"""Volatility & Market Regime tools (7 tools)."""

from __future__ import annotations

import math
from typing import Annotated, Any

import numpy as np
import pandas as pd
from pydantic import Field

from .db import load_parquet
from .oms_tools import _ci_tuple, _load_orders_df
from .registry import DateArg, StrategyIdArg, SymbolArg, make_envelope, register_tool
from .tca_math import summarize_with_ci


def _filter_bars(
    *,
    symbol: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    df = load_parquet("intraday_ohlcv_bars.parquet")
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


@register_tool(
    domain="regime",
    examples=[
        "Compute intraday Parkinson volatility (with optional time buckets) for a symbol",
        "Check if volatility spiked during 10:00-10:30 RBI MPC on 2026-12-11",
    ],
)
def get_intraday_parkinson_volatility(
    start_date: DateArg,
    end_date: DateArg,
    symbol: SymbolArg | None = None,
    bucket_minutes: Annotated[int, Field(ge=5, le=375, description="Optional intraday bucket size in minutes.")] | None = None,
) -> dict[str, Any]:
    """Compute Parkinson high-low volatility (in bps per bar) from intraday_ohlcv_bars.parquet."""
    df = _filter_bars(symbol=symbol, start_date=start_date, end_date=end_date)
    if df.empty:
        return make_envelope({"parkinson_vol_bps": None, "buckets": []}, n=0, method="parquet_ohlcv")

    log_hl = np.log(df["high"].astype(float) / df["low"].astype(float))
    df["hl_sq"] = log_hl ** 2
    denom = 4.0 * math.log(2.0)
    overall_bps = round(float(math.sqrt(float(df["hl_sq"].mean()) / denom) * 10000.0), 4)

    buckets = None
    if bucket_minutes is not None:
        df["bucket_start"] = pd.to_datetime(df["bar_ts"]).dt.floor(f"{bucket_minutes}min").dt.strftime("%Y-%m-%dT%H:%M:%S")
        buckets = []
        for b_start, grp in df.groupby("bucket_start", sort=True):
            b_vol = round(float(math.sqrt(float(grp["hl_sq"].mean()) / denom) * 10000.0), 4)
            buckets.append({"bucket_start": b_start, "n_bars": int(len(grp)), "parkinson_vol_bps": b_vol})

    return make_envelope(
        {"symbol": symbol, "parkinson_vol_bps": overall_bps, "buckets": buckets},
        n=int(len(df)),
        method="parquet_ohlcv",
    )


@register_tool(
    domain="regime",
    examples=["Measure strategy volume participation rate (POV) vs market bar volume"],
)
def get_volume_participation_rate(
    strategy_id: StrategyIdArg,
    start_date: DateArg,
    end_date: DateArg,
    symbol: SymbolArg | None = None,
) -> dict[str, Any]:
    """Compute strategy filled quantity as a percentage of market bar volume."""
    orders = _load_orders_df(strategy_id=strategy_id, symbol=symbol, start_date=start_date, end_date=end_date)
    bars = _filter_bars(symbol=symbol, start_date=start_date, end_date=end_date)
    if orders.empty or bars.empty:
        return make_envelope({"pov_pct": None, "filled_qty": 0, "market_volume": 0}, n=0, method="parquet_ohlcv")

    filled_qty = int(orders["filled_qty"].sum())
    mkt_vol = int(bars["volume"].sum())
    pov_pct = round(filled_qty / mkt_vol * 100.0, 4) if mkt_vol > 0 else 0.0
    return make_envelope(
        {"strategy_id": strategy_id, "filled_qty": filled_qty, "market_volume": mkt_vol, "pov_pct": pov_pct},
        n=int(len(orders)),
        method="parquet_ohlcv",
    )


@register_tool(
    domain="regime",
    examples=["Check daily NSE delivery percentage spikes from daily_delivery_stats.parquet"],
)
def check_delivery_percentage_spike(
    start_date: DateArg,
    end_date: DateArg,
    symbol: SymbolArg | None = None,
    high_threshold_pct: Annotated[float, Field(gt=0.0, le=100.0)] = 65.0,
) -> dict[str, Any]:
    """Query daily_delivery_stats.parquet for delivery_pct summary and spike days."""
    df = load_parquet("daily_delivery_stats.parquet")
    if not df.empty:
        mask = (df["date"] >= start_date) & (df["date"] <= end_date)
        if symbol is not None:
            mask &= df["symbol"] == symbol
        df = df.loc[mask].copy()
    if df.empty:
        return make_envelope({"mean_delivery_pct": None, "spikes": []}, n=0, method="parquet_delivery")

    s = summarize_with_ci(df["delivery_pct"].astype(float).tolist())
    spikes = df[df["delivery_pct"] >= high_threshold_pct][["date", "symbol", "delivery_pct"]].to_dict(orient="records")
    return make_envelope(
        {
            "mean_delivery_pct": s["mean"],
            "max_delivery_pct": round(float(df["delivery_pct"].max()), 2),
            "high_threshold_pct": high_threshold_pct,
            "spikes": spikes,
            "insufficient_evidence": s["insufficient_evidence"],
        },
        n=int(s["n"]),
        ci=_ci_tuple(s),
        method="parquet_delivery",
    )


@register_tool(
    domain="regime",
    examples=["Estimate symbol beta against the equal-weighted desk basket"],
)
def get_cross_asset_beta_and_index_move(
    symbol: SymbolArg,
    start_date: DateArg,
    end_date: DateArg,
) -> dict[str, Any]:
    """Compute symbol 1m return beta and cumulative move vs equal-weighted 8-stock basket."""
    bars = _filter_bars(start_date=start_date, end_date=end_date)
    if bars.empty or symbol not in set(bars["symbol"]):
        return make_envelope({"symbol": symbol, "beta": None, "basket_return_bps": None}, n=0, method="parquet_ohlcv")

    piv = bars.pivot_table(index="bar_ts", columns="symbol", values="close", aggfunc="last").sort_index()
    rets = np.log(piv / piv.shift(1)).dropna(how="all")
    if len(rets) < 5 or symbol not in rets.columns:
        return make_envelope({"symbol": symbol, "beta": None, "basket_return_bps": None}, n=0, method="parquet_ohlcv")

    basket_ret = rets.mean(axis=1)
    sym_ret = rets[symbol].dropna()
    aligned = pd.concat([sym_ret, basket_ret], axis=1).dropna()
    var_b = float(aligned.iloc[:, 1].var(ddof=1))
    beta = round(float(aligned.iloc[:, 0].cov(aligned.iloc[:, 1]) / var_b), 4) if var_b > 0 else None
    return make_envelope(
        {
            "symbol": symbol,
            "beta": beta,
            "symbol_return_bps": round(float(aligned.iloc[:, 0].sum() * 10000.0), 2),
            "basket_return_bps": round(float(aligned.iloc[:, 1].sum() * 10000.0), 2),
        },
        n=int(len(aligned)),
        method="parquet_ohlcv",
    )


@register_tool(
    domain="regime",
    examples=["Detect intraday liquidity droughts (low-volume 1m bars)"],
)
def detect_intraday_liquidity_droughts(
    start_date: DateArg,
    end_date: DateArg,
    symbol: SymbolArg | None = None,
    min_volume: Annotated[int, Field(ge=1)] = 10000,
) -> dict[str, Any]:
    """Count 1-minute bars with volume below min_volume."""
    bars = _filter_bars(symbol=symbol, start_date=start_date, end_date=end_date)
    if bars.empty:
        return make_envelope({"n_drought_bars": 0, "drought_share": 0.0}, n=0, method="parquet_ohlcv")
    n_tot = int(len(bars))
    n_low = int((bars["volume"] < min_volume).sum())
    return make_envelope(
        {"n_bars": n_tot, "n_drought_bars": n_low, "drought_share": round(n_low / n_tot, 4), "min_volume": min_volume},
        n=n_tot,
        method="parquet_ohlcv",
    )


@register_tool(
    domain="regime",
    examples=["Compute Amihud illiquidity ratio from intraday bars"],
)
def compute_amihud_illiquidity_ratio(
    start_date: DateArg,
    end_date: DateArg,
    symbol: SymbolArg | None = None,
) -> dict[str, Any]:
    """Compute mean |log_return| / turnover_inr (scaled by 1e9) from 1-minute bars."""
    bars = _filter_bars(symbol=symbol, start_date=start_date, end_date=end_date)
    if bars.empty:
        return make_envelope({"amihud_1e9": None}, n=0, method="parquet_ohlcv")
    bars = bars.sort_values(["symbol", "bar_ts"]).copy()
    bars["abs_ret"] = np.abs(np.log(bars["close"] / bars.groupby("symbol")["close"].shift(1)))
    bars["turnover"] = bars["close"] * bars["volume"]
    valid = bars.dropna(subset=["abs_ret"])
    valid = valid[valid["turnover"] > 0]
    if valid.empty:
        return make_envelope({"amihud_1e9": None}, n=0, method="parquet_ohlcv")
    ratios = (valid["abs_ret"] / valid["turnover"] * 1e9).tolist()
    s = summarize_with_ci(ratios)
    return make_envelope(
        {"amihud_1e9": s["mean"], "insufficient_evidence": s["insufficient_evidence"]},
        n=int(s["n"]),
        ci=_ci_tuple(s),
        method="parquet_ohlcv",
    )


@register_tool(
    domain="regime",
    examples=["Compute lag-1 intraday 1-minute return autocorrelation"],
)
def get_intraday_return_autocorrelation(
    symbol: SymbolArg,
    start_date: DateArg,
    end_date: DateArg,
) -> dict[str, Any]:
    """Compute lag-1 autocorrelation of 1-minute log returns for a symbol."""
    bars = _filter_bars(symbol=symbol, start_date=start_date, end_date=end_date)
    if len(bars) < 5:
        return make_envelope({"symbol": symbol, "lag1_autocorr": None}, n=0, method="parquet_ohlcv")
    bars = bars.sort_values("bar_ts").copy()
    rets = np.log(bars["close"] / bars["close"].shift(1)).dropna()
    ac = round(float(rets.autocorr(lag=1)), 4) if len(rets) >= 3 else None
    return make_envelope({"symbol": symbol, "lag1_autocorr": ac}, n=int(len(rets)), method="parquet_ohlcv")
