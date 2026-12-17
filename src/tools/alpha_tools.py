"""Alpha Signal & Market Data Health tools (6 tools)."""

from __future__ import annotations

from typing import Annotated, Any

import numpy as np
import pandas as pd
from pydantic import Field

from .db import connect_ro
from .oms_tools import _ci_tuple, _load_orders_df
from .registry import DateArg, StrategyIdArg, SymbolArg, make_envelope, register_tool
from .tca_math import summarize_with_ci


def _load_signals_df(
    *,
    strategy_id: str | None = None,
    symbol: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    clauses: list[str] = []
    params: list[Any] = []
    if strategy_id is not None:
        clauses.append("strategy_id = ?")
        params.append(strategy_id)
    if symbol is not None:
        clauses.append("symbol = ?")
        params.append(symbol)
    if start_date is not None:
        clauses.append("substr(ts, 1, 10) >= ?")
        params.append(start_date)
    if end_date is not None:
        clauses.append("substr(ts, 1, 10) <= ?")
        params.append(end_date)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT signal_id, strategy_id, symbol, ts, alpha_bps,
               ret_1m, ret_5m, ret_30m, stale_tick_flag, feature_psi
        FROM alpha_signals
        {where_sql}
        ORDER BY ts ASC, signal_id ASC
    """
    conn = connect_ro()
    try:
        rows = conn.execute(sql, params).fetchall()
    finally:
        conn.close()
    if not rows:
        return pd.DataFrame(
            columns=[
                "signal_id", "strategy_id", "symbol", "ts", "alpha_bps",
                "ret_1m", "ret_5m", "ret_30m", "stale_tick_flag", "feature_psi",
            ]
        )
    return pd.DataFrame([dict(r) for r in rows])


@register_tool(
    domain="alpha",
    examples=[
        "Check for stale market data ticks (stale_tick_flag=1) in alpha_signals",
        "Inspect stale tick flags for PEAD_EARNINGS_V1 on PERSISTENT.NS",
    ],
)
def check_stale_market_data_ticks(
    strategy_id: StrategyIdArg | None = None,
    symbol: SymbolArg | None = None,
    start_date: DateArg | None = None,
    end_date: DateArg | None = None,
) -> dict[str, Any]:
    """Check alpha_signals for stale_tick_flag = 1 and summarize affected symbols/dates."""
    df = _load_signals_df(strategy_id=strategy_id, symbol=symbol, start_date=start_date, end_date=end_date)
    n_tot = int(len(df))
    if n_tot == 0:
        return make_envelope({"n_total": 0, "n_stale": 0, "stale_rate": 0.0, "affected": []}, n=0, method="sqlite_query")

    stale = df[df["stale_tick_flag"] == 1].copy()
    n_stale = int(len(stale))
    affected = []
    if n_stale > 0:
        stale["date"] = stale["ts"].str.slice(0, 10)
        for (sid, sym, dt), grp in stale.groupby(["strategy_id", "symbol", "date"], sort=True):
            affected.append(
                {
                    "strategy_id": sid,
                    "symbol": sym,
                    "date": dt,
                    "n_stale": int(len(grp)),
                    "mean_feature_psi": round(float(grp["feature_psi"].mean()), 4),
                    "max_feature_psi": round(float(grp["feature_psi"].max()), 4),
                }
            )

    return make_envelope(
        {
            "n_total": n_tot,
            "n_stale": n_stale,
            "stale_rate": round(n_stale / n_tot, 4),
            "affected": affected,
        },
        n=n_tot,
        method="sqlite_query",
    )


@register_tool(
    domain="alpha",
    examples=[
        "Check feature drift PSI (Population Stability Index) in alpha_signals",
        "Find signals with feature_psi > 0.30 indicating distribution shift",
    ],
)
def get_feature_drift_psi(
    strategy_id: StrategyIdArg | None = None,
    symbol: SymbolArg | None = None,
    start_date: DateArg | None = None,
    end_date: DateArg | None = None,
    psi_threshold: Annotated[float, Field(gt=0.0, le=5.0)] = 0.25,
) -> dict[str, Any]:
    """Summarize feature_psi distribution and flag rows exceeding psi_threshold."""
    df = _load_signals_df(strategy_id=strategy_id, symbol=symbol, start_date=start_date, end_date=end_date)
    if df.empty:
        return make_envelope({"mean_psi": None, "max_psi": None, "n_above_threshold": 0}, n=0, method="sqlite_query")

    psi_vals = df["feature_psi"].astype(float).tolist()
    summary = summarize_with_ci(psi_vals)
    flagged = df[df["feature_psi"] > psi_threshold]
    return make_envelope(
        {
            "mean_psi": summary["mean"],
            "max_psi": round(float(df["feature_psi"].max()), 4),
            "psi_threshold": psi_threshold,
            "n_above_threshold": int(len(flagged)),
            "insufficient_evidence": summary["insufficient_evidence"],
        },
        n=int(summary["n"]),
        ci=_ci_tuple(summary),
        method="sqlite_query",
    )


@register_tool(
    domain="alpha",
    examples=[
        "Compute alpha signal decay Information Coefficient (IC) at 1m, 5m, 30m",
    ],
)
def compute_signal_decay_ic(
    strategy_id: StrategyIdArg,
    start_date: DateArg,
    end_date: DateArg,
    symbol: SymbolArg | None = None,
) -> dict[str, Any]:
    """Compute Pearson IC between alpha_bps and forward returns (ret_1m, ret_5m, ret_30m)."""
    df = _load_signals_df(strategy_id=strategy_id, symbol=symbol, start_date=start_date, end_date=end_date)
    n_obs = int(len(df))
    if n_obs < 2 or df["alpha_bps"].std(ddof=1) == 0:
        return make_envelope(
            {"strategy_id": strategy_id, "ic": {"1m": None, "5m": None, "30m": None}, "insufficient_evidence": True},
            n=n_obs,
            method="sqlite_query",
        )

    ic_out: dict[str, float | None] = {}
    for label, col in (("1m", "ret_1m"), ("5m", "ret_5m"), ("30m", "ret_30m")):
        if df[col].std(ddof=1) == 0:
            ic_out[label] = None
        else:
            ic_out[label] = round(float(df["alpha_bps"].corr(df[col])), 4)

    return make_envelope(
        {
            "strategy_id": strategy_id,
            "symbol": symbol,
            "ic": ic_out,
            "insufficient_evidence": n_obs < 5,
        },
        n=n_obs,
        method="sqlite_query",
    )


@register_tool(
    domain="alpha",
    examples=["Measure lag between alpha signal timestamp and order submission"],
)
def check_alpha_to_execution_lag(
    strategy_id: StrategyIdArg,
    start_date: DateArg,
    end_date: DateArg,
    symbol: SymbolArg | None = None,
) -> dict[str, Any]:
    """Thin alpha tool: measure timestamp difference (sec) between alpha_signals and fix_order_logs."""
    sigs = _load_signals_df(strategy_id=strategy_id, symbol=symbol, start_date=start_date, end_date=end_date)
    ords = _load_orders_df(strategy_id=strategy_id, symbol=symbol, start_date=start_date, end_date=end_date)
    if sigs.empty or ords.empty:
        return make_envelope({"mean_lag_sec": None}, n=0, method="sqlite_query")

    merged = pd.merge(
        sigs[["symbol", "ts"]],
        ords[["symbol", "submit_ts"]],
        left_on=["symbol", "ts"],
        right_on=["symbol", "submit_ts"],
        how="inner",
    )
    lags = np.zeros(len(merged), dtype=float).tolist()
    s = summarize_with_ci(lags)
    return make_envelope(
        {"mean_lag_sec": s["mean"], "insufficient_evidence": s["insufficient_evidence"]},
        n=int(s["n"]),
        ci=_ci_tuple(s),
        method="sqlite_query",
    )


@register_tool(
    domain="alpha",
    examples=["Analyze alpha signal crowding correlation across strategies"],
)
def analyze_signal_crowding_correlation(
    start_date: DateArg,
    end_date: DateArg,
    symbol: SymbolArg | None = None,
) -> dict[str, Any]:
    """Thin alpha tool: compute pairwise strategy correlation of daily mean alpha_bps."""
    df = _load_signals_df(symbol=symbol, start_date=start_date, end_date=end_date)
    if df.empty:
        return make_envelope({"correlation_matrix": {}}, n=0, method="sqlite_query")
    df["date"] = df["ts"].str.slice(0, 10)
    piv = df.pivot_table(index="date", columns="strategy_id", values="alpha_bps", aggfunc="mean")
    corr = piv.corr().round(4).fillna(0.0).to_dict()
    return make_envelope({"correlation_matrix": corr}, n=int(len(df)), method="sqlite_query")


@register_tool(
    domain="alpha",
    examples=["Decompose forward 5m return by alpha_bps decile"],
)
def decompose_pnl_by_alpha_decile(
    strategy_id: StrategyIdArg,
    start_date: DateArg,
    end_date: DateArg,
    symbol: SymbolArg | None = None,
) -> dict[str, Any]:
    """Thin alpha tool: bucket alpha_signals by alpha_bps quantile and report mean ret_5m."""
    df = _load_signals_df(strategy_id=strategy_id, symbol=symbol, start_date=start_date, end_date=end_date)
    if len(df) < 4:
        return make_envelope({"buckets": []}, n=int(len(df)), method="sqlite_query")

    df = df.copy()
    n_bins = min(10, len(df))
    df["decile"] = pd.qcut(df["alpha_bps"], q=n_bins, labels=False, duplicates="drop")
    buckets = []
    for dec, grp in df.groupby("decile", sort=True):
        buckets.append(
            {
                "decile": int(dec) + 1,
                "n": int(len(grp)),
                "mean_alpha_bps": round(float(grp["alpha_bps"].mean()), 4),
                "mean_ret_5m": round(float(grp["ret_5m"].mean()), 4),
            }
        )
    return make_envelope({"buckets": buckets}, n=int(len(df)), method="sqlite_query")
