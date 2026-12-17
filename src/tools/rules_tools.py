"""Exchange Rules, Calendar, and Surveillance tools (6 tools)."""

from __future__ import annotations

import json
from typing import Any

from .db import connect_ro, load_parquet
from .oms_tools import _load_orders_df
from .registry import DateArg, StrategyIdArg, SymbolArg, make_envelope, register_tool


def _query_market_events(
    *,
    event_type: str,
    symbol: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[dict[str, Any]]:
    clauses = ["event_type = ?"]
    params: list[Any] = [event_type]
    if symbol is not None:
        clauses.append("(symbol = ? OR symbol IS NULL)")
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

    out = []
    for r in rows:
        d = dict(r)
        d["payload"] = json.loads(d.pop("payload_json"))
        out.append(d)
    return out


@register_tool(
    domain="rules",
    examples=[
        "Check exchange throttle windows and order rate cap events",
        "Did NSE_MAIN have a throttle window on 2026-12-11?",
    ],
)
def check_exchange_throttle_events(
    start_date: DateArg | None = None,
    end_date: DateArg | None = None,
) -> dict[str, Any]:
    """Query market_events for THROTTLE_WINDOW records."""
    events = _query_market_events(event_type="THROTTLE_WINDOW", start_date=start_date, end_date=end_date)
    return make_envelope(events, n=len(events), method="sqlite_query")


@register_tool(
    domain="rules",
    examples=[
        "Check corporate action calendar for ex-dividend dates on PERSISTENT",
        "List EX_DIVIDEND events and dividend adjustments in a date range",
    ],
)
def check_corporate_action_calendar(
    symbol: SymbolArg | None = None,
    start_date: DateArg | None = None,
    end_date: DateArg | None = None,
) -> dict[str, Any]:
    """Query EX_DIVIDEND events from market_events and attach ex_div_adjustment_inr from daily_delivery_stats."""
    events = _query_market_events(
        event_type="EX_DIVIDEND",
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
    )
    if events:
        try:
            deliv = load_parquet("daily_delivery_stats.parquet")
            adj_map = {
                (str(r["date"]), str(r["symbol"])): float(r["ex_div_adjustment_inr"])
                for r in deliv[["date", "symbol", "ex_div_adjustment_inr"]].to_dict(orient="records")
            }
            for ev in events:
                ev["ex_div_adjustment_inr"] = adj_map.get((ev["date"], ev["symbol"]))
        except FileNotFoundError:
            pass
    return make_envelope(events, n=len(events), method="sqlite_query")


@register_tool(
    domain="rules",
    examples=[
        "Get RBI MPC macro announcement timestamps and expected volatility multipliers",
    ],
)
def get_macro_and_rbi_event_timestamps(
    start_date: DateArg | None = None,
    end_date: DateArg | None = None,
) -> dict[str, Any]:
    """Query market_events for RBI_MPC macro announcement windows."""
    events = _query_market_events(event_type="RBI_MPC", start_date=start_date, end_date=end_date)
    return make_envelope(events, n=len(events), method="sqlite_query")


@register_tool(
    domain="rules",
    examples=["Check SEBI ASM/GSM surveillance status for a symbol"],
)
def check_sebi_surveillance_status(
    symbol: SymbolArg | None = None,
    start_date: DateArg | None = None,
    end_date: DateArg | None = None,
) -> dict[str, Any]:
    """Thin rules tool: query market_events for ASM_SURVEILLANCE flags."""
    events = _query_market_events(
        event_type="ASM_SURVEILLANCE",
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
    )
    return make_envelope(events, n=len(events), method="sqlite_query")


@register_tool(
    domain="rules",
    examples=["Check exchange price band or circuit limit hits"],
)
def check_price_band_or_circuit_hits(
    symbol: SymbolArg | None = None,
    start_date: DateArg | None = None,
    end_date: DateArg | None = None,
) -> dict[str, Any]:
    """Thin rules tool: query market_events for PRICE_BAND hits."""
    events = _query_market_events(
        event_type="PRICE_BAND",
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
    )
    return make_envelope(events, n=len(events), method="sqlite_query")


@register_tool(
    domain="rules",
    examples=["Audit gross traded notional and synthetic margin utilization for a strategy"],
)
def audit_margin_and_collateral_utilization(
    strategy_id: StrategyIdArg,
    start_date: DateArg,
    end_date: DateArg,
) -> dict[str, Any]:
    """Thin rules tool: compute gross filled notional vs a 50M INR desk margin limit."""
    df = _load_orders_df(strategy_id=strategy_id, start_date=start_date, end_date=end_date)
    if df.empty:
        return make_envelope({"gross_notional_inr": 0.0, "utilization_pct": 0.0}, n=0, method="sqlite_query")
    filled = df[(df["status"] == "FILLED") & df["fill_px"].notna()]
    gross = float((filled["fill_px"].astype(float) * filled["filled_qty"].astype(float)).sum())
    limit_inr = 50_000_000.0
    return make_envelope(
        {
            "strategy_id": strategy_id,
            "gross_notional_inr": round(gross, 2),
            "margin_limit_inr": limit_inr,
            "utilization_pct": round(gross / limit_inr * 100.0, 2),
        },
        n=int(len(filled)),
        method="sqlite_query",
    )
