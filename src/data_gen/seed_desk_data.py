
"""Deterministic seed generator for Quant-JIT TCA Forensics (SQLite + Parquet)."""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .ground_truth import (
    BASELINE_ACK_MS_MAX,
    BASELINE_ACK_MS_MIN,
    BLOCK_DEAL_END_TIME,
    BLOCK_DEAL_START_TIME,
    CORP_STALE_DATE,
    CORP_STALE_DIVIDEND_INR,
    CORP_STALE_STRATEGY,
    CORP_STALE_SYMBOL,
    DEFAULT_NUM_DAYS,
    DEFAULT_SEED,
    DEFAULT_START_DATE,
    FIXED_CONFIG_UPDATED_AT,
    RBI_MPC_END_MINUTE_IDX,
    RBI_MPC_END_TIME,
    RBI_MPC_START_MINUTE_IDX,
    RBI_MPC_START_TIME,
    RBI_MPC_VOL_MULT,
    ROUTINE_BLOCK_DEAL_DATE,
    ROUTINE_BLOCK_DEAL_SYMBOL,
    THROTTLE_ACK_MS_MAX,
    THROTTLE_ACK_MS_MIN,
    THROTTLE_DATE,
    THROTTLE_END_MINUTE_IDX,
    THROTTLE_END_TIME,
    THROTTLE_REJECT_PROB,
    THROTTLE_START_MINUTE_IDX,
    THROTTLE_START_TIME,
    THROTTLE_STRATEGY,
    TOXIC_DATE,
    TOXIC_LONG_REST_MAX_SEC,
    TOXIC_LONG_REST_MIN_SEC,
    TOXIC_SHORT_REST_MAX_SEC,
    TOXIC_SHORT_REST_MIN_SEC,
    TOXIC_STRATEGY,
    TOXIC_SYMBOLS,
)
from .schema import init_db

SYMBOLS: list[str] = [
    "BALAMINES.NS",
    "APOLLO.NS",
    "SIGACHI.NS",
    "PERSISTENT.NS",
    "KPITTECH.NS",
    "TRENT.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
]

BASE_PRICES: dict[str, float] = {
    "BALAMINES.NS": 1850.0,
    "APOLLO.NS": 6820.0,
    "SIGACHI.NS": 65.0,
    "PERSISTENT.NS": 5420.0,
    "KPITTECH.NS": 1480.0,
    "TRENT.NS": 6800.0,
    "HDFCBANK.NS": 1740.0,
    "ICICIBANK.NS": 1290.0,
}

# Realistic per-step log-return volatility (~12-16% annualized over 375 bars/day)
STEP_VOLATILITY: dict[str, float] = {
    "BALAMINES.NS": 0.00085,
    "APOLLO.NS": 0.00065,
    "SIGACHI.NS": 0.00110,
    "PERSISTENT.NS": 0.00075,
    "KPITTECH.NS": 0.00080,
    "TRENT.NS": 0.00075,
    "HDFCBANK.NS": 0.00050,
    "ICICIBANK.NS": 0.00052,
}

STRATEGIES: list[tuple[str, str, str, list[str], int]] = [
    # 3 strategies with planted scenarios:
    (
        "STATARB_MIDCAP_V1",
        "Midcap Statistical Arbitrage V1",
        "STATARB",
        ["BALAMINES.NS", "APOLLO.NS", "SIGACHI.NS", "PERSISTENT.NS"],
        1,
    ),
    (
        "MOMENTUM_INTRADAY_V2",
        "Intraday Momentum V2",
        "MOMENTUM",
        ["TRENT.NS", "KPITTECH.NS", "BALAMINES.NS", "ICICIBANK.NS"],
        1,
    ),
    (
        "PEAD_EARNINGS_V1",
        "Post-Earnings Drift / Corporate Action Desk V1",
        "EVENT_DRIVEN",
        ["PERSISTENT.NS", "HDFCBANK.NS", "APOLLO.NS", "TRENT.NS"],
        1,
    ),
    # 3 clean no-fault control strategies (normal noise only):
    (
        "PAIRS_BANKING_V1",
        "Banking Pairs Mean-Reversion V1",
        "STATARB",
        ["HDFCBANK.NS", "ICICIBANK.NS"],
        1,
    ),
    (
        "VOL_BREAKOUT_V2",
        "Volatility Range Breakout V2",
        "MOMENTUM",
        ["KPITTECH.NS", "APOLLO.NS"],
        1,
    ),
    (
        "CLOSE_AUCTION_ARB",
        "Closing Session Execution Desk",
        "AUCTION",
        ["TRENT.NS", "HDFCBANK.NS", "ICICIBANK.NS"],
        1,
    ),
]

STRATEGY_CONFIGS: list[tuple[str, int, int, float, str, float]] = [
    ("STATARB_MIDCAP_V1", 45, 30, 12.0, "NSE_MAIN", 1.5),
    ("MOMENTUM_INTRADAY_V2", 15, 15, 18.0, "BSE_SOR", 0.5),
    ("PEAD_EARNINGS_V1", 30, 20, 15.0, "NSE_MAIN", 1.0),
    ("PAIRS_BANKING_V1", 35, 30, 10.0, "NSE_MAIN", 1.2),
    ("VOL_BREAKOUT_V2", 20, 15, 14.0, "BSE_SOR", 0.8),
    ("CLOSE_AUCTION_ARB", 60, 60, 20.0, "NSE_MAIN", 2.0),
]


def _trading_days(start_str: str = DEFAULT_START_DATE, num_days: int = DEFAULT_NUM_DAYS) -> list[date]:
    """Generate Mon-Fri trading dates starting from start_str."""
    current = date.fromisoformat(start_str)
    days: list[date] = []
    while len(days) < num_days:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)
    return days


def _session_start(d: date) -> datetime:
    """NSE market open 09:15 IST."""
    return datetime(d.year, d.month, d.day, 9, 15, 0)


def _generate_day_bars_and_l2(
    d: date,
    day_open_prices: dict[str, float],
    rng: np.random.Generator,
) -> tuple[list[dict], list[dict], list[dict], dict[str, float]]:
    """
    Generate realistic 1-minute OHLCV bars, daily delivery_pct records,
    and top-5 L2 orderbook snapshots using bounded geometric random walks.
    """
    start_dt = _session_start(d)
    ohlcv_rows: list[dict] = []
    l2_rows: list[dict] = []
    daily_delivery_rows: list[dict] = []
    next_day_opens: dict[str, float] = {}

    d_str = d.isoformat()
    for sym in SYMBOLS:
        px = float(day_open_prices[sym])
        vol_step = STEP_VOLATILITY[sym]

        # Ex-dividend corporate action on PERSISTENT.NS on CORP_STALE_DATE (-20.0 INR opening adjustment)
        ex_div_drop = CORP_STALE_DIVIDEND_INR if (d_str == CORP_STALE_DATE and sym == CORP_STALE_SYMBOL) else 0.0
        if ex_div_drop > 0.0:
            px = max(1.0, px - ex_div_drop)

        # Daily NSE delivery percentage (end-of-day metric, stored per day/symbol, not per-bar)
        delivery_pct = round(float(np.clip(rng.normal(46.0, 9.0), 18.0, 78.0)), 2)
        daily_delivery_rows.append(
            {
                "date": d_str,
                "symbol": sym,
                "delivery_pct": delivery_pct,
                "ex_div_adjustment_inr": ex_div_drop,
            }
        )

        for minute_idx in range(375):  # 09:15 to 15:29 (375 1-minute bars)
            bar_dt = start_dt + timedelta(minutes=minute_idx)
            ts_str = bar_dt.isoformat()

            # U-shaped intraday activity multiplier (stronger near open/close)
            norm_t = minute_idx / 374.0
            u_curve = 1.0 + 0.65 * ((2.0 * norm_t - 1.0) ** 2)

            # Morning RBI macro shock on THROTTLE_DATE (10:00 - 10:30)
            local_vol = vol_step * u_curve
            if d_str == THROTTLE_DATE and RBI_MPC_START_MINUTE_IDX <= minute_idx <= RBI_MPC_END_MINUTE_IDX:
                local_vol *= RBI_MPC_VOL_MULT

            # Mean-reverting drift around gentle baseline so prices stay realistic
            drift = -0.00015 * np.log(px / max(1.0, day_open_prices[sym] - ex_div_drop))
            ret = float(rng.normal(loc=drift, scale=local_vol))
            ret = float(np.clip(ret, -0.012, 0.012))  # prevent unrealistic single-minute jumps

            open_px = round(px, 2)
            close_px = round(max(1.0, open_px * np.exp(ret)), 2)

            # Toxic post-fill adverse drift on TOXIC_SYMBOLS on TOXIC_DATE around 10:15-10:25
            if d_str == TOXIC_DATE and sym in TOXIC_SYMBOLS and 60 <= minute_idx <= 70:
                close_px = round(max(1.0, close_px * (1.0 - 0.0018)), 2)

            # Closing auction / late-session drift on TRENT.NS on 2026-12-15 around 15:15-15:29
            if d_str == "2026-12-15" and sym == "TRENT.NS" and minute_idx >= 360:
                close_px = round(max(1.0, close_px * (1.0 - 0.0012)), 2)

            wick_span = abs(close_px - open_px) + open_px * local_vol * float(rng.uniform(0.3, 1.2))
            high_px = round(max(open_px, close_px) + 0.5 * wick_span, 2)
            low_px = round(max(0.5, min(open_px, close_px) - 0.5 * wick_span), 2)

            base_vol = 18000 if sym != "SIGACHI.NS" else 95000
            bar_vol = int(max(500, rng.poisson(base_vol * u_curve)))

            ohlcv_rows.append(
                {
                    "date": d_str,
                    "bar_ts": ts_str,
                    "symbol": sym,
                    "open": open_px,
                    "high": high_px,
                    "low": low_px,
                    "close": close_px,
                    "volume": bar_vol,
                }
            )

            # Top-5 L2 orderbook snapshot at bar timestamp
            mid_px = round(0.5 * (open_px + close_px), 2)
            spread_bps = round(float(np.clip(rng.normal(4.2, 1.4), 1.2, 18.0)), 2)
            half_spread = mid_px * (spread_bps / 20000.0)
            tick = max(0.05, round(mid_px * 0.0002, 2))

            bid1_px = round(mid_px - half_spread, 2)
            ask1_px = round(mid_px + half_spread, 2)
            bid1_sz = int(max(100, rng.integers(350, 2200)))
            ask1_sz = int(max(100, rng.integers(350, 2200)))

            l2_row: dict = {
                "date": d_str,
                "ts": ts_str,
                "symbol": sym,
                "mid_px": mid_px,
                "spread_bps": spread_bps,
                "bid1_px": bid1_px,
                "bid1_sz": bid1_sz,
                "ask1_px": ask1_px,
                "ask1_sz": ask1_sz,
            }
            for lvl in range(2, 6):
                l2_row[f"bid{lvl}_px"] = round(max(0.5, bid1_px - (lvl - 1) * tick), 2)
                l2_row[f"bid{lvl}_sz"] = int(max(100, rng.integers(300, 2500)))
                l2_row[f"ask{lvl}_px"] = round(ask1_px + (lvl - 1) * tick, 2)
                l2_row[f"ask{lvl}_sz"] = int(max(100, rng.integers(300, 2500)))

            l2_rows.append(l2_row)
            px = close_px

        next_day_opens[sym] = px

    return ohlcv_rows, l2_rows, daily_delivery_rows, next_day_opens


def _generate_events(days: list[date], toxic_close_prices: dict[str, float]) -> list[tuple]:
    """Populate realistic market_events including planted anomaly windows."""
    day_strs = {d.isoformat() for d in days}
    events: list[tuple] = []

    def add_event(eid: str, d_str: str, sym: str | None, etype: str, start_t: str, end_t: str, payload: dict) -> None:
        if d_str in day_strs:
            events.append((eid, d_str, sym, etype, f"{d_str}T{start_t}", f"{d_str}T{end_t}", json.dumps(payload)))

    # Planted scenario 1 (2026-12-11): RBI MPC morning announcement + NSE throttle window
    add_event(
        "EVT_20261211_01",
        THROTTLE_DATE,
        None,
        "RBI_MPC",
        RBI_MPC_START_TIME,
        RBI_MPC_END_TIME,
        {"event": "RBI Policy Repo Decision", "expected_vol_mult": RBI_MPC_VOL_MULT},
    )
    add_event(
        "EVT_20261211_02",
        THROTTLE_DATE,
        None,
        "THROTTLE_WINDOW",
        THROTTLE_START_TIME,
        THROTTLE_END_TIME,
        {"venue": "NSE_MAIN", "order_rate_cap_hit": True},
    )

    # Planted scenario 2 (2026-12-10): Ex-dividend event on PERSISTENT.NS
    add_event(
        "EVT_20261210_01",
        CORP_STALE_DATE,
        CORP_STALE_SYMBOL,
        "EX_DIVIDEND",
        "09:15:00",
        "15:30:00",
        {"dividend_per_share": CORP_STALE_DIVIDEND_INR, "ex_date": CORP_STALE_DATE},
    )

    # Planted scenario 3 (2026-12-14): Post-close institutional block deals on BALAMINES.NS & SIGACHI.NS
    for idx, sym in enumerate(TOXIC_SYMBOLS, start=1):
        add_event(
            f"EVT_20261214_{idx:02d}",
            TOXIC_DATE,
            sym,
            "BLOCK_DEAL",
            BLOCK_DEAL_START_TIME,
            BLOCK_DEAL_END_TIME,
            {
                "session_phase": "POST_CLOSE",
                "qty": 320000 if sym == "BALAMINES.NS" else 1850000,
                "price": round(float(toxic_close_prices.get(sym, BASE_PRICES[sym])), 2),
                "buyer_type": "FII",
                "seller_type": "PROMOTER_ENTITY",
            },
        )

    # Routine desk context event (post-close block deal disclosure on clean control symbol)
    if ROUTINE_BLOCK_DEAL_DATE in day_strs:
        add_event(
            "EVT_20261125_01",
            ROUTINE_BLOCK_DEAL_DATE,
            ROUTINE_BLOCK_DEAL_SYMBOL,
            "BLOCK_DEAL",
            "15:30:00",
            "16:00:00",
            {"session_phase": "POST_CLOSE", "shares": 450000},
        )

    return events


def _generate_orders_and_signals(
    days: list[date],
    ohlcv_df: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[list[tuple], list[tuple]]:
    """Generate FIX child orders and alpha signals with planted anomalies on 3 strategies."""
    bar_lookup: dict[tuple[str, str, int], dict] = {}
    for row in ohlcv_df.to_dict(orient="records"):
        dt = datetime.fromisoformat(row["bar_ts"])
        m_idx = (dt.hour - 9) * 60 + (dt.minute - 15)
        bar_lookup[(row["date"], row["symbol"], m_idx)] = row

    order_rows: list[tuple] = []
    signal_rows: list[tuple] = []
    ord_counter = 1
    sig_counter = 1

    for d in days:
        d_str = d.isoformat()
        start_dt = _session_start(d)

        for strat_id, _, _, universe, _ in STRATEGIES:
            for sym in universe:
                # Build parent schedule for (d_str, strat_id, sym)
                if d_str == THROTTLE_DATE and strat_id == THROTTLE_STRATEGY:
                    # Force 3 parent orders inside throttle window per symbol (4*3 = 12 >= 10) + 2 outside
                    parent_specs: list[tuple[int, int, str | None]] = [
                        (int(rng.integers(THROTTLE_START_MINUTE_IDX, THROTTLE_END_MINUTE_IDX - 4)), 3, None),
                        (int(rng.integers(THROTTLE_START_MINUTE_IDX, THROTTLE_END_MINUTE_IDX - 4)), 3, None),
                        (int(rng.integers(THROTTLE_START_MINUTE_IDX, THROTTLE_END_MINUTE_IDX - 4)), 3, None),
                        (int(rng.integers(10, 120)), 3, None),
                        (int(rng.integers(150, 260)), 3, None),
                    ]
                elif d_str == TOXIC_DATE and strat_id == TOXIC_STRATEGY and sym in TOXIC_SYMBOLS:
                    # 4 long-resting parents (12 orders) + 3 short-resting parents (9 orders) per symbol
                    parent_specs = [
                        (int(rng.integers(40, 280)), 3, "LONG_REST") for _ in range(4)
                    ] + [
                        (int(rng.integers(40, 280)), 3, "SHORT_REST") for _ in range(3)
                    ]
                else:
                    num_parents = int(rng.integers(2, 5))
                    parent_specs = [
                        (int(rng.integers(5, 360)), int(rng.integers(2, 5)), None)
                        for _ in range(num_parents)
                    ]

                for p_idx, (base_m, num_children, cohort_tag) in enumerate(parent_specs):
                    parent_id = f"ALGO_{d_str.replace('-', '')}_{strat_id[:6]}_{sym[:4]}_{p_idx}"
                    side = str(rng.choice(["BUY", "SELL"]))
                    if d_str == CORP_STALE_DATE and strat_id == CORP_STALE_STRATEGY and sym == CORP_STALE_SYMBOL:
                        side = "SELL"
                    side_sign = 1.0 if side == "BUY" else -1.0

                    for c_idx in range(num_children):
                        m_idx = min(374, base_m + c_idx * 2)
                        bar = bar_lookup[(d_str, sym, m_idx)]
                        true_mid = round(float(0.5 * (bar["open"] + bar["close"])), 2)
                        arrival_mid = true_mid

                        submit_dt = start_dt + timedelta(minutes=m_idx, seconds=int(rng.integers(0, 46)))
                        in_throttle_window = (
                            d_str == THROTTLE_DATE
                            and strat_id == THROTTLE_STRATEGY
                            and (THROTTLE_START_MINUTE_IDX <= m_idx <= THROTTLE_END_MINUTE_IDX)
                        )
                        if in_throttle_window:
                            ack_ms = int(rng.integers(THROTTLE_ACK_MS_MIN, THROTTLE_ACK_MS_MAX + 1))
                        else:
                            ack_ms = int(rng.integers(BASELINE_ACK_MS_MIN, BASELINE_ACK_MS_MAX + 1))
                        ack_dt = submit_dt + timedelta(milliseconds=ack_ms)

                        order_type = "LIMIT" if strat_id.startswith("STATARB") else str(rng.choice(["LIMIT", "IOC", "TWAP"]))
                        if strat_id == "CLOSE_AUCTION_ARB" and m_idx >= 355:
                            order_type = "MOC"

                        order_qty = int(rng.choice([100, 200, 250, 500, 1000]))
                        limit_px = round(arrival_mid * (1.0 - side_sign * 0.0003), 2) if order_type == "LIMIT" else None
                        venue = "NSE_MAIN" if strat_id != "MOMENTUM_INTRADAY_V2" else str(rng.choice(["NSE_MAIN", "BSE_SOR"]))

                        # Baseline normal execution
                        slip_bps = float(rng.normal(loc=1.8, scale=2.2))
                        status = "FILLED"
                        reject_reason: str | None = None
                        filled_qty = order_qty
                        fill_dt: datetime | None = ack_dt + timedelta(seconds=int(rng.integers(1, 26)))

                        # Planted Anomaly A (2026-12-14): Toxic adverse selection on STATARB_MIDCAP_V1
                        if cohort_tag == "LONG_REST":
                            fill_dt = ack_dt + timedelta(
                                seconds=int(rng.integers(TOXIC_LONG_REST_MIN_SEC, TOXIC_LONG_REST_MAX_SEC + 1))
                            )
                            slip_bps = float(rng.normal(loc=14.5, scale=3.5))
                        elif cohort_tag == "SHORT_REST":
                            fill_dt = ack_dt + timedelta(
                                seconds=int(rng.integers(TOXIC_SHORT_REST_MIN_SEC, TOXIC_SHORT_REST_MAX_SEC + 1))
                            )
                            slip_bps = float(rng.normal(loc=1.8, scale=2.0))

                        # Planted Anomaly B (2026-12-11): Throttle rejections on MOMENTUM_INTRADAY_V2 (14:15-14:45)
                        if in_throttle_window:
                            if float(rng.random()) < THROTTLE_REJECT_PROB:
                                status = "REJECTED"
                                reject_reason = "THROTTLE_LIMIT"
                                filled_qty = 0
                                fill_dt = None
                            else:
                                slip_bps = float(rng.normal(loc=8.2, scale=2.5))

                        # Planted Anomaly C (2026-12-10): Ex-dividend / stale tick trap on PEAD_EARNINGS_V1 (PERSISTENT.NS)
                        stale_flag = 0
                        feat_psi = round(float(np.clip(rng.normal(0.06, 0.02), 0.01, 0.14)), 3)
                        if d_str == CORP_STALE_DATE and strat_id == CORP_STALE_STRATEGY and sym == CORP_STALE_SYMBOL:
                            stale_flag = 1
                            feat_psi = round(float(np.clip(rng.normal(0.38, 0.05), 0.31, 0.52)), 3)
                            # Recorded arrival_mid is unadjusted pre-ex-div reference; fill_px stays at true market price
                            arrival_mid = round(true_mid + CORP_STALE_DIVIDEND_INR, 2)

                        if status == "FILLED":
                            fill_px: float | None = round(max(0.5, true_mid * (1.0 + side_sign * slip_bps / 10000.0)), 2)
                        else:
                            fill_px = None

                        order_rows.append(
                            (
                                f"ORD_{ord_counter:07d}",
                                parent_id,
                                strat_id,
                                sym,
                                side,
                                order_type,
                                limit_px,
                                arrival_mid,
                                fill_px,
                                order_qty,
                                filled_qty,
                                status,
                                reject_reason,
                                submit_dt.isoformat(),
                                ack_dt.isoformat(),
                                fill_dt.isoformat() if fill_dt else None,
                                venue,
                            )
                        )
                        ord_counter += 1

                        # Corresponding alpha signal record
                        alpha_bps = float(rng.normal(loc=6.0, scale=4.0))
                        ret_1m = float(rng.normal(loc=alpha_bps * 0.4, scale=5.0))
                        ret_5m = float(rng.normal(loc=alpha_bps * 0.7, scale=8.0))
                        ret_30m = float(rng.normal(loc=alpha_bps * 0.9, scale=12.0))
                        if stale_flag == 1:
                            ret_5m = float(rng.normal(loc=-12.0, scale=4.0))

                        signal_rows.append(
                            (
                                f"SIG_{sig_counter:07d}",
                                strat_id,
                                sym,
                                submit_dt.isoformat(),
                                round(alpha_bps, 2),
                                round(ret_1m, 2),
                                round(ret_5m, 2),
                                round(ret_30m, 2),
                                stale_flag,
                                feat_psi,
                            )
                        )
                        sig_counter += 1

    return order_rows, signal_rows


def seed_all(
    db_path: str | Path,
    out_dir: str | Path,
    seed: int = DEFAULT_SEED,
    num_days: int = DEFAULT_NUM_DAYS,
) -> dict[str, int]:
    """Populate desk.db and write Parquet files deterministically."""
    rng = np.random.default_rng(seed)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    conn = init_db(db_path)
    days = _trading_days(start_str=DEFAULT_START_DATE, num_days=num_days)

    day_open_prices = dict(BASE_PRICES)
    all_ohlcv: list[dict] = []
    all_l2: list[dict] = []
    all_daily_delivery: list[dict] = []
    toxic_close_prices: dict[str, float] = {}

    for d in days:
        b_rows, l_rows, deliv_rows, day_open_prices = _generate_day_bars_and_l2(d, day_open_prices, rng)
        all_ohlcv.extend(b_rows)
        all_l2.extend(l_rows)
        all_daily_delivery.extend(deliv_rows)
        if d.isoformat() == TOXIC_DATE:
            toxic_close_prices = {sym: day_open_prices[sym] for sym in TOXIC_SYMBOLS}

    ohlcv_df = pd.DataFrame(all_ohlcv)
    l2_df = pd.DataFrame(all_l2)
    delivery_df = pd.DataFrame(all_daily_delivery)

    ohlcv_file = out_path / "intraday_ohlcv_bars.parquet"
    l2_file = out_path / "l2_orderbook_snapshots.parquet"
    delivery_file = out_path / "daily_delivery_stats.parquet"

    ohlcv_df.to_parquet(ohlcv_file, index=False)
    l2_df.to_parquet(l2_file, index=False)
    delivery_df.to_parquet(delivery_file, index=False)

    now_iso = FIXED_CONFIG_UPDATED_AT
    with conn:
        for s_row in STRATEGIES:
            conn.execute(
                """
                INSERT OR REPLACE INTO strategies (strategy_id, name, archetype, universe_json, active)
                VALUES (?, ?, ?, ?, ?);
                """,
                (s_row[0], s_row[1], s_row[2], json.dumps(s_row[3]), s_row[4]),
            )
        for c_row in STRATEGY_CONFIGS:
            conn.execute(
                """
                INSERT OR REPLACE INTO strategy_configs (
                    strategy_id, resting_timeout_sec, slice_interval_sec,
                    max_pov_pct, venue_preference, passive_offset_bps, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (*c_row, now_iso),
            )

        event_rows = _generate_events(days, toxic_close_prices)
        conn.executemany(
            """
            INSERT OR REPLACE INTO market_events (
                event_id, date, symbol, event_type, start_ts, end_ts, payload_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            event_rows,
        )

        order_rows, signal_rows = _generate_orders_and_signals(days, ohlcv_df, rng)
        conn.executemany(
            """
            INSERT OR REPLACE INTO fix_order_logs (
                order_id, parent_algo_id, strategy_id, symbol, side, order_type,
                limit_px, arrival_mid_px, fill_px, order_qty, filled_qty,
                status, reject_reason, submit_ts, ack_ts, fill_ts, venue
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            order_rows,
        )
        conn.executemany(
            """
            INSERT OR REPLACE INTO alpha_signals (
                signal_id, strategy_id, symbol, ts, alpha_bps,
                ret_1m, ret_5m, ret_30m, stale_tick_flag, feature_psi
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            signal_rows,
        )

    conn.close()
    return {
        "strategies": len(STRATEGIES),
        "market_events": len(event_rows),
        "fix_order_logs": len(order_rows),
        "alpha_signals": len(signal_rows),
        "ohlcv_bars": len(ohlcv_df),
        "l2_snapshots": len(l2_df),
        "daily_delivery_rows": len(delivery_df),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed Quant-JIT SQLite and Parquet datasets.")
    parser.add_argument("--db-path", default="data/desk.db", help="Path to SQLite database file.")
    parser.add_argument("--out-dir", default="data/parquet", help="Directory for Parquet files.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed for deterministic generation.")
    parser.add_argument("--days", type=int, default=DEFAULT_NUM_DAYS, help="Number of trading days to simulate.")
    args = parser.parse_args()

    summary = seed_all(db_path=args.db_path, out_dir=args.out_dir, seed=args.seed, num_days=args.days)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

