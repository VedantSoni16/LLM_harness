"""Read-only audit of data/desk.db: tests four claims made about the seeded data.

    python -m scripts.audit_seed

Makes no API calls and changes nothing. Prints numbers, then a plain reading of each.
"""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_gen.ground_truth import (
    CORP_STALE_DATE, CORP_STALE_STRATEGY, CORP_STALE_SYMBOL,
    THROTTLE_DATE, THROTTLE_END_TIME, THROTTLE_START_TIME, THROTTLE_STRATEGY,
    TOXIC_DATE, TOXIC_RESTING_THRESHOLD_SEC, TOXIC_STRATEGY, TOXIC_SYMBOLS,
)

DB = Path(__file__).resolve().parents[1] / "data" / "desk.db"


def load() -> pd.DataFrame:
    conn = sqlite3.connect(str(DB))
    try:
        df = pd.read_sql_query("SELECT * FROM fix_order_logs", conn)
    finally:
        conn.close()
    df["sign"] = np.where(df["side"] == "BUY", 1.0, -1.0)
    df["is_bps"] = df["sign"] * (df["fill_px"] - df["arrival_mid_px"]) / df["arrival_mid_px"] * 1e4
    df["resting_sec"] = (pd.to_datetime(df["fill_ts"], errors="coerce") - pd.to_datetime(df["ack_ts"], errors="coerce")).dt.total_seconds()
    df["date"] = df["submit_ts"].str[:10]
    df["time"] = df["submit_ts"].str[11:19]
    return df


def section(title: str) -> None:
    print(f"\n{'=' * 8} {title} {'=' * 8}")


def main() -> None:
    if not DB.exists():
        raise SystemExit(f"{DB} not found")
    df = load()
    print(f"{len(df)} child orders, {df['parent_algo_id'].nunique()} parents")

    section("CLAIM 2: are there partial or cancelled orders?")
    print(df["status"].value_counts().to_string())
    nonrej = df[df["status"] != "REJECTED"]
    partial = nonrej[(nonrej["filled_qty"] > 0) & (nonrej["filled_qty"] < nonrej["order_qty"])]
    print(f"\npartly filled child orders (0 < filled < ordered): {len(partial)}")
    print(f"cancelled child orders: {(df['status'] == 'CANCELLED').sum()}")
    print("by strategy (share of non-rejected child orders that are not fully filled):")
    share = nonrej.assign(unfilled=nonrej["filled_qty"] < nonrej["order_qty"]).groupby("strategy_id")["unfilled"].mean()
    print(share.round(3).to_string())
    print("reject reasons:", df.loc[df["status"] == "REJECTED", "reject_reason"].value_counts().to_dict())

    section("CLAIM 1: do fills respect limit prices?")
    lim = df[(df["order_type"] == "LIMIT") & df["fill_px"].notna() & df["limit_px"].notna()].copy()
    eps = 1e-9
    lim["breach"] = np.where(lim["side"] == "BUY", lim["fill_px"] > lim["limit_px"] + eps, lim["fill_px"] < lim["limit_px"] - eps)
    lim["breach_bps"] = lim["sign"] * (lim["fill_px"] - lim["limit_px"]) / lim["limit_px"] * 1e4
    print(f"filled LIMIT orders with a limit price: {len(lim)}")
    print(f"fills that BREAK their limit: {int(lim['breach'].sum())}  ({lim['breach'].mean():.1%})")
    if lim["breach"].any():
        print(f"   average breach size: {lim.loc[lim['breach'], 'breach_bps'].mean():.2f} bps worse than the limit")
    print(f"fills exactly at the limit: {(np.isclose(lim['fill_px'], lim['limit_px'])).mean():.1%}")
    print("IS (bps vs arrival) of filled LIMIT orders: mean %.2f, p5 %.2f, p95 %.2f" % (
        lim["is_bps"].mean(), lim["is_bps"].quantile(0.05), lim["is_bps"].quantile(0.95)))

    section("CLAIM 4: how large are the planted faults relative to normal noise?")
    filled = df[df["fill_px"].notna()]

    def effect(label, fault, base):
        if len(fault) == 0 or len(base) < 2:
            print(f"{label}: not enough rows (fault {len(fault)}, base {len(base)})")
            return
        diff = fault["is_bps"].mean() - base["is_bps"].mean()
        print(f"{label}\n   fault: n={len(fault):>4}  mean IS {fault['is_bps'].mean():6.2f} bps"
              f"\n   base : n={len(base):>4}  mean IS {base['is_bps'].mean():6.2f} bps  (std {base['is_bps'].std():.2f})"
              f"\n   gap {diff:+.2f} bps = {diff / base['is_bps'].std():.1f} baseline standard deviations")

    tox_base = filled[(filled["strategy_id"] == TOXIC_STRATEGY) & ~((filled["date"] == TOXIC_DATE) & filled["symbol"].isin(TOXIC_SYMBOLS))]
    tox = filled[(filled["strategy_id"] == TOXIC_STRATEGY) & (filled["date"] == TOXIC_DATE) & filled["symbol"].isin(TOXIC_SYMBOLS)]
    effect("d_toxic: all fills on the toxic symbols that day", tox, tox_base)
    effect("d_toxic: only long-resting fills", tox[tox["resting_sec"] > TOXIC_RESTING_THRESHOLD_SEC], tox_base)

    corp = filled[(filled["strategy_id"] == CORP_STALE_STRATEGY) & (filled["date"] == CORP_STALE_DATE) & (filled["symbol"] == CORP_STALE_SYMBOL)]
    corp_base = filled[(filled["strategy_id"] == CORP_STALE_STRATEGY) & ~((filled["date"] == CORP_STALE_DATE) & (filled["symbol"] == CORP_STALE_SYMBOL))]
    effect("d_corp_stale: PERSISTENT on the ex-dividend day", corp, corp_base)

    mom = df[(df["strategy_id"] == THROTTLE_STRATEGY) & (df["date"] == THROTTLE_DATE)]
    window = mom[(mom["time"] >= THROTTLE_START_TIME) & (mom["time"] <= THROTTLE_END_TIME)]
    rest_of_day = mom.drop(window.index)
    other_days = df[(df["strategy_id"] == THROTTLE_STRATEGY) & (df["date"] != THROTTLE_DATE)]
    print("d_throttle: reject share  in window %.0f%% (n=%d) | rest of that day %.0f%% (n=%d) | other days %.1f%% (n=%d)" % (
        100 * (window["status"] == "REJECTED").mean() if len(window) else float("nan"), len(window),
        100 * (rest_of_day["status"] == "REJECTED").mean() if len(rest_of_day) else float("nan"), len(rest_of_day),
        100 * (other_days["status"] == "REJECTED").mean(), len(other_days)))

    section("HOW TO READ THIS")
    print("Claim 1 matters if 'fills that BREAK their limit' is well above 0%. Claim 2 matters if cancelled/partial counts are ~0.")
    print("Claim 4: gaps of many baseline standard deviations mean the fault is obvious once you look at the right tool.")


if __name__ == "__main__":
    main()