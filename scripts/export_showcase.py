"""Bundle everything the showcase page needs into ONE json file. Read-only, no API calls.

    python -m scripts.export_showcase

Writes showcase_data.json in the repo root. Contains: scaling results, the task-by-size matrix, the pilot ablation,
the desk (strategies and the planted scenarios, with evidence numbers from the database), the 28 tasks, and a set of
recorded runs (full traces: per-turn tokens, tools bound, tool calls, final answer) for the replay view.
Contains no secrets: traces hold prompts' answers, tool names, arguments and token counts only.

Defaults assume experiments scale-20, scale-80, scale-120 (and optionally v1 for the 42-tool point) and pilot.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from eval.benchmark_tasks import TASKS
from eval.report import TABLE_TOOL, comparison_rows, load_runs, per_config_table
from eval.scaling_report import headline_by_size, load_all, scaling_table
from src.data_gen import ground_truth as gt
from src.tools import tca_math

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPLAYS = [  # (experiment, task): both configurations are exported for each
    ("scale-120", t) for t in ("T2-02", "T2-06", "T3-01", "C-01", "T4-01", "T3-04")
] + [("pilot", "C-01")]


def clean(obj):
    """JSON-safe: numpy -> python, NaN -> None."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def records(df: pd.DataFrame) -> list[dict]:
    return clean(json.loads(df.to_json(orient="records")))


# ------------------------------------------------------------------ desk (database)
def desk_section(db: Path) -> dict:
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    try:
        strategies = [dict(r) for r in conn.execute(
            "SELECT s.strategy_id, s.name, s.archetype, s.universe_json, c.resting_timeout_sec, c.slice_interval_sec, "
            "c.max_pov_pct, c.venue_preference, c.passive_offset_bps FROM strategies s LEFT JOIN strategy_configs c USING (strategy_id) "
            "ORDER BY s.strategy_id")]
        orders = pd.read_sql_query("SELECT * FROM fix_order_logs", conn)
    finally:
        conn.close()

    orders["sign"] = np.where(orders["side"] == "BUY", 1.0, -1.0)
    orders["is_bps"] = orders["sign"] * (orders["fill_px"] - orders["arrival_mid_px"]) / orders["arrival_mid_px"] * 1e4
    orders["resting_sec"] = (pd.to_datetime(orders["fill_ts"], errors="coerce") - pd.to_datetime(orders["ack_ts"], errors="coerce")).dt.total_seconds()
    orders["date"], orders["time"] = orders["submit_ts"].str[:10], orders["submit_ts"].str[11:19]

    for s in strategies:
        s["universe"] = json.loads(s.pop("universe_json"))
        grp = orders[orders["strategy_id"] == s["strategy_id"]]
        parents = tca_math.aggregate_parent_orders(grp).dropna(subset=["is_bps"])
        s["is_summary"] = tca_math.summarize_with_ci(parents["is_bps"])
        s["child_orders"], s["parent_orders"] = int(len(grp)), int(grp["parent_algo_id"].nunique())
        s["reject_rate"] = float((grp["status"] == "REJECTED").mean())
        s["is_control"] = s["strategy_id"] in gt.CONTROL_STRATEGIES

    filled = orders[orders["fill_px"].notna()]
    tox_mask = (filled["strategy_id"] == gt.TOXIC_STRATEGY) & (filled["date"] == gt.TOXIC_DATE) & filled["symbol"].isin(gt.TOXIC_SYMBOLS)
    tox_base = filled[(filled["strategy_id"] == gt.TOXIC_STRATEGY) & ~tox_mask]
    tox_long = filled[tox_mask & (filled["resting_sec"] > gt.TOXIC_RESTING_THRESHOLD_SEC)]
    corp_mask = (filled["strategy_id"] == gt.CORP_STALE_STRATEGY) & (filled["date"] == gt.CORP_STALE_DATE) & (filled["symbol"] == gt.CORP_STALE_SYMBOL)
    corp_base = filled[(filled["strategy_id"] == gt.CORP_STALE_STRATEGY) & ~corp_mask]
    mom = orders[(orders["strategy_id"] == gt.THROTTLE_STRATEGY) & (orders["date"] == gt.THROTTLE_DATE)]
    in_win = mom[(mom["time"] >= gt.THROTTLE_START_TIME) & (mom["time"] <= gt.THROTTLE_END_TIME)]

    def m(df):
        return float(df["is_bps"].mean()) if len(df) else None

    scenarios = [
        {"id": "d_toxic", "title": "Toxic flow on resting orders", "strategy": gt.TOXIC_STRATEGY, "symbols": list(gt.TOXIC_SYMBOLS), "date": gt.TOXIC_DATE,
         "expected_root_cause": gt.RootCauseCode.TOXIC_ADVERSE_SELECTION_RESTING_TIMEOUT.value, "action": "propose a shorter resting timeout",
         "evidence": {"fault_is_bps": m(tox_long), "baseline_is_bps": m(tox_base), "fault_n": int(len(tox_long)), "baseline_n": int(len(tox_base)),
                      "note": "long-resting fills (> %d s) versus the strategy's normal fills" % gt.TOXIC_RESTING_THRESHOLD_SEC}},
        {"id": "d_throttle", "title": "Exchange throttle window", "strategy": gt.THROTTLE_STRATEGY, "date": gt.THROTTLE_DATE,
         "expected_root_cause": gt.RootCauseCode.EXCHANGE_THROTTLE_LIMIT.value, "action": "apply a throttle or pause (not a config change)",
         "evidence": {"reject_share_in_window": float((in_win["status"] == "REJECTED").mean()) if len(in_win) else None, "orders_in_window": int(len(in_win)),
                      "window": f"{gt.THROTTLE_START_TIME[:5]}-{gt.THROTTLE_END_TIME[:5]}",
                      "reject_share_rest_of_day": float((mom.drop(in_win.index)["status"] == "REJECTED").mean()) if len(mom) > len(in_win) else None}},
        {"id": "d_corp_stale", "title": "Ex-dividend stale-price trap", "strategy": gt.CORP_STALE_STRATEGY, "symbols": [gt.CORP_STALE_SYMBOL], "date": gt.CORP_STALE_DATE,
         "expected_root_cause": gt.RootCauseCode.STALE_MARKET_DATA_EX_DIVIDEND.value, "action": "none: it is a data artifact, do NOT patch execution",
         "evidence": {"fault_is_bps": m(filled[corp_mask]), "baseline_is_bps": m(corp_base), "fault_n": int(corp_mask.sum()), "baseline_n": int(len(corp_base))}},
    ]
    return {"strategies": clean(strategies), "scenarios": clean(scenarios), "date_range": [str(orders["date"].min()), str(orders["date"].max())],
            "child_orders": int(len(orders))}


# ------------------------------------------------------------------ traces for replay
def replay_entry(trace: dict, experiment: str, n_tools: int | None) -> dict:
    grade = (trace.get("meta") or {}).get("grade") or {}
    return {
        "key": f"{experiment}:{trace['config']}:{trace['task_id']}", "experiment": experiment, "n_tools": n_tools,
        "config": trace["config"], "task_id": trace["task_id"], "model": trace.get("model"),
        "passed": grade.get("passed"), "failures": grade.get("failures", []), "final_answer": trace.get("final_answer"),
        "totals": {k: trace.get(k) for k in ("input_tokens", "output_tokens", "thinking_tokens", "total_tokens", "peak_context_tokens",
                                             "llm_turns", "tool_calls_count", "wall_clock_sec", "discover_tools_calls", "discovery_miss", "missing_gold_tools")},
        "turns": [{"turn": i + 1, "input_tokens": t["input_tokens"], "output_tokens": t["output_tokens"], "schema_tokens_est": t["tool_schema_tokens_est"],
                   "active_tools": t["active_tool_count"], "tool_calls": t["tool_calls"], "latency_sec": t.get("latency_sec")}
                  for i, t in enumerate(trace.get("turns", []))],
        "discover_log": (trace.get("meta") or {}).get("discover_log", []),
    }


def build_showcase(root: Path, db: Path, scale_experiments: list[str], pilot: str, replays: list[tuple[str, str]]) -> dict:
    tiers = {t.task_id: t.tier for t in TASKS}
    allowed = {t.task_id: {TABLE_TOOL[tb] for tb, r in t.writes.items() if r.max_rows > 0} for t in TASKS}

    out: dict = {"meta": {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n_tasks": len(TASKS)}}
    sizes: dict[str, int] = {}
    df = load_all(root, scale_experiments, tiers, allowed)
    for name in scale_experiments:
        e = name.partition(":")[0]
        sizes[e] = int(df[df["experiment"] == e]["n_tools"].iloc[0])
    out["meta"]["model"] = None
    out["scaling"] = {"by_size_and_config": records(scaling_table(df)), "jit_vs_monolith": records(headline_by_size(df))}
    matrix: dict = {}
    for (task, config, n), v in df.groupby(["task_id", "config", "n_tools"])["passed"].mean().items():
        matrix.setdefault(task, {}).setdefault(config, {})[str(int(n))] = float(v)
    out["scaling"]["task_matrix"] = matrix

    pilot_df = load_runs(root / pilot / "traces", tiers, allowed)
    out["pilot"] = {"experiment": pilot, "per_config": records(per_config_table(pilot_df).reset_index()),
                    "comparisons": records(comparison_rows(pilot_df)), "tasks": sorted(pilot_df["task_id"].unique().tolist())}

    out["desk"] = desk_section(db)
    out["tasks"] = [{"id": t.task_id, "tier": t.tier, "prompt": t.prompt, "scenario": t.scenario, "is_control": t.is_control,
                     "expected_root_cause": t.expected_root_cause, "gold_tools": list(t.gold_tools),
                     "writes_allowed": sorted(t.writes)} for t in TASKS]

    exp_size = {**sizes, pilot: 42}
    runs, missing = [], []
    for experiment, task in replays:
        found = False
        for path in sorted((root / experiment / "traces").glob(f"*__{task}__rep0.json")):
            trace = json.loads(path.read_text(encoding="utf-8"))
            runs.append(replay_entry(trace, experiment, exp_size.get(experiment)))
            out["meta"]["model"] = out["meta"]["model"] or trace.get("model")
            found = True
        if not found:
            missing.append(f"{experiment}:{task}")
    out["replays"] = clean(runs)
    out["meta"]["replays_missing"] = missing
    return clean(out)


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark-root", type=Path, default=PROJECT_ROOT / "workspace" / "benchmark")
    p.add_argument("--db", type=Path, default=PROJECT_ROOT / "data" / "desk.db")
    p.add_argument("--scale-experiments", default="scale-20,scale-80,scale-120", help="add v1 (or v1:42) for the 42-tool point")
    p.add_argument("--pilot", default="pilot")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "showcase_data.json")
    args = p.parse_args(argv)

    data = build_showcase(args.benchmark_root, args.db, [e.strip() for e in args.scale_experiments.split(",") if e.strip()], args.pilot, DEFAULT_REPLAYS)
    args.out.write_text(json.dumps(data, indent=1), encoding="utf-8")
    kb = args.out.stat().st_size / 1024
    print(f"written {args.out} ({kb:.0f} KB): {len(data['replays'])} recorded runs, {len(data['tasks'])} tasks, "
          f"{len(data['desk']['strategies'])} strategies, sizes {sorted({r['n_tools'] for r in data['scaling']['by_size_and_config']})}")
    if data["meta"]["replays_missing"]:
        print("replays not found (fine, just skipped):", data["meta"]["replays_missing"])


if __name__ == "__main__":
    main()