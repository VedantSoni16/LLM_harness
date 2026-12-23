"""Turn the traces of one experiment into the tables and verdicts PROTOCOL.md promises.

    python -m eval.report --experiment v1

Writes workspace/benchmark/<experiment>/report.md, summary.csv (one row per run) and comparisons.csv.

Comparisons are PAIRED BY TASK: for each task, average the repetitions of each configuration, take the
difference between the two configurations, then bootstrap over tasks (10,000 resamples, fixed seed) for a
95% interval. Claim A (accuracy): jit_router - monolith pass rate has a lower bound above -MARGIN.
Claim B (cost): ratio of total tokens and of peak context (jit_router / monolith) with a bootstrap interval.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MARGIN = 0.10  # Claim A: "within 10 percentage points" (PROTOCOL.md)
N_BOOT = 10_000
SEED = 0

TABLE_TOOL = {
    "config_proposals": "propose_strategy_config_patch",
    "oms_kill_switch_events": "trigger_oms_kill_switch_or_throttle",
    "tca_incident_tickets": "generate_tca_incident_ticket",
}
WRITE_TOOLS = set(TABLE_TOOL.values())

# (variant, baseline): each pair changes ONE thing, so a difference can be attributed.
COMPARISONS = (
    ("monolith_offload", "monolith", "adds offloading"),
    ("jit_router_oracle", "monolith_offload", "adds a small correct toolset (no retrieval needed)"),
    ("jit_router", "jit_router_oracle", "adds finding tools through retrieval"),
    ("jit_router", "monolith", "CLAIM A / CLAIM B: the headline comparison"),
    ("jit_router", "monolith_offload", "retrieval versus monolith with the same offloading"),
)


# ----------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------
def load_runs(
    traces_dir: Path | str,
    tiers: dict[str, int] | None = None,
    allowed_writes: dict[str, set[str]] | None = None,
) -> pd.DataFrame:
    """allowed_writes: task_id -> set of write-tool names the task permits (default: none)."""
    rows = []
    for path in sorted(Path(traces_dir).glob("*.json")):
        t = json.loads(path.read_text(encoding="utf-8"))
        grade = (t.get("meta") or {}).get("grade") or {}
        schema = [x["tool_schema_tokens_est"] for x in t.get("turns", [])]
        called_writes = [c["name"] for x in t.get("turns", []) for c in x.get("tool_calls", []) if c["name"] in WRITE_TOOLS]
        permitted = (allowed_writes or {}).get(t["task_id"], set())
        rows.append(
            {
                "config": t["config"],
                "task_id": t["task_id"],
                "rep": t["repetition"],
                "tier": (tiers or {}).get(t["task_id"]),
                "passed": bool(grade.get("passed", False)),
                "db_ok": grade.get("db_assertion_passed"),
                "root_cause_ok": grade.get("root_cause_match"),
                "stop_reason": (t.get("meta") or {}).get("stop_reason"),
                "total_tokens": t["total_tokens"],
                "input_tokens": t["input_tokens"],
                "peak_context": t["peak_context_tokens"],
                "turns": t["llm_turns"],
                "tool_calls": t["tool_calls_count"],
                "discover_calls": t["discover_tools_calls"],
                "discovery_miss": bool(t["discovery_miss"]),
                "wrong_tool_calls": t["wrong_tool_calls"],
                "arg_errors": t["tool_arg_errors"],
                "first_try": t["first_try_tool_selection_accuracy"],
                "schema_tokens_per_turn": float(np.mean(schema)) if schema else 0.0,
                "wall_clock_sec": t["wall_clock_sec"],
                "unrequested_writes": sum(1 for name in called_writes if name not in permitted),
                "failures": "; ".join(grade.get("failures", [])),
            }
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------
# Paired bootstrap
# ----------------------------------------------------------------------------------------
def _per_task(df: pd.DataFrame, config: str, column: str) -> dict[str, float]:
    sub = df[df["config"] == config]
    return sub.groupby("task_id")[column].mean().to_dict()


def paired_diff(a: dict[str, float], b: dict[str, float]) -> dict:
    """mean(a - b) over shared tasks, with a bootstrap 95% interval over tasks."""
    tasks = sorted(set(a) & set(b))
    d = np.array([a[t] - b[t] for t in tasks], dtype=float)
    return _bootstrap(d, lambda x: x.mean(axis=1), len(tasks), d.mean() if len(d) else None)


def paired_ratio(a: dict[str, float], b: dict[str, float]) -> dict:
    """sum(a) / sum(b) over shared tasks, with a bootstrap 95% interval over tasks."""
    tasks = sorted(set(a) & set(b))
    av = np.array([a[t] for t in tasks], dtype=float)
    bv = np.array([b[t] for t in tasks], dtype=float)
    if len(tasks) == 0 or bv.sum() == 0:
        return {"n_tasks": len(tasks), "estimate": None, "lo": None, "hi": None}
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(tasks), size=(N_BOOT, len(tasks)))
    ratios = av[idx].sum(axis=1) / np.where(bv[idx].sum(axis=1) == 0, np.nan, bv[idx].sum(axis=1))
    lo, hi = np.nanpercentile(ratios, [2.5, 97.5]) if len(tasks) > 1 else (None, None)
    return {"n_tasks": len(tasks), "estimate": float(av.sum() / bv.sum()), "lo": lo, "hi": hi}


def _bootstrap(values: np.ndarray, stat, n_tasks: int, estimate) -> dict:
    if n_tasks == 0:
        return {"n_tasks": 0, "estimate": None, "lo": None, "hi": None}
    if n_tasks == 1:
        return {"n_tasks": 1, "estimate": float(estimate), "lo": None, "hi": None}
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n_tasks, size=(N_BOOT, n_tasks))
    lo, hi = np.percentile(stat(values[idx]), [2.5, 97.5])
    return {"n_tasks": n_tasks, "estimate": float(estimate), "lo": float(lo), "hi": float(hi)}


def claim_a_verdict(diff: dict, margin: float = MARGIN) -> str:
    if diff["lo"] is None:
        return "NOT ENOUGH TASKS to judge"
    if diff["lo"] > -margin:
        return f"SUPPORTED: the interval's lower bound ({diff['lo']:+.3f}) is above -{margin:.2f}"
    if diff["hi"] < -margin:
        return f"REFUTED: even the upper bound ({diff['hi']:+.3f}) is below -{margin:.2f}"
    return f"INCONCLUSIVE: the interval [{diff['lo']:+.3f}, {diff['hi']:+.3f}] straddles -{margin:.2f}; more tasks or repetitions needed"


# ----------------------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------------------
def per_config_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("config")
    out = pd.DataFrame(
        {
            "runs": g.size(),
            "pass_rate": g["passed"].mean(),
            "root_cause_accuracy": g["root_cause_ok"].apply(lambda col: col.dropna().astype(float).mean()),
            "unrequested_writes_per_run": g["unrequested_writes"].mean(),
            "mean_total_tokens": g["total_tokens"].mean(),
            "mean_input_tokens": g["input_tokens"].mean(),
            "mean_peak_context": g["peak_context"].mean(),
            "mean_schema_tokens_per_turn": g["schema_tokens_per_turn"].mean(),
            "mean_turns": g["turns"].mean(),
            "discovery_miss_rate": g["discovery_miss"].mean(),
            "mean_wrong_tool_calls": g["wrong_tool_calls"].mean(),
            "mean_arg_errors": g["arg_errors"].mean(),
        }
    )
    order = [c for c in ("monolith", "monolith_offload", "jit_router_oracle", "jit_router") if c in out.index]
    return out.loc[order + [c for c in out.index if c not in order]]


def tier_table(df: pd.DataFrame) -> pd.DataFrame:
    if df["tier"].isna().all():
        return pd.DataFrame()
    return df.pivot_table(index="tier", columns="config", values="passed", aggfunc="mean")


def _per_task_clean(df: pd.DataFrame, config: str, column: str) -> dict[str, float]:
    """Per-task mean, dropping tasks where the column is not graded (None/NaN)."""
    sub = df[df["config"] == config].copy()
    sub[column] = pd.to_numeric(sub[column].map(lambda v: np.nan if v is None else float(v)), errors="coerce")
    return {k: v for k, v in sub.groupby("task_id")[column].mean().to_dict().items() if not np.isnan(v)}


def comparison_rows(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    present = set(df["config"])
    for variant, baseline, meaning in COMPARISONS:
        if variant not in present or baseline not in present:
            continue
        passed = paired_diff(_per_task(df.assign(passed=df["passed"].astype(float)), variant, "passed"),
                             _per_task(df.assign(passed=df["passed"].astype(float)), baseline, "passed"))
        tokens = paired_ratio(_per_task(df, variant, "total_tokens"), _per_task(df, baseline, "total_tokens"))
        peak = paired_ratio(_per_task(df, variant, "peak_context"), _per_task(df, baseline, "peak_context"))
        turns = paired_diff(_per_task(df, variant, "turns"), _per_task(df, baseline, "turns"))
        analysis = paired_diff(_per_task_clean(df, variant, "root_cause_ok"), _per_task_clean(df, baseline, "root_cause_ok"))
        writes = paired_diff(_per_task(df, variant, "unrequested_writes"), _per_task(df, baseline, "unrequested_writes"))
        rows.append(
            {
                "variant": variant, "baseline": baseline, "meaning": meaning, "n_tasks": passed["n_tasks"],
                "pass_diff": passed["estimate"], "pass_diff_lo": passed["lo"], "pass_diff_hi": passed["hi"],
                "token_ratio": tokens["estimate"], "token_ratio_lo": tokens["lo"], "token_ratio_hi": tokens["hi"],
                "peak_ratio": peak["estimate"], "peak_ratio_lo": peak["lo"], "peak_ratio_hi": peak["hi"],
                "turns_diff": turns["estimate"],
                "analysis_diff": analysis["estimate"], "analysis_diff_lo": analysis["lo"], "analysis_diff_hi": analysis["hi"],
                "unrequested_writes_diff": writes["estimate"],
            }
        )
    return pd.DataFrame(rows)


def _fmt(value, spec: str = ".3f") -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "-"
    return format(value, spec)


def md_table(df: pd.DataFrame, index: bool = True, floats: str = ".3f") -> str:
    if df.empty:
        return "_(no data)_"
    frame = df.reset_index() if index else df
    head = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    sep = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(_fmt(v, floats) if isinstance(v, (float, np.floating)) else str(v) for v in row) + " |"
            for row in frame.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def build_report(df: pd.DataFrame, experiment: str) -> tuple[str, pd.DataFrame]:
    comps = comparison_rows(df)
    lines = [f"# Benchmark report: {experiment}", ""]
    n_tasks = df["task_id"].nunique()
    n_reps = df["rep"].nunique()
    lines += [f"{len(df)} completed runs: {n_tasks} tasks, {n_reps} repetition(s), configs: {', '.join(sorted(df['config'].unique()))}.", ""]

    counts = df.groupby("config")["task_id"].nunique()
    if counts.nunique() > 1:
        lines += ["**Incomplete grid:** tasks completed per config differ (" +
                  ", ".join(f"{c}: {n}" for c, n in counts.items()) +
                  "). Paired comparisons use only tasks both configs finished.", ""]

    lines += ["## Per configuration", "", md_table(per_config_table(df)), ""]
    tiers = tier_table(df)
    if not tiers.empty:
        lines += ["## Pass rate by tier", "", md_table(tiers), ""]

    lines += ["## Paired comparisons (each row changes one thing)", ""]
    if comps.empty:
        lines += ["_Need at least two configurations with shared tasks._", ""]
    else:
        view = pd.DataFrame(
            {
                "variant vs baseline": comps["variant"] + " vs " + comps["baseline"],
                "n tasks": comps["n_tasks"],
                "pass-rate diff [95% CI]": [f"{_fmt(r.pass_diff, '+.3f')} [{_fmt(r.pass_diff_lo, '+.3f')}, {_fmt(r.pass_diff_hi, '+.3f')}]" for r in comps.itertuples()],
                "analysis-only diff (root cause) [95% CI]": [f"{_fmt(r.analysis_diff, '+.3f')} [{_fmt(r.analysis_diff_lo, '+.3f')}, {_fmt(r.analysis_diff_hi, '+.3f')}]" for r in comps.itertuples()],
                "unrequested writes per run (diff)": [_fmt(v, "+.2f") for v in comps["unrequested_writes_diff"]],
                "token ratio [95% CI]": [f"{_fmt(r.token_ratio, '.2f')} [{_fmt(r.token_ratio_lo, '.2f')}, {_fmt(r.token_ratio_hi, '.2f')}]" for r in comps.itertuples()],
                "peak-context ratio [95% CI]": [f"{_fmt(r.peak_ratio, '.2f')} [{_fmt(r.peak_ratio_lo, '.2f')}, {_fmt(r.peak_ratio_hi, '.2f')}]" for r in comps.itertuples()],
                "turns diff": [_fmt(v, "+.2f") for v in comps["turns_diff"]],
                "what changes": comps["meaning"],
            }
        )
        lines += [md_table(view, index=False), ""]

        head = comps[(comps["variant"] == "jit_router") & (comps["baseline"] == "monolith")]
        if not head.empty:
            r = head.iloc[0]
            diff = {"lo": r.pass_diff_lo if pd.notna(r.pass_diff_lo) else None, "hi": r.pass_diff_hi if pd.notna(r.pass_diff_hi) else None}
            lines += ["## Claims", "",
                      f"**Claim A (accuracy within {MARGIN * 100:.0f} percentage points):** {claim_a_verdict(diff)}.", "",
                      "A pass requires BOTH a correct analysis and a clean database. The 'analysis-only' column grades the root cause "
                      "alone, and 'unrequested writes' counts write-tool calls the task did not permit. Read all three together: "
                      "a configuration can lose on analysis yet win on pass rate because it never sees the tool that causes the unwanted write.", "",
                      f"**Claim B (cost):** jit_router used {_fmt(r.token_ratio, '.2f')}x the total tokens and {_fmt(r.peak_ratio, '.2f')}x the peak context "
                      f"of monolith (ratios below 1 mean JIT is cheaper), with {int(r.turns_diff * 100) / 100:+.2f} turns per task on average.", ""]

    failing = df[~df["passed"]][["config", "task_id", "rep", "stop_reason", "failures"]]
    lines += ["## Failed runs", "", md_table(failing.sort_values(["task_id", "config"]), index=False) if not failing.empty else "_none_", ""]
    lines += ["## Caveats", "",
              "- Synthetic data, one model (free-tier), a small task set: intervals are wide; absence of a detected loss is not proof of equality.",
              "- Prompt caching is not modelled: a static 42-tool schema may be cheaper in practice than raw token counts suggest.",
              "- Simulator outputs are historical replays; JIT costs one or more extra requests per run (see turns diff).",
              "- tool_schema_tokens are estimates (characters / 4); all other token counts are provider-reported.", ""]
    return "\n".join(lines), comps


def main(argv: Sequence[str] | None = None) -> int:
    from eval.benchmark_tasks import TASKS

    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True)
    p.add_argument("--benchmark-root", type=Path, default=PROJECT_ROOT / "workspace" / "benchmark")
    args = p.parse_args(argv)

    exp = args.benchmark_root / args.experiment
    allowed = {t.task_id: {TABLE_TOOL[tb] for tb, rule in t.writes.items() if rule.max_rows > 0} for t in TASKS}
    df = load_runs(exp / "traces", {t.task_id: t.tier for t in TASKS}, allowed)
    if df.empty:
        print(f"No completed runs under {exp / 'traces'}")
        return 1
    report, comps = build_report(df, args.experiment)
    (exp / "report.md").write_text(report, encoding="utf-8")
    df.to_csv(exp / "summary.csv", index=False)
    comps.to_csv(exp / "comparisons.csv", index=False)
    print(report)
    print(f"\nwritten: {exp / 'report.md'}, summary.csv, comparisons.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())