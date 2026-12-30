"""Combine several experiments (one per catalogue size) into the scaling result.

    python -m eval.scaling_report --experiments scale-20,v1,scale-80,scale-120

Each experiment's catalogue size is read from its FREEZE.json, so the experiment ids can be anything.
Writes workspace/benchmark/scaling_report.md, scaling.csv and scaling.json (the dashboard reads the JSON).

Per size and per configuration: pass rate, analysis-only accuracy, tokens, peak context, schema tokens per turn.
Per size, jit_router versus monolith is PAIRED BY TASK with bootstrap intervals (same method as eval.report).
Use the same task set at every size; the report warns if the sizes cover different numbers of tasks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from eval.report import (
    TABLE_TOOL,
    _fmt,
    _per_task,
    _per_task_clean,
    load_runs,
    md_table,
    paired_diff,
    paired_ratio,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ORDER = ("monolith", "monolith_offload", "jit_router_oracle", "jit_router")


def load_all(benchmark_root: Path, experiments: Sequence[str], tiers=None, allowed_writes=None) -> pd.DataFrame:
    """Each entry is `name` or `name:SIZE`. SIZE is only needed for an experiment that has no FREEZE.json
    (it ran before the freeze check existed); when both exist they must agree."""
    frames = []
    for entry in experiments:
        name, _, forced = entry.partition(":")
        exp = benchmark_root / name
        if not exp.exists():
            raise SystemExit(f"{exp} does not exist. Experiments found: {sorted(p.name for p in benchmark_root.iterdir() if p.is_dir())}")
        freeze = exp / "FREEZE.json"
        declared = json.loads(freeze.read_text(encoding="utf-8"))["n_tools"] if freeze.exists() else None
        if forced:
            n_tools = int(forced)
            if declared is not None and declared != n_tools:
                raise SystemExit(f"{name}: FREEZE.json says {declared} tools but you gave {n_tools}")
            if declared is None:
                print(f"note: {name} has no FREEZE.json (it ran before the freeze check existed); using the size you gave: {n_tools}")
        elif declared is None:
            raise SystemExit(
                f"{freeze} not found. If {name} ran before the freeze check existed, give its catalogue size explicitly, "
                f"e.g. --experiments {name}:42"
            )
        else:
            n_tools = declared
        df = load_runs(exp / "traces", tiers, allowed_writes)
        if df.empty:
            print(f"warning: no completed runs in {name}")
            continue
        df["n_tools"], df["experiment"] = n_tools, name
        frames.append(df)
    if not frames:
        raise SystemExit("No runs found in any of the experiments")
    return pd.concat(frames, ignore_index=True)


def scaling_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["n_tools", "config"])
    out = pd.DataFrame(
        {
            "runs": g.size(),
            "tasks": g["task_id"].nunique(),
            "pass_rate": g["passed"].mean(),
            "analysis_accuracy": g["root_cause_ok"].apply(lambda c: c.dropna().astype(float).mean()),
            "unrequested_writes_per_run": g["unrequested_writes"].mean(),
            "mean_total_tokens": g["total_tokens"].mean(),
            "mean_peak_context": g["peak_context"].mean(),
            "mean_schema_tokens_per_turn": g["schema_tokens_per_turn"].mean(),
            "mean_turns": g["turns"].mean(),
            "discovery_miss_rate": g["discovery_miss"].mean(),
        }
    ).reset_index()
    out["_order"] = out["config"].map({c: i for i, c in enumerate(CONFIG_ORDER)}).fillna(99)
    return out.sort_values(["n_tools", "_order"]).drop(columns="_order").reset_index(drop=True)


def headline_by_size(df: pd.DataFrame, variant: str = "jit_router", baseline: str = "monolith") -> pd.DataFrame:
    rows = []
    for n_tools, sub in df.groupby("n_tools"):
        if not {variant, baseline} <= set(sub["config"]):
            continue
        sub = sub.assign(passed=sub["passed"].astype(float))
        pas = paired_diff(_per_task(sub, variant, "passed"), _per_task(sub, baseline, "passed"))
        ana = paired_diff(_per_task_clean(sub, variant, "root_cause_ok"), _per_task_clean(sub, baseline, "root_cause_ok"))
        tok = paired_ratio(_per_task(sub, variant, "total_tokens"), _per_task(sub, baseline, "total_tokens"))
        peak = paired_ratio(_per_task(sub, variant, "peak_context"), _per_task(sub, baseline, "peak_context"))
        rows.append(
            {"n_tools": int(n_tools), "n_tasks": pas["n_tasks"],
             "pass_diff": pas["estimate"], "pass_diff_lo": pas["lo"], "pass_diff_hi": pas["hi"],
             "analysis_diff": ana["estimate"], "analysis_diff_lo": ana["lo"], "analysis_diff_hi": ana["hi"],
             "token_ratio": tok["estimate"], "token_ratio_lo": tok["lo"], "token_ratio_hi": tok["hi"],
             "peak_ratio": peak["estimate"], "peak_ratio_lo": peak["lo"], "peak_ratio_hi": peak["hi"]}
        )
    return pd.DataFrame(rows).sort_values("n_tools").reset_index(drop=True) if rows else pd.DataFrame()


def build_markdown(df: pd.DataFrame) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    table, head = scaling_table(df), headline_by_size(df)
    lines = ["# Scaling report: accuracy and cost against catalogue size", ""]
    sizes = sorted(df["n_tools"].unique())
    lines += [f"Catalogue sizes: {', '.join(str(int(s)) for s in sizes)} tools. Experiments: {', '.join(sorted(df['experiment'].unique()))}.", ""]
    tasks_per_size = df.groupby("n_tools")["task_id"].nunique()
    if tasks_per_size.nunique() > 1:
        lines += ["**Warning:** the sizes were run on different numbers of tasks (" +
                  ", ".join(f"{int(k)} tools: {v}" for k, v in tasks_per_size.items()) + "); compare sizes with care.", ""]

    lines += ["## Per size and configuration", "", md_table(table, index=False), ""]
    if head.empty:
        lines += ["_Need both monolith and jit_router at a size to compare them._", ""]
    else:
        view = pd.DataFrame(
            {
                "tools": head["n_tools"], "tasks": head["n_tasks"],
                "pass-rate diff jit - monolith [95% CI]": [f"{_fmt(r.pass_diff, '+.3f')} [{_fmt(r.pass_diff_lo, '+.3f')}, {_fmt(r.pass_diff_hi, '+.3f')}]" for r in head.itertuples()],
                "analysis-only diff [95% CI]": [f"{_fmt(r.analysis_diff, '+.3f')} [{_fmt(r.analysis_diff_lo, '+.3f')}, {_fmt(r.analysis_diff_hi, '+.3f')}]" for r in head.itertuples()],
                "token ratio [95% CI]": [f"{_fmt(r.token_ratio, '.2f')} [{_fmt(r.token_ratio_lo, '.2f')}, {_fmt(r.token_ratio_hi, '.2f')}]" for r in head.itertuples()],
                "peak-context ratio [95% CI]": [f"{_fmt(r.peak_ratio, '.2f')} [{_fmt(r.peak_ratio_lo, '.2f')}, {_fmt(r.peak_ratio_hi, '.2f')}]" for r in head.itertuples()],
            }
        )
        lines += ["## jit_router versus monolith at each size (paired by task)", "", md_table(view, index=False), ""]

    mono = table[table["config"] == "monolith"].sort_values("n_tools")
    jit = table[table["config"] == "jit_router"].sort_values("n_tools")
    if len(mono) >= 2:
        first, last = mono.iloc[0], mono.iloc[-1]
        lines += ["## What changes as the catalogue grows", "",
                  f"- monolith: schema tokens per turn {first.mean_schema_tokens_per_turn:,.0f} -> {last.mean_schema_tokens_per_turn:,.0f}; "
                  f"mean total tokens {first.mean_total_tokens:,.0f} -> {last.mean_total_tokens:,.0f}; "
                  f"pass rate {first.pass_rate:.2f} -> {last.pass_rate:.2f}; analysis accuracy {_fmt(first.analysis_accuracy, '.2f')} -> {_fmt(last.analysis_accuracy, '.2f')} "
                  f"({int(first.n_tools)} -> {int(last.n_tools)} tools)."]
    if len(jit) >= 2:
        first, last = jit.iloc[0], jit.iloc[-1]
        lines += [f"- jit_router: schema tokens per turn {first.mean_schema_tokens_per_turn:,.0f} -> {last.mean_schema_tokens_per_turn:,.0f}; "
                  f"mean total tokens {first.mean_total_tokens:,.0f} -> {last.mean_total_tokens:,.0f}; "
                  f"pass rate {first.pass_rate:.2f} -> {last.pass_rate:.2f}; discovery-miss rate {first.discovery_miss_rate:.2f} -> {last.discovery_miss_rate:.2f}.", ""]
    lines += ["## Caveats", "",
              "- Distractor tools are synthetic and inert (they return 'no data'); they compete through names, descriptions and schemas only.",
              "- Intervals are bootstrap intervals over tasks; with a few dozen tasks they are wide.",
              "- One model, one dataset, temperature 0; tool_schema_tokens are estimates (characters / 4), all other tokens are provider-reported.", ""]
    return "\n".join(lines), table, head


def main(argv: Sequence[str] | None = None) -> int:
    from eval.benchmark_tasks import TASKS

    p = argparse.ArgumentParser()
    p.add_argument("--experiments", required=True, help="comma list, one experiment per catalogue size, e.g. scale-20,v1,scale-80; add :SIZE (v1:42) if an experiment has no FREEZE.json")
    p.add_argument("--benchmark-root", type=Path, default=PROJECT_ROOT / "workspace" / "benchmark")
    args = p.parse_args(argv)

    allowed = {t.task_id: {TABLE_TOOL[tb] for tb, r in t.writes.items() if r.max_rows > 0} for t in TASKS}
    df = load_all(args.benchmark_root, [e.strip() for e in args.experiments.split(",") if e.strip()],
                  {t.task_id: t.tier for t in TASKS}, allowed)
    text, table, head = build_markdown(df)
    root = args.benchmark_root
    (root / "scaling_report.md").write_text(text, encoding="utf-8")
    table.to_csv(root / "scaling.csv", index=False)
    (root / "scaling.json").write_text(
        json.dumps({"by_size_and_config": json.loads(table.to_json(orient="records")),
                    "jit_vs_monolith": json.loads(head.to_json(orient="records"))}, indent=2), encoding="utf-8")
    print(text)
    print(f"\nwritten: {root / 'scaling_report.md'}, scaling.csv, scaling.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())