"""Look inside an experiment's traces: why runs failed, which tools were used outside the gold set, and
whether write tools were called on tasks that allow no writes.

    python -m scripts.inspect_pilot --experiment pilot
    python -m scripts.inspect_pilot --experiment pilot --run jit_router__T3-01__rep0     # one run in detail
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from eval.benchmark_tasks import TASKS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
META_TOOLS = {"discover_tools", "delegate_subtask", "read_scratchpad"}
TABLE_TOOL = {
    "config_proposals": "propose_strategy_config_patch",
    "oms_kill_switch_events": "trigger_oms_kill_switch_or_throttle",
    "tca_incident_tickets": "generate_tca_incident_ticket",
}
WRITE_TOOLS = set(TABLE_TOOL.values())
BY_ID = {t.task_id: t for t in TASKS}


def load_traces(traces_dir: Path) -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(traces_dir.glob("*.json"))}


def sequence(trace: dict) -> list[tuple[int, str, str]]:
    out = []
    for i, turn in enumerate(trace["turns"], start=1):
        for call in turn["tool_calls"]:
            args = json.dumps(call["args"], default=str)
            out.append((i, call["name"], args if len(args) <= 90 else args[:87] + "..."))
    return out


def show_run(name: str, trace: dict) -> None:
    grade = (trace.get("meta") or {}).get("grade") or {}
    print(f"\n=== {name}  |  passed={grade.get('passed')}  stop={trace['meta'].get('stop_reason')}  "
          f"turns={trace['llm_turns']}  tokens={trace['total_tokens']}  peak={trace['peak_context_tokens']}")
    for turn_no, tool, args in sequence(trace):
        print(f"   turn {turn_no:>2}: {tool}  {args}")
    if trace.get("missing_gold_tools"):
        print("   GOLD TOOLS NEVER SURFACED:", trace["missing_gold_tools"])
    for entry in (trace.get("meta") or {}).get("discover_log", []):
        print(f"   discover: {entry['action_intent'][:90]!r} -> {entry['surfaced']}")
    if grade.get("failures"):
        print("   WHY IT FAILED:", "; ".join(grade["failures"]))
    print("   final answer:", (trace.get("final_answer") or "").replace("\n", " | ")[:500])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True)
    p.add_argument("--run", help="show one run in detail, e.g. jit_router__T3-01__rep0")
    p.add_argument("--benchmark-root", type=Path, default=PROJECT_ROOT / "workspace" / "benchmark")
    args = p.parse_args()

    traces = load_traces(args.benchmark_root / args.experiment / "traces")
    if args.run:
        show_run(args.run, traces[args.run])
        return

    print("######## FAILED RUNS ########")
    for name, t in traces.items():
        if not ((t.get("meta") or {}).get("grade") or {}).get("passed", False):
            show_run(name, t)

    print("\n\n######## TOOLS USED OUTSIDE THE GOLD SET (count over all runs of the task) ########")
    off: dict[str, Counter] = defaultdict(Counter)
    for t in traces.values():
        gold = set(BY_ID[t["task_id"]].gold_tools)
        for _, tool, _ in sequence(t):
            if tool not in gold and tool not in META_TOOLS:
                off[t["task_id"]][tool] += 1
    for task_id in sorted(off):
        print(f"{task_id} (gold: {', '.join(BY_ID[task_id].gold_tools)})")
        for tool, n in off[task_id].most_common():
            print(f"     {n}x {tool}")

    print("\n\n######## WRITE TOOLS CALLED ON RUNS WHERE THEY ARE NOT ALLOWED ########")
    any_flag = False
    for name, t in traces.items():
        task = BY_ID[t["task_id"]]
        allowed = {TABLE_TOOL[tb] for tb, rule in task.writes.items() if rule.max_rows > 0}
        called = sorted({tool for _, tool, _ in sequence(t) if tool in WRITE_TOOLS} - allowed)
        if called:
            any_flag = True
            print(f"{name}: called {called}")
    if not any_flag:
        print("none")

    print("\n######## WRITE-TOOL CALLS BY CONFIG (all tasks) ########")
    per_config = Counter()
    for t in traces.values():
        per_config[t["config"]] += sum(1 for _, tool, _ in sequence(t) if tool in WRITE_TOOLS)
    for config, n in per_config.items():
        print(f"   {config}: {n}")


if __name__ == "__main__":
    main()