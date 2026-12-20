"""Live smoke test: ONE small task through the monolith harness with the real model and real tools.

Run from the repo root (venv active):
    python -m scripts.smoke_monolith                       # easy task, monolith
    python -m scripts.smoke_monolith --task throttle       # a real investigation (more calls)
    python -m scripts.smoke_monolith --offload             # monolith_offload (adds read_scratchpad)

Uses about 2-8 API requests. Writes the trace to workspace/smoke_traces/. Never prints the API key.
Only read-only analysis tools are expected to be used; the prompts forbid write actions, but if a write
tool were called it would modify data/desk.db, which is why you should check the printed tool list.
"""

import argparse
from dataclasses import dataclass, field

from src.harness.llm import make_gemini_client
from src.harness.monolith import run_monolith
from src.tools import default_registry

TRACE_DIR = "workspace/smoke_traces"


@dataclass
class SmokeTask:
    task_id: str
    prompt: str
    gold_tools: list = field(default_factory=list)


TASKS = {
    "list": SmokeTask(
        "SMOKE_LIST",
        "List the active strategies on the desk and tell me how many there are. Do not take any action.",
        ["list_active_strategies"],
    ),
    "throttle": SmokeTask(
        "SMOKE_THROTTLE",
        "MOMENTUM_INTRADAY_V2 had many rejected orders on 2026-12-11. Find out why using the tools. "
        "Do not take any action: no config patches, no kill switches, no tickets.",
        ["get_order_reject_and_cancel_breakdown", "check_exchange_throttle_events"],
    ),
}


def report(outcome, client) -> None:
    m = outcome.metrics
    print("\n=== RESULT ===")
    print("config            :", m["config"], "| model:", m["model"])
    print("stop reason       :", outcome.stop_reason, "| turns:", m["llm_turns"])
    print("tokens            : input", m["input_tokens"], "| output", m["output_tokens"],
          "| thinking", m["thinking_tokens"], "| total", m["total_tokens"])
    print("peak context      :", m["peak_context_tokens"], "| tool schema tokens (est) per turn:",
          [t["tool_schema_tokens_est"] for t in m["turns"]])
    print("active tools/turn :", [t["active_tool_count"] for t in m["turns"]])
    calls = [(t["agent"], c["name"]) for t in m["turns"] for c in t["tool_calls"]]
    print("tool calls        :", [name for _, name in calls])
    print("arg errors        :", m["tool_arg_errors"], "| wrong tool calls:", m["wrong_tool_calls"],
          "| discover calls:", m["discover_tools_calls"], "| discovery miss:", m["discovery_miss"],
          m["missing_gold_tools"] or "")
    print("first-try gold    :", m["first_try_tool_selection_accuracy"], "| gold coverage:", m["gold_tool_coverage"])
    if m["failures"]:
        print("FAILURES          :", m["failures"])
    print("ledger today      :", client.ledger.count_today(), "/", client.ledger.rpd_limit)
    print("\n--- final answer ---\n" + (outcome.final_text or "(empty)"))
    print("\ntrace saved to    :", outcome.tracer.save())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=sorted(TASKS), default="list")
    parser.add_argument("--offload", action="store_true", help="run monolith_offload instead of monolith")
    args = parser.parse_args()

    client = make_gemini_client()
    task = TASKS[args.task]
    outcome = run_monolith(task, client, default_registry, offload=args.offload, trace_dir=TRACE_DIR, max_turns=12)
    report(outcome, client)


if __name__ == "__main__":
    main()