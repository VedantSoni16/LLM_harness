"""Per-run telemetry. One RunTracer per (config, task, repetition); finalize() returns the metrics
dict and save() writes it as JSON. Nothing is hidden: failures are recorded, not swallowed.

Metric definitions (also stated in PROTOCOL.md):
  total_tokens          = input + output + thinking, summed over every LLM call by every agent
  peak_context_tokens   = largest input_tokens of any SINGLE call by any SINGLE agent
  discovery_miss        = some gold tool was never visible to any agent during the run
                          (monolith/oracle always show them, so this is False there)
  wrong_tool_calls      = calls to domain tools outside the task's gold set + unknown-tool errors
  first_try_tool_selection_accuracy
                        = 1.0 if the FIRST domain-tool call of the run is a gold tool, else 0.0
                          (None when there are no domain calls or no gold set)
  gold_tool_coverage    = share of gold tools called at least once
  tool_schema_tokens_est is an ESTIMATE (len/4) supplied by the harness; everything else is
                          provider-reported.
Meta tools (discover_tools, delegate_subtask, read_scratchpad) are not "domain" calls.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from src.harness.llm import PROJECT_ROOT, ToolCall, Usage

DEFAULT_TRACE_DIR = PROJECT_ROOT / "workspace" / "traces"
META_TOOLS = {"discover_tools", "delegate_subtask", "read_scratchpad"}


class RunTracer:
    def __init__(
        self,
        config_name: str,
        task_id: str,
        repetition: int,
        model: str,
        gold_tools: Iterable[str] = (),
        out_dir: Path | str = DEFAULT_TRACE_DIR,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self.config_name, self.task_id, self.repetition, self.model = config_name, task_id, repetition, model
        self.gold_tools = set(gold_tools)
        self.out_dir = Path(out_dir)
        self._clock = clock
        self._t0 = clock()
        self.run_id = f"{config_name}__{task_id}__rep{repetition}"
        self.timestamp = datetime.now(timezone.utc).isoformat()

        self.turns: list[dict] = []
        self.tool_results: list[dict] = []
        self.failures: list[dict] = []
        self.visible_tools: set[str] = set()
        self.meta: dict[str, Any] = {}  # run-level facts: prompt version/hash, max_turns, stop_reason, ...
        self.final_answer: str | None = None
        self.db_assertion_passed: bool | None = None
        self.root_cause_match: bool | None = None
        self._turn_counter: dict[str, int] = {}

    # -- recording ------------------------------------------------------------------
    def note_visible_tools(self, names: Iterable[str]) -> None:
        """Call whenever an agent's bound toolset changes (and at the start of every turn)."""
        self.visible_tools.update(names)

    def record_turn(
        self,
        agent: str,
        usage: Usage,
        *,
        tool_schema_tokens_est: int,
        active_tool_count: int,
        tool_calls: Sequence[ToolCall],
        latency_sec: float,
    ) -> None:
        index = self._turn_counter.get(agent, 0) + 1
        self._turn_counter[agent] = index
        self.turns.append(
            {
                "agent": agent,
                "turn": index,
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "thinking_tokens": usage.thinking_tokens,
                "tool_schema_tokens_est": tool_schema_tokens_est,
                "active_tool_count": active_tool_count,
                "tool_calls": [{"name": c.name, "args": c.args} for c in tool_calls],
                "latency_sec": round(latency_sec, 4),
            }
        )

    def record_tool_result(self, agent: str, tool_name: str, result: dict) -> None:
        error = result.get("error") if isinstance(result, dict) else None
        self.tool_results.append(
            {
                "agent": agent,
                "tool": tool_name,
                "ok": (bool(result["ok"]) if "ok" in result else "error" not in result) if isinstance(result, dict) else True,
                "error_type": error.get("type") if isinstance(error, dict) else None,
            }
        )

    def record_failure(self, agent: str, exc: BaseException) -> None:
        self.failures.append({"agent": agent, "type": type(exc).__name__, "message": str(exc)[:500]})

    def set_final_answer(self, text: str) -> None:
        self.final_answer = text

    def set_grades(self, db_assertion_passed: bool | None, root_cause_match: bool | None) -> None:
        self.db_assertion_passed = db_assertion_passed
        self.root_cause_match = root_cause_match

    # -- summary --------------------------------------------------------------------
    def finalize(self) -> dict[str, Any]:
        per_agent: dict[str, dict[str, int]] = {}
        for t in self.turns:
            a = per_agent.setdefault(
                t["agent"],
                {"input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "total_tokens": 0, "turns": 0, "peak_context_tokens": 0},
            )
            a["input_tokens"] += t["input_tokens"]
            a["output_tokens"] += t["output_tokens"]
            a["thinking_tokens"] += t["thinking_tokens"]
            a["total_tokens"] += t["input_tokens"] + t["output_tokens"] + t["thinking_tokens"]
            a["turns"] += 1
            a["peak_context_tokens"] = max(a["peak_context_tokens"], t["input_tokens"])

        all_calls = [c["name"] for t in self.turns for c in t["tool_calls"]]
        domain_calls = [n for n in all_calls if n not in META_TOOLS]
        unknown_tool_errors = sum(1 for r in self.tool_results if r["error_type"] == "unknown_tool")
        arg_errors = sum(1 for r in self.tool_results if r["error_type"] == "arg_validation")

        gold = self.gold_tools
        if gold:
            wrong = sum(1 for n in domain_calls if n not in gold) + unknown_tool_errors
            first_try = (1.0 if domain_calls[0] in gold else 0.0) if domain_calls else None
            coverage = len(gold & set(domain_calls)) / len(gold)
            missing = sorted(gold - self.visible_tools)
        else:
            wrong, first_try, coverage, missing = None, None, None, []

        return {
            "run_id": self.run_id,
            "config": self.config_name,
            "task_id": self.task_id,
            "repetition": self.repetition,
            "model": self.model,
            "timestamp": self.timestamp,
            "input_tokens": sum(t["input_tokens"] for t in self.turns),
            "output_tokens": sum(t["output_tokens"] for t in self.turns),
            "thinking_tokens": sum(t["thinking_tokens"] for t in self.turns),
            "total_tokens": sum(a["total_tokens"] for a in per_agent.values()),
            "peak_context_tokens": max((t["input_tokens"] for t in self.turns), default=0),
            "llm_turns": len(self.turns),
            "tool_calls_count": len(all_calls),
            "domain_tool_calls": len(domain_calls),
            "wall_clock_sec": round(self._clock() - self._t0, 4),
            "discover_tools_calls": sum(1 for n in all_calls if n == "discover_tools"),
            "discovery_miss": bool(missing),
            "missing_gold_tools": missing,
            "wrong_tool_calls": wrong,
            "tool_arg_errors": arg_errors,
            "first_try_tool_selection_accuracy": first_try,
            "gold_tool_coverage": coverage,
            "per_agent": per_agent,
            "turns": self.turns,
            "tool_results": self.tool_results,
            "failures": self.failures,
            "meta": self.meta,
            "final_answer": self.final_answer,
            "db_assertion_passed": self.db_assertion_passed,
            "root_cause_match": self.root_cause_match,
        }

    def save(self) -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"{self.run_id}.json"
        path.write_text(json.dumps(self.finalize(), indent=2, default=str), encoding="utf-8")
        return path