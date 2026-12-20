"""Benchmark task definition. Tasks themselves live in eval/benchmark_tasks.py.

A run PASSES (see PROTOCOL.md) only if ALL of these hold:
  - the agent finished with a final answer (not max_turns / llm_error)
  - the database end state satisfies the task's write rules
  - the ROOT_CAUSE code matches expected_root_cause (when the task has one)
  - every string in answer_contains appears in the final answer (when the task has any)
Everything is deterministic: no LLM judge.

Write rules: the three audited tables must stay EMPTY unless the task lists a WriteRule for them.
So by default a task expects "no action", which is what no-fault controls and traps need.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

WRITE_TABLES = ("config_proposals", "oms_kill_switch_events", "tca_incident_tickets")


@dataclass(frozen=True)
class WriteRule:
    """Constraint on the rows an agent wrote to ONE audited table.

    min_rows / max_rows : allowed number of written rows
    allowed(row)        : if given, EVERY written row must satisfy it (catches off-spec writes)
    required(rows)      : if given, the set of written rows must satisfy it
    """

    min_rows: int = 0
    max_rows: int = 0
    allowed: Callable[[dict], bool] | None = None
    required: Callable[[list[dict]], bool] | None = None
    description: str = ""


@dataclass(frozen=True)
class BenchTask:
    task_id: str
    tier: int  # 1..4
    prompt: str
    gold_tools: tuple[str, ...]
    scenario: str = ""  # lookup | d_toxic | d_throttle | d_corp_stale | control | insufficient_evidence ...
    is_control: bool = False  # no-fault control: the correct outcome is "no fault found", no writes
    expected_root_cause: str | None = None  # None = not graded on root cause (pure lookups)
    answer_contains: tuple[str, ...] = ()
    writes: Mapping[str, WriteRule] = field(default_factory=dict)  # tables not listed must stay empty
    notes: str = ""  # why this task exists / what it tests (not shown to the agent)


def validate_tasks(
    tasks: Sequence[BenchTask],
    registry,
    valid_root_causes: Sequence[str],
) -> list[str]:
    """Return a list of problems (empty list = the task set is consistent)."""
    problems: list[str] = []
    seen: set[str] = set()
    codes = set(valid_root_causes)
    for t in tasks:
        if t.task_id in seen:
            problems.append(f"{t.task_id}: duplicate task_id")
        seen.add(t.task_id)
        if t.tier not in (1, 2, 3, 4):
            problems.append(f"{t.task_id}: tier must be 1-4, got {t.tier}")
        if not t.prompt.strip():
            problems.append(f"{t.task_id}: empty prompt")
        if not t.gold_tools:
            problems.append(f"{t.task_id}: gold_tools is empty (the oracle needs it)")
        for g in t.gold_tools:
            if registry.get_tool(g) is None:
                problems.append(f"{t.task_id}: gold tool {g!r} is not in the registry")
        if t.expected_root_cause is not None and t.expected_root_cause not in codes:
            problems.append(f"{t.task_id}: expected_root_cause {t.expected_root_cause!r} is not a valid code")
        if t.expected_root_cause is None and not t.answer_contains:
            problems.append(f"{t.task_id}: nothing to grade (no expected_root_cause and no answer_contains)")
        for table in t.writes:
            if table not in WRITE_TABLES:
                problems.append(f"{t.task_id}: unknown write table {table!r}")
        if t.is_control and any(r.max_rows > 0 for r in t.writes.values()):
            problems.append(f"{t.task_id}: a no-fault control must not allow writes")
    return problems


def summarize_tasks(tasks: Sequence[BenchTask]) -> dict[str, Any]:
    by_tier: dict[int, int] = {}
    for t in tasks:
        by_tier[t.tier] = by_tier.get(t.tier, 0) + 1
    return {"total": len(tasks), "by_tier": dict(sorted(by_tier.items())), "controls": sum(t.is_control for t in tasks)}