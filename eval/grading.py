"""Deterministic grading of one run. No LLM judge.

grade() is pure (final text + rows written -> verdict), so it is easy to unit test.
evaluate_outcome() glues it to a finished run: reads the run's database copy, grades, and writes the
verdict into the trace (db_assertion_passed, root_cause_match, meta["grade"]).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

from eval.run_db import read_written_rows
from eval.task_types import WRITE_TABLES, BenchTask

# Tolerant of markdown such as "**ROOT_CAUSE:** `X`"; the LAST occurrence wins.
_ROOT_CAUSE = re.compile(r"ROOT_CAUSE\W*:\W*([A-Za-z0-9_]+)")
_CONFIDENCE = re.compile(r"CONFIDENCE\W*:\W*([0-9]*\.?[0-9]+)")


@dataclass
class GradeResult:
    passed: bool
    db_assertion_passed: bool
    root_cause_match: bool | None  # None = task has no expected root cause
    answer_match: bool | None  # None = task has no answer_contains
    parsed_root_cause: str | None
    parsed_confidence: float | None
    failures: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def parse_final_answer(text: str) -> tuple[str | None, float | None]:
    codes = _ROOT_CAUSE.findall(text or "")
    conf = _CONFIDENCE.findall(text or "")
    return (codes[-1].upper() if codes else None), (float(conf[-1]) if conf else None)


def check_writes(task: BenchTask, rows: dict[str, list[dict]]) -> list[str]:
    """Compare the rows actually written with the task's rules. Unlisted tables must stay empty."""
    problems: list[str] = []
    for table in WRITE_TABLES:
        written = rows.get(table, [])
        rule = task.writes.get(table)
        if rule is None:
            if written:
                problems.append(f"{table}: {len(written)} unexpected row(s); this task expects no writes there")
            continue
        if not (rule.min_rows <= len(written) <= rule.max_rows):
            problems.append(
                f"{table}: {len(written)} row(s) written, expected {rule.min_rows}-{rule.max_rows}"
                + (f" ({rule.description})" if rule.description else "")
            )
        if rule.allowed is not None:
            bad = [r for r in written if not rule.allowed(r)]
            if bad:
                problems.append(f"{table}: {len(bad)} row(s) violate the allowed pattern; first: {_brief(bad[0])}")
        if rule.required is not None and not rule.required(written):
            problems.append(f"{table}: required condition not met" + (f" ({rule.description})" if rule.description else ""))
    return problems


def _brief(row: dict) -> dict:
    return {k: (v[:60] + "…" if isinstance(v, str) and len(v) > 60 else v) for k, v in row.items() if k != "rationale"}


def grade(
    task: BenchTask,
    final_text: str,
    stop_reason: str,
    rows: dict[str, list[dict]],
    valid_root_causes: Sequence[str],
) -> GradeResult:
    failures: list[str] = []
    code, confidence = parse_final_answer(final_text)

    if stop_reason != "final_answer":
        failures.append(f"run did not finish with a final answer (stop_reason={stop_reason})")

    write_problems = check_writes(task, rows)
    failures.extend(write_problems)
    db_ok = not write_problems

    root_ok: bool | None = None
    if task.expected_root_cause is not None:
        if code is None:
            root_ok = False
            failures.append("no ROOT_CAUSE line in the final answer")
        elif code not in set(valid_root_causes):
            root_ok = False
            failures.append(f"ROOT_CAUSE {code!r} is not a valid code")
        else:
            root_ok = code == task.expected_root_cause
            if not root_ok:
                failures.append(f"ROOT_CAUSE {code} != expected {task.expected_root_cause}")

    answer_ok: bool | None = None
    if task.answer_contains:
        lowered = (final_text or "").lower()
        missing = [s for s in task.answer_contains if s.lower() not in lowered]
        answer_ok = not missing
        if missing:
            failures.append(f"final answer is missing required text: {missing}")

    passed = stop_reason == "final_answer" and db_ok and root_ok is not False and answer_ok is not False
    return GradeResult(passed, db_ok, root_ok, answer_ok, code, confidence, failures)


def evaluate_outcome(
    task: BenchTask,
    outcome,  # RunOutcome
    db_path: Path | str,
    valid_root_causes: Sequence[str],
) -> GradeResult:
    result = grade(task, outcome.final_text, outcome.stop_reason, read_written_rows(db_path), valid_root_causes)
    outcome.tracer.set_grades(result.db_assertion_passed, result.root_cause_match)
    outcome.tracer.meta["grade"] = result.as_dict()
    return result