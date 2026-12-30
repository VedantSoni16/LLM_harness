"""Resumable benchmark runner.

    python -m eval.run_benchmark --experiment pilot --pilot            # 8 tasks x monolith + jit_router, 1 rep
    python -m eval.run_benchmark --experiment v1 --max-runs 80         # stage the full grid in daily chunks
    python -m eval.run_benchmark --experiment v1 --configs monolith,jit_router --tasks T2-01,T3-01 --reps 1
    python -m eval.run_benchmark --experiment test --dry-run           # no API calls: checks the pipeline

Everything for one experiment lives in workspace/benchmark/<experiment>/ :
    traces/   one JSON per COMPLETED run (graded). A run with a trace is skipped on the next invocation.
    failed/   runs that ended in an API error (llm_error): kept for inspection, retried next time.
    runs/     per-run copies of desk.db (deleted after grading unless --keep-dbs)
    workspace/ offloaded tool outputs per run

Run order is rep -> task -> config, so if you stop early you still have PAIRED data for the tasks you finished.
When the daily request cap is reached the runner stops cleanly; run the same command again tomorrow.
Change nothing frozen in PROTOCOL.md between invocations of one experiment; a change = a new experiment id.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from eval import freeze
from eval.grading import evaluate_outcome
from eval.run_db import prepare_run_db
from eval.task_types import BenchTask, validate_tasks
from src.harness.agent_loop import DEFAULT_MAX_TURNS, RunOutcome
from src.harness.jit_router import run_jit_router, run_jit_router_oracle
from src.harness.llm import LLMResponse, QuotaExhausted, Usage, fake_response
from src.harness.monolith import run_monolith
from src.harness.prompts import build_system_prompt, get_root_cause_codes
from src.tools import db as tool_db

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ("monolith", "monolith_offload", "jit_router_oracle", "jit_router")  # jit_subagents: not built yet
PILOT_TASKS = ("T1-02", "T2-02", "T2-06", "C-01", "T3-01", "T3-04", "T4-01", "T4-03")
PILOT_CONFIGS = ("monolith", "jit_router")
AVG_REQUESTS_PER_RUN = 5  # rough planning figure; replace with the measured mean after the pilot
CONSECUTIVE_ERROR_LIMIT = 3


# ----------------------------------------------------------------------------------------
# Dry run: a fake model and a fake embedder, so the whole pipeline can be exercised for free
# ----------------------------------------------------------------------------------------
class DryRunLLM:
    """Discovers tools if it can, then immediately answers NO_FAULT_FOUND. Never touches the network."""

    model_name = "dry-run"

    def generate(self, system, messages, tools) -> LLMResponse:
        names = [t["name"] for t in tools]
        already_discovered = any(m["role"] == "assistant" for m in messages)
        if "discover_tools" in names and not already_discovered:
            return fake_response(tool_calls=[("discover_tools", {"action_intent": messages[0]["text"][:200]})],
                                 input_tokens=500, output_tokens=20)
        return fake_response("Dry run.\nROOT_CAUSE: NO_FAULT_FOUND\nCONFIDENCE: 0.5\nSUMMARY: dry run, no analysis.",
                             input_tokens=600, output_tokens=30)


class HashEmbedder:
    model_name = "dry-run-hash"

    def _vec(self, text):
        import hashlib
        import re
        v = np.zeros(64, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 64] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


# ----------------------------------------------------------------------------------------
# One run
# ----------------------------------------------------------------------------------------
@dataclass
class ExperimentDirs:
    root: Path

    @property
    def traces(self) -> Path:
        return self.root / "traces"

    @property
    def failed(self) -> Path:
        return self.root / "failed"

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def workspace(self) -> Path:
        return self.root / "workspace"


def run_id(config: str, task_id: str, rep: int) -> str:
    return f"{config}__{task_id}__rep{rep}"


def is_done(dirs: ExperimentDirs, config: str, task_id: str, rep: int) -> bool:
    return (dirs.traces / f"{run_id(config, task_id, rep)}.json").exists()


def execute_run(
    config: str,
    task: BenchTask,
    rep: int,
    *,
    llm,
    registry,
    router_factory: Callable[[], object],
    dirs: ExperimentDirs,
    source_db: Path,
    valid_codes: Sequence[str],
    max_turns: int,
    system_prompt: str,
    keep_db: bool = False,
):
    """Run one (config, task, repetition) in its own database copy, grade it, and save the trace."""
    rid = run_id(config, task.task_id, rep)
    db_copy = prepare_run_db(source_db, dirs.runs, rid)
    tool_db.set_db_path(db_copy)  # tools now read and write ONLY this copy
    try:
        common = dict(repetition=rep, workspace_root=dirs.workspace, trace_dir=dirs.traces,
                      max_turns=max_turns, system_prompt=system_prompt)
        if config == "monolith":
            outcome: RunOutcome = run_monolith(task, llm, registry, offload=False, **common)
        elif config == "monolith_offload":
            outcome = run_monolith(task, llm, registry, offload=True, **common)
        elif config == "jit_router":
            outcome = run_jit_router(task, llm, registry, router_factory(), **common)
        elif config == "jit_router_oracle":
            outcome = run_jit_router_oracle(task, llm, registry, **common)
        else:
            raise ValueError(f"Unknown config {config!r}")
        grade = evaluate_outcome(task, outcome, db_copy, valid_codes)
    finally:
        tool_db.set_db_path(None)

    if outcome.stop_reason == "llm_error":
        outcome.tracer.out_dir = dirs.failed  # kept for inspection, NOT counted as done: retried next time
    outcome.tracer.save()
    if not keep_db:
        for suffix in ("", "-wal", "-shm"):
            Path(str(db_copy) + suffix).unlink(missing_ok=True)
    return outcome, grade


def _llm_settings(llm) -> dict:
    cfg = getattr(llm, "config", None)  # ManagedClient exposes its LLMConfig
    if cfg is not None:
        return {"model": cfg.model, "temperature": cfg.temperature, "thinking_budget": cfg.thinking_budget}
    return {"model": llm.model_name}


def current_manifest(registry, llm, max_turns: int) -> dict:
    from src.harness.jit_toolbox import DEFAULT_MAX_ACTIVE, DEFAULT_TOP_K
    from src.retrieval.hybrid_router import EMBED_MODEL, RRF_K

    return freeze.build_manifest(
        PROJECT_ROOT,
        registry_docs=registry.get_retrieval_docs(),
        llm_settings=_llm_settings(llm),
        max_turns=max_turns,
        retrieval={"embed_model": EMBED_MODEL, "rrf_k": RRF_K, "top_k": DEFAULT_TOP_K, "active_cap": DEFAULT_MAX_ACTIVE},
    )


# ----------------------------------------------------------------------------------------
# The loop
# ----------------------------------------------------------------------------------------
@dataclass
class Summary:
    planned: int = 0
    already_done: int = 0
    executed: int = 0
    passed: int = 0
    llm_errors: int = 0
    stopped: str | None = None  # None | "quota" | "errors" | "max_runs"
    remaining: int = 0
    results: list[dict] = field(default_factory=list)


def run_benchmark(
    *,
    experiment: str,
    tasks: Sequence[BenchTask],
    configs: Sequence[str],
    reps: int,
    llm,
    registry,
    router_factory: Callable[[], object],
    source_db: Path,
    benchmark_root: Path | None = None,
    max_runs: int | None = None,
    max_turns: int = DEFAULT_MAX_TURNS,
    keep_dbs: bool = False,
    allow_manifest_change: bool = False,
    out: Callable[[str], None] = print,
) -> Summary:
    dirs = ExperimentDirs((benchmark_root or PROJECT_ROOT / "workspace" / "benchmark") / experiment)
    valid_codes = get_root_cause_codes()
    system_prompt = build_system_prompt(valid_codes)

    problems = validate_tasks(tasks, registry, valid_codes)
    if problems:
        raise SystemExit("Task set is inconsistent:\n  " + "\n  ".join(problems))

    changed = freeze.check_or_write(dirs.root, current_manifest(registry, llm, max_turns), allow_manifest_change)
    if changed:
        out("WARNING: frozen settings changed (logged in FREEZE_HISTORY.log):\n  " + "\n  ".join(changed[:10]))

    grid = [(rep, task, cfg) for rep in range(reps) for task in tasks for cfg in configs]  # paired data first
    todo = [(rep, task, cfg) for rep, task, cfg in grid if not is_done(dirs, cfg, task.task_id, rep)]
    summary = Summary(planned=len(grid), already_done=len(grid) - len(todo), remaining=len(todo))
    out(f"experiment '{experiment}': {summary.planned} runs planned, {summary.already_done} already done, {len(todo)} to go "
        f"(about {len(todo) * AVG_REQUESTS_PER_RUN} requests at ~{AVG_REQUESTS_PER_RUN} per run)")

    consecutive_errors = 0
    for rep, task, cfg in todo:
        if max_runs is not None and summary.executed >= max_runs:
            summary.stopped = "max_runs"
            break
        try:
            outcome, grade = execute_run(
                cfg, task, rep, llm=llm, registry=registry, router_factory=router_factory, dirs=dirs,
                source_db=source_db, valid_codes=valid_codes, max_turns=max_turns, system_prompt=system_prompt,
                keep_db=keep_dbs,
            )
        except QuotaExhausted as exc:
            out(f"\nDaily request budget reached ({exc}). Progress is saved; run the same command again tomorrow.")
            summary.stopped = "quota"
            break
        except Exception:
            consecutive_errors += 1
            out(f"ERROR in {run_id(cfg, task.task_id, rep)}:\n{traceback.format_exc()}")
            if consecutive_errors >= CONSECUTIVE_ERROR_LIMIT:
                out(f"{CONSECUTIVE_ERROR_LIMIT} errors in a row: stopping. Fix the cause before rerunning.")
                summary.stopped = "errors"
                break
            continue

        consecutive_errors = 0
        summary.executed += 1
        summary.remaining -= 1 if outcome.stop_reason != "llm_error" else 0
        summary.passed += int(grade.passed)
        summary.llm_errors += int(outcome.stop_reason == "llm_error")
        m = outcome.metrics
        ledger = getattr(llm, "ledger", None)
        verdict = "PASS" if grade.passed else "FAIL"
        out(f"[{summary.already_done + summary.executed}/{summary.planned}] {cfg:<18} {task.task_id:<6} rep{rep} {verdict} "
            f"stop={outcome.stop_reason} turns={m['llm_turns']} tokens={m['total_tokens']} peak={m['peak_context_tokens']}"
            + (f" | requests today {ledger.count_today()}/{ledger.rpd_limit}" if ledger else ""))
        if not grade.passed:
            out("      why: " + "; ".join(grade.failures)[:300])
        summary.results.append({"run_id": run_id(cfg, task.task_id, rep), "passed": grade.passed, "stop_reason": outcome.stop_reason})

    if not keep_dbs and dirs.runs.exists() and not any(dirs.runs.iterdir()):
        shutil.rmtree(dirs.runs, ignore_errors=True)
    out(f"\nexecuted {summary.executed}, passed {summary.passed}, API errors {summary.llm_errors}, "
        f"still to do {max(summary.remaining, 0)}" + (f" (stopped: {summary.stopped})" if summary.stopped else ""))
    return summary


# ----------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------
def _csv(value: str | None) -> list[str] | None:
    return [v.strip() for v in value.split(",") if v.strip()] if value else None


def main(argv: Sequence[str] | None = None) -> int:
    from eval.benchmark_tasks import TASKS
    from src.tools import default_registry

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", required=True, help="experiment id; one folder under workspace/benchmark/")
    p.add_argument("--configs", help=f"comma list from {', '.join(CONFIGS)}")
    p.add_argument("--tasks", help="comma list of task ids (default: all 28)")
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--pilot", action="store_true", help=f"quick pilot: tasks {', '.join(PILOT_TASKS)} on {', '.join(PILOT_CONFIGS)}")
    p.add_argument("--max-runs", type=int, help="stop after this many NEW runs (to stage the grid)")
    p.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    p.add_argument("--n-tools", type=int, help="scaling experiment: total catalogue size (real tools + synthetic "
                   "distractors, or a subset below 42). Use its own --experiment id, e.g. scale-80")
    p.add_argument("--dry-run", action="store_true", help="fake model, no API calls")
    p.add_argument("--keep-dbs", action="store_true")
    p.add_argument("--allow-manifest-change", action="store_true",
                   help="pilot only: continue after a change to frozen settings (the change is logged)")
    args = p.parse_args(argv)

    configs = _csv(args.configs) or (list(PILOT_CONFIGS) if args.pilot else list(CONFIGS))
    unknown = [c for c in configs if c not in CONFIGS]
    if unknown:
        p.error(f"unknown config(s) {unknown}; choose from {CONFIGS}")
    wanted = _csv(args.tasks) or (list(PILOT_TASKS) if args.pilot else [t.task_id for t in TASKS])
    by_id = {t.task_id: t for t in TASKS}
    missing = [w for w in wanted if w not in by_id]
    if missing:
        p.error(f"unknown task id(s): {missing}")
    tasks = [by_id[w] for w in wanted]

    registry = default_registry
    if args.n_tools:
        from eval.scaling import build_scaled_registry, gold_union

        registry = build_scaled_registry(default_registry, args.n_tools, must_keep=gold_union(TASKS))
        print(f"scaled catalogue: {len(registry.list_tools())} tools "
              f"(~{registry.estimate_schema_tokens()} schema tokens)")

    if args.dry_run:
        from src.retrieval.hybrid_router import HybridToolRouter, docs_from_registry

        llm = DryRunLLM()
        router_factory = lambda: HybridToolRouter(docs_from_registry(registry), HashEmbedder(), cache_dir=None)
    else:
        from src.harness.llm import make_gemini_client
        from src.retrieval.hybrid_router import FastEmbedder, HybridToolRouter, docs_from_registry

        llm = make_gemini_client()
        _router = []
        def router_factory():
            if not _router:
                _router.append(HybridToolRouter(docs_from_registry(registry), FastEmbedder()))
            return _router[0]

    summary = run_benchmark(
        experiment=args.experiment, tasks=tasks, configs=configs, reps=args.reps, llm=llm, registry=registry,
        router_factory=router_factory, source_db=PROJECT_ROOT / "data" / "desk.db", max_runs=args.max_runs,
        max_turns=args.max_turns, keep_dbs=args.keep_dbs, allow_manifest_change=args.allow_manifest_change,
    )
    print(f"\nreport:  python -m eval.report --experiment {args.experiment}")
    return 0 if summary.stopped in (None, "max_runs", "quota") else 1


if __name__ == "__main__":
    sys.exit(main())