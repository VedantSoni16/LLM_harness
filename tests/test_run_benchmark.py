"""Runner tests: dry-run model + dummy tools + a tiny database, no network."""

import json
from pathlib import Path

import pytest

from eval.benchmark_tasks import TASKS
from eval.run_benchmark import (
    CONFIGS,
    DryRunLLM,
    ExperimentDirs,
    HashEmbedder,
    execute_run,
    is_done,
    run_benchmark,
    run_id,
)
from src.data_gen.schema import init_db
from src.harness.llm import QuotaExhausted
from src.harness.prompts import build_system_prompt, get_root_cause_codes
from src.retrieval.hybrid_router import HybridToolRouter, docs_from_registry
from src.tools import db as tool_db
from src.tools import default_registry

BY_ID = {t.task_id: t for t in TASKS}
CONTROL, LOOKUP, LOOKUP2 = BY_ID["C-01"], BY_ID["T1-02"], BY_ID["T1-04"]


def router_factory():
    return HybridToolRouter(docs_from_registry(default_registry), HashEmbedder(), cache_dir=None)


@pytest.fixture
def source_db(tmp_path):
    path = tmp_path / "desk.db"
    init_db(path).close()
    return path


def run(tmp_path, source_db, *, tasks, configs, llm=None, reps=1, **kw):
    lines: list[str] = []
    summary = run_benchmark(
        experiment="t", tasks=tasks, configs=configs, reps=reps, llm=llm or DryRunLLM(), registry=default_registry,
        router_factory=kw.pop("router_factory", router_factory), source_db=source_db,
        benchmark_root=tmp_path / "bench", out=lines.append, **kw,
    )
    return summary, lines


def traces(tmp_path):
    return sorted((tmp_path / "bench" / "t" / "traces").glob("*.json"))


def test_dry_run_executes_every_config_grades_and_saves_traces(tmp_path, source_db):
    summary, _ = run(tmp_path, source_db, tasks=[CONTROL, LOOKUP], configs=CONFIGS)
    assert summary.executed == 8 and summary.stopped is None
    assert len(traces(tmp_path)) == 8
    saved = json.loads((tmp_path / "bench/t/traces/monolith__C-01__rep0.json").read_text(encoding="utf-8"))
    assert saved["meta"]["grade"]["passed"] is True and saved["db_assertion_passed"] is True
    # the control passes under every config (dry-run says NO_FAULT_FOUND); the lookup cannot (no answer text)
    assert summary.passed == 4
    lookup = json.loads((tmp_path / "bench/t/traces/jit_router__T1-02__rep0.json").read_text(encoding="utf-8"))
    assert lookup["meta"]["grade"]["passed"] is False and lookup["discover_tools_calls"] == 1


def test_each_run_points_the_tools_at_its_own_copy_then_resets(tmp_path, source_db, monkeypatch):
    calls = []
    monkeypatch.setattr(tool_db, "set_db_path", lambda p: calls.append(p))
    run(tmp_path, source_db, tasks=[CONTROL], configs=["monolith"])
    assert str(calls[0]).endswith("monolith__C-01__rep0.db") and Path(calls[0]) != source_db
    assert calls[-1] is None
    assert not (tmp_path / "bench" / "t" / "runs").exists()  # run copies cleaned up, emptied folder removed


def test_a_second_invocation_resumes_and_skips_finished_runs(tmp_path, source_db):
    first, _ = run(tmp_path, source_db, tasks=[CONTROL, LOOKUP], configs=["monolith", "jit_router"])
    second, lines = run(tmp_path, source_db, tasks=[CONTROL, LOOKUP], configs=["monolith", "jit_router"])
    assert first.executed == 4 and second.executed == 0 and second.already_done == 4
    assert any("0 to go" in line for line in lines)


def test_max_runs_stages_the_grid_and_the_rest_finishes_later(tmp_path, source_db):
    kw = dict(tasks=[CONTROL, LOOKUP], configs=["monolith", "jit_router"])
    part, _ = run(tmp_path, source_db, max_runs=3, **kw)
    assert part.executed == 3 and part.stopped == "max_runs" and len(traces(tmp_path)) == 3
    rest, _ = run(tmp_path, source_db, **kw)
    assert rest.executed == 1 and len(traces(tmp_path)) == 4


def test_run_order_gives_paired_data_first(tmp_path, source_db):
    summary, _ = run(tmp_path, source_db, tasks=[CONTROL, LOOKUP], configs=["monolith", "jit_router"])
    assert [r["run_id"] for r in summary.results] == [
        "monolith__C-01__rep0", "jit_router__C-01__rep0", "monolith__T1-02__rep0", "jit_router__T1-02__rep0"]


def test_quota_exhaustion_stops_cleanly_and_keeps_finished_runs(tmp_path, source_db, monkeypatch):
    class QuotaAfter(DryRunLLM):
        def __init__(self, ok_calls):
            self.left = ok_calls

        def generate(self, *a):
            if self.left == 0:
                raise QuotaExhausted("cap")
            self.left -= 1
            return super().generate(*a)

    calls = []
    monkeypatch.setattr(tool_db, "set_db_path", lambda p: calls.append(p))
    summary, lines = run(tmp_path, source_db, tasks=[CONTROL, LOOKUP], configs=["monolith"], llm=QuotaAfter(1))
    assert summary.stopped == "quota" and summary.executed == 1
    assert [p.name for p in traces(tmp_path)] == ["monolith__C-01__rep0.json"]
    assert calls[-1] is None and len(calls) == 4  # set + reset for each of the two runs, even the interrupted one
    assert any("tomorrow" in line for line in lines)


def test_api_errors_are_kept_aside_and_retried_next_time(tmp_path, source_db):
    class Broken(DryRunLLM):
        def generate(self, *a):
            raise RuntimeError("HTTP 400")

    summary, _ = run(tmp_path, source_db, tasks=[CONTROL], configs=["monolith"], llm=Broken())
    assert summary.llm_errors == 1
    assert traces(tmp_path) == [] and len(list((tmp_path / "bench/t/failed").glob("*.json"))) == 1
    dirs = ExperimentDirs(tmp_path / "bench" / "t")
    assert not is_done(dirs, "monolith", "C-01", 0)
    retry, _ = run(tmp_path, source_db, tasks=[CONTROL], configs=["monolith"])  # healthy model this time
    assert retry.executed == 1 and is_done(dirs, "monolith", "C-01", 0)


def test_three_consecutive_crashes_stop_the_runner(tmp_path, source_db):
    def broken_router():
        raise RuntimeError("embedding model missing")

    tasks = [BY_ID["T1-01"], BY_ID["T1-02"], BY_ID["T1-03"], BY_ID["T1-04"]]
    summary, lines = run(tmp_path, source_db, tasks=tasks, configs=["jit_router"], router_factory=broken_router)
    assert summary.stopped == "errors" and summary.executed == 0
    assert sum("ERROR in" in line for line in lines) == 3  # stopped after the third, did not try the fourth


def test_unknown_config_and_dirty_source_database_are_rejected(tmp_path, source_db):
    dirs = ExperimentDirs(tmp_path / "bench" / "t")
    kw = dict(llm=DryRunLLM(), registry=default_registry, router_factory=router_factory, dirs=dirs, source_db=source_db,
              valid_codes=get_root_cause_codes(), max_turns=5, system_prompt=build_system_prompt())
    with pytest.raises(ValueError):
        execute_run("nope", CONTROL, 0, **kw)

    import sqlite3
    conn = sqlite3.connect(source_db)
    conn.execute("INSERT INTO strategies VALUES ('S','S','STATARB','[]',1)")
    conn.execute("INSERT INTO tca_incident_tickets (strategy_id, date, root_cause_code, summary, confidence, created_at) "
                 "VALUES ('S','d','X','s',0.5,'t')")
    conn.commit()
    conn.close()
    with pytest.raises(RuntimeError):
        execute_run("monolith", CONTROL, 0, **kw)


def test_an_inconsistent_task_set_is_refused_before_any_run(tmp_path, source_db):
    from dataclasses import replace

    bad = replace(CONTROL, gold_tools=("not_a_tool",))
    with pytest.raises(SystemExit):
        run(tmp_path, source_db, tasks=[bad], configs=["monolith"])


def test_run_id_format_matches_the_tracer():
    assert run_id("jit_router", "T3-01", 2) == "jit_router__T3-01__rep2"


def test_changing_a_frozen_setting_mid_experiment_is_refused_unless_explicitly_allowed(tmp_path, source_db):
    kw = dict(tasks=[CONTROL], configs=["monolith"])
    run(tmp_path, source_db, max_turns=25, **kw)
    assert (tmp_path / "bench/t/FREEZE.json").exists()
    with pytest.raises(SystemExit) as exc:
        run(tmp_path, source_db, max_turns=30, **kw)  # a frozen setting changed under the same experiment id
    assert "max_turns" in str(exc.value)
    summary, lines = run(tmp_path, source_db, max_turns=30, allow_manifest_change=True, **kw)
    assert any("frozen settings changed" in line for line in lines)
    assert (tmp_path / "bench/t/FREEZE_HISTORY.log").exists()