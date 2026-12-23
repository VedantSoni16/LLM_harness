import json

import pytest

from eval.report import (
    build_report,
    claim_a_verdict,
    comparison_rows,
    load_runs,
    main,
    paired_diff,
    paired_ratio,
    per_config_table,
)


def write_trace(folder, config, task, rep, passed, total=1000, peak=500, turns=3, failures=(), root_ok=True, writes=()):
    folder.mkdir(parents=True, exist_ok=True)
    trace = {
        "config": config, "task_id": task, "repetition": rep, "total_tokens": total, "input_tokens": total - 50,
        "peak_context_tokens": peak, "llm_turns": turns, "tool_calls_count": 2, "discover_tools_calls": 0,
        "discovery_miss": False, "wrong_tool_calls": 0, "tool_arg_errors": 0, "first_try_tool_selection_accuracy": 1.0,
        "wall_clock_sec": 1.0, "turns": [{"tool_schema_tokens_est": 900, "tool_calls": [{"name": w, "args": {}} for w in writes]}, {"tool_schema_tokens_est": 900}],
        "meta": {"stop_reason": "final_answer", "grade": {"passed": passed, "failures": list(failures), "root_cause_match": root_ok, "db_assertion_passed": passed}},
    }
    (folder / f"{config}__{task}__rep{rep}.json").write_text(json.dumps(trace), encoding="utf-8")


def build_experiment(tmp_path):
    traces = tmp_path / "exp" / "traces"
    mono_pass = {"T1-01": True, "T1-02": True, "T2-01": True, "T3-01": False}
    jit_pass = {"T1-01": True, "T1-02": True, "T2-01": False, "T3-01": False}
    for task in mono_pass:
        write_trace(traces, "monolith", task, 0, mono_pass[task], total=1000, peak=800, turns=3)
        write_trace(traces, "jit_router", task, 0, jit_pass[task], total=300, peak=200, turns=4,
                    failures=() if jit_pass[task] else ("ROOT_CAUSE mismatch",))
    return traces


def test_load_runs_reads_every_field_and_the_tier_map(tmp_path):
    df = load_runs(build_experiment(tmp_path), {"T1-01": 1, "T1-02": 1, "T2-01": 2, "T3-01": 3})
    assert len(df) == 8 and set(df["config"]) == {"monolith", "jit_router"}
    row = df[(df.config == "jit_router") & (df.task_id == "T2-01")].iloc[0]
    assert row.passed == False and row.tier == 2 and row.schema_tokens_per_turn == 900 and "mismatch" in row.failures


def test_per_config_table_aggregates(tmp_path):
    table = per_config_table(load_runs(build_experiment(tmp_path)))
    assert table.loc["monolith", "pass_rate"] == 0.75 and table.loc["jit_router", "pass_rate"] == 0.5
    assert table.loc["jit_router", "mean_total_tokens"] == 300 and list(table.index) == ["monolith", "jit_router"]


def test_paired_diff_is_computed_over_shared_tasks_with_a_deterministic_interval():
    a = {"t1": 1.0, "t2": 1.0, "t3": 0.0, "t4": 0.0}
    b = {"t1": 1.0, "t2": 1.0, "t3": 1.0, "t4": 0.0, "only_b": 1.0}
    d = paired_diff(a, b)
    assert d["n_tasks"] == 4 and d["estimate"] == pytest.approx(-0.25)
    assert d["lo"] <= d["estimate"] <= d["hi"]
    assert paired_diff(a, b) == d  # fixed seed: same answer every time
    assert paired_diff({"t": 1.0}, {"t": 0.0}) == {"n_tasks": 1, "estimate": 1.0, "lo": None, "hi": None}
    assert paired_diff({}, {"t": 0.0})["estimate"] is None


def test_paired_ratio_of_sums_and_zero_guard():
    r = paired_ratio({"a": 300.0, "b": 300.0, "c": 300.0}, {"a": 1000.0, "b": 1000.0, "c": 1000.0})
    assert r["estimate"] == pytest.approx(0.3) and r["lo"] == pytest.approx(0.3) and r["hi"] == pytest.approx(0.3)
    assert paired_ratio({"a": 1.0}, {"a": 0.0})["estimate"] is None


def test_claim_a_verdict_covers_the_three_outcomes():
    assert claim_a_verdict({"lo": -0.05, "hi": 0.1}).startswith("SUPPORTED")
    assert claim_a_verdict({"lo": -0.30, "hi": -0.12}).startswith("REFUTED")
    assert claim_a_verdict({"lo": -0.25, "hi": 0.05}).startswith("INCONCLUSIVE")
    assert "NOT ENOUGH" in claim_a_verdict({"lo": None, "hi": None})


def test_comparison_rows_only_use_pairs_that_exist_and_shared_tasks(tmp_path):
    traces = build_experiment(tmp_path)
    (traces / "jit_router__T3-01__rep0.json").unlink()  # jit_router did not finish this task
    comps = comparison_rows(load_runs(traces))
    assert list(comps["variant"]) == ["jit_router"] and list(comps["baseline"]) == ["monolith"]
    row = comps.iloc[0]
    assert row.n_tasks == 3
    assert row.token_ratio == pytest.approx(0.3) and row.peak_ratio == pytest.approx(0.25) and row.turns_diff == pytest.approx(1.0)


def test_report_text_contains_the_claims_the_tables_and_the_caveats(tmp_path):
    df = load_runs(build_experiment(tmp_path), {"T1-01": 1, "T1-02": 1, "T2-01": 2, "T3-01": 3})
    text, comps = build_report(df, "demo")
    for needle in ("# Benchmark report: demo", "## Per configuration", "## Pass rate by tier", "## Paired comparisons",
                   "Claim A", "Claim B", "0.30x the total tokens", "## Failed runs", "ROOT_CAUSE mismatch", "## Caveats"):
        assert needle in text, needle
    assert len(comps) == 1


def test_incomplete_grid_is_flagged_and_a_single_config_still_reports(tmp_path):
    traces = tmp_path / "solo" / "traces"
    write_trace(traces, "monolith", "T1-01", 0, True)
    text, comps = build_report(load_runs(traces), "solo")
    assert comps.empty and "Need at least two configurations" in text
    write_trace(traces, "jit_router", "T1-01", 0, True)
    write_trace(traces, "jit_router", "T1-02", 0, True)
    text, _ = build_report(load_runs(traces), "solo")
    assert "Incomplete grid" in text


def test_cli_writes_report_and_csv_files(tmp_path, capsys):
    build_experiment(tmp_path)
    assert main(["--experiment", "exp", "--benchmark-root", str(tmp_path)]) == 0
    for name in ("report.md", "summary.csv", "comparisons.csv"):
        assert (tmp_path / "exp" / name).exists()
    assert main(["--experiment", "missing", "--benchmark-root", str(tmp_path)]) == 1


def test_analysis_accuracy_is_separated_from_unwanted_writes(tmp_path):
    """A config can lose passes to an unwanted write while its analysis is right (and vice versa)."""
    traces = tmp_path / "split" / "traces"
    # monolith: right analysis everywhere, but files a ticket on 2 of 4 tasks where none is allowed
    for task, wrote in {"T1": True, "T2": True, "T3": False, "T4": False}.items():
        write_trace(traces, "monolith", task, 0, passed=not wrote, root_ok=True,
                    writes=("generate_tca_incident_ticket",) if wrote else ())
    # jit_router: never writes, but gets one analysis wrong
    for task, ok in {"T1": True, "T2": True, "T3": True, "T4": False}.items():
        write_trace(traces, "jit_router", task, 0, passed=ok, root_ok=ok)
    df = load_runs(traces)
    table = per_config_table(df)
    assert table.loc["monolith", "pass_rate"] == 0.5 and table.loc["jit_router", "pass_rate"] == 0.75
    assert table.loc["monolith", "root_cause_accuracy"] == 1.0 and table.loc["jit_router", "root_cause_accuracy"] == 0.75
    assert table.loc["monolith", "unrequested_writes_per_run"] == 0.5 and table.loc["jit_router", "unrequested_writes_per_run"] == 0.0
    row = comparison_rows(df).iloc[0]
    assert row.pass_diff == pytest.approx(0.25) and row.analysis_diff == pytest.approx(-0.25)  # the two views disagree
    assert row.unrequested_writes_diff == pytest.approx(-0.5)


def test_permitted_writes_are_not_counted_as_unrequested(tmp_path):
    traces = tmp_path / "allowed" / "traces"
    write_trace(traces, "monolith", "T3-01", 0, True, writes=("propose_strategy_config_patch", "generate_tca_incident_ticket"))
    df = load_runs(traces, allowed_writes={"T3-01": {"propose_strategy_config_patch"}})
    assert df.iloc[0].unrequested_writes == 1  # only the ticket was not permitted


def test_ungraded_root_cause_tasks_are_ignored_in_analysis_accuracy(tmp_path):
    traces = tmp_path / "lookup" / "traces"
    write_trace(traces, "monolith", "T1-01", 0, True, root_ok=None)
    write_trace(traces, "monolith", "T2-01", 0, True, root_ok=True)
    assert per_config_table(load_runs(traces)).loc["monolith", "root_cause_accuracy"] == 1.0