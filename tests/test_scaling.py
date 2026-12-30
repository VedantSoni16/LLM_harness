import json

import pytest

from eval.benchmark_tasks import TASKS
from eval.run_benchmark import DryRunLLM, HashEmbedder, run_benchmark
from eval.scaling import MAX_DISTRACTORS, build_scaled_registry, distractor_specs, gold_union
from eval.scaling_report import build_markdown, headline_by_size, load_all, scaling_table
from src.data_gen.schema import init_db
from src.retrieval.hybrid_router import HybridToolRouter, docs_from_registry
from src.tools import default_registry

REAL = {t.name for t in default_registry.list_tools()}
MUST = gold_union(TASKS)
BY_ID = {t.task_id: t for t in TASKS}


# ---------------------------------------------------------------- distractor generation
def test_distractors_are_unique_deterministic_and_do_not_collide_with_real_tools():
    specs = distractor_specs()
    names = [s.name for s in specs]
    assert len(names) == len(set(names)) == MAX_DISTRACTORS == 96
    assert not set(names) & REAL
    assert [s.name for s in distractor_specs()] == names  # deterministic


def test_any_prefix_of_the_distractors_is_balanced_across_domains():
    first_36 = distractor_specs()[:36]
    counts = {g: sum(1 for s in first_36 if s.group == g) for g in {s.group for s in first_36}}
    assert set(counts.values()) == {6} and len(counts) == 6


# ---------------------------------------------------------------- scaled registries
def test_larger_catalogues_keep_every_real_tool_and_add_inert_distractors():
    reg = build_scaled_registry(default_registry, 80, must_keep=MUST)
    names = {t.name for t in reg.list_tools()}
    assert len(names) == 80 and REAL <= names
    assert len(default_registry.list_tools()) == 42  # the original registry is untouched
    distractor = next(n for n in names - REAL)
    result = reg.execute(distractor, {"strategy_id": "S", "start_date": "2026-12-01", "end_date": "2026-12-02"})
    assert result["data"]["status"] == "no_data" and result["method"] == "synthetic_distractor" and result["n"] == 0
    bad = reg.execute(distractor, {"strategy_id": "S"})  # missing required arguments must error like a real tool
    assert "error" in bad


def test_catalogues_are_nested_so_sizes_are_comparable():
    small = {t.name for t in build_scaled_registry(default_registry, 60).list_tools()}
    large = {t.name for t in build_scaled_registry(default_registry, 80).list_tools()}
    assert small < large and len(large - small) == 20


def test_a_smaller_catalogue_always_keeps_the_tools_the_tasks_need():
    reg = build_scaled_registry(default_registry, 20, must_keep=MUST)
    names = {t.name for t in reg.list_tools()}
    assert len(names) == 20 and set(MUST) <= names
    with pytest.raises(ValueError):
        build_scaled_registry(default_registry, len(MUST) - 1, must_keep=MUST)  # cannot drop a needed tool
    with pytest.raises(ValueError):
        build_scaled_registry(default_registry, 20, must_keep=["no_such_tool"])
    with pytest.raises(ValueError):
        build_scaled_registry(default_registry, 42 + MAX_DISTRACTORS + 1)


def test_distractor_schema_cost_is_in_the_same_ballpark_per_tool_as_a_dummy_real_tool():
    reg = build_scaled_registry(default_registry, 120)
    per_tool = reg.estimate_schema_tokens() / 120
    assert 60 < per_tool < 400  # sanity bounds; real per-tool cost is printed by `python -m eval.scaling`


def test_the_retriever_can_index_a_scaled_catalogue_and_distractors_compete():
    reg = build_scaled_registry(default_registry, 120)
    router = HybridToolRouter(docs_from_registry(reg), HashEmbedder(), cache_dir=None)
    hits = router.search("realized spread after fills", k=4)
    assert hits and all(h in {t.name for t in reg.list_tools()} for h in hits)
    assert any(h not in REAL for h in router.search("realized spread effective spread price improvement", k=4))


def test_write_tools_stay_write_tools_in_a_scaled_registry():
    reg = build_scaled_registry(default_registry, 80)
    assert {t.name for t in reg.list_tools() if t.is_write} == {t.name for t in default_registry.list_tools() if t.is_write}


# ---------------------------------------------------------------- running on a scaled catalogue
def test_a_scaled_experiment_records_its_catalogue_size_and_refuses_mixing(tmp_path):
    src = tmp_path / "desk.db"
    init_db(src).close()
    reg = build_scaled_registry(default_registry, 80, must_keep=MUST)
    router = lambda: HybridToolRouter(docs_from_registry(reg), HashEmbedder(), cache_dir=None)
    kw = dict(experiment="scale-80", tasks=[BY_ID["C-01"]], configs=["monolith", "jit_router"], reps=1, llm=DryRunLLM(),
              router_factory=router, source_db=src, benchmark_root=tmp_path / "bench", out=lambda s: None)
    summary = run_benchmark(registry=reg, **kw)
    assert summary.executed == 2
    assert json.loads((tmp_path / "bench/scale-80/FREEZE.json").read_text(encoding="utf-8"))["n_tools"] == 80
    with pytest.raises(SystemExit) as exc:  # same experiment id, different catalogue
        run_benchmark(registry=default_registry, **{**kw, "router_factory": lambda: HybridToolRouter(docs_from_registry(default_registry), HashEmbedder(), cache_dir=None)})
    assert "n_tools" in str(exc.value)


# ---------------------------------------------------------------- scaling report
def write_trace(folder, config, task, passed, total, peak, schema, root_ok=True, turns=3):
    folder.mkdir(parents=True, exist_ok=True)
    trace = {"config": config, "task_id": task, "repetition": 0, "total_tokens": total, "input_tokens": total - 20,
             "peak_context_tokens": peak, "llm_turns": turns, "tool_calls_count": 2, "discover_tools_calls": 0,
             "discovery_miss": False, "wrong_tool_calls": 0, "tool_arg_errors": 0, "first_try_tool_selection_accuracy": 1.0,
             "wall_clock_sec": 1.0, "turns": [{"tool_schema_tokens_est": schema, "tool_calls": []}],
             "meta": {"stop_reason": "final_answer", "grade": {"passed": passed, "failures": [], "root_cause_match": root_ok}}}
    (folder / f"{config}__{task}__rep0.json").write_text(json.dumps(trace), encoding="utf-8")


def build_two_sizes(tmp_path):
    for exp, n_tools, mono_schema, mono_total, mono_pass in (("v1", 42, 9000, 60000, True), ("scale-120", 120, 26000, 160000, False)):
        root = tmp_path / exp
        root.mkdir(parents=True)
        (root / "FREEZE.json").write_text(json.dumps({"n_tools": n_tools}), encoding="utf-8")
        for task in ("T1", "T2", "T3", "T4"):
            write_trace(root / "traces", "monolith", task, mono_pass or task == "T1", mono_total, 20000, mono_schema)
            write_trace(root / "traces", "jit_router", task, True, 12000, 3500, 1300)
    return tmp_path


def test_scaling_report_reads_sizes_from_the_freeze_files_and_computes_per_size_comparisons(tmp_path):
    df = load_all(build_two_sizes(tmp_path), ["scale-120", "v1"])
    assert sorted(df["n_tools"].unique()) == [42, 120]
    table = scaling_table(df)
    mono = table[table.config == "monolith"].set_index("n_tools")
    assert mono.loc[42, "pass_rate"] == 1.0 and mono.loc[120, "pass_rate"] == 0.25
    assert mono.loc[120, "mean_schema_tokens_per_turn"] == 26000
    head = headline_by_size(df).set_index("n_tools")
    assert head.loc[42, "pass_diff"] == pytest.approx(0.0) and head.loc[120, "pass_diff"] == pytest.approx(0.75)
    assert head.loc[42, "token_ratio"] == pytest.approx(0.2) and head.loc[120, "token_ratio"] == pytest.approx(0.075)


def test_scaling_markdown_states_the_trend_and_warns_about_uneven_task_sets(tmp_path):
    root = build_two_sizes(tmp_path)
    (root / "scale-120/traces/monolith__T4__rep0.json").unlink()
    (root / "scale-120/traces/jit_router__T4__rep0.json").unlink()
    text, _, _ = build_markdown(load_all(root, ["v1", "scale-120"]))
    assert "## What changes as the catalogue grows" in text and "9,000 -> 26,000" in text
    assert "different numbers of tasks" in text and "## Caveats" in text


def test_missing_freeze_file_is_a_clear_error(tmp_path):
    (tmp_path / "old" / "traces").mkdir(parents=True)
    with pytest.raises(SystemExit):
        load_all(tmp_path, ["old"])


def test_an_experiment_without_a_freeze_file_can_be_given_its_size_explicitly(tmp_path, capsys):
    root = build_two_sizes(tmp_path)
    (root / "v1" / "FREEZE.json").unlink()  # v1 ran before the freeze check existed
    with pytest.raises(SystemExit) as exc:
        load_all(root, ["v1", "scale-120"])
    assert "v1:42" in str(exc.value)  # the error tells you exactly what to type
    df = load_all(root, ["v1:42", "scale-120"])
    assert sorted(df["n_tools"].unique()) == [42, 120]
    assert "no FREEZE.json" in capsys.readouterr().out


def test_an_explicit_size_that_contradicts_the_freeze_file_is_refused(tmp_path):
    root = build_two_sizes(tmp_path)
    with pytest.raises(SystemExit) as exc:
        load_all(root, ["v1:80"])  # FREEZE.json says 42
    assert "says 42" in str(exc.value)


def test_a_misspelt_experiment_name_lists_the_ones_that_exist(tmp_path):
    root = build_two_sizes(tmp_path)
    with pytest.raises(SystemExit) as exc:
        load_all(root, ["v-1"])
    assert "scale-120" in str(exc.value) and "v1" in str(exc.value)