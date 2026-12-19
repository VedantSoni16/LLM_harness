import json

import pytest

from src.harness.llm import ToolCall, Usage
from src.harness.tracer import RunTracer

GOLD = {"compute_implementation_shortfall", "check_corporate_action_calendar", "get_feature_drift_psi"}


def call(name, **args):
    return ToolCall(name, args)


def build_multi_agent_trace(tmp_path, clock=None):
    """orchestrator -> two workers -> orchestrator, with hand-picked token counts."""
    kwargs = {"clock": clock} if clock else {}
    t = RunTracer("jit_subagents", "T1", 0, "m", gold_tools=GOLD, out_dir=tmp_path, **kwargs)
    t.note_visible_tools(["delegate_subtask"])
    t.record_turn("orchestrator", Usage(1000, 50, 0), tool_schema_tokens_est=80, active_tool_count=1,
                  tool_calls=[call("delegate_subtask", goal="a"), call("delegate_subtask", goal="b")], latency_sec=1.0)
    t.note_visible_tools(["compute_implementation_shortfall"])
    t.record_turn("worker_a", Usage(3000, 100, 20), tool_schema_tokens_est=900, active_tool_count=3,
                  tool_calls=[call("compute_implementation_shortfall", strategy_id="S")], latency_sec=2.0)
    t.note_visible_tools(["check_corporate_action_calendar"])
    t.record_turn("worker_b", Usage(2500, 80, 0), tool_schema_tokens_est=900, active_tool_count=3,
                  tool_calls=[call("check_corporate_action_calendar", symbol="X")], latency_sec=2.0)
    t.record_turn("orchestrator", Usage(1800, 200, 10), tool_schema_tokens_est=80, active_tool_count=1,
                  tool_calls=[], latency_sec=1.5)
    return t


def test_totals_peak_and_per_agent_breakdown_from_a_multi_agent_trace(tmp_path):
    m = build_multi_agent_trace(tmp_path).finalize()
    assert m["input_tokens"] == 1000 + 3000 + 2500 + 1800
    assert m["output_tokens"] == 50 + 100 + 80 + 200
    assert m["thinking_tokens"] == 30
    assert m["total_tokens"] == 8300 + 430 + 30  # thinking is counted in the total
    assert m["peak_context_tokens"] == 3000  # largest single call by any single agent
    assert m["llm_turns"] == 4
    assert m["tool_calls_count"] == 4 and m["domain_tool_calls"] == 2
    orch = m["per_agent"]["orchestrator"]
    assert orch["input_tokens"] == 2800 and orch["peak_context_tokens"] == 1800 and orch["turns"] == 2
    assert m["per_agent"]["worker_a"]["total_tokens"] == 3120
    assert sum(a["total_tokens"] for a in m["per_agent"].values()) == m["total_tokens"]


def test_gold_tool_metrics_and_discovery_miss(tmp_path):
    m = build_multi_agent_trace(tmp_path).finalize()
    assert m["discovery_miss"] is True and m["missing_gold_tools"] == ["get_feature_drift_psi"]
    assert m["first_try_tool_selection_accuracy"] == 1.0
    assert m["gold_tool_coverage"] == pytest.approx(2 / 3)
    assert m["wrong_tool_calls"] == 0


def test_no_discovery_miss_when_every_gold_tool_was_visible(tmp_path):
    t = RunTracer("monolith", "T1", 0, "m", gold_tools=GOLD, out_dir=tmp_path)
    t.note_visible_tools(GOLD | {"other_tool"})  # monolith: everything is bound from the start
    assert t.finalize()["discovery_miss"] is False


def test_wrong_calls_arg_errors_and_unknown_tools_are_counted(tmp_path):
    t = RunTracer("jit_router", "T1", 0, "m", gold_tools=GOLD, out_dir=tmp_path)
    t.record_turn("agent", Usage(100, 10, 0), tool_schema_tokens_est=10, active_tool_count=2,
                  tool_calls=[call("rank_strategies_by_slippage"), call("discover_tools", query="x")], latency_sec=0.1)
    t.record_tool_result("agent", "rank_strategies_by_slippage", {"ok": False, "error": {"type": "arg_validation", "message": "m"}})
    t.record_tool_result("agent", "made_up_tool", {"ok": False, "error": {"type": "unknown_tool", "message": "m"}})
    t.record_tool_result("agent", "discover_tools", {"ok": True})
    m = t.finalize()
    assert m["tool_arg_errors"] == 1
    assert m["wrong_tool_calls"] == 2  # one off-gold domain call + one unknown-tool error
    assert m["first_try_tool_selection_accuracy"] == 0.0  # first domain call was not a gold tool
    assert m["discover_tools_calls"] == 1 and m["domain_tool_calls"] == 1  # meta tool is not a domain call


def test_without_a_gold_set_gold_metrics_are_none(tmp_path):
    t = RunTracer("monolith", "T1", 0, "m", out_dir=tmp_path)
    m = t.finalize()
    assert m["wrong_tool_calls"] is None and m["first_try_tool_selection_accuracy"] is None
    assert m["discovery_miss"] is False and m["total_tokens"] == 0 and m["peak_context_tokens"] == 0


def test_wall_clock_failures_grades_and_saved_json(tmp_path):
    ticks = iter([100.0, 107.5])
    t = build_multi_agent_trace(tmp_path, clock=lambda: next(ticks))
    t.record_failure("worker_a", RuntimeError("boom"))
    t.set_final_answer("no fault found")
    path = t.save()
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert path.name == "jit_subagents__T1__rep0.json"
    assert saved["wall_clock_sec"] == 7.5
    assert saved["failures"][0]["type"] == "RuntimeError"
    assert saved["final_answer"] == "no fault found"
    assert saved["db_assertion_passed"] is None and saved["root_cause_match"] is None  # filled by the eval later
    t.set_grades(True, False)
    assert (t.db_assertion_passed, t.root_cause_match) == (True, False)