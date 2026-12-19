"""Loop, toolbox and read_scratchpad tests. FakeLLM only; an isolated ToolRegistry with dummy tools,
so no database is touched."""

import json

import pytest

from src.harness.agent_loop import run_agent
from src.harness.llm import FakeLLM, QuotaExhausted, fake_response
from src.harness.toolbox import MAX_READ_CHARS, ToolBox, flatten_schema, make_read_scratchpad
from src.harness.tracer import RunTracer
from src.tools.registry import RuntimeConfig, ToolRegistry, make_envelope, register_tool


def make_registry():
    reg = ToolRegistry()

    @register_tool(domain="test", examples=["add numbers"], registry=reg)
    def add_numbers(a: int, b: int) -> dict:
        """Add two integers."""
        return make_envelope({"sum": a + b}, n=2)

    @register_tool(domain="test", examples=["big output"], registry=reg)
    def big_output(rows: int) -> dict:
        """Return many rows."""
        return make_envelope([{"row": i, "text": "x" * 20} for i in range(rows)], n=rows)

    @register_tool(domain="test", examples=["write"], registry=reg, is_write=True)
    def stage_change(note: str) -> dict:
        """Stage a change."""
        return make_envelope({"staged": note})

    return reg


def tracer_for(tmp_path, gold=()):
    return RunTracer("t", "T1", 0, "fake", gold_tools=gold, out_dir=tmp_path)


def run(llm, toolbox, tracer, max_turns=10):
    return run_agent(llm, toolbox, tracer, agent="agent", system_prompt="SYS", user_prompt="task", max_turns=max_turns)


# ---------------------------------------------------------------- toolbox
def test_flatten_schema_converts_openai_style_to_flat_form():
    flat = flatten_schema({"type": "function", "function": {"name": "x", "description": "d", "parameters": {"type": "object"}}})
    assert flat == {"name": "x", "description": "d", "input_schema": {"type": "object"}}


def test_toolbox_binds_every_registry_tool_including_writes_by_default():
    tb = ToolBox(make_registry())
    assert tb.names() == ["add_numbers", "big_output", "stage_change"]
    assert [s["name"] for s in tb.schemas()] == tb.names()
    assert all(set(s) == {"name", "description", "input_schema"} for s in tb.schemas())
    assert tb.schema_tokens_est() > 0


def test_toolbox_rejects_tools_that_are_not_bound_even_if_they_exist():
    tb = ToolBox(make_registry(), tool_names=["add_numbers"])
    res = tb.call("big_output", {"rows": 1})
    assert res["ok"] is False and res["error"]["type"] == "unknown_tool"
    assert tb.call("add_numbers", {"a": 1, "b": 2})["data"] == {"sum": 3}


def test_extra_tool_is_listed_counted_and_callable(tmp_path):
    tb = ToolBox(make_registry(), extra_tools=[make_read_scratchpad(tmp_path)])
    assert "read_scratchpad" in tb.names() and "read_scratchpad" in [s["name"] for s in tb.schemas()]
    bare = ToolBox(make_registry())
    assert tb.schema_tokens_est() > bare.schema_tokens_est()


# ---------------------------------------------------------------- read_scratchpad
def test_scratchpad_pages_through_a_file_and_reports_has_more(tmp_path):
    f = tmp_path / "call_0001.json"
    f.write_text("a" * 100 + "b" * 100, encoding="utf-8")
    handler = make_read_scratchpad(tmp_path).handler
    first = handler({"path": str(f), "max_chars": 120})
    assert first["ok"] and first["data"]["returned_chars"] == 120 and first["data"]["has_more"] is True
    assert first["data"]["total_chars"] == 200
    second = handler({"path": str(f), "offset": 120, "max_chars": 120})
    assert second["data"]["content"] == "b" * 80 and second["data"]["has_more"] is False


def test_scratchpad_caps_chunk_size_and_accepts_bare_filename_and_float_args(tmp_path):
    f = tmp_path / "call_0002.json"
    f.write_text("z" * (MAX_READ_CHARS + 500), encoding="utf-8")
    handler = make_read_scratchpad(tmp_path).handler
    out = handler({"path": "call_0002.json", "max_chars": 99999.0, "offset": 0.0})  # models often send floats
    assert out["ok"] and out["data"]["returned_chars"] == MAX_READ_CHARS


def test_scratchpad_refuses_files_outside_the_run_folder_and_bad_args(tmp_path):
    base = tmp_path / "run"
    base.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("nope", encoding="utf-8")
    handler = make_read_scratchpad(base).handler
    assert handler({"path": str(secret)})["error"]["type"] == "not_found"
    assert handler({"path": str(base / ".." / "secret.txt")})["error"]["type"] == "not_found"
    assert handler({"path": ""})["error"]["type"] == "arg_validation"
    assert handler({"path": "x", "offset": -1})["error"]["type"] == "arg_validation"
    assert handler({"path": "x", "offset": "abc"})["error"]["type"] == "arg_validation"


# ---------------------------------------------------------------- agent loop
def test_final_answer_on_first_turn(tmp_path):
    llm = FakeLLM([fake_response("all good\nROOT_CAUSE: NO_FAULT_FOUND", input_tokens=500, output_tokens=20)])
    tr = tracer_for(tmp_path)
    res = run(llm, ToolBox(make_registry()), tr)
    assert res.stop_reason == "final_answer" and res.turns == 1 and "ROOT_CAUSE" in res.final_text
    assert tr.finalize()["total_tokens"] == 520
    assert llm.calls[0]["system"] == "SYS" and len(llm.calls[0]["tool_names"]) == 3


def test_tool_call_result_is_fed_back_and_traced(tmp_path):
    llm = FakeLLM([
        fake_response(tool_calls=[("add_numbers", {"a": 2, "b": 3})], input_tokens=400),
        fake_response("done", input_tokens=700),
    ])
    tr = tracer_for(tmp_path, gold=["add_numbers"])
    res = run(llm, ToolBox(make_registry()), tr)
    assert res.stop_reason == "final_answer" and res.turns == 2
    second_call_messages = llm.calls[1]["messages"]
    assert [m["role"] for m in second_call_messages] == ["user", "assistant", "tool"]
    assert second_call_messages[2]["result"]["data"] == {"sum": 5}
    m = tr.finalize()
    assert m["tool_calls_count"] == 1 and m["wrong_tool_calls"] == 0
    assert m["first_try_tool_selection_accuracy"] == 1.0 and m["peak_context_tokens"] == 700


def test_parallel_tool_calls_in_one_turn_are_all_executed(tmp_path):
    llm = FakeLLM([
        fake_response(tool_calls=[("add_numbers", {"a": 1, "b": 1}), ("add_numbers", {"a": 2, "b": 2})]),
        fake_response("done"),
    ])
    run(llm, ToolBox(make_registry()), tracer_for(tmp_path))
    tool_msgs = [m for m in llm.calls[1]["messages"] if m["role"] == "tool"]
    assert [m["result"]["data"]["sum"] for m in tool_msgs] == [2, 4]


def test_calling_an_unavailable_tool_is_an_error_the_agent_can_recover_from(tmp_path):
    llm = FakeLLM([fake_response(tool_calls=[("made_up_tool", {})]), fake_response("recovered")])
    tr = tracer_for(tmp_path, gold=["add_numbers"])
    res = run(llm, ToolBox(make_registry()), tr)
    assert res.stop_reason == "final_answer"
    tool_msg = llm.calls[1]["messages"][-1]
    assert tool_msg["result"]["error"]["type"] == "unknown_tool"
    assert tr.finalize()["wrong_tool_calls"] >= 1


def test_registry_argument_errors_are_counted_by_the_tracer(tmp_path):
    # If this fails, your registry's error shape differs from {"ok": False, "error": {"type": "arg_validation"}}:
    # adapt RunTracer.record_tool_result (one place), not the loop.
    llm = FakeLLM([fake_response(tool_calls=[("add_numbers", {"a": "not a number"})]), fake_response("ok")])
    tr = tracer_for(tmp_path)
    run(llm, ToolBox(make_registry()), tr)
    assert tr.finalize()["tool_arg_errors"] == 1


def test_max_turns_stops_a_runaway_agent(tmp_path):
    llm = FakeLLM([fake_response(tool_calls=[("add_numbers", {"a": 1, "b": 1})]) for _ in range(10)])
    res = run(llm, ToolBox(make_registry()), tracer_for(tmp_path), max_turns=3)
    assert res.stop_reason == "max_turns" and res.turns == 3 and len(llm.calls) == 3


def test_empty_reply_is_reported_as_empty_response(tmp_path):
    res = run(FakeLLM([fake_response("")]), ToolBox(make_registry()), tracer_for(tmp_path))
    assert res.stop_reason == "empty_response"


def test_llm_error_is_recorded_but_quota_exhaustion_propagates(tmp_path):
    class Boom:
        model_name = "boom"

        def __init__(self, exc):
            self.exc = exc

        def generate(self, *a):
            raise self.exc

    tr = tracer_for(tmp_path)
    res = run(Boom(RuntimeError("HTTP 400")), ToolBox(make_registry()), tr)
    assert res.stop_reason == "llm_error" and tr.finalize()["failures"][0]["type"] == "RuntimeError"
    with pytest.raises(QuotaExhausted):
        run(Boom(QuotaExhausted("cap")), ToolBox(make_registry()), tracer_for(tmp_path))


# ---------------------------------------------------------------- offloading end to end through the loop
def find_path(obj):
    """Locate the scratchpad path inside an offloaded result, wherever the registry puts it."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "path" and isinstance(v, str):
                return v
            found = find_path(v)
            if found:
                return found
    elif isinstance(obj, list):
        for v in obj:
            found = find_path(v)
            if found:
                return found
    return None


def test_offloaded_output_can_be_read_back_with_read_scratchpad(tmp_path):
    reg = make_registry()
    reg.set_runtime_config(RuntimeConfig(offload_enabled=True, run_id="r1", workspace_dir=tmp_path))
    tb = ToolBox(reg, extra_tools=[make_read_scratchpad(tmp_path / "r1")])

    def read_it(system, messages, tools):
        path = find_path(messages[-1]["result"])
        assert path, f"offloaded result has no path: {messages[-1]['result']}"
        return fake_response(tool_calls=[("read_scratchpad", {"path": path, "max_chars": 200})])

    llm = FakeLLM([fake_response(tool_calls=[("big_output", {"rows": 200})]), read_it, fake_response("read it")])
    res = run(llm, tb, tracer_for(tmp_path))
    assert res.stop_reason == "final_answer"
    big = llm.calls[1]["messages"][-1]["result"]
    assert len(json.dumps(big)) < 2000  # the context got a small stub, not 200 rows
    chunk = llm.calls[2]["messages"][-1]["result"]
    assert chunk["ok"] and chunk["data"]["returned_chars"] == 200 and chunk["data"]["has_more"] is True


def test_without_offloading_the_raw_output_stays_in_the_context(tmp_path):
    reg = make_registry()
    reg.set_runtime_config(RuntimeConfig(offload_enabled=False, run_id="r2", workspace_dir=tmp_path))
    llm = FakeLLM([fake_response(tool_calls=[("big_output", {"rows": 200})]), fake_response("done")])
    run(llm, ToolBox(reg), tracer_for(tmp_path))
    result = llm.calls[1]["messages"][-1]["result"]
    assert len(result["data"]) == 200 and not list(tmp_path.rglob("*.json"))