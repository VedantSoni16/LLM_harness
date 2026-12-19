import json
from dataclasses import dataclass, field

import pytest

from src.harness.llm import FakeLLM, fake_response
from src.harness.monolith import run_monolith
from src.harness.prompts import (
    SYSTEM_PROMPT_VERSION,
    build_system_prompt,
    codes_from,
    get_root_cause_codes,
    prompt_fingerprint,
)
from src.tools.registry import ToolRegistry, make_envelope, register_tool
from typing import Literal


@dataclass
class Task:
    task_id: str = "T1"
    prompt: str = "Investigate strategy X."
    gold_tools: list = field(default_factory=lambda: ["add_numbers"])


def make_registry():
    reg = ToolRegistry()

    @register_tool(domain="test", examples=["add"], registry=reg)
    def add_numbers(a: int, b: int) -> dict:
        """Add two integers."""
        return make_envelope({"sum": a + b}, n=2)

    @register_tool(domain="test", examples=["other"], registry=reg)
    def other_tool(x: int) -> dict:
        """Something else."""
        return make_envelope({"x": x})

    return reg


CODES = ["TOXIC_ADVERSE_SELECTION", "NO_FAULT_FOUND"]


def script():
    return [fake_response(tool_calls=[("add_numbers", {"a": 1, "b": 2})], input_tokens=300, output_tokens=10),
            fake_response("fine\nROOT_CAUSE: NO_FAULT_FOUND", input_tokens=450, output_tokens=30)]


def go(tmp_path, offload, llm=None, **kw):
    llm = llm or FakeLLM(script())
    out = run_monolith(Task(), llm, make_registry(), offload=offload, workspace_root=tmp_path / "ws",
                       trace_dir=tmp_path / "traces", system_prompt=build_system_prompt(CODES), **kw)
    return out, llm


def test_monolith_binds_every_tool_and_has_no_scratchpad(tmp_path):
    out, llm = go(tmp_path, offload=False)
    assert llm.calls[0]["tool_names"] == ["add_numbers", "other_tool"]
    m = out.metrics
    assert m["config"] == "monolith" and out.stop_reason == "final_answer"
    assert m["total_tokens"] == 300 + 10 + 450 + 30 and m["peak_context_tokens"] == 450
    assert m["discovery_miss"] is False  # everything is visible from turn 1
    assert m["meta"]["offload_enabled"] is False and m["meta"]["bound_tool_count"] == 2


def test_monolith_offload_adds_only_the_scratchpad_tool(tmp_path):
    out, llm = go(tmp_path, offload=True)
    assert llm.calls[0]["tool_names"] == ["add_numbers", "other_tool", "read_scratchpad"]
    m = out.metrics
    assert m["config"] == "monolith_offload" and m["meta"]["offload_enabled"] is True
    assert m["tool_calls_count"] == 1  # the scratchpad being available does not count as a call


def test_both_configs_use_the_identical_system_prompt_and_record_its_fingerprint(tmp_path):
    a, llm_a = go(tmp_path / "a", offload=False)
    b, llm_b = go(tmp_path / "b", offload=True)
    assert llm_a.calls[0]["system"] == llm_b.calls[0]["system"]
    meta_a, meta_b = a.metrics["meta"], b.metrics["meta"]
    assert meta_a["system_prompt_sha"] == meta_b["system_prompt_sha"] == prompt_fingerprint(llm_a.calls[0]["system"])
    assert meta_a["system_prompt_version"] == SYSTEM_PROMPT_VERSION


def test_trace_file_is_saved_with_grade_slots_empty_and_final_answer_present(tmp_path):
    out, _ = go(tmp_path, offload=False, repetition=2)
    path = out.tracer.save()
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert path.name == "monolith__T1__rep2.json"
    assert saved["final_answer"].endswith("NO_FAULT_FOUND")
    assert saved["db_assertion_passed"] is None and saved["meta"]["stop_reason"] == "final_answer"


def test_max_turns_is_applied_and_recorded(tmp_path):
    llm = FakeLLM([fake_response(tool_calls=[("add_numbers", {"a": 1, "b": 1})]) for _ in range(5)])
    out, _ = go(tmp_path, offload=False, llm=llm, max_turns=2)
    assert out.stop_reason == "max_turns" and out.metrics["llm_turns"] == 2 and out.metrics["meta"]["max_turns"] == 2


# ---------------------------------------------------------------- prompt
def test_prompt_lists_every_root_cause_code_and_demands_the_answer_format():
    prompt = build_system_prompt(CODES)
    assert all(c in prompt for c in CODES)
    for line in ("ROOT_CAUSE:", "CONFIDENCE:", "SUMMARY:"):
        assert line in prompt
    with pytest.raises(ValueError):
        build_system_prompt([])


def test_codes_can_be_read_from_an_enum_or_a_literal():
    from enum import Enum

    class E(str, Enum):
        A = "ALPHA"
        B = "BETA"

    assert codes_from(E) == ["ALPHA", "BETA"]
    assert codes_from(Literal["X", "Y"]) == ["X", "Y"]
    with pytest.raises(TypeError):
        codes_from(int)


def test_real_root_cause_codes_load_from_ground_truth():
    codes = get_root_cause_codes()
    assert codes and all(isinstance(c, str) and c for c in codes)
    assert all(c in build_system_prompt() for c in codes)