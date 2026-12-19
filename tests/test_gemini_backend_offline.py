"""Builds real google-genai objects without any network call, to catch SDK-shape mistakes early.
Skipped automatically if google-genai is not installed."""

import pytest

pytest.importorskip("google.genai")
from google.genai import types  # noqa: E402

from src.harness.llm import GeminiBackend, LLMConfig, ToolCall, assistant_message, tool_message, user_message  # noqa: E402

CONFIG = LLMConfig(model="test-model", thinking_budget=0)


class RecordingClient:
    """Stands in for genai.Client: records the request, returns a canned response."""

    def __init__(self, response):
        self.response = response
        self.request = None
        self.models = self

    def generate_content(self, *, model, contents, config):
        self.request = {"model": model, "contents": contents, "config": config}
        return self.response


def make_response(parts, prompt=120, cand=15, thoughts=7):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts), finish_reason="STOP")],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt, candidates_token_count=cand, thoughts_token_count=thoughts
        ),
    )


TOOLS = [
    {
        "name": "compute_implementation_shortfall",
        "description": "IS in bps.",
        "input_schema": {
            "type": "object",
            "properties": {
                "strategy_id": {"type": "string", "description": "id"},
                "symbol": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
            },
            "required": ["strategy_id"],
        },
    },
    {"name": "list_active_strategies", "description": "List.", "input_schema": {"type": "object", "properties": {}}},
]


def test_parse_function_call_text_and_provider_usage():
    parts = [
        types.Part.from_text(text="Checking."),
        types.Part.from_function_call(name="compute_implementation_shortfall", args={"strategy_id": "S1", "limit": 30.0}),
    ]
    backend = GeminiBackend(CONFIG, client=RecordingClient(make_response(parts)))
    out = backend.generate_once("sys", [user_message("go")], TOOLS)
    assert out.text == "Checking."
    assert out.tool_calls == [ToolCall("compute_implementation_shortfall", {"strategy_id": "S1", "limit": 30.0}, "call_1")]
    assert (out.usage.input_tokens, out.usage.output_tokens, out.usage.thinking_tokens) == (120, 15, 7)
    assert out.usage.total == 142
    assert out.raw is not None  # provider content kept for replay


def test_thought_parts_are_not_returned_as_answer_text():
    parts = [types.Part(text="private reasoning", thought=True), types.Part.from_text(text="final")]
    out = GeminiBackend(CONFIG, client=RecordingClient(make_response(parts))).generate_once("s", [user_message("x")], [])
    assert out.text == "final"


def test_empty_candidate_list_does_not_crash():
    empty = types.GenerateContentResponse(candidates=[], usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=5))
    out = GeminiBackend(CONFIG, client=RecordingClient(empty)).generate_once("s", [user_message("x")], [])
    assert out.text == "" and out.tool_calls == [] and out.usage.input_tokens == 5


def test_request_building_tools_thinking_and_merged_tool_results():
    client = RecordingClient(make_response([types.Part.from_text(text="ok")]))
    backend = GeminiBackend(CONFIG, client=client)
    first = backend._parse(make_response([
        types.Part.from_function_call(name="a", args={}),
        types.Part.from_function_call(name="b", args={}),
    ]))
    history = [
        user_message("task"),
        assistant_message(first),
        tool_message("a", {"ok": True, "n": 3}),
        tool_message("b", {"ok": True}),  # parallel results must merge into one user turn
    ]
    backend.generate_once("system text", history, TOOLS)
    req = client.request
    roles = [c.role for c in req["contents"]]
    assert roles == ["user", "model", "user"]
    assert len(req["contents"][2].parts) == 2
    cfg = req["config"]
    assert cfg.temperature == 0.0
    assert cfg.thinking_config.thinking_budget == 0
    assert cfg.automatic_function_calling.disable is True
    decls = cfg.tools[0].function_declarations
    assert [d.name for d in decls] == ["compute_implementation_shortfall", "list_active_strategies"]
    assert decls[0].parameters is not None and decls[1].parameters is None  # no-arg tool omits parameters


def test_assistant_message_without_raw_is_rebuilt_from_neutral_fields():
    backend = GeminiBackend(CONFIG, client=RecordingClient(None))
    msgs = [user_message("t"), {"role": "assistant", "text": "hm", "tool_calls": [{"name": "a", "args": {"x": 1}, "id": "c"}], "raw": None}]
    contents = backend._to_contents(msgs)
    assert contents[1].role == "model" and len(contents[1].parts) == 2


def test_no_thinking_config_when_budget_is_none_and_numpy_results_are_serialised():
    import numpy as np

    cfg = LLMConfig(model="m", thinking_budget=None)
    client = RecordingClient(make_response([types.Part.from_text(text="ok")]))
    backend = GeminiBackend(cfg, client=client)
    backend.generate_once("s", [user_message("x"), tool_message("a", {"n": np.int64(4), "v": np.float64(1.5)})], [])
    assert client.request["config"].thinking_config is None