"""JIT toolbox and the jit_router / jit_router_oracle runners. FakeLLM + FakeEmbedder only (offline)."""

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pytest

from src.harness.jit_router import run_jit_router, run_jit_router_oracle
from src.harness.jit_toolbox import JITToolBox
from src.harness.llm import FakeLLM, fake_response
from src.harness.prompts import build_system_prompt
from src.retrieval.hybrid_router import HybridToolRouter, docs_from_registry, tokenize
from src.tools.registry import ToolRegistry, make_envelope, register_tool

CODES = ["NO_FAULT_FOUND", "EXCHANGE_THROTTLE"]


class FakeEmbedder:
    model_name = "fake-bow"

    def _vec(self, text):
        v = np.zeros(64, dtype=np.float32)
        for tok in tokenize(text):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 64] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


def make_registry():
    reg = ToolRegistry()
    specs = [
        ("check_exchange_throttle_events", "rules", "Check exchange throttle windows and message rate limits that rejected orders.", ["did the exchange throttle our orders"]),
        ("get_bid_ask_spread_regime", "l2", "Classify bid ask spread regime wide or narrow quoted spreads for a symbol.", ["were spreads wide"]),
        ("check_corporate_action_calendar", "rules", "List dividends splits bonus corporate actions ex date calendar events.", ["was there a dividend"]),
        ("check_stale_market_data_ticks", "alpha", "Find stale frozen market data ticks and quote feed problems.", ["were prices stale"]),
        ("compute_signal_decay_ic", "alpha", "Information coefficient decay of the alpha signal against forward returns.", ["did the signal decay"]),
        ("compute_implementation_shortfall", "oms", "Implementation shortfall slippage in bps versus arrival price per strategy.", ["how much slippage"]),
    ]
    for name, domain, doc, examples in specs:
        def make(name=name, doc=doc):
            def tool(strategy_id: str = "S") -> dict:
                return make_envelope({"tool": name, "strategy_id": strategy_id}, n=1)
            tool.__name__ = name
            tool.__doc__ = doc
            return tool
        register_tool(domain=domain, examples=examples, registry=reg)(make())

    @register_tool(domain="oms", examples=["raw orders"], registry=reg)
    def big_output(rows: int = 200) -> dict:
        """Return a large table of raw order rows."""
        return make_envelope([{"row": i, "text": "x" * 20} for i in range(rows)], n=rows)

    return reg


class ScriptedRouter:
    """Returns pre-set discovery results, so eviction order is fully deterministic in tests."""

    def __init__(self, results):
        self.results = list(results)

    def discover(self, action_intent, domain=None, entities_involved=(), k=4):
        return self.results.pop(0)


A, B, C, D, E, F = ("check_exchange_throttle_events", "get_bid_ask_spread_regime", "check_corporate_action_calendar",
                    "check_stale_market_data_ticks", "compute_signal_decay_ic", "compute_implementation_shortfall")


def make_router(reg):
    return HybridToolRouter(docs_from_registry(reg), FakeEmbedder(), cache_dir=None)


@dataclass
class Task:
    task_id: str = "T1"
    prompt: str = "Investigate."
    gold_tools: list = field(default_factory=lambda: ["check_exchange_throttle_events"])


def discover(text, **extra):
    return fake_response(tool_calls=[("discover_tools", {"action_intent": text, **extra})])


def run_router(tmp_path, script, task=None, reg=None, **kw):
    reg = reg or make_registry()
    llm = FakeLLM(script)
    out = run_jit_router(task or Task(), llm, reg, make_router(reg), workspace_root=tmp_path / "ws",
                         trace_dir=tmp_path / "tr", system_prompt=build_system_prompt(CODES), **kw)
    return out, llm


# ---------------------------------------------------------------- toolbox
def test_starts_with_only_the_two_harness_tools(tmp_path):
    out, llm = run_router(tmp_path, [fake_response("nothing to do")])
    assert llm.calls[0]["tool_names"] == ["discover_tools", "read_scratchpad"]
    assert out.metrics["config"] == "jit_router"


def test_discovery_binds_tools_for_the_next_turn_and_they_can_be_called(tmp_path):
    out, llm = run_router(tmp_path, [
        discover("did the exchange throttle our orders with a message rate limit"),
        fake_response(tool_calls=[("check_exchange_throttle_events", {"strategy_id": "MOM"})]),
        fake_response("done\nROOT_CAUSE: EXCHANGE_THROTTLE"),
    ])
    second_turn_tools = llm.calls[1]["tool_names"]
    assert "check_exchange_throttle_events" in second_turn_tools
    domain_tools = [t for t in second_turn_tools if t not in ("discover_tools", "read_scratchpad")]
    assert 1 <= len(domain_tools) <= 4  # top_k
    disc = llm.calls[1]["messages"][-1]["result"]
    assert disc["ok"] and disc["data"]["bound_tools"][0]["newly_bound"] is True
    assert llm.calls[2]["messages"][-1]["result"]["data"]["tool"] == "check_exchange_throttle_events"
    m = out.metrics
    assert m["discover_tools_calls"] == 1 and m["discovery_miss"] is False
    assert m["wrong_tool_calls"] == 0 and m["first_try_tool_selection_accuracy"] == 1.0
    assert m["turns"][0]["active_tool_count"] == 2 and m["turns"][1]["active_tool_count"] > 2
    assert m["meta"]["discover_log"][0]["surfaced"] and m["meta"]["top_k"] == 4 and m["meta"]["active_cap"] == 12


def test_discovery_miss_when_a_gold_tool_is_never_surfaced(tmp_path):
    task = Task(gold_tools=["check_exchange_throttle_events", "compute_signal_decay_ic"])
    out, _ = run_router(tmp_path, [
        discover("exchange throttle rate limit"),
        fake_response("answer without the second tool"),
    ], task=task, top_k=1)
    m = out.metrics
    assert m["discovery_miss"] is True and m["missing_gold_tools"] == ["compute_signal_decay_ic"]


def test_calling_a_tool_in_the_same_turn_as_discovery_fails_with_a_helpful_hint(tmp_path):
    out, llm = run_router(tmp_path, [
        fake_response(tool_calls=[("discover_tools", {"action_intent": "exchange throttle"}),
                                  ("check_exchange_throttle_events", {})]),
        fake_response("ok"),
    ])
    results = [m["result"] for m in llm.calls[1]["messages"] if m["role"] == "tool"]
    assert results[0]["ok"] is True
    assert results[1]["error"]["type"] == "unknown_tool" and "discover_tools" in results[1]["error"]["message"]


def test_discover_tools_validates_arguments_and_accepts_a_single_string_entity(tmp_path):
    reg = make_registry()
    box = JITToolBox(reg, make_router(reg))
    assert box.call("discover_tools", {})["error"]["type"] == "arg_validation"
    assert box.call("discover_tools", {"action_intent": "  "})["error"]["type"] == "arg_validation"
    assert box.call("discover_tools", {"action_intent": "x", "domain": 5})["error"]["type"] == "arg_validation"
    assert box.call("discover_tools", {"action_intent": "x", "entities_involved": [1]})["error"]["type"] == "arg_validation"
    assert box.call("discover_tools", {"action_intent": "stale ticks", "entities_involved": "PERSISTENT"})["ok"] is True


def test_staged_tools_are_not_callable_until_the_next_turn():
    reg = make_registry()
    box = JITToolBox(reg, ScriptedRouter([[A, B]]), top_k=2, max_active=3)
    box.call("discover_tools", {"action_intent": "x"})
    assert box.call(A, {})["error"]["type"] == "unknown_tool"  # same turn: not bound yet
    assert A not in box.names()  # still invisible to the agent this turn
    box.advance_turn()
    assert "error" not in box.call(A, {})  # next turn: bound


def test_lru_cap_evicts_the_oldest_unused_tool_first():
    reg = make_registry()
    box = JITToolBox(reg, ScriptedRouter([[A, B], [C, D]]), top_k=2, max_active=3)
    box.call("discover_tools", {"action_intent": "first"})
    second = box.call("discover_tools", {"action_intent": "second"})
    assert second["data"]["unbound_to_make_room"] == [A]  # oldest goes, B, C, D stay
    box.advance_turn()
    domain = [n for n in box.names() if n not in ("discover_tools", "read_scratchpad")]
    assert sorted(domain) == sorted([B, C, D]) and box.evictions == 1


def test_calling_a_tool_refreshes_its_recency_so_it_survives_eviction():
    reg = make_registry()
    box = JITToolBox(reg, ScriptedRouter([[A, B], [C, D], [E, F]]), top_k=2, max_active=3)
    box.call("discover_tools", {"action_intent": "1"})
    box.advance_turn()
    box.call("discover_tools", {"action_intent": "2"})  # staged: B, C, D (A evicted)
    box.advance_turn()
    box.call(B, {})  # B is now the most recently used
    box.call("discover_tools", {"action_intent": "3"})  # would evict the two oldest: C and D, not B
    box.advance_turn()
    domain = sorted(n for n in box.names() if n not in ("discover_tools", "read_scratchpad"))
    assert domain == sorted([B, E, F])


def test_rediscovering_an_already_bound_tool_is_reported_and_refreshes_it():
    reg = make_registry()
    box = JITToolBox(reg, ScriptedRouter([[A, B], [A, C]]), top_k=2, max_active=4)
    box.call("discover_tools", {"action_intent": "1"})
    out = box.call("discover_tools", {"action_intent": "2"})
    flags = {t["name"]: t["newly_bound"] for t in out["data"]["bound_tools"]}
    assert flags == {A: False, C: True}


def test_max_active_below_top_k_is_rejected():
    reg = make_registry()
    with pytest.raises(ValueError):
        JITToolBox(reg, make_router(reg), top_k=4, max_active=3)


def test_schema_token_estimate_grows_as_tools_are_bound():
    reg = make_registry()
    box = JITToolBox(reg, make_router(reg))
    before = box.schema_tokens_est()
    box.call("discover_tools", {"action_intent": "exchange throttle"})
    box.advance_turn()
    assert box.schema_tokens_est() > before > 0


# ---------------------------------------------------------------- oracle
def test_oracle_binds_exactly_the_gold_tools_from_turn_one_without_discovery(tmp_path):
    reg = make_registry()
    llm = FakeLLM([fake_response("done")])
    task = Task(gold_tools=["compute_signal_decay_ic", "check_stale_market_data_ticks"])
    out = run_jit_router_oracle(task, llm, reg, workspace_root=tmp_path / "ws", trace_dir=tmp_path / "tr",
                                system_prompt=build_system_prompt(CODES))
    assert llm.calls[0]["tool_names"] == ["check_stale_market_data_ticks", "compute_signal_decay_ic", "read_scratchpad"]
    m = out.metrics
    assert m["config"] == "jit_router_oracle" and m["discover_tools_calls"] == 0 and m["discovery_miss"] is False
    assert m["meta"]["oracle_tools"] == ["check_stale_market_data_ticks", "compute_signal_decay_ic"]


def test_oracle_requires_valid_gold_tools(tmp_path):
    reg = make_registry()
    kw = dict(workspace_root=tmp_path, trace_dir=tmp_path, system_prompt=build_system_prompt(CODES))
    with pytest.raises(ValueError):
        run_jit_router_oracle(Task(gold_tools=[]), FakeLLM([]), reg, **kw)
    with pytest.raises(ValueError):
        run_jit_router_oracle(Task(gold_tools=["not_a_tool"]), FakeLLM([]), reg, **kw)


# ---------------------------------------------------------------- offloading is ON in both
def find_path(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "path" and isinstance(v, str):
                return v
            hit = find_path(v)
            if hit:
                return hit
    return None


def test_big_outputs_are_offloaded_and_readable_in_both_configs(tmp_path):
    reg = make_registry()
    task = Task(gold_tools=["big_output"])

    def read_it(system, messages, tools):
        path = find_path(messages[-1]["result"])
        assert path, "expected an offloaded result with a path"
        return fake_response(tool_calls=[("read_scratchpad", {"path": path, "max_chars": 100})])

    llm = FakeLLM([fake_response(tool_calls=[("big_output", {"rows": 200})]), read_it, fake_response("read")])
    run_jit_router_oracle(task, llm, reg, workspace_root=tmp_path / "ws", trace_dir=tmp_path / "tr",
                          system_prompt=build_system_prompt(CODES))
    stub = llm.calls[1]["messages"][-1]["result"]
    assert find_path(stub) and len(str(stub)) < 1500  # a small stub, not 200 rows
    assert llm.calls[2]["messages"][-1]["result"]["data"]["returned_chars"] == 100


def test_same_system_prompt_as_the_monolith_configs(tmp_path):
    out, llm = run_router(tmp_path, [fake_response("x")])
    assert llm.calls[0]["system"] == build_system_prompt(CODES)