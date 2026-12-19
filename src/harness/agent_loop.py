"""The ReAct loop shared by every configuration.

One loop for all: monolith, monolith_offload and (later) the JIT configurations differ only in the
ToolBox they pass in and in the runtime config of the registry. Keeping the loop identical is what
makes the comparison fair.

Each turn: ask the model -> record the turn -> if it requested tools, run them and feed the results
back -> repeat. It stops on a final answer (a reply with no tool calls) or after max_turns.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol, Sequence

from src.harness.llm import LLMClient, QuotaExhausted, assistant_message, tool_message, user_message
from src.harness.toolbox import ToolBox
from src.harness.tracer import RunTracer

DEFAULT_MAX_TURNS = 25  # identical for every configuration; recorded in every trace


class TaskLike(Protocol):
    task_id: str
    prompt: str
    gold_tools: Sequence[str]


@dataclass
class AgentResult:
    final_text: str
    stop_reason: str  # final_answer | empty_response | max_turns | llm_error
    turns: int


@dataclass
class RunOutcome:
    tracer: RunTracer
    final_text: str
    stop_reason: str

    @property
    def metrics(self) -> dict:
        return self.tracer.finalize()


def run_agent(
    llm: LLMClient,
    toolbox: ToolBox,
    tracer: RunTracer,
    *,
    agent: str,
    system_prompt: str,
    user_prompt: str,
    max_turns: int = DEFAULT_MAX_TURNS,
    clock=time.perf_counter,
) -> AgentResult:
    messages = [user_message(user_prompt)]
    last_text = ""

    for turn in range(1, max_turns + 1):
        tools = toolbox.schemas()
        tracer.note_visible_tools(toolbox.names())

        started = clock()
        try:
            response = llm.generate(system_prompt, messages, tools)
        except QuotaExhausted:
            raise  # not a failed run: the runner must stop, and this run must be repeated later
        except Exception as exc:
            tracer.record_failure(agent, exc)
            return AgentResult(last_text, "llm_error", turn - 1)

        tracer.record_turn(
            agent,
            response.usage,
            tool_schema_tokens_est=toolbox.schema_tokens_est(),
            active_tool_count=len(tools),
            tool_calls=response.tool_calls,
            latency_sec=clock() - started,
        )
        last_text = response.text
        messages.append(assistant_message(response))

        if not response.tool_calls:
            return AgentResult(response.text, "final_answer" if response.text.strip() else "empty_response", turn)

        for call in response.tool_calls:
            result = toolbox.call(call.name, call.args)
            tracer.record_tool_result(agent, call.name, result)
            messages.append(tool_message(call.name, result, call.id))

    return AgentResult(last_text, "max_turns", max_turns)