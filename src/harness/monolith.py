"""Architecture 1: all 42 tools bound on every turn, single agent.

  monolith          offloading OFF: raw tool outputs stay in the conversation history.
  monolith_offload  offloading ON : big outputs go to workspace/<run_id>/ and the agent gets a
                    preview + path, plus the read_scratchpad tool to read them in pieces.

The two differ ONLY in that one switch (and the extra read_scratchpad tool it requires). That is the
point of the pair: it isolates the effect of offloading from the effect of retrieval.
"""

from __future__ import annotations

from pathlib import Path

from src.harness.agent_loop import DEFAULT_MAX_TURNS, RunOutcome, TaskLike, run_agent
from src.harness.llm import LLMClient
from src.harness.prompts import SYSTEM_PROMPT_VERSION, build_system_prompt, prompt_fingerprint
from src.harness.toolbox import ToolBox, make_read_scratchpad
from src.harness.tracer import DEFAULT_TRACE_DIR, RunTracer
from src.tools.registry import RuntimeConfig


def run_monolith(
    task: TaskLike,
    llm: LLMClient,
    registry,
    *,
    offload: bool,
    repetition: int = 0,
    workspace_root: Path | str = "workspace",
    trace_dir: Path | str = DEFAULT_TRACE_DIR,
    max_turns: int = DEFAULT_MAX_TURNS,
    system_prompt: str | None = None,
) -> RunOutcome:
    config_name = "monolith_offload" if offload else "monolith"
    run_id = f"{config_name}__{task.task_id}__rep{repetition}"
    workspace_root = Path(workspace_root)
    system_prompt = system_prompt or build_system_prompt()

    # Offloading is a per-run runtime setting on the registry, nothing else changes.
    registry.set_runtime_config(
        RuntimeConfig(offload_enabled=offload, run_id=run_id, workspace_dir=workspace_root)
    )
    extras = [make_read_scratchpad(workspace_root / run_id)] if offload else []
    toolbox = ToolBox(registry, tool_names=None, extra_tools=extras)  # None = every registered tool

    tracer = RunTracer(
        config_name, task.task_id, repetition, llm.model_name, gold_tools=task.gold_tools, out_dir=trace_dir
    )
    tracer.meta.update(
        {
            "system_prompt_version": SYSTEM_PROMPT_VERSION,
            "system_prompt_sha": prompt_fingerprint(system_prompt),
            "max_turns": max_turns,
            "offload_enabled": offload,
            "bound_tool_count": len(toolbox.names()),
        }
    )

    result = run_agent(
        llm,
        toolbox,
        tracer,
        agent="agent",
        system_prompt=system_prompt,
        user_prompt=task.prompt,
        max_turns=max_turns,
    )
    tracer.set_final_answer(result.final_text)
    tracer.meta["stop_reason"] = result.stop_reason
    return RunOutcome(tracer=tracer, final_text=result.final_text, stop_reason=result.stop_reason)