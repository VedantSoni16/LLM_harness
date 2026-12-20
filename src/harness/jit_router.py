"""Architecture 2: single agent with just-in-time tool binding, plus its oracle ablation.

  jit_router         starts with only discover_tools (+ read_scratchpad); the hybrid retriever binds the
                     top-k tools per discovery; active set capped with LRU eviction; offloading ON.
  jit_router_oracle  same, except the task's gold tools are bound from turn 1 and there is no discovery.
                     It is the upper bound that separates retrieval failures from reasoning failures.

Ablation chain (each step changes one thing):
  monolith -> monolith_offload      : + offloading
  monolith_offload -> oracle        : + a small, correct toolset (no retrieval needed)
  oracle -> jit_router              : + having to find the tools through retrieval
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from src.harness.agent_loop import DEFAULT_MAX_TURNS, RunOutcome, TaskLike, run_agent
from src.harness.jit_toolbox import DEFAULT_MAX_ACTIVE, DEFAULT_TOP_K, JITToolBox
from src.harness.llm import LLMClient
from src.harness.prompts import SYSTEM_PROMPT_VERSION, build_system_prompt, prompt_fingerprint
from src.harness.toolbox import ExtraTool, ToolBox, make_read_scratchpad
from src.harness.tracer import DEFAULT_TRACE_DIR, RunTracer
from src.tools.registry import RuntimeConfig


def _run(
    config_name: str,
    task: TaskLike,
    llm: LLMClient,
    registry,
    build_toolbox: Callable[[ExtraTool], ToolBox],
    *,
    repetition: int,
    workspace_root: Path | str,
    trace_dir: Path | str,
    max_turns: int,
    system_prompt: str | None,
    meta: dict,
) -> RunOutcome:
    run_id = f"{config_name}__{task.task_id}__rep{repetition}"
    workspace_root = Path(workspace_root)
    system_prompt = system_prompt or build_system_prompt()

    registry.set_runtime_config(RuntimeConfig(offload_enabled=True, run_id=run_id, workspace_dir=workspace_root))
    toolbox = build_toolbox(make_read_scratchpad(workspace_root / run_id))

    tracer = RunTracer(
        config_name, task.task_id, repetition, llm.model_name, gold_tools=task.gold_tools, out_dir=trace_dir
    )
    tracer.meta.update(
        {
            "system_prompt_version": SYSTEM_PROMPT_VERSION,
            "system_prompt_sha": prompt_fingerprint(system_prompt),
            "max_turns": max_turns,
            "offload_enabled": True,
            **meta,
        }
    )

    result = run_agent(
        llm, toolbox, tracer, agent="agent", system_prompt=system_prompt, user_prompt=task.prompt, max_turns=max_turns
    )
    tracer.set_final_answer(result.final_text)
    tracer.meta["stop_reason"] = result.stop_reason
    if isinstance(toolbox, JITToolBox):
        tracer.meta["discover_log"] = toolbox.discover_log
        tracer.meta["evictions"] = toolbox.evictions
        tracer.meta["final_bound_tools"] = sorted(toolbox._staged)
    return RunOutcome(tracer=tracer, final_text=result.final_text, stop_reason=result.stop_reason)


def run_jit_router(
    task: TaskLike,
    llm: LLMClient,
    registry,
    router,
    *,
    repetition: int = 0,
    workspace_root: Path | str = "workspace",
    trace_dir: Path | str = DEFAULT_TRACE_DIR,
    max_turns: int = DEFAULT_MAX_TURNS,
    system_prompt: str | None = None,
    top_k: int = DEFAULT_TOP_K,
    max_active: int = DEFAULT_MAX_ACTIVE,
) -> RunOutcome:
    return _run(
        "jit_router",
        task,
        llm,
        registry,
        lambda scratchpad: JITToolBox(registry, router, top_k=top_k, max_active=max_active, extra_tools=[scratchpad]),
        repetition=repetition,
        workspace_root=workspace_root,
        trace_dir=trace_dir,
        max_turns=max_turns,
        system_prompt=system_prompt,
        meta={
            "top_k": top_k,
            "active_cap": max_active,
            "retriever_model": getattr(getattr(router, "embedder", None), "model_name", None),
        },
    )


def run_jit_router_oracle(
    task: TaskLike,
    llm: LLMClient,
    registry,
    *,
    repetition: int = 0,
    workspace_root: Path | str = "workspace",
    trace_dir: Path | str = DEFAULT_TRACE_DIR,
    max_turns: int = DEFAULT_MAX_TURNS,
    system_prompt: str | None = None,
) -> RunOutcome:
    gold = sorted(set(task.gold_tools))
    if not gold:
        raise ValueError(f"Task {task.task_id!r} has no gold_tools; the oracle needs them.")
    unknown = [g for g in gold if registry.get_tool(g) is None]
    if unknown:
        raise ValueError(f"gold_tools not in the registry: {unknown}")
    return _run(
        "jit_router_oracle",
        task,
        llm,
        registry,
        lambda scratchpad: ToolBox(registry, tool_names=gold, extra_tools=[scratchpad]),
        repetition=repetition,
        workspace_root=workspace_root,
        trace_dir=trace_dir,
        max_turns=max_turns,
        system_prompt=system_prompt,
        meta={"oracle_tools": gold},
    )