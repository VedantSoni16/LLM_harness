"""ToolBox whose registry tools change during a run (used by jit_router).

The agent starts with NO domain tools, only two harness tools:
  discover_tools   : describe what you want to do -> the hybrid retriever picks the top-k tools
  read_scratchpad  : read offloaded outputs (same tool as in monolith_offload)

Discovered tools are STAGED and bound from the agent's NEXT turn: schemas() applies the staged set at the
start of each turn, so a tool discovered in a step cannot be called in that same step (as the tool
description promises). _active is what the agent can call now; _staged is what it will have next turn.
The set of bound domain tools is capped (max_active) with least-recently-used eviction: a tool counts
as "used" when it is discovered again or called. The cap stops a long session from drifting back
towards the monolith. discover_tools and read_scratchpad never count toward the cap.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Sequence

from src.harness.toolbox import ExtraTool, ToolBox, _estimate_tokens, error_result, flatten_schema

DEFAULT_TOP_K = 4
DEFAULT_MAX_ACTIVE = 12


class JITToolBox(ToolBox):
    def __init__(
        self,
        registry,
        router,
        *,
        top_k: int = DEFAULT_TOP_K,
        max_active: int = DEFAULT_MAX_ACTIVE,
        extra_tools: Sequence[ExtraTool] = (),
    ):
        if max_active < top_k:
            raise ValueError("max_active must be >= top_k, or a discovery could evict its own results.")
        self.router = router
        self.top_k = top_k
        self.max_active = max_active
        self._active: OrderedDict[str, None] = OrderedDict()  # callable this turn
        self._staged: OrderedDict[str, None] = OrderedDict()  # callable next turn; oldest first = next to evict
        self._flat_cache: dict[str, dict] = {}
        self.discover_log: list[dict] = []
        self.evictions = 0
        domains = sorted({t.domain for t in registry.list_tools()})
        discover = ExtraTool(self._discover_schema(domains), self._handle_discover)
        super().__init__(registry, tool_names=[], extra_tools=[discover, *extra_tools])

    # -- what the agent sees --------------------------------------------------------
    def names(self) -> list[str]:
        return sorted(self._active) + sorted(self._extras)

    def _flat(self, name: str) -> dict:
        if name not in self._flat_cache:
            self._flat_cache[name] = flatten_schema(self.registry.export_schemas([name])[0])
        return self._flat_cache[name]

    def advance_turn(self) -> None:
        """Make the staged toolset the active one. Called at the start of every turn (via schemas())."""
        self._active = OrderedDict(self._staged)

    def schemas(self) -> list[dict]:
        self.advance_turn()
        return [self._flat(n) for n in sorted(self._active)] + [e.schema for e in self._extras.values()]

    def schema_tokens_est(self) -> int:
        reg = self.registry.estimate_schema_tokens(sorted(self._active)) if self._active else 0
        return reg + _estimate_tokens([e.schema for e in self._extras.values()])

    # -- calling --------------------------------------------------------------------
    def call(self, name: str, args: dict | None) -> dict:
        args = args or {}
        if name in self._extras:
            return super().call(name, args)
        if name in self._active:
            self._active.move_to_end(name)  # a call counts as use
            if name in self._staged:
                self._staged.move_to_end(name)
            self._counter += 1
            try:
                return self.registry.execute(name, args, tool_call_id=f"call_{self._counter:04d}")
            except Exception as exc:
                return error_result("tool_runtime", f"{type(exc).__name__}: {exc}")
        return error_result(
            "unknown_tool",
            f"Tool {name!r} is not currently bound. Use discover_tools to find and bind it, "
            "then call it on your next step.",
        )

    # -- discovery ------------------------------------------------------------------
    def _discover_schema(self, domains: list[str]) -> dict:
        return {
            "name": "discover_tools",
            "description": (
                "You start without any analysis tools; call this first. Describe what you want to do and the "
                f"most relevant tools (up to {self.top_k} per call) are bound, available from your NEXT step. "
                f"To keep the toolset small, tools you have not used for a while may be unbound; discover them "
                f"again if you need them. Tool areas: {', '.join(domains)}."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "action_intent": {
                        "type": "string",
                        "description": "What you want to accomplish, in plain words (e.g. 'check whether the exchange throttled our orders').",
                    },
                    "domain": {"type": "string", "description": "Optional hint: the area of the problem."},
                    "entities_involved": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional strategy ids, symbols, dates or event names involved.",
                    },
                },
                "required": ["action_intent"],
            },
        }

    def _short_desc(self, name: str) -> str:
        spec = self.registry.get_tool(name)
        text = spec.description if spec is not None else ""
        return text.split(". ")[0][:200]

    def _bind(self, names: Sequence[str]) -> tuple[list[str], list[str]]:
        newly: list[str] = []
        for name in names:
            if name in self._staged:
                self._staged.move_to_end(name)
            else:
                self._staged[name] = None
                newly.append(name)
        evicted: list[str] = []
        while len(self._staged) > self.max_active:
            oldest, _ = self._staged.popitem(last=False)
            evicted.append(oldest)
        self.evictions += len(evicted)
        return newly, evicted

    def _handle_discover(self, args: dict) -> dict:
        intent = args.get("action_intent")
        if not isinstance(intent, str) or not intent.strip():
            return error_result("arg_validation", "action_intent: a non-empty string is required")
        domain = args.get("domain")
        if domain is not None and not isinstance(domain, str):
            return error_result("arg_validation", "domain: must be a string")
        entities = args.get("entities_involved") or []
        if isinstance(entities, str):  # models often send a single string
            entities = [entities]
        if not isinstance(entities, list) or not all(isinstance(e, str) for e in entities):
            return error_result("arg_validation", "entities_involved: must be a list of strings")

        retrieved = self.router.discover(intent, domain=domain or None, entities_involved=entities, k=self.top_k)
        found = [n for n in retrieved if self.registry.get_tool(n) is not None]
        newly, evicted = self._bind(found)
        self.discover_log.append(
            {"action_intent": intent, "domain": domain, "entities_involved": entities, "surfaced": found, "evicted": evicted}
        )
        return {
            "ok": True,
            "data": {
                "bound_tools": [
                    {"name": n, "description": self._short_desc(n), "newly_bound": n in newly} for n in found
                ],
                "all_bound_tools": sorted(self._staged),
                "unbound_to_make_room": evicted,
                "note": "Bound tools can be called starting from your next step, not in this same step.",
            },
            "n": len(found),
        }