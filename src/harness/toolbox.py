"""What an agent can call right now: registry tools plus optional harness-level "extra" tools.

The registry exports OpenAI-style schemas ({"type": "function", "function": {...}}); the LLM client
wants flat ones ({"name", "description", "input_schema"}). flatten_schema() converts, once, here.

ToolBox is a FIXED toolset (used by monolith). The JIT configurations will subclass it and change
schemas()/names() between turns, so the agent loop never needs to know which configuration it runs.

read_scratchpad is a harness tool, NOT one of the 42 registry tools: it is never indexed for
retrieval and never counts toward the tool-count experiment. It exists only so offloaded outputs
are not lost: the agent reads a saved result in bounded pieces.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

DEFAULT_READ_CHARS = 3000
MAX_READ_CHARS = 6000


def flatten_schema(schema: dict) -> dict:
    fn = schema.get("function", schema)
    return {
        "name": fn["name"],
        "description": fn.get("description", ""),
        "input_schema": fn.get("parameters") or fn.get("input_schema") or {},
    }


def error_result(error_type: str, message: str) -> dict:
    return {"ok": False, "error": {"type": error_type, "message": message}}


@dataclass(frozen=True)
class ExtraTool:
    schema: dict  # flat schema
    handler: Callable[[dict], dict]

    @property
    def name(self) -> str:
        return self.schema["name"]


def _estimate_tokens(obj: Any) -> int:
    return math.ceil(len(json.dumps(obj)) / 4)  # same len/4 heuristic as the registry; an ESTIMATE


class ToolBox:
    def __init__(
        self,
        registry,
        tool_names: Sequence[str] | None = None,
        extra_tools: Sequence[ExtraTool] = (),
    ):
        self.registry = registry
        names = list(tool_names) if tool_names is not None else [t.name for t in registry.list_tools()]
        self._registry_names = sorted(names)
        self._registry_set = set(names)
        self._extras = {e.name: e for e in extra_tools}
        self._counter = 0
        self._schemas = (
            [flatten_schema(s) for s in registry.export_schemas(self._registry_names)]
            if self._registry_names
            else []
        ) + [e.schema for e in self._extras.values()]
        reg_tokens = registry.estimate_schema_tokens(self._registry_names) if self._registry_names else 0
        self._schema_tokens = reg_tokens + (_estimate_tokens([e.schema for e in self._extras.values()]) if self._extras else 0)

    def names(self) -> list[str]:
        return self._registry_names + sorted(self._extras)

    def schemas(self) -> list[dict]:
        return list(self._schemas)

    def schema_tokens_est(self) -> int:
        return self._schema_tokens

    def call(self, name: str, args: dict | None) -> dict:
        args = args or {}
        if name in self._extras:
            try:
                return self._extras[name].handler(args)
            except Exception as exc:
                return error_result("tool_runtime", f"{type(exc).__name__}: {exc}")
        if name in self._registry_set:
            self._counter += 1
            try:
                return self.registry.execute(name, args, tool_call_id=f"call_{self._counter:04d}")
            except Exception as exc:  # the registry should return error dicts; this is a safety net
                return error_result("tool_runtime", f"{type(exc).__name__}: {exc}")
        return error_result("unknown_tool", f"No tool named {name!r} is available to you.")


# ----------------------------------------------------------------------------------------
# read_scratchpad
# ----------------------------------------------------------------------------------------
READ_SCRATCHPAD_SCHEMA = {
    "name": "read_scratchpad",
    "description": (
        "Read part of a large tool result that was saved to a file. When a tool result is too big, it is "
        "replaced by a short preview and a file path. Call this with that path to read the content in "
        "pieces: it returns at most max_chars characters starting at offset, plus total_chars and "
        "has_more so you can continue from the next offset."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path exactly as shown in the offloaded result."},
            "offset": {"type": "integer", "description": "Character offset to start from (default 0)."},
            "max_chars": {"type": "integer", "description": f"Characters to return (default {DEFAULT_READ_CHARS}, max {MAX_READ_CHARS})."},
        },
        "required": ["path"],
    },
}


def _resolve_inside(base: Path, raw: str) -> Path | None:
    """Return the file only if it lives inside this run's scratchpad folder (no path traversal)."""
    base_resolved = base.resolve()
    for candidate in (Path(raw), base / Path(raw).name):  # also accept a bare file name
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved.is_file() and base_resolved in resolved.parents:
            return resolved
    return None


def make_read_scratchpad(base_dir: Path | str) -> ExtraTool:
    base = Path(base_dir)

    def handler(args: dict) -> dict:
        raw = args.get("path")
        if not isinstance(raw, str) or not raw.strip():
            return error_result("arg_validation", "path: a file path string is required")
        try:
            offset = int(args.get("offset", 0))
            max_chars = int(args.get("max_chars", DEFAULT_READ_CHARS))
        except (TypeError, ValueError):
            return error_result("arg_validation", "offset and max_chars must be integers")
        if offset < 0 or max_chars < 1:
            return error_result("arg_validation", "offset must be >= 0 and max_chars >= 1")
        max_chars = min(max_chars, MAX_READ_CHARS)

        target = _resolve_inside(base, raw)
        if target is None:
            return error_result("not_found", "No such file in this run's scratchpad. Use the path shown in the offloaded result.")
        text = target.read_text(encoding="utf-8")
        chunk = text[offset : offset + max_chars]
        return {
            "ok": True,
            "data": {
                "path": raw,
                "total_chars": len(text),
                "offset": offset,
                "returned_chars": len(chunk),
                "has_more": offset + len(chunk) < len(text),
                "content": chunk,
            },
        }

    return ExtraTool(schema=READ_SCRATCHPAD_SCHEMA, handler=handler)