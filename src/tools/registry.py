"""Tool registry, shared Pydantic arg types, envelope builder, and scratchpad offloader."""

from __future__ import annotations

import inspect
import json
import math
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Callable, Literal, get_type_hints

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError, create_model

from .db import normalize_symbol

FORBIDDEN_TOOL_ARGS: frozenset[str] = frozenset({"db_path", "parquet_dir", "run_id", "workspace_dir"})
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _validate_iso_date(value: Any) -> str:
    if not isinstance(value, str) or not _DATE_RE.match(value.strip()):
        raise ValueError("date must be a YYYY-MM-DD string")
    cleaned = value.strip()
    date.fromisoformat(cleaned)
    return cleaned


def _validate_symbol(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("symbol must be a string")
    return normalize_symbol(value)


def _validate_side(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("side must be 'BUY' or 'SELL'")
    cleaned = value.strip().upper()
    if cleaned not in ("BUY", "SELL"):
        raise ValueError("side must be 'BUY' or 'SELL'")
    return cleaned


def _validate_strategy_id(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("strategy_id must be a non-empty string")
    return value.strip()


# Shared Pydantic argument types (consistent names across all 42 tools)
StrategyIdArg = Annotated[
    str,
    BeforeValidator(_validate_strategy_id),
    Field(description="Strategy identifier, e.g. STATARB_MIDCAP_V1."),
]
SymbolArg = Annotated[
    str,
    BeforeValidator(_validate_symbol),
    Field(description="NSE ticker symbol, e.g. BALAMINES or BALAMINES.NS."),
]
DateArg = Annotated[
    str,
    BeforeValidator(_validate_iso_date),
    Field(description="Trading date in YYYY-MM-DD format."),
]
SideArg = Annotated[
    Literal["BUY", "SELL"],
    BeforeValidator(_validate_side),
    Field(description="Order side: BUY or SELL."),
]


class StrictBaseModel(BaseModel):
    """Base model forbidding unexpected extra arguments from LLM tool calls."""

    model_config = ConfigDict(extra="forbid")


@dataclass
class RuntimeConfig:
    """Per-run execution configuration (controls scratchpad offloading)."""

    offload_enabled: bool = False
    offload_threshold: int = 2000
    run_id: str = "default"
    workspace_dir: Path = Path("workspace")


@dataclass(frozen=True)
class ToolSpec:
    """Registered tool metadata, schema, retrieval document, and callable."""

    name: str
    domain: str
    description: str
    examples: tuple[str, ...]
    args_schema: type[BaseModel]
    func: Callable[..., dict[str, Any]]
    is_write: bool = False

    def retrieval_document(self) -> dict[str, Any]:
        """Structured document used by BM25 / dense retrieval in Phase 3."""
        examples_text = "\n".join(f"- {ex}" for ex in self.examples)
        text = f"{self.name}\nDomain: {self.domain}\n{self.description}\nExamples:\n{examples_text}"
        return {
            "name": self.name,
            "domain": self.domain,
            "description": self.description,
            "examples": list(self.examples),
            "text": text,
        }

    def llm_schema(self) -> dict[str, Any]:
        """OpenAI/Gemini-style JSON schema for LLM tool binding."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_schema.model_json_schema(),
            },
        }


def make_envelope(
    data: Any,
    *,
    n: int | None = None,
    ci: Any = None,
    method: str | None = None,
    limitations: str | None = None,
) -> dict[str, Any]:
    """Build the standard tool output envelope."""
    return {
        "data": data,
        "n": n,
        "ci": ci,
        "method": method,
        "limitations": limitations,
    }


def _summarize_shape(data: Any) -> str:
    """Return a concise structural summary of offloaded data."""
    if isinstance(data, list):
        if not data:
            return "list[0]"
        first = data[0]
        if isinstance(first, dict):
            keys = ", ".join(list(first.keys())[:8])
            suffix = ", ..." if len(first) > 8 else ""
            return f"list[{len(data)}] of dict(keys: {keys}{suffix})"
        return f"list[{len(data)}] of {type(first).__name__}"
    if isinstance(data, dict):
        keys = ", ".join(list(data.keys())[:8])
        suffix = ", ..." if len(data) > 8 else ""
        return f"dict({len(data)} keys: {keys}{suffix})"
    if isinstance(data, str):
        return f"str({len(data)} chars)"
    return type(data).__name__


def _build_args_schema(func: Callable[..., Any]) -> type[BaseModel]:
    """Auto-derive a StrictBaseModel from a tool function's type annotations."""
    sig = inspect.signature(func)
    try:
        hints = get_type_hints(func, include_extras=True)
    except Exception:
        hints = {}
    fields: dict[str, tuple[Any, Any]] = {}
    for param_name, param in sig.parameters.items():
        if param_name in FORBIDDEN_TOOL_ARGS:
            raise ValueError(f"Tool '{func.__name__}' uses forbidden parameter '{param_name}'")
        annotation = hints.get(
            param_name,
            param.annotation if param.annotation is not inspect.Parameter.empty else Any,
        )
        default = ... if param.default is inspect.Parameter.empty else param.default
        fields[param_name] = (annotation, default)
    return create_model(f"{func.__name__}_Args", __base__=StrictBaseModel, **fields)


class ToolRegistry:
    """Central registry for Quant-JIT tools, schema export, and offloaded execution."""

    def __init__(self, runtime_config: RuntimeConfig | None = None) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._runtime_config: RuntimeConfig = runtime_config or RuntimeConfig()
        self._call_counter: int = 0

    @property
    def runtime_config(self) -> RuntimeConfig:
        return self._runtime_config

    def set_runtime_config(self, config: RuntimeConfig) -> None:
        """Set per-run config and reset the monotonic call counter."""
        self._runtime_config = config
        self._call_counter = 0

    def register(
        self,
        func: Callable[..., dict[str, Any]],
        *,
        domain: str,
        examples: list[str] | tuple[str, ...] = (),
        args_schema: type[BaseModel] | None = None,
        is_write: bool = False,
    ) -> Callable[..., dict[str, Any]]:
        name = func.__name__
        if name in self._tools:
            raise ValueError(f"Duplicate tool registration: '{name}'")

        schema_cls = args_schema if args_schema is not None else _build_args_schema(func)
        for field_name in schema_cls.model_fields:
            if field_name in FORBIDDEN_TOOL_ARGS:
                raise ValueError(f"Tool '{name}' schema contains forbidden field '{field_name}'")

        doc = inspect.getdoc(func) or f"{name} tool in domain {domain}."
        spec = ToolSpec(
            name=name,
            domain=domain,
            description=doc,
            examples=tuple(examples),
            args_schema=schema_cls,
            func=func,
            is_write=is_write,
        )
        self._tools[name] = spec
        return func

    def list_tools(self, *, domain: str | None = None, include_writes: bool = True) -> list[ToolSpec]:
        specs = list(self._tools.values())
        if domain is not None:
            specs = [s for s in specs if s.domain == domain]
        if not include_writes:
            specs = [s for s in specs if not s.is_write]
        return specs

    def get_tool(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def export_schemas(self, names: list[str] | None = None) -> list[dict[str, Any]]:
        if names is None:
            specs = list(self._tools.values())
        else:
            specs = [self._tools[n] for n in names if n in self._tools]
        return [s.llm_schema() for s in specs]

    def estimate_schema_tokens(self, names: list[str] | None = None) -> int:
        """Approximate token count of exported tool schemas (len/4 char heuristic)."""
        serialized = json.dumps(self.export_schemas(names), separators=(",", ":"))
        return math.ceil(len(serialized) / 4)

    def get_retrieval_docs(self) -> list[dict[str, Any]]:
        return [s.retrieval_document() for s in self._tools.values()]

    def execute(
        self,
        name: str,
        args: dict[str, Any] | None = None,
        *,
        offload: bool | None = None,
        tool_call_id: str | None = None,
    ) -> dict[str, Any]:
        """Validate args, run tool, optionally offload large data, and never raise."""
        spec = self._tools.get(name)
        if spec is None:
            return {
                "tool": name,
                "ok": False,
                "error": {"type": "unknown_tool", "message": f"Unknown tool: '{name}'"},
            }

        raw_args = {} if args is None else args
        if not isinstance(raw_args, dict):
            return {
                "tool": name,
                "ok": False,
                "error": {"type": "arg_validation", "message": "Tool arguments must be a JSON object/dict."},
            }

        try:
            validated = spec.args_schema.model_validate(raw_args)
        except ValidationError as exc:
            return {
                "tool": name,
                "ok": False,
                "error": {"type": "arg_validation", "message": str(exc)},
            }

        try:
            result = spec.func(**validated.model_dump())
        except Exception as exc:  # noqa: BLE001
            return {
                "tool": name,
                "ok": False,
                "error": {"type": "tool_runtime", "message": f"{type(exc).__name__}: {exc}"},
            }

        if not isinstance(result, dict) or "data" not in result:
            result = make_envelope(result)

        cfg = self._runtime_config
        use_offload = cfg.offload_enabled if offload is None else offload
        if use_offload:
            serialized = json.dumps(result["data"], default=str)
            if len(serialized) > cfg.offload_threshold:
                self._call_counter += 1
                call_id = tool_call_id or f"call_{self._call_counter:04d}_{name}"
                out_dir = Path(cfg.workspace_dir) / cfg.run_id
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / f"{call_id}.json"
                out_path.write_text(serialized, encoding="utf-8")

                return make_envelope(
                    data={
                        "offloaded": True,
                        "path": str(out_path),
                        "total_chars": len(serialized),
                        "shape": _summarize_shape(result["data"]),
                        "preview": serialized[:300],
                    },
                    n=result.get("n"),
                    ci=result.get("ci"),
                    method=result.get("method"),
                    limitations=result.get("limitations"),
                )

        return result


default_registry = ToolRegistry()


def register_tool(
    *,
    domain: str,
    examples: list[str] | tuple[str, ...] = (),
    args_schema: type[BaseModel] | None = None,
    is_write: bool = False,
    registry: ToolRegistry | None = None,
) -> Callable[[Callable[..., dict[str, Any]]], Callable[..., dict[str, Any]]]:
    """Decorator to register a tool on default_registry (or a custom ToolRegistry)."""
    target = registry if registry is not None else default_registry

    def decorator(func: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
        return target.register(
            func,
            domain=domain,
            examples=examples,
            args_schema=args_schema,
            is_write=is_write,
        )

    return decorator
