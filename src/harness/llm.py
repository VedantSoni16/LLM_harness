"""LLM access layer for every harness.

Layers, bottom to top:
  1. Neutral types (ToolCall, Usage, LLMResponse) and a neutral message format, so no harness
     knows which provider is behind the client.
  2. RateLimiter   : stays under requests-per-minute and tokens-per-minute (injectable clock/sleep).
  3. UsageLedger   : persistent per-day count of EVERY API attempt; raises QuotaExhausted at the cap.
  4. ManagedClient : limiter + ledger + retries wrapped around any backend with generate_once().
  5. GeminiBackend : the only code that touches the google-genai SDK.
  6. FakeLLM       : scripted client for offline tests.

Token counts always come from the provider's usage metadata. We never estimate them.
"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # src/harness/llm.py -> repo root
DEFAULT_LEDGER_PATH = PROJECT_ROOT / "workspace" / "usage_ledger.json"

# Google's free-tier daily quota resets on Pacific time. Verify in AI Studio's rate-limit page and
# change this one constant if it differs. (zoneinfo needs `pip install tzdata` on Windows.)
QUOTA_TZ_NAME = "America/Los_Angeles"


# ----------------------------------------------------------------------------------------
# Errors
# ----------------------------------------------------------------------------------------
class QuotaExhausted(RuntimeError):
    """Local daily request budget used up. The runner should stop and resume tomorrow."""


# ----------------------------------------------------------------------------------------
# Configuration (everything from environment variables; the API key is NOT part of it)
# ----------------------------------------------------------------------------------------
def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw not in (None, "") else default


@dataclass(frozen=True)
class LLMConfig:
    """One shared config object for every harness, so sampling settings can never differ."""

    model: str
    temperature: float = 0.0
    thinking_budget: int | None = 0  # None = do not send a thinking config (provider default)
    rpm_limit: int = 12
    tpm_limit: int = 200_000
    rpd_limit: int = 450
    max_retries: int = 4

    @classmethod
    def from_env(cls) -> "LLMConfig":
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
        model = os.environ.get("GEMINI_MODEL")
        if not model:
            raise RuntimeError("GEMINI_MODEL is missing. Set it in .env.")
        raw_thinking = os.environ.get("LLM_THINKING_BUDGET", "0").strip().lower()
        return cls(
            model=model,
            temperature=float(os.environ.get("LLM_TEMPERATURE", "0")),
            thinking_budget=None if raw_thinking in ("", "none") else int(raw_thinking),
            rpm_limit=_env_int("LLM_RPM_LIMIT", 12),
            tpm_limit=_env_int("LLM_TPM_LIMIT", 200_000),
            rpd_limit=_env_int("LLM_RPD_LIMIT", 450),
            max_retries=_env_int("LLM_MAX_RETRIES", 4),
        )


# ----------------------------------------------------------------------------------------
# Neutral types and message format
# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict
    id: str = ""


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens + self.thinking_tokens


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    finish_reason: str | None = None
    raw: Any = None  # provider object, replayed verbatim next turn (keeps provider-side state intact)


class LLMClient(Protocol):
    model_name: str

    def generate(self, system: str, messages: Sequence[dict], tools: Sequence[dict]) -> LLMResponse: ...


# Messages are plain dicts, the same for every provider:
def user_message(text: str) -> dict:
    return {"role": "user", "text": text}


def assistant_message(resp: LLMResponse) -> dict:
    return {
        "role": "assistant",
        "text": resp.text,
        "tool_calls": [{"name": c.name, "args": c.args, "id": c.id} for c in resp.tool_calls],
        "raw": resp.raw,
    }


def tool_message(name: str, result: dict, call_id: str = "") -> dict:
    return {"role": "tool", "name": name, "result": result, "call_id": call_id}


# ----------------------------------------------------------------------------------------
# Rate limiter (RPM + TPM sliding windows)
# ----------------------------------------------------------------------------------------
class RateLimiter:
    """
    Blocks (via the injected sleep) until a call fits under both limits.

    RPM: counts every attempt in the last 60 s.
    TPM: counts provider-reported tokens of completed calls in the last 60 s. The size of the NEXT
    call is unknown, so the caller passes `expected_tokens` (we use the previous call's reported
    input size, which is a good predictor because conversations grow slowly).
    """

    WINDOW = 60.0

    def __init__(
        self,
        rpm: int,
        tpm: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.rpm, self.tpm = rpm, tpm
        self.clock, self.sleep = clock, sleep
        self._requests: deque[float] = deque()
        self._tokens: deque[tuple[float, int]] = deque()

    def _prune(self, now: float) -> None:
        cutoff = now - self.WINDOW
        while self._requests and self._requests[0] <= cutoff:
            self._requests.popleft()
        while self._tokens and self._tokens[0][0] <= cutoff:
            self._tokens.popleft()

    def acquire(self, expected_tokens: int = 0) -> None:
        while True:
            now = self.clock()
            self._prune(now)
            wait = 0.0
            if self.rpm and len(self._requests) >= self.rpm:
                wait = max(wait, self._requests[0] + self.WINDOW - now)
            if self.tpm and expected_tokens and self._tokens:
                used = sum(t for _, t in self._tokens)
                need = used + expected_tokens - self.tpm
                if need > 0:
                    freed = 0
                    for ts, t in self._tokens:
                        freed += t
                        if freed >= need:
                            wait = max(wait, ts + self.WINDOW - now)
                            break
            if wait <= 0:
                break
            self.sleep(wait + 0.01)
        self._requests.append(self.clock())

    def record_tokens(self, tokens: int) -> None:
        self._tokens.append((self.clock(), tokens))


# ----------------------------------------------------------------------------------------
# Daily ledger
# ----------------------------------------------------------------------------------------
def quota_day(now_utc: datetime | None = None) -> str:
    now = now_utc or datetime.now(timezone.utc)
    try:
        from zoneinfo import ZoneInfo

        return now.astimezone(ZoneInfo(QUOTA_TZ_NAME)).strftime("%Y-%m-%d")
    except Exception:  # tzdata missing on Windows: fall back to fixed UTC-8 (correct in winter)
        return now.astimezone(timezone(timedelta(hours=-8))).strftime("%Y-%m-%d")


class UsageLedger:
    """Counts every API attempt (successes, failures, retries) per quota day, on disk."""

    def __init__(
        self,
        path: Path | str = DEFAULT_LEDGER_PATH,
        rpd_limit: int = 450,
        day_fn: Callable[[], str] = quota_day,
    ):
        self.path = Path(path)
        self.rpd_limit = rpd_limit
        self.day_fn = day_fn

    def _load(self) -> dict[str, int]:
        if not self.path.exists():
            return {}
        try:
            return {str(k): int(v) for k, v in json.loads(self.path.read_text(encoding="utf-8")).items()}
        except Exception as exc:  # never silently reset: that could blow the real quota
            raise RuntimeError(f"Usage ledger {self.path} is unreadable ({exc}). Fix or delete it deliberately.")

    def count_today(self) -> int:
        return self._load().get(self.day_fn(), 0)

    def count_attempt(self) -> int:
        """Reserve one request for today, or raise QuotaExhausted. Returns today's new count."""
        data = self._load()
        day = self.day_fn()
        used = data.get(day, 0)
        if used >= self.rpd_limit:
            raise QuotaExhausted(f"Daily request budget reached ({used}/{self.rpd_limit}) for {day}.")
        data[day] = used + 1
        data = dict(sorted(data.items())[-14:])  # keep two weeks
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)  # atomic: a crash cannot leave a half-written ledger
        return data[day]


# ----------------------------------------------------------------------------------------
# ManagedClient: limiter + ledger + retries around any backend
# ----------------------------------------------------------------------------------------
RETRYABLE_CODES = {429, 500, 502, 503, 504}


def is_retryable(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    return code in RETRYABLE_CODES or isinstance(exc, (TimeoutError, ConnectionError))


class ManagedClient:
    def __init__(
        self,
        backend,
        config: LLMConfig,
        limiter: RateLimiter | None = None,
        ledger: UsageLedger | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.backend = backend
        self.config = config
        self.model_name = config.model
        self.sleep = sleep
        self.limiter = limiter or RateLimiter(config.rpm_limit, config.tpm_limit, sleep=sleep)
        self.ledger = ledger or UsageLedger(rpd_limit=config.rpd_limit)
        self.attempts_total = 0  # attempts made by this client instance (includes retries)
        self._last_input_tokens = 0

    def generate(self, system: str, messages: Sequence[dict], tools: Sequence[dict]) -> LLMResponse:
        attempt = 0
        while True:
            self.limiter.acquire(expected_tokens=self._last_input_tokens)
            self.ledger.count_attempt()  # counted BEFORE the call, so failures and retries count too
            self.attempts_total += 1
            try:
                response = self.backend.generate_once(system, messages, tools)
            except Exception as exc:
                if is_retryable(exc) and attempt < self.config.max_retries:
                    self.sleep(min(60.0, 2.0 * 2**attempt))
                    attempt += 1
                    continue
                raise
            self.limiter.record_tokens(response.usage.total)
            self._last_input_tokens = response.usage.input_tokens
            return response


# ----------------------------------------------------------------------------------------
# Gemini backend (the only place that knows the google-genai SDK)
# ----------------------------------------------------------------------------------------
_KEEP_SCHEMA_KEYS = {"type", "description", "enum", "items", "properties", "required", "nullable"}


def to_gemini_schema(schema: dict) -> dict:
    """Reduce a Pydantic JSON schema to the subset Gemini accepts: inline $refs, turn
    anyOf[X, null] into X + nullable, and drop everything else (title, default, pattern, format...).
    Our own Pydantic models still validate the real constraints server-side of the LLM."""
    defs = schema.get("$defs", {})

    def conv(node: dict) -> dict:
        if "$ref" in node:
            node = {**defs[node["$ref"].split("/")[-1]], **{k: v for k, v in node.items() if k != "$ref"}}
        if "anyOf" in node:
            options = [o for o in node["anyOf"] if o.get("type") != "null"]
            if len(options) == 1:
                out = conv(options[0])
                if len(options) != len(node["anyOf"]):
                    out["nullable"] = True
                if "description" in node and "description" not in out:
                    out["description"] = node["description"]
                return out
        out: dict = {}
        for key, value in node.items():
            if key not in _KEEP_SCHEMA_KEYS:
                continue
            if key == "properties":
                out[key] = {name: conv(sub) for name, sub in value.items()}
            elif key == "items":
                out[key] = conv(value)
            else:
                out[key] = value
        return out

    return conv(schema)


def _jsonable(obj: Any) -> Any:
    """Make a tool result safe to send to the provider (numpy scalars, timestamps, NaN-free)."""
    return json.loads(json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


class GeminiBackend:
    def __init__(self, config: LLMConfig, client: Any = None):
        from google.genai import types

        self.config = config
        self._types = types
        if client is None:
            from google import genai

            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                from dotenv import load_dotenv

                load_dotenv(PROJECT_ROOT / ".env")
                api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY is missing. Set it in .env.")
            client = genai.Client(api_key=api_key)
        self._client = client

    # -- request building -----------------------------------------------------------
    def _declarations(self, tools: Sequence[dict]) -> list:
        types = self._types
        out = []
        for tool in tools:
            params = to_gemini_schema(tool.get("input_schema") or tool.get("parameters") or {})
            kwargs: dict[str, Any] = {"name": tool["name"], "description": tool.get("description", "")}
            if params.get("properties"):  # Gemini rejects an object schema with no properties
                kwargs["parameters"] = params
            out.append(types.FunctionDeclaration(**kwargs))
        return out

    def _to_contents(self, messages: Sequence[dict]) -> list:
        types = self._types
        contents: list = []
        pending_results: list = []  # consecutive tool results are sent as ONE user turn

        def flush() -> None:
            if pending_results:
                contents.append(types.Content(role="user", parts=list(pending_results)))
                pending_results.clear()

        for msg in messages:
            role = msg["role"]
            if role == "tool":
                pending_results.append(
                    types.Part.from_function_response(name=msg["name"], response=_jsonable(msg["result"]))
                )
                continue
            flush()
            if role == "user":
                contents.append(types.Content(role="user", parts=[types.Part.from_text(text=msg["text"])]))
            elif role == "assistant":
                if msg.get("raw") is not None:
                    contents.append(msg["raw"])  # replay exactly what the model produced
                else:
                    parts = []
                    if msg.get("text"):
                        parts.append(types.Part.from_text(text=msg["text"]))
                    for call in msg.get("tool_calls", []):
                        parts.append(types.Part.from_function_call(name=call["name"], args=call["args"]))
                    contents.append(types.Content(role="model", parts=parts))
            else:
                raise ValueError(f"Unknown message role {role!r}")
        flush()
        return contents

    # -- response parsing -----------------------------------------------------------
    def _parse(self, response: Any) -> LLMResponse:
        candidate = response.candidates[0] if getattr(response, "candidates", None) else None
        content = candidate.content if candidate is not None else None
        parts = (content.parts if content is not None else None) or []

        texts: list[str] = []
        calls: list[ToolCall] = []
        for i, part in enumerate(parts):
            if getattr(part, "function_call", None):
                fc = part.function_call
                calls.append(ToolCall(name=fc.name, args=dict(fc.args or {}), id=f"call_{i}"))
            elif getattr(part, "text", None) and not getattr(part, "thought", False):
                texts.append(part.text)

        meta = getattr(response, "usage_metadata", None)
        usage = Usage(
            input_tokens=int(getattr(meta, "prompt_token_count", 0) or 0),
            output_tokens=int(getattr(meta, "candidates_token_count", 0) or 0),
            thinking_tokens=int(getattr(meta, "thoughts_token_count", 0) or 0),
        )
        finish = getattr(candidate, "finish_reason", None) if candidate is not None else None
        return LLMResponse(
            text="".join(texts),
            tool_calls=calls,
            usage=usage,
            finish_reason=str(finish) if finish is not None else None,
            raw=content,
        )

    # -- the call -------------------------------------------------------------------
    def generate_once(self, system: str, messages: Sequence[dict], tools: Sequence[dict]) -> LLMResponse:
        types = self._types
        cfg: dict[str, Any] = {
            "system_instruction": system,
            "temperature": self.config.temperature,
            # we run the tool loop ourselves so every call and token is traced
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
        }
        if tools:
            cfg["tools"] = [types.Tool(function_declarations=self._declarations(tools))]
        if self.config.thinking_budget is not None:
            cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=self.config.thinking_budget)
        response = self._client.models.generate_content(
            model=self.config.model,
            contents=self._to_contents(messages),
            config=types.GenerateContentConfig(**cfg),
        )
        return self._parse(response)


def make_gemini_client(config: LLMConfig | None = None) -> ManagedClient:
    config = config or LLMConfig.from_env()
    return ManagedClient(GeminiBackend(config), config)


# ----------------------------------------------------------------------------------------
# FakeLLM for offline tests
# ----------------------------------------------------------------------------------------
def fake_response(
    text: str = "",
    tool_calls: Sequence[tuple[str, dict]] = (),
    input_tokens: int = 100,
    output_tokens: int = 10,
    thinking_tokens: int = 0,
) -> LLMResponse:
    calls = [ToolCall(name=n, args=a, id=f"call_{i}") for i, (n, a) in enumerate(tool_calls)]
    return LLMResponse(
        text=text,
        tool_calls=calls,
        usage=Usage(input_tokens, output_tokens, thinking_tokens),
        finish_reason="STOP",
    )


class FakeLLM:
    """Replays scripted responses. Items may be LLMResponse objects or callables(system, messages, tools)."""

    model_name = "fake-llm"

    def __init__(self, script: Sequence[LLMResponse | Callable]):
        self._script = list(script)
        self.calls: list[dict] = []

    def generate(self, system: str, messages: Sequence[dict], tools: Sequence[dict]) -> LLMResponse:
        self.calls.append({"system": system, "messages": list(messages), "tool_names": [t["name"] for t in tools]})
        if not self._script:
            raise AssertionError("FakeLLM script exhausted: the harness made more LLM calls than scripted.")
        item = self._script.pop(0)
        return item(system, messages, tools) if callable(item) else item