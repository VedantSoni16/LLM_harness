"""The ONE system prompt shared by every configuration (monolith, jit_router, jit_subagents, ...).

Frozen before any benchmark run (see PROTOCOL.md). If you change the text, bump SYSTEM_PROMPT_VERSION:
every trace records the version and a hash, so mixed-version results can be detected.
Configuration-specific behaviour (discovering tools, reading the scratchpad) lives in the tool
descriptions, not here, so the prompt stays identical across configurations.
"""

from __future__ import annotations

import hashlib
from enum import Enum
from typing import Any, Sequence, get_args

SYSTEM_PROMPT_VERSION = "v1"

_TEMPLATE = """You are an execution-forensics analyst for an Indian equities (NSE) algorithmic trading desk that runs six strategies. You investigate transaction-cost (TCA) questions using the tools you are given.

How to work:
1. Get every number from a tool. Never compute multi-row arithmetic yourself and never invent values.
2. Conventions: implementation shortfall (IS) is measured in basis points against the arrival mid, side-signed, so a positive value is a cost. VWAP slippage is a different metric; do not mix them up.
3. Respect sample sizes. Tools report n and confidence intervals. If n is small or an interval is wide, say the evidence is insufficient instead of naming a cause.
4. Before blaming execution behaviour, rule out data and corporate-action artifacts (stale ticks, ex-dividend price drops, feature drift) and market-wide or exchange-wide causes (volatility events, exchange throttling).
5. Counterfactual simulations are historical replays and cannot include the desk's own market impact. Present trade-offs and their limitations; never promise an improvement.
6. Tools that change state (configuration proposals, kill switches or throttles, incident tickets) create audited records. Use them only when the task asks for an action and the evidence supports it. If you find no fault, say so and take no action.
7. Be efficient: do not call tools you do not need, and stop investigating once the evidence is conclusive.

When you are finished, reply with a final answer that ends with exactly these three lines:
ROOT_CAUSE: <one code from: <<CODES>>>
CONFIDENCE: <a number from 0 to 1>
SUMMARY: <two or three sentences: the evidence, the cause, and any action you took>
"""


def codes_from(obj: Any) -> list[str]:
    """Extract string codes from an Enum class or a typing.Literal."""
    if isinstance(obj, type) and issubclass(obj, Enum):
        return [str(member.value) for member in obj]
    args = get_args(obj)
    if args:
        return [str(a) for a in args]
    raise TypeError(f"Cannot read root-cause codes from {obj!r}: expected an Enum class or a Literal.")


def get_root_cause_codes() -> list[str]:
    """The single source of truth for valid codes is src/data_gen/ground_truth.RootCauseCode."""
    from src.data_gen.ground_truth import RootCauseCode

    return codes_from(RootCauseCode)


def build_system_prompt(codes: Sequence[str] | None = None) -> str:
    codes = list(codes) if codes is not None else get_root_cause_codes()
    if not codes:
        raise ValueError("No root-cause codes available for the system prompt.")
    return _TEMPLATE.replace("<<CODES>>", ", ".join(codes))


def prompt_fingerprint(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]