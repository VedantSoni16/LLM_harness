"""Scaling experiment: the same benchmark with a bigger (or smaller) tool catalogue.

    python -m eval.scaling          # prints catalogue sizes and the tool-schema cost of each

build_scaled_registry(base, N):
  N > 42  all real tools + (N - 42) synthetic DISTRACTORS
  N = 42  the real tools unchanged
  N < 42  a subset that always keeps every tool the tasks need (the union of gold tools) plus a few fillers

Distractors are designed to be PLAUSIBLE, not obviously fake: they use the same vocabulary as the real
tools (spreads, markout, queue, participation, auction ...), the same argument names and similar schema size,
and descriptions in the same style, so they genuinely compete in retrieval and in the model's choice.
They are INERT: calling one returns "no data" (method = synthetic_distractor), so a wrong pick costs a turn
but can never change a correct answer. Generation is deterministic and prefix-stable: the first K distractors
are the same in every scaled registry, so N=80 contains everything N=60 does.

Run each size as its OWN experiment (e.g. --experiment scale-80 --n-tools 80): the freeze manifest records
the catalogue and refuses to mix sizes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from pydantic import Field, create_model

from src.tools.registry import StrictBaseModel, ToolRegistry, make_envelope

GROUPS = ("oms", "l2", "regime", "alpha", "rules", "sim")

# group -> (function-name verb, eight topics). Topics deliberately overlap in vocabulary with the real tools.
TOPICS: dict[str, tuple[str, tuple[str, ...]]] = {
    "oms": ("get", ("cancel to fill ratio", "order modification rate", "child order size distribution", "parent order completion time",
                    "slice schedule adherence", "order type mix", "algo wave participation", "reject rate by venue")),
    "l2": ("compute", ("realized spread", "effective spread", "price improvement", "quote depth at best",
                       "book resilience after trades", "trade through rate", "queue jump events", "microprice deviation")),
    "regime": ("get", ("intraday volume profile", "realized volatility by bucket", "overnight gap", "relative volume",
                       "tick size regime", "volatility of volatility", "market breadth", "index futures basis")),
    "alpha": ("compute", ("signal turnover", "signal half life", "feature importance shift", "prediction error autocorrelation",
                          "alpha capacity estimate", "signal sign flips", "hit rate by decile", "forecast bias")),
    "rules": ("check", ("short sell restrictions", "circuit filter revisions", "market holiday calendar", "settlement cycle",
                        "margin requirement changes", "lot size changes", "pre open session rules", "trade to trade segment")),
    "sim": ("simulate", ("twap slice count", "participation cap", "limit offset ladder", "aggressiveness schedule",
                         "venue split", "close auction allocation", "cooldown after reject", "urgency parameter")),
}
FACETS = ("", " broken down by symbol")  # 6 groups x 8 topics x 2 facets = 96 distractors at most

# Real tools kept as fillers in a catalogue smaller than the real one (the ones agents most often use anyway).
DEFAULT_FILLERS = ("query_fix_drop_copies", "check_alpha_to_execution_lag", "check_sebi_surveillance_status", "check_price_band_or_circuit_hits")

_DESCRIPTION = {
    "oms": "Report {topic} for a strategy's orders over a date range{by}. Includes the sample size and a confidence interval where meaningful.",
    "l2": "Compute {topic} from order book snapshots around the strategy's fills over a date range{by}. Returns the mean, sample size and a confidence interval.",
    "regime": "Return {topic} for a symbol or the strategy universe over a date range{by}, to characterise the market regime.",
    "alpha": "Evaluate {topic} for a strategy's alpha signal over a date range{by}. Returns the estimate, sample size and uncertainty.",
    "rules": "Check {topic} for the strategy's symbols over a date range{by}, using the exchange rule and calendar data.",
    "sim": "Replay history with a different {topic} setting{by} and compare fill rate and cost. Historical replay only; it ignores the desk's own market impact.",
}


@dataclass(frozen=True)
class DistractorSpec:
    name: str
    group: str
    description: str
    examples: tuple[str, ...]


def _snake(text: str) -> str:
    return text.strip().lower().replace(" ", "_")


def distractor_specs() -> list[DistractorSpec]:
    """All 96 distractors in a fixed, domain-interleaved order (so any prefix is balanced across domains)."""
    specs: list[DistractorSpec] = []
    for facet in FACETS:
        for i in range(8):
            for group in GROUPS:
                verb, topics = TOPICS[group]
                topic = topics[i]
                name = f"{verb}_{_snake(topic)}" + ("_by_symbol" if facet else "")
                description = _DESCRIPTION[group].format(topic=topic, by=facet)
                examples = (f"show the {topic} for a strategy last week", f"was the {topic} unusual on a given day")
                if group == "sim":
                    examples = (f"what if we changed the {topic}", f"replay the day with a different {topic}")
                specs.append(DistractorSpec(name, group, description, examples))
    return specs


MAX_DISTRACTORS = len(distractor_specs())


def _make_distractor(spec: DistractorSpec, domain: str):
    """A tool function plus its explicit argument model (same argument names as the real tools)."""

    def tool(strategy_id: str, start_date: str, end_date: str, symbol: str | None = None) -> dict:
        return make_envelope(
            {"status": "no_data", "tool": spec.name, "message": "No data is available for this metric in the current dataset."},
            n=0,
            method="synthetic_distractor",
            limitations="Placeholder tool that only enlarges the tool catalogue in the scaling experiment.",
        )

    tool.__name__ = spec.name
    tool.__qualname__ = spec.name
    tool.__doc__ = spec.description
    args = create_model(
        f"{spec.name}_Args",
        __base__=StrictBaseModel,
        strategy_id=(str, Field(description="Strategy id, e.g. STATARB_MIDCAP_V1")),
        start_date=(str, Field(description="Start date, YYYY-MM-DD")),
        end_date=(str, Field(description="End date, YYYY-MM-DD")),
        symbol=(str | None, Field(default=None, description="Optional NSE ticker, e.g. TRENT.NS")),
    )
    return tool, args


def gold_union(tasks: Iterable) -> list[str]:
    return sorted({g for t in tasks for g in t.gold_tools})


def _domain_for(group: str, real_domains: Sequence[str]) -> str:
    if group in real_domains:
        return group
    return real_domains[GROUPS.index(group) % len(real_domains)]


def build_scaled_registry(base: ToolRegistry, n_tools: int, must_keep: Sequence[str] = (), fillers: Sequence[str] = DEFAULT_FILLERS) -> ToolRegistry:
    real = {t.name: t for t in base.list_tools()}
    if n_tools >= len(real):
        chosen = sorted(real)
        extra = n_tools - len(real)
        if extra > MAX_DISTRACTORS:
            raise ValueError(f"At most {len(real) + MAX_DISTRACTORS} tools are available ({MAX_DISTRACTORS} distractors).")
    else:
        keep = list(dict.fromkeys(must_keep))
        unknown = [k for k in keep if k not in real]
        if unknown:
            raise ValueError(f"must_keep tools not in the base registry: {unknown}")
        if len(keep) > n_tools:
            raise ValueError(f"{len(keep)} tools are required by the tasks, so a catalogue of {n_tools} is impossible.")
        pool = [f for f in fillers if f in real and f not in keep] + [n for n in sorted(real) if n not in keep and n not in fillers]
        chosen = sorted(keep + pool[: n_tools - len(keep)])
        extra = 0

    scaled = ToolRegistry()
    for name in chosen:
        spec = real[name]
        scaled.register(spec.func, domain=spec.domain, examples=spec.examples, args_schema=spec.args_schema, is_write=spec.is_write)

    domains = sorted({t.domain for t in real.values()})
    existing = set(real)
    for spec in distractor_specs()[:extra]:
        assert spec.name not in existing, f"distractor name collides with a real tool: {spec.name}"
        func, args = _make_distractor(spec, _domain_for(spec.group, domains))
        scaled.register(func, domain=_domain_for(spec.group, domains), examples=spec.examples, args_schema=args, is_write=False)
    return scaled


def main() -> None:
    from eval.benchmark_tasks import TASKS
    from src.tools import default_registry

    must = gold_union(TASKS)
    print(f"{len(must)} distinct tools are needed by the 28 tasks.\n")
    print(f"{'tools':>6} {'real':>5} {'distractors':>12} {'schema tokens (est)':>20} {'per tool':>9}")
    for n in (20, 42, 80, 120):
        reg = build_scaled_registry(default_registry, n, must_keep=must)
        tools = reg.list_tools()
        real = sum(1 for t in tools if not t.name in {s.name for s in distractor_specs()})
        tokens = reg.estimate_schema_tokens()
        print(f"{len(tools):>6} {real:>5} {len(tools) - real:>12} {tokens:>20} {tokens / len(tools):>9.0f}")
    print("\nCompare 'per tool' at 80 and 120 with the 42-tool row: distractors should cost about the same as real tools.")


if __name__ == "__main__":
    main()