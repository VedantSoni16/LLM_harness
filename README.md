# Do agents need every tool in context?

A benchmark of two ways to give an LLM agent its tools, on a synthetic NSE algo-trading desk: **bind every tool at once**, or **retrieve them just in time**. 28 execution-forensics tasks, catalogues of 20 to 120 tools, deterministic grading, recorded runs.

**Interactive walkthrough:** [https://vedantsoni16.github.io/agent-architecture-eval](https://vedantsoni16.github.io/agent-architecture-eval) · Settings and results are frozen and fingerprinted per experiment (`eval/freeze.py`).

## Result

Model: Gemini 3.5 Flash Lite, temperature 0, one system prompt. 28 tasks per cell.

| Tools | Tokens per run, all tools | Tokens per run, tool-RAG | Ratio (95% interval) | Pass-rate difference (RAG − all) |
|---|---|---|---|---|
| 20 | 26.8K | 13.7K | 0.51 (0.41–0.64) | +0.04 (−0.14, +0.21) |
| 80 | 69.7K | 14.2K | 0.20 (0.14–0.30) | −0.14 (−0.32, +0.04) |
| 120 | 113.9K | 11.0K | 0.10 (0.08–0.12) | +0.04 (−0.07, +0.14) |

- **Cost.** The all-tools agent re-sends every tool schema each turn (25K tokens at 120 tools). Retrieval keeps it near 1.2K, so cost stays flat as the catalogue grows.
- **Accuracy.** No loss detected at 20 or 120 tools; inconclusive at 80. With 28 tasks the intervals are wide and differences of about 15 points cannot be ruled out. The all-tools agent did not get less accurate up to 120 tools on this model.
- **Side effects.** Unrequested writes to audited tables: 8 for the all-tools agent, 1 for tool-RAG, across 84 runs each.
- **Where retrieval fails.** On the hardest multi-step tasks it passed 18 of 24 runs against 23 of 24. At 80 tools, 5 of its 8 failures never surfaced the post-fill markout tool, and the agent then reported no fault.

## How it works

- **Agents** (`src/harness`): one shared ReAct loop. Configurations differ only in the tools exposed: `monolith`, `monolith_offload`, `jit_router` (hybrid BM25 + dense retrieval with reciprocal rank fusion, top 4, active-tool cap with LRU eviction) and `jit_router_oracle` (right tools handed over, no search).
- **Tools** (`src/tools`): 42 tools over a SQLite order log and Parquet market data, with a registry that exports schemas, validates arguments and offloads large outputs.
- **Data** (`src/data_gen`): a seeded six-strategy desk with three planted faults (toxic flow on resting orders, an exchange throttle window, an ex-dividend stale-price trap) and three clean controls.
- **Grading** (`eval`): a run passes only with the correct root-cause code *and* a database end state matching the task's write rules. No LLM judge. Comparisons are paired by task with bootstrap intervals.
- **Scaling** (`eval/scaling.py`): larger catalogues add inert synthetic distractor tools with realistic names and schemas.

## Reproduce

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -e .            # or install the dependencies listed in pyproject.toml
copy .env.example .env      # add GEMINI_API_KEY and GEMINI_MODEL
python -m src.data_gen.seed_desk_data --db-path data/desk.db --out-dir data/parquet   # deterministic (--seed 42 by default)
python -m pytest -q
python -m eval.run_benchmark --experiment demo --pilot --dry-run     # no API calls
python -m eval.run_benchmark --experiment v1 --configs monolith,jit_router
python -m eval.report --experiment v1
```

Runs are resumable and stop cleanly at the daily request cap. `PROTOCOL.md` states the claims and the analysis before any result; build notes are in `docs/design/`.

## Limitations

- The data is synthetic. Filled limit orders do not respect their limit prices, there are no partial fills or cancellations, and the planted faults are strong, so analysis is easy and differences come from tool access.
- One model, one dataset, one run per cell; 28 tasks give wide intervals.
- Prompt caching is not modelled, so a static schema may cost less in practice than raw token counts suggest.
- Tool-schema token counts are estimates; all other token counts are provider-reported.