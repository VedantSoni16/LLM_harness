# PROTOCOL.md

## Claims
A. jit_router's task pass rate is within 10 percentage points of monolith's.
B. jit_router uses substantially fewer input tokens and smaller peak context than monolith,
   and the gap grows with tool count.

## Primary metric
Task pass = DB end-state assertion passes AND root-cause enum matches. Deterministic, no LLM judge.

## Comparisons
Paired by task. Report pass-rate difference (jit_router - monolith) with a paired bootstrap 95% CI.
Claim A is supported if the lower bound of the CI is above -10 pp. Otherwise report it as
not supported and use the oracle and miss logs to explain why.

## Secondary metrics
Input/output/total tokens, peak context, turns, discover_tools calls, wall clock,
tool-schema tokens per turn, discovery_miss rate, wrong_tool_calls, tool_arg_errors.

## Fixed before any run (frozen)
Model, temperature, system prompt, tool descriptions, retriever settings (k=4, RRF k=60,
bge-small-en-v1.5), held-out queries, 28 tasks, grading code. Any change after the first
benchmark run is logged as a new experiment version.

## Scaling
monolith and jit_router at 20, 42 and 80 tools (padding with synthetic distractors).

## Known limitations to state in the report
Synthetic data, one model, ~28 tasks (wide CIs), prompt-caching effects not modelled,
simulator outputs are historical replay.

"Model: Gemini 3.5 Flash Lite (exact id), temperature 0, thinking setting fixed for all configs, free tier limits 15 RPM / 250K TPM / 500 RPD