# PROGRESS.md: Quant-JIT live status and handoff

> **Any agent starting a session: read this file FIRST, then PROTOCOL.md, then BUILD_BRIEF.md. Do not start work until you have read "Resume protocol" and "Next action".**
> Last updated: 2026-12-18 (by: Vedant + assistant; Phase 3 closed, Phase 4a next)

## Resume protocol (for every agent, every session)

1. Read this file, then `PROTOCOL.md`, then `BUILD_BRIEF.md`. Read `PROJECT_SPEC.md` and `CHANGE_SPEC.md` only for the phase you are about to do. Priority when sources disagree: **real code (`schema.py`) > CHANGE_SPEC.md > PROJECT_SPEC.md**. Tell Vedant about any contradiction; do not silently choose.
2. Run `python -m pytest -q`. Compare with "Test status" below. If they disagree, say so and fix or report before new work.
3. Do **only** the phase named in "Next action". Plan first, wait for Vedant's OK, build, stop at the gate.
4. **Update this file as you work, not just at the end**: after every completed file or tool, tick its box, update "Test status" and add one line to the Session log. Usage limits can cut a session off at any moment, so unrecorded work is lost work.
5. When you finish or are about to run out of budget, rewrite "Next action" so a brand-new agent with zero memory can continue exactly where you stopped (name half-written files and functions).
6. Never mark a box done unless its test passes. Use `[~]` and explain if partial.
7. **Secrets:** never open, print, log or copy `.env`. No key values anywhere in the repo, traces, tests or this file.

## Repo facts that differ from the spec (ground truth = `src/data_gen/schema.py`)

| Spec says | Real code |
|---|---|
| tables `oms_kill_switches`, `incident_tickets` | `oms_kill_switch_events`, `tca_incident_tickets` |
| `resting_sec`, `trade_date` columns in `fix_order_logs` | not stored; derive: `resting_sec = fill_ts - ack_ts`, `trade_date = substr(submit_ts,1,10)` |
| `ret_1m_bps` ... `ret_60m_bps` | `alpha_signals.ret_1m`, `ret_5m`, `ret_30m` |
| `venue_mode`, `vol_spread_mult` | `strategy_configs.venue_preference`, `passive_offset_bps` |
| fix columns `arrival_mid`, `fill_price`, `reject_code` | `arrival_mid_px`, `fill_px`, `reject_reason` |
| 6 archetypes | CHECK allows only `STATARB`, `MOMENTUM`, `EVENT_DRIVEN`, `AUCTION` |
| `data/market/*.parquet` | `data/parquet/`: `daily_delivery_stats.parquet`, `intraday_ohlcv_bars.parquet`, `l2_orderbook_snapshots.parquet` |
| symbols like `BALAMINES` | stored as `BALAMINES.NS`; tools accept both and normalise to `.NS` |
| timestamps | ISO text, e.g. `2026-11-18T11:17:02` (sort lexicographically) |
| registry retrieval doc | `registry.get_retrieval_docs()` returns dicts with keys `name`, `domain`, `description`, `examples`, `text` (note: `description`, not `docstring`) |

`tca_math.py` public API (do not re-implement; call it): `side_sign`, `implementation_shortfall_bps`, `vw_avg_fill_price`, `aggregate_parent_orders` (needs columns `parent_algo_id, strategy_id, symbol, side, arrival_mid_px, fill_px, order_qty, filled_qty, submit_ts`), `vwap_slippage_bps`, `markout_bps`, `unfilled_opportunity_cost_bps`, `summarize_with_ci` (flags `insufficient_evidence` when n < 5), `markout_baseline_comparison`.

## Project goal and experiment settings (see PROTOCOL.md; frozen before any benchmark run)

- **Goal:** show that retrieving tools just-in-time (JIT) costs little task accuracy versus binding all tools, while greatly reducing tool-schema context.
- **Claim A:** `jit_router` pass rate is within 10 percentage points of `monolith` (paired bootstrap 95% CI lower bound above -10 pp). **Claim B:** fewer input tokens and smaller peak context, with the gap growing as tool count grows (scaling curve 20/42/80 tools is a core deliverable).
- **Model:** Gemini 3.5 Flash Lite via Google AI Studio free tier (exact id in `.env` as `GEMINI_MODEL`), temperature 0, thinking setting fixed and identical in all configurations. Same model for pilot and final runs.
- **Free-tier limits:** 15 RPM, 250K TPM, 500 RPD. Runner uses ~80-90% of these (`LLM_RPM_LIMIT=12`, `LLM_TPM_LIMIT=200000`, `LLM_RPD_LIMIT=450` in `.env`).
- **Budget estimate (to be replaced by pilot measurements):** ~10 LLM calls per run; pilot ~150 calls; core grid (3 configs x 28 tasks x 1 rep) ~840; with 3 reps ~2,500; scaling curve ~1,100. At 450 calls/day the whole study is roughly 9 days, so the runner must stop and resume.
- **Fallback:** if the pilot shows `monolith` near 0% or 100% pass rate, the model or tasks need changing (a stronger model with billing enabled for the eval period is the option); decide with Vedant before the full grid.
- **Env vars (names only):** `GEMINI_API_KEY`, `GEMINI_MODEL`, `LLM_TEMPERATURE`, `LLM_RPM_LIMIT`, `LLM_TPM_LIMIT`, `LLM_RPD_LIMIT`. `.env` is gitignored; `.env.example` holds placeholders only. `scripts/check_key.py` confirmed a working call with provider-reported token usage.

## Phase 3 results (retriever FROZEN: no tuning of descriptions, examples, retriever settings or held-out queries without logging a new experiment version)

- Retriever: BM25 (`rank-bm25`) + dense (`fastembed`, `BAAI/bge-small-en-v1.5`) + RRF (k=60). One document per tool, no chunking, no vector store (numpy matrix cached on disk under `workspace/_embedding_cache/`).
- Held-out set: 126 queries (3 per tool) in `eval/retrieval_queries.py`; leakage test (no 5-word overlap with description/examples) passes after rewording one query.

| retriever | recall@3 | recall@4 |
|---|---|---|
| bm25 | 0.587 | 0.643 |
| dense | 0.659 | 0.730 |
| hybrid RRF | 0.706 | 0.746 |

- Hybrid misses at k=4: 32 of 126. Approximate hand classification (not a measurement): ~7 vague queries, ~10 confusable-neighbour cases (distractor design working: e.g. `rank_strategies_by_slippage` vs `compute_implementation_shortfall`), ~14 vocabulary gaps (acronyms such as VWAP/PSI/RBI MPC in tool text vs plain language in queries; no stemming).
- "Hub" tools that appear in many unrelated misses: `simulate_passive_resting_timeout`, `rank_strategies_by_slippage`, `get_cross_asset_beta_and_index_move`.
- Per-query recall understates agent-level recall because the agent can rephrase and retry; `discovery_miss` in the tracer and the `jit_router_oracle` configuration measure this end to end.
- Optional later experiment (separate, clearly labelled, must use a FRESH query set): stemming, acronym expansion, tightening hub descriptions.

## Open design decisions (do not silently decide; ask Vedant)

- **Offloading gap (decide at Phase 4b):** offloaded outputs return a path plus preview, but no tool can read the file. Recommended: a small `read_scratchpad` tool bound only in the offloading configs, outside the 42-tool count and outside retrieval. Alternative: richer previews.
- **Task count (decide before Phase 5):** 25 + 3 controls = 28 (confirm).
- **Daily-limit timezone:** the 4a agent must state which timezone defines the "day" in the usage ledger and why (Google's quota reset boundary should be checked).
- Resolved: embedding model (fastembed bge-small), import style, Phase 0 data issues.

## Phase checklist

Status key: [x] done and tested, [~] partial (explain), [ ] not started

- [x] Data layer: `schema.py`, `seed_desk_data.py`, `data/desk.db`, parquet files generated
- [x] `src/tools/tca_math.py` and `tests/test_tca_math.py` (5 tests passing)
- [x] **Phase 0**: seed-data audit and fixes, `src/data_gen/ground_truth.py`, `tests/test_seed_data.py`
- [x] **Phase 1**: `registry.py` (+ `db.py` helper), `tests/test_registry.py`
- [x] **Phase 2a**: OMS + sim + write tools (`oms_tools.py` 8 tools, `sim_tools.py` 7 tools)
- [x] **Phase 2b**: L2 + rules + alpha tools (`l2_tools.py` 8, `rules_tools.py` 6, `alpha_tools.py` 6)
- [x] **Phase 2c**: regime tools (`regime_tools.py` 7 tools, `src/tools/__init__.py`) and 42-tool exact-name test
- [x] **Phase 3**: `src/retrieval/hybrid_router.py`, `eval/retrieval_queries.py`, `eval/retrieval_report.py`, `tests/test_hybrid_router.py` (recall table above)
- [x] `PROTOCOL.md` committed (claims, 10 pp margin, frozen settings, scaling, limitations)
- [x] Environment: `.env` + `.env.example` + `scripts/check_key.py` (live call verified)
- [x] **Phase 4a**: llm.py, tracer.py, live check passed
- [x] **Phase 4b**: agent_loop.py, toolbox.py (+ read_scratchpad, a harness tool outside the 42), prompts.py (system prompt v1, frozen), monolith.py (monolith, monolith_offload)
- [x] **Phase 4c**: jit_toolbox.py, jit_router.py (jit_router, jit_router_oracle); smoke-tested live
- [x] **Phase 5**: eval/task_types.py, grading.py, run_db.py, benchmark_tasks.py (28 tasks: T1 x5, T2 x8, controls x3, T3 x8, T4 x4), data_checks.py; probe_n verified all 4 data assumptions
- [~] **Phase 6**: eval/run_benchmark.py (resumable, per-run DB copies) and eval/report.py (paired bootstrap) written; pilot not yet run
- [ ] jit_subagents (4d): not built; decide after the pilot
- [ ] Scaling curve (20/42/80 tools): not built

## 42-tool table (name, domain, core/thin, is_write, test file)

> TODO (agent): generate this table from the registry and paste it here. It was requested after Phase 2 and is still missing.

## Test status

- Last fully recorded run: `pytest -q` -> 67 passed (2026-12-17, 9 test files, before Phase 3).
- Phase 3: `tests/test_hybrid_router.py` had 1 failure (leakage, one generic 5-word overlap) before one held-out query was reworded; expected 13 passed after. **Full-suite count after Phase 3 not yet recorded: run `python -m pytest -q -rs` and update this line (date, command, result).**
- Last full run: `python -m pytest -q` -> 136 passed (28 new in Phase 4a + 108 earlier), 2026-12-18, venv active.
- Update this line after every run.

## Decisions log (append only)

- 2026-12-17: Primary TCA benchmark is IS vs arrival mid, positive = cost; VWAP slippage is secondary and named separately.
- 2026-12-17: Build via Antigravity (Gemini) in phases with gates; BUILD_BRIEF.md is the plan.
- 2026-12-17: `EX_DIVIDEND` (`d_corp_stale`) moved to `2026-12-10` (Thursday) so all 3 scenarios have distinct weekday dates.
- 2026-12-17: `THROTTLE_WINDOW` (`d_throttle`) set to `14:15-14:45` on `2026-12-11` (replaces spec's `14:05-14:20`); `RBI_MPC` kept at `10:00-10:30`.
- 2026-12-17: Kept 20 trading days (`2026-11-18` to `2026-12-15`) instead of spec's 30 trading days.
- 2026-12-17: `estimate_schema_tokens` uses an approximate `ceil(len(json)/4)` heuristic (`tiktoken` is not installed).
- 2026-12-17: Reworded 1 held-out query (get_bid_ask_spread_regime) to remove a generic 5-word overlap; test unchanged. Done before any recall numbers were seen.
- 2026-12-18: Embedding model for retrieval: `fastembed` with `BAAI/bge-small-en-v1.5`; one document per tool; no vector store.
- 2026-12-18: Retriever, tool descriptions and held-out queries frozen after Phase 3 (recall@4 hybrid 0.746). Any later change = new experiment version, evaluated on fresh queries.
- 2026-12-18: PROTOCOL.md committed: Claim A margin 10 pp (paired bootstrap), Claim B tokens and peak context, scaling curve is a core deliverable.
- 2026-12-18: LLM = Gemini 3.5 Flash Lite (only text model with a usable free-tier daily cap: 15 RPM / 250K TPM / 500 RPD; Flash/Hydrogen models allow only 20 RPD). Temperature 0; thinking setting fixed across configs; thinking tokens recorded and counted in total_tokens.
- 2026-12-18: LLM_THINKING_BUDGET set to <the value you finally used, e.g. none> (budget 0 returned HTTP 400 on this model). Fixed for ALL configurations; thinking tokens are still recorded and counted in total_tokens.
- 2026-12-18: tool_schema_tokens in traces is an ESTIMATE (len/4), named tool_schema_tokens_est; every other token count is provider-reported.
- 2026-12-18: Antigravity quota ran out; Phase 4a was written by hand with chat assistance. Daily-quota "day" uses America/Los_Angeles (verify against AI Studio).
- 2026-12-18: Only 400 failed in the live check; client correctly does not retry 4xx other than 429. SDK has its own retry layer: pin it explicitly before the full benchmark so no uncounted requests occur.
Max turns = 25 for every configuration.
System prompt v1 is frozen, and each trace records its hash.
read_scratchpad is a harness tool outside the 42 and is bound only in offload configurations.
Phase 4b done, with the new test count.
- 2026-12-18: Smoke results (throttle task, n=1 each): monolith total 26,407 tokens / peak 8,885 / schema ~9,230 per turn; jit_router 7,745 / 2,382 / ~1,364; oracle 2,629 / 1,404 / 635. All four configs answered correctly.
- 2026-12-18: Success is detected by the ABSENCE of an `error` key, not by `ok` (the real registry adds no `ok` on success).
- 2026-12-18: JIT binding is staged: tools discovered in a step are callable from the next step. top_k=4, active cap=12, LRU eviction, max_turns=25 for every config.
- 2026-12-18: 28 tasks; expected causes and forbidden actions come from ground_truth.py. Judgement calls: T3-04 accepts THROTTLE or PAUSE_STRATEGY (not KILL_SWITCH) and forbids config proposals; tickets are optional on trap tasks; T2-01 gold lists only rank_strategies_by_slippage.
- 2026-12-18: probe_n confirmed: PAIRS_BANKING_V1 worst mean IS (2.263 bps, a clean control); T4-03 n=4; C-03 window n=14; no THROTTLE_LIMIT rejects outside MOMENTUM_INTRADAY_V2 on 2026-12-11.
- 2026-12-18: Experiments are versioned: workspace/benchmark/<experiment>/. Pilot results go in experiment "pilot" and are NOT part of the final result. Any change to a frozen setting = a new experiment id.

## Session log (newest first; one line per work chunk)
- 2026-12-18: Phase 4a done: llm.py, tracer.py, 3 test files (28 tests) + live check script; fixed a 400 by changing the thinking setting; full suite 136 passed.
- 2026-12-18: Rewrote PROGRESS.md to current state (Phase 3 results, protocol, model/limits, 4a spec).
- 2026-12-18: Verified API key with `scripts/check_key.py` (provider token usage returned); `.env.example` updated with placeholder variable names.
- 2026-12-18: Committed PROTOCOL.md; chose model and limits.
- 2026-12-18: Phase 3 closed: ran `python -m eval.retrieval_report` (table above); analysed 32 hybrid misses; retriever frozen.
- 2026-12-18: Added Phase 3 files (`hybrid_router.py`, `retrieval_queries.py`, `retrieval_report.py`, `test_hybrid_router.py`); fixed `docstring` -> `description` key and one leakage overlap.
- 2026-12-17: Phase 2c gate reached: added `src/tools/__init__.py` and `tests/test_regime_tools.py` (42-tool exact-name check + regime tests), `pytest -q` 67 passed.
- 2026-12-17: Created `src/tools/regime_tools.py` (7 regime/volatility tools).
- 2026-12-17: Phase 2b gate reached: added `tests/test_l2_tools.py`, `tests/test_rules_tools.py`, `tests/test_alpha_tools.py`, `pytest -q` 58 passed.
- 2026-12-17: Created `src/tools/alpha_tools.py`, `rules_tools.py`, `l2_tools.py` (20 tools).
- 2026-12-17: Phase 2a gates reached (`oms_tools.py` 8 tools, `sim_tools.py` 7 tools incl. 3 guarded writes), `pytest -q` 34 passed.
- 2026-12-17: Phase 1 complete: `registry.py` (`ToolRegistry`, `RuntimeConfig`, `@register_tool`, shared arg types, `make_envelope`, offloader), `db.py` (`PRAGMA query_only = ON`, path overrides, `normalize_symbol`), tests.
- 2026-12-17: Phase 0 complete: regenerated `data/desk.db` + `data/parquet/`, added `tests/test_seed_data.py`, `ground_truth.py`; single seeded generator, fixed timestamps.
- 2026-12-17: Project state recorded. Schema, seed, tca_math and tests done by Vedant.

## Next action (rewrite this at the end of every session)

**Phase 4a. Plan first, wait for Vedant's OK, then build. Do not start 4b.** Read PROTOCOL.md first; everything built must support its metrics and frozen settings. Tasks:

1. **`src/harness/llm.py`**
   - `LLMClient` interface: input = system prompt, message history, tool schemas; output = assistant text, tool calls, provider-REPORTED token usage (input, output, thinking). Never estimate tokens ourselves.
   - `GeminiClient` (real; `google-genai` SDK; style reference `scripts/check_key.py`) and `FakeLLM` (scripted responses incl. tool calls and token counts; all harness tests run offline). State which SDK calls are used for function calling and why.
   - One shared config object (all from env vars listed above): model, temperature, thinking setting fixed for all configurations.
   - Rate limiting inside the client: RPM limiter; sliding 60 s window of provider-reported tokens for TPM. Injectable clock so tests never really sleep.
   - Persistent daily ledger `workspace/usage_ledger.json` (gitignored) counting EVERY API attempt incl. retries/failures per calendar day; at `LLM_RPD_LIMIT` raise `QuotaExhausted` (runner stops and resumes later); survives restarts. State the timezone used for the day boundary and why.
   - Retry with capped exponential backoff on 429/transient 5xx; every attempt counted.
2. **`src/harness/tracer.py`**: one JSON per run with run_id, config, task_id, repetition, model, timestamp; per turn: input/output/thinking tokens, `tool_schema_tokens`, `active_tool_count`, tool calls (name+args), latency; run totals: input/output/total tokens (thinking included), `peak_context_tokens` (max input tokens of any single call by any single agent), `llm_turns`, `tool_calls_count`, `wall_clock_sec`; `discover_tools_calls`, `discovery_miss`, `wrong_tool_calls`, `tool_arg_errors` (results with `error.type == "arg_validation"`), `first_try_tool_selection_accuracy`; per-agent token breakdown (for `jit_subagents` total vs peak); final answer; empty slots `db_assertion_passed`, `root_cause_match`. Record failures; never hide or mutate data.
3. **Tests (FakeLLM only, no network, never touch repo ledger file):** (a) totals/peak from a scripted multi-turn multi-agent trace; (b) `QuotaExhausted` at the limit and ledger persists across two client instances; (c) RPM limiter delays calls using the fake clock; (d) thinking tokens counted in total_tokens.

**Phase 4b (blocked on two inputs from Vedant):** (1) the public signatures of src/tools/registry.py (execute, export_schemas, list_tools, estimate_schema_tokens, RuntimeConfig); (2) the offloading decision (recommended: a small `read_scratchpad` tool, outside the 42 and outside retrieval, bound only in offloading configs). Then build: src/harness/agent_loop.py (shared ReAct loop using LLMClient, tracer, registry.execute, max-turn cap, one frozen system prompt), monolith.py (all 42 tools, offload OFF), monolith_offload.py (offload ON + read_scratchpad), tests with FakeLLM only. Stop at the gate.

4. No new dependencies without asking. `.env` and `workspace/` stay gitignored. Update this file after each file. At the gate show pytest output and one example trace JSON.

**Vedant's checks at the gate:** trace token counts are non-zero and look real; ledger file exists in `workspace/` and is untracked; one live call through `GeminiClient` increments the ledger by exactly one; `git check-ignore -v .env` matches.

**Also pending (small):** generate the 42-tool table above; record the full-suite pytest count.
80 passed in 23.02s

## Handoff prompt for a new agent (paste as the first message)

> You are taking over an in-progress project. Read `PROGRESS.md`, then `PROTOCOL.md`, then `BUILD_BRIEF.md`. Follow the Resume protocol in PROGRESS.md exactly. Run `python -m pytest -q` first and compare to the recorded test status. Do only the phase under "Next action", plan first, wait for my OK, stop at the gate, and update PROGRESS.md after every completed file. Never open or print `.env`. If anything contradicts the code, trust the code and tell me.
