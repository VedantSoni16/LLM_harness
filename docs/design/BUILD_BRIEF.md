# BUILD_BRIEF.md: Quant-JIT, continue from current state

You are continuing an existing project. Read this file fully, then read `PROJECT_SPEC.md` (original spec) and `CHANGE_SPEC.md` (architecture review). **Where they conflict, CHANGE_SPEC.md wins.** Where either conflicts with the code already in the repo, stop and ask me; do not silently pick one.

## 0. Ground rules (apply to every phase)

1. **Work one phase at a time.** At the end of a phase, stop, summarise what you did, show test output, and wait for me to say "next". Never start the next phase on your own.
2. **Plan first.** At the start of each phase, write a short plan (files to create or edit, function names, assumptions) and wait for my OK before writing code if the plan contains any assumption you are unsure about.
3. **Small diffs.** Do not rewrite or reformat existing files. Do not edit `src/tools/tca_math.py` or `tests/test_tca_math.py` except to fix a real bug, and tell me if you do.
4. **Do not add dependencies** without asking. Check `pyproject.toml` and the installed venv first.
5. **Everything must be testable without an LLM API key or quota.** Build a thin `LLMClient` interface (`src/harness/llm.py`) with a real implementation and a `FakeLLM` that replays scripted tool calls. All harness tests use `FakeLLM`.
6. **Environment is Windows + PowerShell + `.venv`.** Give PowerShell-compatible commands. Use `pathlib`, never hard-coded `/` paths.
7. **Keep the repo's actual layout** (e.g. `data/parquet/` if that is what exists). Do not rename folders to match the spec. Note any mismatch and adapt.
8. **No invented facts.** If a spec detail is missing (column name, enum value), read `schema.py` and `seed_desk_data.py`. If still unclear, ask.
9. **Consistent argument names across all tools:** `strategy_id`, `symbol`, `start_date`, `end_date`, `side`. Define them once as shared Pydantic types in `registry.py`.
10. After each phase run `pytest -q` and report the result honestly. Do not mark something done if a test fails or was skipped.

## 1. What this project is

Quant-JIT benchmarks three LLM agent harnesses (`monolith`, `jit_router`, `jit_subagents`) plus two ablations (`monolith_offload`, `jit_router_oracle`) on TCA forensics for a synthetic 6-strategy NSE desk. Same model, same DB, same 42 tools across all configurations. The goal is trustworthy experimental conclusions, not a product. Prefer small changes over infrastructure.

## 2. Current state (already done by me)

- `src/data_gen/schema.py`, `src/data_gen/seed_desk_data.py`, `data/desk.db`, `data/parquet/`
- `src/tools/tca_math.py` with `aggregate_parent_orders`, side-sign convention, implementation shortfall in bps, quantity-weighted fills, markout, unfilled opportunity cost, summary with CI and markout baseline
- `tests/test_tca_math.py`: 5 tests passing
- Nothing else exists yet: no registry, tools, retrieval, harness, or eval.

`tca_math.py` is the single source of truth for TCA maths. Tool modules **must call it** and never re-implement the formulas.

## 3. Non-negotiable design requirements (from CHANGE_SPEC)

- **TCA definition:** IS (bps) = `side_sign * (fill_price - arrival_mid) / arrival_mid * 10000`, buy = +1, sell = -1, positive = cost. Parent-level aggregation by `parent_algo_id` with qty-weighted fill price. VWAP slippage is a separately named secondary metric.
- **Every analytic tool returns** `n` and a CI or standard error where meaningful. All `simulate_*` tools return `"method": "historical_replay"` and a short `limitations` string.
- **`simulate_passive_resting_timeout`** returns a trade-off table per candidate timeout: fill rate, avg slippage on filled orders, estimated cost of unfilled quantity. No single "recommended" number.
- **Markout** is side-signed (negative = moved against the fill) and is compared against a baseline (long-resting `resting_sec > 30` vs short-resting orders on the same symbols and dates).
- **Write tools** (`propose_strategy_config_patch`, `trigger_oms_kill_switch_or_throttle`, `generate_tca_incident_ticket`) are orchestrator-only in `jit_subagents`; workers are read-only.
- **3 clean control strategies:** `PAIRS_BANKING_V1`, `VOL_BREAKOUT_V2`, `CLOSE_AUCTION_ARB` have normal noise only. Correct outcome on them is "no fault found" and the write tables stay unchanged.
- **Retrieval test queries are held out:** no verbatim overlap with tool example queries.
- **All 42 tools must exist** with schema and docstring (tool count is the experimental variable). Only ~15-18 need deep logic; the rest are thin but real (valid schema, simple SQL/pandas, plausible output).

Exact 42 tool names (do not rename):
- OMS (8): `list_active_strategies`, `rank_strategies_by_slippage`, `query_fix_drop_copies`, `compute_implementation_shortfall`, `compute_ack_to_fill_latency_percentiles`, `get_order_reject_and_cancel_breakdown`, `analyze_passive_vs_aggressive_fill_split`, `get_venue_routing_distribution`
- L2 (8): `compute_post_fill_markout_curve`, `get_l2_orderbook_imbalance_at_fills`, `get_bid_ask_spread_regime`, `detect_quote_stuffing_or_book_flicker`, `estimate_temporary_vs_permanent_impact`, `check_queue_position_starvation`, `fetch_institutional_block_bulk_deals`, `compute_intraday_vwap_slippage_by_bucket`
- Regime (7): `get_intraday_parkinson_volatility`, `get_volume_participation_rate`, `check_delivery_percentage_spike`, `get_cross_asset_beta_and_index_move`, `detect_intraday_liquidity_droughts`, `compute_amihud_illiquidity_ratio`, `get_intraday_return_autocorrelation`
- Alpha (6): `compute_signal_decay_ic`, `check_alpha_to_execution_lag`, `analyze_signal_crowding_correlation`, `get_feature_drift_psi`, `decompose_pnl_by_alpha_decile`, `check_stale_market_data_ticks`
- Rules (6): `check_exchange_throttle_events`, `check_sebi_surveillance_status`, `check_corporate_action_calendar`, `get_macro_and_rbi_event_timestamps`, `check_price_band_or_circuit_hits`, `audit_margin_and_collateral_utilization`
- Sim + writes (7): `simulate_passive_resting_timeout`, `simulate_twap_slice_intervals`, `simulate_venue_routing_override`, `simulate_volatility_adaptive_spread_offset`, `propose_strategy_config_patch`, `trigger_oms_kill_switch_or_throttle`, `generate_tca_incident_ticket`

Deliberate distractors to keep overlapping: `compute_implementation_shortfall`, `rank_strategies_by_slippage`, `compute_intraday_vwap_slippage_by_bucket`.

**Fully implement (core set):** `list_active_strategies`, `rank_strategies_by_slippage`, `query_fix_drop_copies`, `compute_implementation_shortfall`, `get_order_reject_and_cancel_breakdown`, `analyze_passive_vs_aggressive_fill_split`, `compute_post_fill_markout_curve`, `get_bid_ask_spread_regime`, `fetch_institutional_block_bulk_deals`, `check_exchange_throttle_events`, `get_macro_and_rbi_event_timestamps`, `check_corporate_action_calendar`, `check_stale_market_data_ticks`, `get_feature_drift_psi`, `compute_signal_decay_ic`, `simulate_passive_resting_timeout`, and the 3 write tools. Everything else: thin.

---

## PHASE 0: Audit and fix seed data (read-only audit first)

**Task:** Audit `schema.py` and `seed_desk_data.py` against CHANGE_SPEC sections 4.4 and 4.7. **Report findings before changing anything.** Check:
1. Are `PAIRS_BANKING_V1`, `VOL_BREAKOUT_V2`, `CLOSE_AUCTION_ARB` truly clean (no injected anomaly)?
2. Is delivery % stored per symbol per day, not on intraday bars?
3. Is there a single bar size (1-minute)?
4. Is the RBI event time sensible or labelled as a synthetic macro shock?
5. `d_corp_stale`: ex-dividend drop appears as apparent slippage only because `arrival_mid` is stale/unadjusted, with `stale_tick_flag = 1` and `feature_psi > 0.30` on the **same rows**?
6. Are `d_toxic` and `d_throttle` mechanically consistent with the spec (symbols, windows, `resting_sec > 30`, `THROTTLE_LIMIT` rejects)?
7. Does the generator use a fixed seed (deterministic)?

Then propose minimal fixes, wait for my OK, apply them, regenerate data, and add `tests/test_seed_data.py` asserting each ground-truth scenario exists and each control strategy has no injected anomaly.

**Gate:** audit report approved, `pytest -q` green, seed script reproducible.

## PHASE 1: `src/tools/registry.py`

- `@register_tool(domain=..., examples=[...])` decorator.
- Strict Pydantic input schema per tool, built from shared arg types (rule 9).
- Standard output envelope: `{"data":..., "n":int|None, "ci":..., "method":..., "limitations":...}`.
- Retrieval document builder (name + docstring + domain + examples).
- Scratchpad offloader: when serialized output exceeds a configurable char threshold (default 2000), write to `workspace/<run_id>/<tool_call_id>.json|csv` and return a compact summary plus the path. Offloading must be **switchable per run** (needed for `monolith` vs `monolith_offload`).
- Registry API: list tools, get tool by name, export LLM-facing JSON schemas, count tokens of schemas (needed later for the scaling curve).
- Tests: registration, schema export, offload on/off, duplicate-name rejection.

**Gate:** tests green; show me one registered dummy tool end to end.

## PHASE 2a: OMS + sim + write tools
## PHASE 2b: L2 + rules + alpha tools
## PHASE 2c: Regime tools and remaining thin tools

Rules for all of Phase 2:
- Tools call `tca_math.py`; they never duplicate formulas.
- Read-only tools open SQLite read-only. Write tools write only to `config_proposals`, `incident_tickets`, `oms_kill_switches`.
- Write tools validate inputs and refuse nonsense (unknown strategy, absurd parameter values).
- One unit test per core tool against known seeded data. One smoke test per thin tool (valid schema, returns envelope).
- At the end of 2c, a test asserts the registry has **exactly 42 tools** with the exact names above.

**Gate each sub-phase:** `pytest -q` green. Before 2c finishes, show me a table: tool name, domain, core/thin, test file.

## PHASE 3: `src/retrieval/hybrid_router.py`

- BM25 (`rank-bm25`), dense embeddings, RRF fusion. Embedding model must run locally/free; ask me which one before choosing. Cache embeddings to disk.
- Discovery query schema (`domain`, `action_intent`, `entities_involved`), top-k (4 for single agent, 3 for subagents).
- `evaluate_recall_at_k(test_queries, k)` reporting recall@3 and recall@4 for **BM25-only, dense-only and hybrid**.
- Create `eval/retrieval_queries.py`: 3-5 **held-out** queries per tool, written in task-prompt style. Add a test that fails if any held-out query shares verbatim text with the tool's example queries.
- Print a recall table.

**Gate:** table shown; leakage test green.

## PHASE 4a: tracer + LLM interface
## PHASE 4b: `monolith` and `monolith_offload`
## PHASE 4c: `jit_router` and `jit_router_oracle`
## PHASE 4d: `jit_subagents`

- `tracer.py`: per-turn and per-span: input/output/total tokens, `peak_context_tokens`, llm turns, tool calls, `wrong_tool_calls`, `tool_arg_errors`, `first_try_tool_selection_accuracy`, wall clock, active toolset size per turn, `discover_tools` call count, `discovery_miss` flag (a `gold_tools` tool was needed but never surfaced).
- `jit_router`: starts with only `discover_tools`; merges retrieved schemas; **active-set cap (config, default 12) with LRU eviction**.
- `jit_router_oracle`: injects the task's `gold_tools` instead of retrieving.
- `monolith_offload`: all 42 tools bound, offloading on.
- `monolith`: all 42 bound, offloading off.
- `jit_subagents`: orchestrator has only `delegate_subtask`; workers via `asyncio.gather`, read-only tools only; orchestrator alone holds write tools. Report **total tokens** (sum over all agents) and **peak context** (max over any one agent) separately.
- Subagent check: orchestrator's final conclusion must contain cross-domain evidence no single worker saw alone (add a hook the eval can inspect).
- All five configs share one code path for the ReAct loop wherever possible; differences only where the design says so. Test each with `FakeLLM`.

**Gate each sub-phase:** `FakeLLM` end-to-end test per config; show me a trace JSON example.

## PHASE 5: `eval/benchmark_tasks.py`

- 25 tasks across 4 tiers (5 / 8 / 8 / 4) **plus 3 no-fault control tasks** (one per clean strategy). Total 28. Flag it if you think this should be different.
- Each task: `id`, `tier`, `prompt`, `gold_tools: list[str]`, `expected_root_cause` (enum or short string, never free text), `expected_db_state` (Tier 3/4 and controls).
- `d_corp_stale` and all control tasks assert **no** config proposal and **no** kill switch. `d_throttle` expects throttle/pacing action, not an alpha-signal change. `d_toxic` expects a shorter `resting_timeout_sec` proposal for `STATARB_MIDCAP_V1`.
- Rubric: reward "insufficient evidence" when `n` is small; penalise confident claims from tiny samples.
- Deterministic DB assertions run against a **fresh copy of `desk.db` per run** so runs never contaminate each other.

**Gate:** I review the task list before you write the runner.

## PHASE 6: `eval/run_benchmark.py`

- Runs 5 configs x tasks x 3 repetitions. Support `--configs`, `--tasks`, `--reps`, `--dry-run` (FakeLLM) so I can test cheaply.
- Resume support: skip completed (config, task, rep) results already on disk. Essential for free-tier quotas.
- Exports JSON, CSV, Markdown. Report mean and spread, total vs peak tokens, and a section attributing improvement to offloading vs retrieval vs subagent isolation (monolith -> monolith_offload -> jit_router -> jit_router_oracle; jit_subagents separately).

**Gate:** dry-run produces all three report files.

## PHASE 7 (optional): scaling curve at 20 / 42 / 80 tools

Only if I ask.

---

## Definition of done

All five configs run end to end and export JSON/CSV/Markdown; report separates offloading, retrieval and subagent contributions; held-out recall for BM25, dense, hybrid; control tasks show no invented faults; variance across 3 runs; total and peak tokens; simulator outputs carry `n`, CI and replay label; `pytest -q` green.

## Start now

Begin with **Phase 0 audit only**. Do not modify anything yet. Report findings and wait.
