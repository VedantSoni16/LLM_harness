# PROGRESS.md: Quant-JIT live status and handoff

> **Any agent starting a session: read this file FIRST, then BUILD_BRIEF.md. Do not start work until you have read "Resume protocol" and "Next action".**
> Last updated: 2026-12-17 (by: Vedant, initial state)

## Resume protocol (for every agent, every session)

1. Read this file, then `BUILD_BRIEF.md`. Read `PROJECT_SPEC.md` and `CHANGE_SPEC.md` only for the phase you are about to do. CHANGE_SPEC wins over PROJECT_SPEC; **the real code (`schema.py`) wins over both**.
2. Run `pytest -q`. Compare with "Test status" below. If they disagree, say so and fix or report before new work.
3. Do **only** the phase named in "Next action". Stop at its gate.
4. **Update this file as you work, not just at the end**: after every completed file or tool, tick its box, update "Test status" and add one line to the Session log. Limits can cut a session off at any moment, so unrecorded work is lost work.
5. When you finish or are about to run out of budget, rewrite "Next action" so a brand-new agent with zero memory can continue exactly where you stopped.
6. Never mark a box done unless its test passes. Write "partial" with details instead.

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
| symbols like `BALAMINES` | stored as `BALAMINES.NS`; tools must accept both and normalise to `.NS` |
| timestamps | ISO text, e.g. `2026-11-18T11:17:02` (sort lexicographically) |

`tca_math.py` public API (do not re-implement; call it): `side_sign`, `implementation_shortfall_bps`, `vw_avg_fill_price`, `aggregate_parent_orders` (needs columns `parent_algo_id, strategy_id, symbol, side, arrival_mid_px, fill_px, order_qty, filled_qty, submit_ts`), `vwap_slippage_bps`, `markout_bps`, `unfilled_opportunity_cost_bps`, `summarize_with_ci` (flags `insufficient_evidence` when n < 5), `markout_baseline_comparison`.

## Known data issues (resolved in Phase 0)

- All Phase 0 issues resolved: `EX_DIVIDEND` (`d_corp_stale`) moved to `2026-12-10` (Thursday) with consistent `dividend / price * 10000` apparent IS; `d_toxic` (`2026-12-14`) has `POST_CLOSE` `BLOCK_DEAL` events for both `BALAMINES.NS` and `SIGACHI.NS` plus >=10 long-resting and >=8 short-resting orders per symbol; `d_throttle` (`2026-12-11` `14:15-14:45`) has 12 parent orders, `THROTTLE_LIMIT` rejects, and elevated ack latency; `2026-11-25` `HDFCBANK.NS` `BLOCK_DEAL` kept as routine context; `20`-day window kept (spec said 30 trading days).

## Open design decisions (do not silently decide; ask Vedant)

- **Offloading gap:** offloaded outputs return a path plus preview, but no tool can read the file. Options: add a `read_scratchpad` tool (then it is a 43rd tool; keep it out of the 42-tool count and out of retrieval) or make previews richer. Decide before Phase 4.
- Task count: 25 + 3 controls = 28 (confirm).
- Embedding model for Phase 3 (must be free/local).
- Import style: confirm how existing `tests/test_tca_math.py` imports modules and match it.

## Phase checklist

Status key: [x] done and tested, [~] partial (explain), [ ] not started

- [x] Data layer: `schema.py`, `seed_desk_data.py`, `data/desk.db`, parquet files generated
- [x] `src/tools/tca_math.py` and `tests/test_tca_math.py` (5 tests passing)
- [x] **Phase 0**: seed-data audit and fixes, `src/data_gen/ground_truth.py`, `tests/test_seed_data.py`
- [x] **Phase 1**: `registry.py` (+ `db.py` helper), `tests/test_registry.py`
- [x] **Phase 2a**: OMS + sim + write tools (`oms_tools.py` 8 tools, `sim_tools.py` 7 tools)
  - [x] list_active_strategies
  - [x] compute_implementation_shortfall
  - [x] rank_strategies_by_slippage
  - [x] query_fix_drop_copies
  - [x] get_order_reject_and_cancel_breakdown
  - [x] analyze_passive_vs_aggressive_fill_split
  - [x] (thin) compute_ack_to_fill_latency_percentiles, get_venue_routing_distribution
  - [x] simulate_passive_resting_timeout (trade-off table, `method: historical_replay`)
  - [x] (thin) simulate_twap_slice_intervals, simulate_venue_routing_override, simulate_volatility_adaptive_spread_offset
  - [x] propose_strategy_config_patch, trigger_oms_kill_switch_or_throttle, generate_tca_incident_ticket (validated writes)
- [x] **Phase 2b**: L2 + rules + alpha tools (`l2_tools.py` 8, `rules_tools.py` 6, `alpha_tools.py` 6)
- [x] **Phase 2c**: regime tools (`regime_tools.py` 7 tools, `src/tools/__init__.py`) and 42-tool exact-name test
- [ ] **Phase 3**: `hybrid_router.py`, held-out queries, recall table (BM25 / dense / hybrid)
- [ ] **Phase 4a**: `tracer.py` + `llm.py` (`LLMClient`, `FakeLLM`)
- [ ] **Phase 4b**: `monolith`, `monolith_offload`
- [ ] **Phase 4c**: `jit_router`, `jit_router_oracle`
- [ ] **Phase 4d**: `jit_subagents`
- [ ] **Phase 5**: `benchmark_tasks.py` (28 tasks with `gold_tools`, expected DB state)
- [ ] **Phase 6**: `run_benchmark.py`, 3 reps, JSON/CSV/Markdown report
- [ ] Phase 7 (optional): scaling curve

## Test status

- Last full run: `pytest -q` -> 67 passed in 18.90s (2026-12-17, all 42 tools verified across 9 test files)
- Update this line after every run: date, command, result.

## Decisions log (append only)

- 2026-12-17: Primary TCA benchmark is IS vs arrival mid, positive = cost; VWAP slippage is secondary and named separately.
- 2026-12-17: Build via Antigravity (Gemini) in phases with gates; BUILD_BRIEF.md is the plan.
- 2026-12-17: `EX_DIVIDEND` (`d_corp_stale`) moved to `2026-12-10` (Thursday) so all 3 scenarios have distinct weekday dates.
- 2026-12-17: `THROTTLE_WINDOW` (`d_throttle`) set to `14:15-14:45` on `2026-12-11` (replaces spec's `14:05-14:20`); `RBI_MPC` kept at `10:00-10:30`.
- 2026-12-17: Kept 20 trading days (`2026-11-18` to `2026-12-15`) instead of spec's 30 trading days.
- 2026-12-17: `estimate_schema_tokens` uses an approximate `ceil(len(json)/4)` heuristic (`tiktoken` is not installed).
- 2026-12-17: Reworded 1 held-out query (get_bid_ask_spread_regime) to remove a generic 5-word overlap; test unchanged

## Session log (newest first; one line per work chunk)

- 2026-12-17: Phase 2c gate reached: added `src/tools/__init__.py` and `tests/test_regime_tools.py` (42-tool exact-name check + regime tests), `pytest -q` 67 passed.
- 2026-12-17: Created `src/tools/regime_tools.py` (7 regime/volatility tools).
- 2026-12-17: Phase 2b gate reached: added `tests/test_l2_tools.py`, `tests/test_rules_tools.py`, `tests/test_alpha_tools.py`, `pytest -q` 58 passed.
- 2026-12-17: Created `src/tools/alpha_tools.py` (6 alpha/data-health tools: 3 core + 3 thin).
- 2026-12-17: Created `src/tools/rules_tools.py` (6 rules/calendar tools: 3 core + 3 thin).
- 2026-12-17: Created `src/tools/l2_tools.py` (8 L2 tools: 3 core + 5 thin, using `tca_math` and `l2_orderbook_snapshots.parquet`).
- 2026-12-17: Phase 2a-ii gate reached: fixed `get_type_hints` in `registry.py`, added `tests/test_sim_tools.py` (6 tests), `pytest -q` 34 passed.
- 2026-12-17: Added `RootCauseCode` to `src/data_gen/ground_truth.py` and created `src/tools/sim_tools.py` (4 `simulate_*` + 3 `is_write=True` tools).
- 2026-12-17: Phase 2a-i gate reached: added `tests/test_oms_tools.py` (12 tests/cases), `pytest -q` 28 passed, 1 skipped.
- 2026-12-17: Created `src/tools/oms_tools.py` (8 OMS tools: 6 core + 2 thin, using `tca_math.py` and `connect_ro`).
- 2026-12-17: Phase 1 complete: added `tests/test_registry.py` (6 tests, 1 skipped `simulate_*` placeholder), `pytest -q` 16 passed, 1 skipped.
- 2026-12-17: Created `src/tools/registry.py` (`ToolRegistry`, `RuntimeConfig`, `@register_tool`, shared arg types, `make_envelope`, `estimate_schema_tokens`, offloader).
- 2026-12-17: Created `src/tools/db.py` with `PRAGMA query_only = ON`, `set_db_path`/`set_parquet_dir` + env overrides, and `normalize_symbol`.
- 2026-12-17: Phase 0 complete: regenerated `data/desk.db` + `data/parquet/`, added `tests/test_seed_data.py` (6 tests), `pytest -q` 11 passed.
- 2026-12-17: Created `src/data_gen/ground_truth.py` and updated `src/data_gen/seed_desk_data.py` (single `np.random.Generator`, fixed `updated_at`, `d_corp_stale` moved to 2026-12-10, `d_toxic` block deals & cohorts, `d_throttle` 10+ parents & latency).
- 2026-12-17: Phase 0 read-only audit complete; `pytest -q` 5 passed; found `2026-12-12` is Saturday so `d_corp_stale`/`EX_DIVIDEND` never seeded.
- 2026-12-17: Project state recorded. Schema, seed, tca_math and tests done by Vedant. Nothing else started.

## Next action (rewrite this at the end of every session)

**Phase 2c gate reached (awaiting Vedant's "next").** All 42 tools are implemented and tested (`pytest -q`: 67 passed). Next is **Phase 3**: write a short plan for `src/retrieval/hybrid_router.py` (BM25 + local dense embeddings + RRF) and `eval/retrieval_queries.py` (held-out queries + leakage test + recall@3/recall@4 table), and ask Vedant which local/free embedding model & dependencies (`rank-bm25`, `sentence-transformers` / `fastembed` / etc.) to use before installing/building.

## Handoff prompt for a new agent (paste as the first message)

> You are taking over an in-progress project. Read `PROGRESS.md`, then `BUILD_BRIEF.md`. Follow the Resume protocol in PROGRESS.md exactly. Run `pytest -q` first and compare to the recorded test status. Do only the phase under "Next action", plan first, stop at the gate, and update PROGRESS.md after every completed file. If anything contradicts the code, trust the code and tell me.
