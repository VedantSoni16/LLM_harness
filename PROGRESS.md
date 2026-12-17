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

## Known data issues (resolve in Phase 0 BEFORE writing rules/alpha tools)

- `market_events` has only 3 rows: `RBI_MPC` 2026-12-11 10:00 (symbol NULL), `THROTTLE_WINDOW` 2026-12-11 14:15 (symbol NULL), `BLOCK_DEAL` 2026-11-25 15:30 on `HDFCBANK.NS`.
- **Missing:** an `EX_DIVIDEND` event for PERSISTENT (needed for the `d_corp_stale` trap).
- **Suspicious:** the block deal is on HDFCBANK, but `d_toxic` expects one on BALAMINES/SIGACHI. Confirm whether intentional.
- Throttle window should cover about 14:05-14:20 per spec; check `end_ts` and `payload_json`.
- Still to verify (Phase 0 checklist): control strategies truly clean; `d_corp_stale` rows have `stale_tick_flag=1` and `feature_psi>0.30` with arrival_mid stale around ex-date; fixed random seed; single 1-minute bar size.

## Open design decisions (do not silently decide; ask Vedant)

- **Offloading gap:** offloaded outputs return a path plus preview, but no tool can read the file. Options: add a `read_scratchpad` tool (then it is a 43rd tool; keep it out of the 42-tool count and out of retrieval) or make previews richer. Decide before Phase 4.
- Task count: 25 + 3 controls = 28 (confirm).
- Embedding model for Phase 3 (must be free/local).
- Import style: confirm how existing `tests/test_tca_math.py` imports modules and match it.

## Phase checklist

Status key: [x] done and tested, [~] partial (explain), [ ] not started

- [x] Data layer: `schema.py`, `seed_desk_data.py`, `data/desk.db`, parquet files generated
- [x] `src/tools/tca_math.py` and `tests/test_tca_math.py` (5 tests passing)
- [ ] **Phase 0**: seed-data audit and fixes, `tests/test_seed_data.py`
- [ ] **Phase 1**: `registry.py` (+ `db.py` helper), `tests/test_registry.py`
- [ ] **Phase 2a**: OMS + sim + write tools
  - [ ] list_active_strategies
  - [ ] compute_implementation_shortfall
  - [ ] rank_strategies_by_slippage
  - [ ] query_fix_drop_copies
  - [ ] get_order_reject_and_cancel_breakdown
  - [ ] analyze_passive_vs_aggressive_fill_split
  - [ ] (thin) compute_ack_to_fill_latency_percentiles, get_venue_routing_distribution
  - [ ] simulate_passive_resting_timeout (trade-off table, `method: historical_replay`)
  - [ ] (thin) simulate_twap_slice_intervals, simulate_venue_routing_override, simulate_volatility_adaptive_spread_offset
  - [ ] propose_strategy_config_patch, trigger_oms_kill_switch_or_throttle, generate_tca_incident_ticket (validated writes)
- [ ] **Phase 2b**: L2 + rules + alpha tools
- [ ] **Phase 2c**: regime tools and remaining thin tools; test asserts exactly 42 tools
- [ ] **Phase 3**: `hybrid_router.py`, held-out queries, recall table (BM25 / dense / hybrid)
- [ ] **Phase 4a**: `tracer.py` + `llm.py` (`LLMClient`, `FakeLLM`)
- [ ] **Phase 4b**: `monolith`, `monolith_offload`
- [ ] **Phase 4c**: `jit_router`, `jit_router_oracle`
- [ ] **Phase 4d**: `jit_subagents`
- [ ] **Phase 5**: `benchmark_tasks.py` (28 tasks with `gold_tools`, expected DB state)
- [ ] **Phase 6**: `run_benchmark.py`, 3 reps, JSON/CSV/Markdown report
- [ ] Phase 7 (optional): scaling curve

## Test status

- Last full run: `pytest -q` -> 5 passed (only `tests/test_tca_math.py` so far)
- Update this line after every run: date, command, result.

## Decisions log (append only)

- 2026-12-17: Primary TCA benchmark is IS vs arrival mid, positive = cost; VWAP slippage is secondary and named separately.
- 2026-12-17: Build via Antigravity (Gemini) in phases with gates; BUILD_BRIEF.md is the plan.

## Session log (newest first; one line per work chunk)

- 2026-12-17: Project state recorded. Schema, seed, tca_math and tests done by Vedant. Nothing else started.

## Next action (rewrite this at the end of every session)

**Start Phase 0, audit only.** Read `schema.py` and `seed_desk_data.py`; query `market_events` (including `payload_json`); report findings against the Known data issues list and the Phase 0 checklist in BUILD_BRIEF.md. Change nothing until Vedant approves the findings. Then update this file.

## Handoff prompt for a new agent (paste as the first message)

> You are taking over an in-progress project. Read `PROGRESS.md`, then `BUILD_BRIEF.md`. Follow the Resume protocol in PROGRESS.md exactly. Run `pytest -q` first and compare to the recorded test status. Do only the phase under "Next action", plan first, stop at the gate, and update PROGRESS.md after every completed file. If anything contradicts the code, trust the code and tell me.
