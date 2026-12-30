# Quant-JIT: Just-In-Time Tool Routing & Subagent Context Isolation for Multi-Strategy TCA Forensics

## 1. Project Goal & Engineering Thesis
Modern LLM agent harnesses frequently suffer from **context rot**, **tool-selection degradation**, and **prompt bloat** when exposed to large tool catalogs (40+ schemas) and verbose numerical/log payloads.

**Quant-JIT** investigates and benchmarks **Just-In-Time (JIT) context and tool assembly** on a realistic, non-generic quantitative engineering problem: **Transaction Cost Analysis (TCA) & Live Execution Decay Forensics** across a 6-strategy algorithmic trading desk (`STATARB_MIDCAP_V1`, `MOMENTUM_INTRADAY_V2`, `PEAD_EARNINGS_V1`, `PAIRS_BANKING_V1`, `VOL_BREAKOUT_V2`, `CLOSE_AUCTION_ARB`).

### Core Design Principles
- **LLMs do not predict prices or place blind trades:** The LLM acts as a diagnostic orchestrator and forensic investigator over execution logs, L2 microstructure snapshots, signal decay metrics, exchange/corporate events, and deterministic counterfactual simulators.
- **Deterministic math lives in Python (`numpy`/`pandas`/`scipy`):** The LLM never performs multi-row floating-point arithmetic from raw tables.
- **Data lives outside the prompt:** Raw FIX logs, L2 orderbook snapshots, and 1-minute/4-minute market bars reside in SQLite (`data/desk.db`) and Parquet (`data/market/*.parquet`). Large tool outputs are offloaded to run scratchpad files (`workspace/<run_id>/`) with compact summaries and file pointers returned to the context window.

---

## 2. Repository & Module Layout
```text
quant-jit-harness/
├── pyproject.toml
├── PROJECT_SPEC.md
├── data/
│   ├── desk.db
│   └── market/
│       ├── intraday_ohlcv.parquet
│       └── l2_snapshots.parquet
├── src/
│   ├── __init__.py
│   ├── data_gen/
│   │   ├── __init__.py
│   │   ├── schema.py
│   │   └── seed_desk_data.py
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── registry.py          # @register_tool, Pydantic schema export, scratchpad offloader
│   │   ├── oms_tools.py         # 8 FIX OMS & implementation shortfall tools
│   │   ├── l2_tools.py          # 8 L2 microstructure, markout & imbalance tools
│   │   ├── regime_tools.py      # 7 volatility, liquidity & market regime tools
│   │   ├── alpha_tools.py       # 6 signal IC decay, PSI drift & stale tick tools
│   │   ├── rules_tools.py       # 6 exchange throttle, corporate action & surveillance tools
│   │   └── sim_tools.py         # 7 counterfactual simulators + 3 guarded write/patch tools
│   ├── retrieval/
│   │   ├── __init__.py
│   │   └── hybrid_router.py     # BM25 + dense embedding hybrid tool retriever + recall@k
│   └── harness/
│       ├── __init__.py
│       ├── tracer.py            # Per-turn & per-span telemetry (tokens, latency, tool calls)
│       ├── monolith.py          # Architecture 1: Static 42-tool ReAct baseline
│       ├── jit_router.py        # Architecture 2: Single-agent JIT top-k tool binding + offloading
│       └── jit_subagents.py     # Architecture 3: Planner + async isolated worker subagents
├── eval/
│   ├── __init__.py
│   ├── benchmark_tasks.py     # 25 tasks across 4 tiers + deterministic SQLite assertions
│   └── run_benchmark.py       # Executes all 3 architectures & exports JSON/CSV/Markdown report
└── workspace/                 # Runtime scratchpad directory (gitignored)
```

---

## 3. Data Layer & Ground-Truth Anomalies
### Storage Schema (`src/data_gen/schema.py`)
- **SQLite (`data/desk.db`):**
  - `strategies`: 6 active strategies with distinct archetypes (`statarb`, `momentum`, `pead`, `pairs`, `vol_breakout`, `close_auction`), ticker universes, and baseline slippage.
  - `strategy_configs`: Execution parameters (`resting_timeout_sec`, `slice_interval_sec`, `max_pov_pct`, `venue_mode`, `vol_spread_mult`).
  - `fix_order_logs`: Order lifecycle (`order_id`, `parent_algo_id`, `strategy_id`, `trade_date`, `symbol`, `side`, `leg_tag`, `order_type`, `arrival_mid`, `fill_price`, `resting_sec`, `ack_ts`, `fill_ts`, `venue`, `status`, `reject_code`).
  - `alpha_signals`: Signal predictions (`alpha_bps`), `exec_lag_sec`, `feature_psi`, `stale_tick_flag`, and forward returns (`ret_1m_bps`..`ret_60m_bps`).
  - `market_events`: Exchange throttles, RBI policy windows, corporate dividends, block deals, ASM/price-band flags.
  - `config_proposals`, `incident_tickets`, `oms_kill_switches`: Audited state tables mutated by write tools and asserted in benchmarks.
- **Parquet (`data/market/`):**
  - `intraday_ohlcv.parquet`: Intraday price/volume/delivery bars across 6 NSE tickers (`BALAMINES`, `SIGACHI`, `KPITTECH`, `PERSISTENT`, `TRENT`, `APOLLO`) over 30 trading days.
  - `l2_snapshots.parquet`: Top-of-book & depth prices/sizes, spreads, and post-fill markout moves.

### Injected Ground-Truth Scenarios (`src/data_gen/seed_desk_data.py`)
1. **Toxic Adverse Selection (`d_toxic`):** `STATARB_MIDCAP_V1` suffers elevated slippage on resting `LIMIT` orders (`resting_sec > 30s`) on `BALAMINES` and `SIGACHI` accompanied by a block deal event.
2. **Exchange Throttle + Macro Vol (`d_throttle`):** `MOMENTUM_INTRADAY_V2` experiences `THROTTLE_LIMIT` rejections and elevated latency during an `RBI_POLICY` + `EXCHANGE_THROTTLE` window (`14:05–14:20`).
3. **False Slippage Illusion (`d_corp_stale`):** `PEAD_EARNINGS_V1` on `PERSISTENT` coincides with a `CORP_DIVIDEND` event and `stale_tick_flag = 1` (`feature_psi > 0.30`), testing whether the harness diagnoses data/corporate-action causes rather than blindly mutating execution parameters.

---

## 4. Tool Registry & 42-Tool Catalog
Every tool is registered via `@register_tool(domain=..., examples=[...])` in `src/tools/registry.py`, automatically generating:
- A strict Pydantic input schema (`args_schema`)
- A rich retrieval document (name + docstring + domain + sample intent queries)
- Automatic scratchpad offloading when serialized output exceeds a configurable byte/char threshold (e.g., 2,000 chars), saving full data to `workspace/<run_id>/<tool_call_id>.json` or `.csv` and returning a concise summary + file path.

### Six Tool Engines (42 Tools Total)
1. **OMS & Execution (`src/tools/oms_tools.py` — 8 tools):**
   `list_active_strategies`, `rank_strategies_by_slippage`, `query_fix_drop_copies`, `compute_implementation_shortfall`, `compute_ack_to_fill_latency_percentiles`, `get_order_reject_and_cancel_breakdown`, `analyze_passive_vs_aggressive_fill_split`, `get_venue_routing_distribution`
2. **L2 Microstructure (`src/tools/l2_tools.py` — 8 tools):**
   `compute_post_fill_markout_curve`, `get_l2_orderbook_imbalance_at_fills`, `get_bid_ask_spread_regime`, `detect_quote_stuffing_or_book_flicker`, `estimate_temporary_vs_permanent_impact`, `check_queue_position_starvation`, `fetch_institutional_block_bulk_deals`, `compute_intraday_vwap_slippage_by_bucket`
3. **Volatility & Regime (`src/tools/regime_tools.py` — 7 tools):**
   `get_intraday_parkinson_volatility`, `get_volume_participation_rate`, `check_delivery_percentage_spike`, `get_cross_asset_beta_and_index_move`, `detect_intraday_liquidity_droughts`, `compute_amihud_illiquidity_ratio`, `get_intraday_return_autocorrelation`
4. **Alpha Signal & Data Health (`src/tools/alpha_tools.py` — 6 tools):**
   `compute_signal_decay_ic`, `check_alpha_to_execution_lag`, `analyze_signal_crowding_correlation`, `get_feature_drift_psi`, `decompose_pnl_by_alpha_decile`, `check_stale_market_data_ticks`
5. **Exchange Rules & Calendar (`src/tools/rules_tools.py` — 6 tools):**
   `check_exchange_throttle_events`, `check_sebi_surveillance_status`, `check_corporate_action_calendar`, `get_macro_and_rbi_event_timestamps`, `check_price_band_or_circuit_hits`, `audit_margin_and_collateral_utilization`
6. **Counterfactual Simulation & Guarded Writes (`src/tools/sim_tools.py` — 7 tools):**
   `simulate_passive_resting_timeout`, `simulate_twap_slice_intervals`, `simulate_venue_routing_override`, `simulate_volatility_adaptive_spread_offset`, `propose_strategy_config_patch`, `trigger_oms_kill_switch_or_throttle`, `generate_tca_incident_ticket`

---

## 5. Hybrid Tool Router (`src/retrieval/hybrid_router.py`)
- Combines **BM25 lexical scoring** (`rank-bm25`) and **dense vector cosine similarity** (embeddings over tool name, domain, docstring, and synthetic example queries) using Reciprocal Rank Fusion (RRF).
- Exposes a structured discovery query schema (`domain`, `action_intent`, `entities_involved`) and returns top-$k$ (default `k=4` for single-agent JIT router, `k=3` for scoped subagents) tool definitions.
- Includes a unit-testable `evaluate_recall_at_k(test_queries, k)` method to benchmark retrieval quality independently of LLM calls.

---

## 6. Three Harness Architectures to Compare
All three share the identical LLM model client, system prompt philosophy, SQLite/Parquet database, and 42 tool implementations:

1. **`monolith` (`src/harness/monolith.py`):**
   - Binds all **42 tool schemas** on every turn in a single ReAct loop.
   - Keeps raw tool outputs directly in conversation history without scratchpad offloading.
2. **`jit_router` (`src/harness/jit_router.py`):**
   - Starts with **only `discover_tools`** bound.
   - Dynamically merges newly retrieved top-$k$ tool schemas into the active session toolset per turn and offloads large tool outputs to `workspace/<run_id>/`.
3. **`jit_subagents` (`src/harness/jit_subagents.py`):**
   - Orchestrator starts with **only `delegate_subtask`** bound.
   - Spawns isolated worker sub-loops concurrently via `asyncio.gather`, each pre-equipped with top-$k$ tools retrieved for its scoped `subtask_goal` and `domain_hint`, writing heavy artifacts to `workspace/<run_id>/` and returning a compact summary to the orchestrator.

---

## 7. Benchmark & Evaluation Suite (`eval/`)
### Metrics Captured Per Run (`src/harness/tracer.py`)
- `input_tokens`, `output_tokens`, `total_tokens`, and `peak_context_tokens`
- `llm_turns` and `tool_calls_count`
- `wall_clock_sec`
- `db_assertion_passed` (deterministic checks against `config_proposals`, `incident_tickets`, and `oms_kill_switches`) + rubric/ground-truth root-cause match.

### 25 Benchmark Tasks Across 4 Tiers (`eval/benchmark_tasks.py`)
- **Tier 1 (5 tasks):** Single-engine discovery & lookups (e.g., listing strategies, checking exchange throttles or corporate actions).
- **Tier 2 (8 tasks):** Two-engine cross-checks & distractor disambiguation (e.g., comparing passive vs. aggressive fills vs. spread regimes).
- **Tier 3 (8 tasks):** Multi-engine root-cause forensics + counterfactual simulation + staging a config patch (`propose_strategy_config_patch`) or incident ticket (`generate_tca_incident_ticket`).
- **Tier 4 (4 tasks):** Deceptive/no-fault/data-corruption traps (e.g., `d_corp_stale` where stale ticks/ex-dividend explain observed metrics and blind execution parameter patching must be avoided).

---

## 8. How to Run Data Generation & Next Build Steps
1. **Generate data now:**
   ```bash
   python -m src.data_gen.seed_desk_data --db-path data/desk.db --data-dir data/market --end-date 2026-12-15
   ```
2. **Build sequence for the next steps:**
   - Implement `src/tools/registry.py` and the 6 tool modules (`oms_tools.py` through `sim_tools.py`).
   - Implement `src/retrieval/hybrid_router.py` and verify `recall@3` and `recall@4`.
   - Implement `src/harness/tracer.py` and the 3 harnesses (`monolith.py`, `jit_router.py`, `jit_subagents.py`).
   - Implement `eval/benchmark_tasks.py` and `eval/run_benchmark.py` to produce side-by-side metrics.