# Quant-JIT: Architecture Review and Change Specification

*Handoff document for the project owner or an implementing agent. Source: review of `end_to_end_quant_jit_engineering_specification.md`.*

## 1. Purpose and scope

Quant-JIT benchmarks three LLM agent harnesses (`monolith`, `jit_router`, `jit_subagents`) on Transaction Cost Analysis (TCA) forensics for a synthetic 6-strategy NSE algo desk. It is a learning and portfolio project, not a product. Every recommendation below is sized for that: prefer small changes that make the experiment's conclusions trustworthy over anything that adds infrastructure.

The existing design is sound: one model, one database and one tool set across all three architectures; planted ground-truth anomalies; deterministic DB assertions; retrieval quality evaluated separately from LLM calls. The changes below fix confounds in the experiment, close gaps in the finance modelling, and trim implementation effort.

## 2. Summary of changes by priority

| # | Change | Lens | Effort |
| --- | --- | --- | --- |
| P1 | Add ablations: `monolith + offloading` and `jit_router` with oracle tools | Agent | Low |
| P1 | Write retrieval test queries independently of tool example queries | Agent | Low |
| P1 | Model unfilled/cancelled orders in the passive-timeout simulator | Finance | Medium |
| P1 | Use the 3 clean strategies as no-fault control tasks | Finance | Low |
| P1 | Run each task 3 times and report variance | Agent | Low |
| P2 | Fix the benchmark definition, sign convention and markout baseline | Finance | Low |
| P2 | Cap or evict the active toolset in `jit_router`; log discovery misses | Agent | Low |
| P2 | Subagent rules: writes orchestrator-only; report total and peak tokens | Agent | Low |
| P2 | Tools return `n` and confidence intervals; label simulator output as replay estimates | Finance | Medium |
| P3 | Implement \~15 tools fully, keep the rest as thin distractors | Scope | Saves effort |
| P3 | Tool-count scaling curve (20 / 42 / 80 tools) | Agent | Medium |
| P3 | Data-realism fixes (delivery %, bulk-deal timing, typo, RBI time) | Finance | Low |

## 3. Agent and tool architecture changes

### 3.1 Remove the confound between retrieval and offloading (P1)

**Problem.** `jit_router` introduces two features at once: just-in-time tool retrieval and scratchpad offloading of large outputs. `monolith` has neither. If `jit_router` wins, the result cannot be attributed to either feature.

**Change.** Add two extra configurations to the benchmark runner:

- `monolith_offload`: all 42 tools bound every turn, with scratchpad offloading enabled.
- `jit_router_oracle`: `jit_router` but with the gold tool set for each task injected instead of retrieved. This gives an upper bound and separates retrieval failures from reasoning failures.

Each task in `benchmark_tasks.py` therefore needs a `gold_tools: list[str]` field.

**Acceptance.** The report can state, for each metric, how much of the improvement comes from offloading, from retrieval, and from subagent isolation.

### 3.2 Remove retrieval-eval leakage (P1)

**Problem.** Each tool's retrieval document includes its synthetic example queries. If `evaluate_recall_at_k` uses queries drawn from the same set, recall is inflated.

**Change.**

- Write a separate held-out query set (suggest 3 to 5 queries per tool) in different wording, ideally phrased like task prompts or subtask goals.
- Report `recall@3` and `recall@4` for BM25-only, dense-only and hybrid RRF. This is cheap and gives a clear ablation.

**Acceptance.** Held-out queries share no verbatim text with the example queries used in retrieval documents.

### 3.3 Handle `discover_tools` failure modes (P2)

**Problems.**

- If retrieval misses, the agent never sees the right tool.
- The merged active toolset only grows, so a long session drifts back toward the monolith.

**Changes.**

- Log per-turn active toolset size, number of `discover_tools` calls, and a `discovery_miss` flag (a tool from `gold_tools` was needed but never surfaced).
- Add a cap on active tool count (e.g. 12) with least-recently-used eviction. Make the cap a config value so it can be ablated.

### 3.4 Subagent design rules (P2)

- Guarded write tools (`propose_strategy_config_patch`, `trigger_oms_kill_switch_or_throttle`, `generate_tca_incident_ticket`) are available to the orchestrator only. Workers are read-only, which avoids concurrent SQLite writes.
- Report **total tokens** (sum across orchestrator and all workers) and **peak context** (max over any single agent) separately. Subagent isolation usually wins on peak context and may lose on total cost; both numbers should be visible.
- Worker summaries are lossy. Tier 4 tasks require combining evidence across domains (for example stale ticks plus an ex-dividend date). Add a check that the orchestrator's final conclusion contains the evidence a single-domain worker could not see alone.

### 3.5 Metrics and statistical hygiene (P1/P2)

In addition to the metrics in the spec:

- Run each task 3 times per architecture (25 tasks x 5 configurations x 3 runs is about 375 runs; budget accordingly or drop to 3 architectures plus the oracle).
- Report mean and spread, not single runs.
- Add `wrong_tool_calls`, `tool_arg_errors`, and `first_try_tool_selection_accuracy`.
- Use consistent argument names across all tools (`strategy_id`, `symbol`, `start_date`, `end_date`, `side`). Inconsistent names cause avoidable argument errors that look like architecture effects.

### 3.6 Scope reduction (P3)

Tool count is the experimental variable, so all 42 tools must exist with schemas and docstrings. They do not all need deep logic.

- Fully implement the \~15 tools that the 25 tasks actually require.
- Implement the rest as thin but real tools (valid schema, simple SQL or pandas query, plausible output).
- Keep deliberately overlapping tools as distractors: `compute_implementation_shortfall`, `rank_strategies_by_slippage`, `compute_intraday_vwap_slippage_by_bucket`.

### 3.7 Optional: scaling curve (P3)

42 tools may not stress a modern model. Optionally run the monolith and `jit_router` at 20, 42 and 80 tools (padding with synthetic distractor tools) and plot accuracy and tokens against tool count. Log the token cost of the tool schemas alone for each size.

## 4. Finance use-case changes

### 4.1 Fix a single TCA definition and sign convention (P2)

Pick one primary benchmark and document it in the module docstring of `oms_tools.py`:

- Implementation shortfall (bps) = `side_sign * (fill_price - arrival_mid) / arrival_mid * 10000`, where `side_sign = +1` for buys and `-1` for sells. Positive means cost.
- For partial fills, aggregate by `parent_algo_id` using quantity-weighted average fill price.
- VWAP slippage is a secondary metric and must be named separately so the agent does not confuse the two.

Unit-test the sign convention on a few hand-computed orders.

### 4.2 Account for unfilled orders (P1)

**Problem.** Filled passive orders look cheap. Orders that rested and were cancelled or never filled have an opportunity cost that does not appear in slippage on filled orders. `simulate_passive_resting_timeout` will recommend the wrong direction if it ignores this.

**Change.** The simulator must report, for each candidate timeout: fill rate, average slippage on filled orders, and an estimate of the cost of unfilled quantity (for example, the move from arrival mid to the close or to a fixed horizon). Return these as a trade-off table rather than a single recommended number.

### 4.3 Markout needs a baseline (P2)

Adverse selection is diagnosed by comparing post-fill markout against something. For `d_toxic`, compare long-resting orders (`resting_sec > 30`) on `BALAMINES` and `SIGACHI` against short-resting orders on the same symbols and dates. Markout is side-signed, with negative meaning the price moved against the fill.

### 4.4 Add no-fault control tasks (P1)

Only 3 of 6 strategies have injected anomalies. Keep `PAIRS_BANKING_V1`, `VOL_BREAKOUT_V2` and `CLOSE_AUCTION_ARB` clean (normal noise only) and add a control task for each in Tier 4 or as an extra tier-2 variant. The correct outcome for these is no config patch, no kill switch, and a conclusion of "no fault found". The DB assertion checks that the guarded write tables are unchanged.

### 4.5 Sample size and uncertainty (P2)

With 30 trading days, IC, slippage and markout estimates are noisy.

- Every analytic tool returns `n` (observations) and, where meaningful, a confidence interval or standard error.
- Add a rubric item that rewards "insufficient evidence" when `n` is small, and penalises confident claims from tiny samples.

### 4.6 Label counterfactuals honestly (P2)

Historical replay cannot model the desk's own market impact. All `simulate_*` tools include a field such as `"method": "historical_replay"` and a short limitations note in their output, so the agent can pass that caveat on instead of presenting a guaranteed improvement.

### 4.7 Data-realism fixes (P3)

- Delivery percentage on NSE is a daily end-of-day figure. Store it per symbol per day, not on intraday bars.
- Bulk and block deal data is generally published after the close. Fine for post-hoc forensics; do not frame any live-time task as if it were known during the session.
- The spec says "1-minute/4-minute" market bars, which looks like a typo. Decide on one bar size (1-minute is the natural choice).
- An RBI policy announcement at 14:05 is unusual (announcements are normally in the morning). Harmless for synthetic data, but consider moving it or labelling the event as a synthetic macro shock.
- For `d_corp_stale`, make the trap mechanically realistic: the ex-dividend price drop should appear as apparent slippage only because `arrival_mid` is stale or unadjusted, with `stale_tick_flag = 1` and `feature_psi > 0.30` set on the same rows. The correct agent behaviour is to diagnose a data/corporate-action cause and not to patch execution parameters.

## 5. Updated task design

Keep the 25 tasks and 4 tiers, with these additions:

- Each task has `gold_tools` and, for Tier 3 and 4, an expected DB end-state (for example `config_proposals` has one row for strategy X with a shorter `resting_timeout_sec`, or all three write tables are empty).
- Three no-fault control tasks (section 4.4).
- `d_corp_stale` and at least one control task assert that **no** config proposal and **no** kill switch were created.
- `d_throttle` expects pacing or throttle-aware action, not an alpha-signal change.
- Rubric root-cause match is checked against a short string or enum for each scenario, not free text.

## 6. Suggested implementation order

1. Fix TCA definitions and sign convention; unit-test them (4.1).
2. Seed data with the data-realism fixes and clean control strategies (4.4, 4.7).
3. Implement `registry.py` with consistent argument names and `n`/CI in outputs (3.5, 4.5).
4. Implement the \~15 required tools fully, then thin versions of the rest (3.6).
5. Implement `hybrid_router.py`; write held-out queries; report recall for BM25, dense and hybrid (3.2).
6. Implement `tracer.py` with the added metrics (3.3, 3.5).
7. Implement `monolith`, then `monolith_offload`, `jit_router`, `jit_router_oracle`, `jit_subagents`.
8. Write benchmark tasks with `gold_tools` and DB end-state assertions; run 3 repetitions.
9. Optional: scaling curve (3.7).

## 7. Definition of done

- All benchmark configurations run end to end and export JSON/CSV/Markdown.
- Report separates the contribution of offloading, retrieval and subagent isolation.
- Retrieval recall is reported on held-out queries for three retrievers.
- Control tasks show the harness does not invent faults.
- Results include variance across repeated runs and both total and peak token counts.
- Simulator and statistical outputs carry their limitations (`n`, CI, replay label).
