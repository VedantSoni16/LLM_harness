"""Held-out retrieval test queries: 3 per tool, phrased like task prompts or subtask goals.

RULES (enforced by tests/test_hybrid_router.py):
  - every one of the 42 tools has 3-5 queries
  - each query has at least 6 words
  - no query shares a verbatim 5-word phrase with its tool's docstring or example queries
FROZEN once written: do not edit queries to make recall look better. If you change one for a
good reason (e.g. it was unfair), note it in PROGRESS.md.
"""

from __future__ import annotations

HELD_OUT: dict[str, list[str]] = {
    # ---- OMS & execution ----
    "list_active_strategies": [
        "What strategies are live on the desk right now and what universes do they trade?",
        "Before digging in, I need a quick inventory of everything currently running",
        "Which algos are switched on and how are their execution knobs set?",
    ],
    "rank_strategies_by_slippage": [
        "Which of our six strategies is bleeding the most execution cost this month?",
        "Order the desk's algos from worst to best by how much they pay versus arrival",
        "Where should I look first: who has the highest transaction costs?",
    ],
    "query_fix_drop_copies": [
        "Pull the raw order messages for BALAMINES on the afternoon of the 14th",
        "Show me the actual child orders and their timestamps behind this anomaly",
        "I need to eyeball individual FIX records for one strategy and day",
    ],
    "compute_implementation_shortfall": [
        "How much did MOMENTUM_INTRADAY_V2 lose to arrival price over the last two weeks?",
        "Give me the average cost in basis points against the arrival mid for one strategy",
        "Is the execution cost for this strategy statistically different from zero, with a confidence interval?",
    ],
    "compute_ack_to_fill_latency_percentiles": [
        "Did orders sit longer than usual before getting filled during the afternoon?",
        "What are the median and tail latencies between acknowledgement and fill?",
        "Check whether the exchange got slower at responding to our orders",
    ],
    "get_order_reject_and_cancel_breakdown": [
        "Why were so many orders turned away by the exchange on the 11th?",
        "Count rejections and cancellations by reason for a strategy",
        "Was there a burst of rejected orders in a particular half hour?",
    ],
    "analyze_passive_vs_aggressive_fill_split": [
        "Are we paying up with marketable orders more than we should?",
        "Compare how resting limit orders performed against immediate-or-cancel ones",
        "Did the mix between patient and aggressive execution change recently?",
    ],
    "get_venue_routing_distribution": [
        "Which exchange venues are our orders being sent to and in what proportion?",
        "Check if routing changed from NSE to BSE for this strategy",
        "Break down filled quantity by trading venue",
    ],
    # ---- L2 microstructure ----
    "compute_post_fill_markout_curve": [
        "After our buys fill, does the price keep falling against us?",
        "Show how the market moves in the seconds and minutes after each execution",
        "Is there evidence the counterparties on our resting orders knew something we did not?",
    ],
    "get_l2_orderbook_imbalance_at_fills": [
        "Was the order book lopsided against us at the moment we got filled?",
        "Compare bid-side and ask-side depth when our passive orders executed",
        "Did the queue ahead of us look heavy on the wrong side at fill time?",
    ],
    "get_bid_ask_spread_regime": [
        "Were quoted spreads unusually wide for SIGACHI on the day of the problem?",
        "Is the cost explained by thin markets with big gaps between bid and offer?",
        "Classify the spread environment as normal or stressed on the day of the incident",
    ],
    "detect_quote_stuffing_or_book_flicker": [
        "Was the order book flickering with rapid cancellations that could confuse our algo?",
        "Look for bursts of quote updates that suggest someone was spamming the book",
        "Check for abnormal message traffic in the top of book",
    ],
    "estimate_temporary_vs_permanent_impact": [
        "How much of our price impact reverted afterwards versus stuck for good?",
        "Split the market move caused by our trading into a fleeting part and a lasting part",
        "Did our own orders push the price or was it just noise?",
    ],
    "check_queue_position_starvation": [
        "Are our limit orders stuck at the back of the queue and never getting hit?",
        "Do resting orders sit unfilled because others were ahead of us at the same price?",
        "Look for signs of being starved of fills while the price traded through our level",
    ],
    "fetch_institutional_block_bulk_deals": [
        "Did any large institutional trades print on BALAMINES around that time?",
        "Look up big negotiated deals disclosed by the exchange for these symbols",
        "Was there unusual large-holder activity that could explain informed selling?",
    ],
    "compute_intraday_vwap_slippage_by_bucket": [
        "How did our fills compare to the market average price across each hour of the day?",
        "Break the day into time slices and show slippage against the volume-weighted average",
        "Which part of the session had the worst performance versus VWAP?",
    ],
    # ---- Volatility & regime ----
    "get_intraday_parkinson_volatility": [
        "How volatile was PERSISTENT during the first hour after the policy announcement?",
        "Estimate intraday range-based volatility for a symbol in half-hour windows",
        "Was the market unusually jumpy when the problem occurred?",
    ],
    "get_volume_participation_rate": [
        "What share of market volume were we representing in each interval?",
        "Did we exceed our participation cap and move the price ourselves?",
        "Check how large our trading was relative to total traded volume",
    ],
    "check_delivery_percentage_spike": [
        "Was there an abnormal jump in delivery-based trading on that stock?",
        "Look at the share of volume that was actually delivered rather than squared off intraday",
        "Does end-of-day delivery data show unusual accumulation or distribution?",
    ],
    "get_cross_asset_beta_and_index_move": [
        "Did the whole market fall that day or just our stock?",
        "How much of the symbol's move is explained by the broad index?",
        "Separate stock-specific moves from market-wide moves for the affected names",
    ],
    "detect_intraday_liquidity_droughts": [
        "Were there stretches where almost nothing traded in our names?",
        "Find periods of very thin volume that could have inflated our costs",
        "Did liquidity dry up for a few minutes in the middle of the session?",
    ],
    "compute_amihud_illiquidity_ratio": [
        "How illiquid is this small-cap stock compared with the rest of our universe?",
        "Measure price move per unit of traded value for each symbol",
        "Is the stock structurally hard to trade, independent of any one-off event?",
    ],
    "get_intraday_return_autocorrelation": [
        "Do short-term returns tend to reverse or continue in this name?",
        "Check whether prices mean-revert minute to minute, which hurts breakout logic",
        "Is there serial correlation in one-minute returns for the symbol?",
    ],
    # ---- Alpha signal & data health ----
    "compute_signal_decay_ic": [
        "How quickly does the predictive power of the signal fade after it fires?",
        "Has the information coefficient of the forecast dropped compared with earlier weeks?",
        "Is the alpha still correlated with forward returns at five and thirty minutes?",
    ],
    "check_alpha_to_execution_lag": [
        "How long between the signal being generated and the order reaching the market?",
        "Are we acting on stale predictions because of delay in our pipeline?",
        "Measure the gap from the model's timestamp to the first order submission",
    ],
    "analyze_signal_crowding_correlation": [
        "Are our signals highly correlated with each other so the desk is crowded?",
        "Do multiple strategies fire on the same names at the same time?",
        "Check overlap between strategies that might be competing against our own flow",
    ],
    "get_feature_drift_psi": [
        "Have the model's input distributions shifted from their training baseline?",
        "Check the population stability index for the features feeding this strategy",
        "Is there evidence of data drift on the earnings strategy inputs?",
    ],
    "decompose_pnl_by_alpha_decile": [
        "Is profit coming from the strongest signals or are weak ones dragging it down?",
        "Break results down by signal strength bucket",
        "Does the top decile of predictions still make money after costs?",
    ],
    "check_stale_market_data_ticks": [
        "Were we trading off frozen prices that had not updated?",
        "Look for stale quotes feeding the arrival price on affected orders",
        "Did a data feed problem make the benchmark price unreliable?",
    ],
    # ---- Exchange rules & calendar ----
    "check_exchange_throttle_events": [
        "Did the exchange cap our message rate during the afternoon?",
        "Look for order-per-second limit windows that hit our algo",
        "Was there an official throttling period that explains the rejections?",
    ],
    "check_sebi_surveillance_status": [
        "Is any of our stock under additional surveillance measures that restrict trading?",
        "Check whether a regulator watchlist stage applies to these symbols",
        "Could a surveillance framework flag explain the changed order behavior?",
    ],
    "check_corporate_action_calendar": [
        "Did PERSISTENT go ex-dividend around the time slippage looked bad?",
        "Check for dividends, splits or bonus events on the affected dates",
        "Could a corporate action explain a sudden price drop that is not real cost?",
    ],
    "get_macro_and_rbi_event_timestamps": [
        "Was there a central bank policy announcement during the session?",
        "At what time did the monetary policy decision come out on that day?",
        "List scheduled macro events that could have moved the whole market",
    ],
    "check_price_band_or_circuit_hits": [
        "Did any symbol touch its upper or lower circuit limit?",
        "Were orders blocked because the stock hit its daily price band?",
        "Check for trading halts or band revisions on these names",
    ],
    "audit_margin_and_collateral_utilization": [
        "Were we running close to margin limits that could have forced rejections?",
        "How much collateral was in use during the problem window?",
        "Check whether a funding shortfall caused orders to be refused",
    ],
    # ---- Counterfactual simulation & guarded writes ----
    "simulate_passive_resting_timeout": [
        "Would cancelling resting orders sooner have reduced the adverse fills?",
        "What happens to fill rate and cost if the patience window is shortened?",
        "Replay history with different limit-order time limits and show the trade-off",
    ],
    "simulate_twap_slice_intervals": [
        "Would slicing the parent order more slowly have reduced our footprint?",
        "Test different time spacing between child slices for the time-weighted algo",
        "What if we spread the execution over longer intervals?",
    ],
    "simulate_venue_routing_override": [
        "How would costs look if we forced everything to one exchange?",
        "Replay the orders with a different venue preference and compare results",
        "Would changing the routing destination have helped?",
    ],
    "simulate_volatility_adaptive_spread_offset": [
        "Should we quote further away from the touch when volatility spikes?",
        "Replay with a wider passive offset during turbulent periods",
        "Test a volatility-scaled limit price margin and see the effect on fills and cost",
    ],
    "propose_strategy_config_patch": [
        "Stage a change to the strategy's resting timeout for review",
        "Record a recommended parameter change so a human can approve it",
        "Write up a proposed adjustment to the execution settings of the affected strategy",
    ],
    "trigger_oms_kill_switch_or_throttle": [
        "Halt this strategy immediately because it is misbehaving",
        "Slow down order flow for the strategy during the exchange limit window",
        "Pause trading in one symbol while we investigate",
    ],
    "generate_tca_incident_ticket": [
        "Open a ticket summarizing what we found and the likely root cause",
        "File an incident report with our conclusion and how confident we are",
        "Log that no fault was found so the desk has a record",
    ],
}


def as_test_queries() -> list[tuple[str, list[str]]]:
    """Flatten to (query, [gold_tool]) pairs for HybridToolRouter.evaluate_recall_at_k."""
    return [(q, [tool]) for tool, queries in HELD_OUT.items() for q in queries]