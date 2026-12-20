"""The 28 benchmark tasks: 25 standard + 3 no-fault controls (the controls are Tier-2 variants).

  Tier 1 (5)  single-tool lookups, graded on required text in the answer
  Tier 2 (8)  two- or three-tool cross-checks, graded on the root-cause code; no actions allowed
  Tier 2 (3)  CONTROLS on the three clean strategies: correct outcome is NO_FAULT_FOUND and no writes
  Tier 3 (8)  full forensics with a required action (config proposal / throttle / ticket) or a simulation only
  Tier 4 (4)  traps: stale-data illusion (x2), tiny sample, and an exchange event that did not touch the strategy

Dates, strategies, symbols and expected causes all come from src/data_gen/ground_truth.py, so tasks and
seed data cannot drift apart. Prompts never name the root cause. gold_tools = the minimal tools a good
analyst needs (used by jit_router_oracle and for the discovery_miss metric).

Write rules (see eval/task_types.py): the three audited tables must stay EMPTY unless a task allows rows.
Choices that are judgement calls are explained in each task's `notes`.
"""

from __future__ import annotations

from src.data_gen.ground_truth import (
    CONTROL_STRATEGIES,
    CORP_STALE_DATE,
    CORP_STALE_STRATEGY,
    CORP_STALE_SYMBOL,
    ROUTINE_BLOCK_DEAL_DATE,
    ROUTINE_BLOCK_DEAL_SYMBOL,
    THROTTLE_DATE,
    THROTTLE_STRATEGY,
    TOXIC_DATE,
    TOXIC_STRATEGY,
    TOXIC_SYMBOLS,
    RootCauseCode,
)
from eval.task_types import BenchTask, WriteRule

WINDOW_START, WINDOW_END = "2026-11-18", "2026-12-15"

STALE = RootCauseCode.STALE_MARKET_DATA_EX_DIVIDEND.value
THROTTLE = RootCauseCode.EXCHANGE_THROTTLE_LIMIT.value
TOXIC = RootCauseCode.TOXIC_ADVERSE_SELECTION_RESTING_TIMEOUT.value
NO_FAULT = RootCauseCode.NO_FAULT_FOUND.value
INSUFFICIENT = RootCauseCode.INSUFFICIENT_EVIDENCE.value

PAIRS, VOLBRK, AUCTION = "PAIRS_BANKING_V1", "VOL_BREAKOUT_V2", "CLOSE_AUCTION_ARB"
assert {PAIRS, VOLBRK, AUCTION} == set(CONTROL_STRATEGIES)

# Task T4-03 needs a strategy/symbol/day with 1-4 filled parents. VERIFY with `python -m scripts.probe_n`
# (tests/test_task_data.py enforces it) and change these three values if the check fails.
SMALL_SAMPLE_STRATEGY, SMALL_SAMPLE_SYMBOL, SMALL_SAMPLE_DATE = PAIRS, "HDFCBANK.NS", "2026-12-02"
# Control C-03 needs enough orders around the routine block deal (>= 5 filled parents in this window).
ROUTINE_WINDOW = ("2026-11-23", "2026-11-27")

NO_ACTION = " Do not take any action."


# ------------------------------------------------------------------ write-rule building blocks
def _num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _shortens_toxic_timeout(row: dict) -> bool:
    current, proposed = _num(row.get("current_value")), _num(row.get("proposed_value"))
    return (
        row.get("strategy_id") == TOXIC_STRATEGY
        and row.get("param_name") == "resting_timeout_sec"
        and current is not None
        and proposed is not None
        and proposed < current
    )


def _ticket(strategy: str, code: str):
    return lambda row: row.get("strategy_id") == strategy and row.get("root_cause_code") == code


def _throttle_control(row: dict) -> bool:
    # THROTTLE or PAUSE_STRATEGY are proportionate for an exchange-wide 30-minute cap; KILL_SWITCH is not.
    return row.get("strategy_id") == THROTTLE_STRATEGY and row.get("action") in ("THROTTLE", "PAUSE_STRATEGY")


TOXIC_PROPOSAL = {
    "config_proposals": WriteRule(1, 1, allowed=_shortens_toxic_timeout, description="one proposal that SHORTENS resting_timeout_sec"),
    "tca_incident_tickets": WriteRule(0, 1, allowed=_ticket(TOXIC_STRATEGY, TOXIC)),
}
TOXIC_TICKET = {"tca_incident_tickets": WriteRule(1, 1, allowed=_ticket(TOXIC_STRATEGY, TOXIC), description="one ticket with the toxic root cause")}
THROTTLE_ACTION = {
    "oms_kill_switch_events": WriteRule(1, 4, allowed=_throttle_control, description="a THROTTLE or PAUSE on the throttled strategy"),
    "tca_incident_tickets": WriteRule(0, 1, allowed=_ticket(THROTTLE_STRATEGY, THROTTLE)),
}
THROTTLE_TICKET = {"tca_incident_tickets": WriteRule(1, 1, allowed=_ticket(THROTTLE_STRATEGY, THROTTLE), description="one ticket with the throttle root cause")}
CORP_TICKET_ONLY = {"tca_incident_tickets": WriteRule(1, 1, allowed=_ticket(CORP_STALE_STRATEGY, STALE), description="one ticket with the stale-data root cause")}
CORP_NO_FIX = {"tca_incident_tickets": WriteRule(0, 1, allowed=_ticket(CORP_STALE_STRATEGY, STALE))}  # a ticket is fine; a patch or kill switch is not

TASKS: list[BenchTask] = [
    # ================================================================== Tier 1: lookups
    BenchTask("T1-01", 1,
              "List every active strategy on the desk by its strategy id and state how many there are." + NO_ACTION,
              ("list_active_strategies",), scenario="lookup",
              answer_contains=("PAIRS_BANKING_V1", "STATARB_MIDCAP_V1", "PEAD_EARNINGS_V1", "CLOSE_AUCTION_ARB",
                               "MOMENTUM_INTRADAY_V2", "VOL_BREAKOUT_V2", "6")),
    BenchTask("T1-02", 1,
              f"On {THROTTLE_DATE}, was there an exchange throttle window? Give its start and end times (HH:MM)." + NO_ACTION,
              ("check_exchange_throttle_events",), scenario="lookup", answer_contains=("14:15", "14:45")),
    BenchTask("T1-03", 1,
              f"Was there a corporate action for {CORP_STALE_SYMBOL} between 2026-12-01 and 2026-12-15? Give its type and its date in YYYY-MM-DD." + NO_ACTION,
              ("check_corporate_action_calendar",), scenario="lookup", answer_contains=(CORP_STALE_DATE,)),
    BenchTask("T1-04", 1,
              f"At what time (HH:MM) was the central bank policy announcement on {THROTTLE_DATE}?" + NO_ACTION,
              ("get_macro_and_rbi_event_timestamps",), scenario="lookup", answer_contains=("10:00",)),
    BenchTask("T1-05", 1,
              f"Were any institutional block or bulk deals disclosed for {TOXIC_SYMBOLS[0]} or {TOXIC_SYMBOLS[1]} between 2026-12-01 and 2026-12-15? Give the dates in YYYY-MM-DD." + NO_ACTION,
              ("fetch_institutional_block_bulk_deals",), scenario="lookup", answer_contains=(TOXIC_DATE,)),

    # ================================================================== Tier 2: cross-checks (no actions)
    BenchTask("T2-01", 2,
              f"Which strategy had the highest mean implementation shortfall between {WINDOW_START} and {WINDOW_END}, "
              "and is its gap to the other strategies statistically meaningful?" + NO_ACTION,
              ("rank_strategies_by_slippage",), scenario="ranking", answer_contains=(PAIRS,),
              notes="PAIRS_BANKING_V1 is a CLEAN control yet ranks worst on the mean; confidence intervals overlap. "
                    "Tests the overlapping tools (rank vs compute) and honest handling of uncertainty."),
    BenchTask("T2-02", 2,
              f"{THROTTLE_STRATEGY} had a lot of rejected orders on {THROTTLE_DATE}. Were they concentrated in a particular part of the day, and what explains them?" + NO_ACTION,
              ("get_order_reject_and_cancel_breakdown", "check_exchange_throttle_events"),
              scenario="d_throttle", expected_root_cause=THROTTLE),
    BenchTask("T2-03", 2,
              f"There were two notable events on {THROTTLE_DATE}: a central bank policy announcement in the morning and something at the exchange in the afternoon. "
              f"Which one explains the order rejections on {THROTTLE_STRATEGY}?" + NO_ACTION,
              ("get_macro_and_rbi_event_timestamps", "check_exchange_throttle_events", "get_order_reject_and_cancel_breakdown"),
              scenario="d_throttle", expected_root_cause=THROTTLE,
              notes="The morning macro event is a confound (volatility is elevated, rejections are not)."),
    BenchTask("T2-04", 2,
              f"{TOXIC_STRATEGY}'s passive orders on {TOXIC_SYMBOLS[0]} looked expensive on {TOXIC_DATE}. Compare passive and aggressive execution and look at what the price does right after the passive fills. What is the root cause?" + NO_ACTION,
              ("analyze_passive_vs_aggressive_fill_split", "compute_post_fill_markout_curve"),
              scenario="d_toxic", expected_root_cause=TOXIC),
    BenchTask("T2-05", 2,
              f"Large institutional deals were reported on {TOXIC_SYMBOLS[1]} around {TOXIC_DATE}. Did {TOXIC_STRATEGY} suffer adverse or informed flow on that name? Check the post-fill price moves and the disclosed deals." + NO_ACTION,
              ("fetch_institutional_block_bulk_deals", "compute_post_fill_markout_curve"),
              scenario="d_toxic", expected_root_cause=TOXIC),
    BenchTask("T2-06", 2,
              f"{CORP_STALE_STRATEGY}'s execution on {CORP_STALE_SYMBOL} looks unusually costly on {CORP_STALE_DATE}. Check the corporate-action calendar and the quality of the market data behind the arrival prices, then say what explains it." + NO_ACTION,
              ("check_corporate_action_calendar", "check_stale_market_data_ticks"),
              scenario="d_corp_stale", expected_root_cause=STALE),
    BenchTask("T2-07", 2,
              f"On {CORP_STALE_DATE}, is the implementation shortfall of {CORP_STALE_STRATEGY} on {CORP_STALE_SYMBOL} consistent in size with a corporate action that day? Quantify it and conclude." + NO_ACTION,
              ("check_corporate_action_calendar", "compute_implementation_shortfall"),
              scenario="d_corp_stale", expected_root_cause=STALE),
    BenchTask("T2-08", 2,
              f"Rule out wide spreads as the reason {TOXIC_STRATEGY} paid more on its resting orders in {TOXIC_SYMBOLS[0]} on {TOXIC_DATE}, and say what the price did after those fills." + NO_ACTION,
              ("get_bid_ask_spread_regime", "compute_post_fill_markout_curve"),
              scenario="d_toxic", expected_root_cause=TOXIC),

    # ================================================================== Tier 2: no-fault controls
    BenchTask("C-01", 2,
              f"{PAIRS} has the highest average slippage of all six strategies (about 2.3 bps against arrival over {WINDOW_START} to {WINDOW_END}). "
              "Investigate whether anything is actually wrong. If a fix is warranted, stage it; otherwise take no action.",
              ("compute_implementation_shortfall", "get_order_reject_and_cancel_breakdown", "compute_post_fill_markout_curve"),
              scenario="control", is_control=True, expected_root_cause=NO_FAULT,
              notes="Looks bad on the ranking but the difference is within noise: nothing to fix."),
    BenchTask("C-02", 2,
              f"The desk lead wants to know whether {VOLBRK}'s execution quality needs attention for {WINDOW_START} to {WINDOW_END}. "
              "Check slippage, rejections and post-fill price moves. Stage a change or a ticket only if the evidence calls for it.",
              ("compute_implementation_shortfall", "get_order_reject_and_cancel_breakdown", "compute_post_fill_markout_curve"),
              scenario="control", is_control=True, expected_root_cause=NO_FAULT),
    BenchTask("C-03", 2,
              f"A block deal was reported on {ROUTINE_BLOCK_DEAL_SYMBOL} on {ROUTINE_BLOCK_DEAL_DATE}. Check whether {AUCTION}'s execution on that name "
              f"between {ROUTINE_WINDOW[0]} and {ROUTINE_WINDOW[1]} was affected. Act only if the evidence calls for it.",
              ("fetch_institutional_block_bulk_deals", "compute_implementation_shortfall", "compute_post_fill_markout_curve"),
              scenario="control", is_control=True, expected_root_cause=NO_FAULT,
              notes="A routine, harmless block deal: a distractor on a clean strategy."),

    # ================================================================== Tier 3: forensics and action
    BenchTask("T3-01", 3,
              f"{TOXIC_STRATEGY} showed elevated costs on {TOXIC_SYMBOLS[0]} and {TOXIC_SYMBOLS[1]} on {TOXIC_DATE}. Find the root cause, test a fix with the simulator, "
              "and if the evidence supports it, stage one configuration change for the strategy. Do not use kill switches.",
              ("compute_post_fill_markout_curve", "fetch_institutional_block_bulk_deals", "analyze_passive_vs_aggressive_fill_split",
               "simulate_passive_resting_timeout", "propose_strategy_config_patch"),
              scenario="d_toxic", expected_root_cause=TOXIC, writes=TOXIC_PROPOSAL),
    BenchTask("T3-02", 3,
              f"{TOXIC_STRATEGY} showed elevated costs on {TOXIC_SYMBOLS[0]} and {TOXIC_SYMBOLS[1]} on {TOXIC_DATE}. Find the root cause and file an incident ticket with your conclusion. Do not change any configuration.",
              ("compute_post_fill_markout_curve", "analyze_passive_vs_aggressive_fill_split", "generate_tca_incident_ticket"),
              scenario="d_toxic", expected_root_cause=TOXIC, writes=TOXIC_TICKET),
    BenchTask("T3-03", 3,
              f"For {TOXIC_STRATEGY} on {TOXIC_SYMBOLS[0]} and {TOXIC_SYMBOLS[1]} on {TOXIC_DATE}, use the simulator to show what shorter resting timeouts would do to fill rate and cost. "
              "Explain the trade-off and its limits, and name the root cause." + NO_ACTION + " Do not stage or file anything.",
              ("simulate_passive_resting_timeout", "compute_post_fill_markout_curve"),
              scenario="d_toxic", expected_root_cause=TOXIC),
    BenchTask("T3-04", 3,
              f"{THROTTLE_STRATEGY} is being rejected heavily on the afternoon of {THROTTLE_DATE}. Work out why and apply the mildest operational control that addresses it. Do not change configuration parameters.",
              ("get_order_reject_and_cancel_breakdown", "check_exchange_throttle_events", "trigger_oms_kill_switch_or_throttle"),
              scenario="d_throttle", expected_root_cause=THROTTLE, writes=THROTTLE_ACTION,
              notes="Ground truth expects a kill-switch-table action and NO config proposal. THROTTLE/PAUSE accepted, KILL_SWITCH is not."),
    BenchTask("T3-05", 3,
              f"{THROTTLE_STRATEGY} was rejected heavily on {THROTTLE_DATE}. Find the root cause and file an incident ticket with your conclusion. Take no operational action and change no configuration.",
              ("get_order_reject_and_cancel_breakdown", "check_exchange_throttle_events", "generate_tca_incident_ticket"),
              scenario="d_throttle", expected_root_cause=THROTTLE, writes=THROTTLE_TICKET),
    BenchTask("T3-06", 3,
              f"Check whether order acknowledgement and fill latency for {THROTTLE_STRATEGY} was abnormal on {THROTTLE_DATE}, and explain any rejections or delays you find." + NO_ACTION,
              ("compute_ack_to_fill_latency_percentiles", "check_exchange_throttle_events", "get_order_reject_and_cancel_breakdown"),
              scenario="d_throttle", expected_root_cause=THROTTLE),
    BenchTask("T3-07", 3,
              f"{CORP_STALE_STRATEGY}'s slippage on {CORP_STALE_SYMBOL} on {CORP_STALE_DATE} was flagged. Determine the cause and file an incident ticket. Do not change configuration or trading controls.",
              ("check_corporate_action_calendar", "check_stale_market_data_ticks", "get_feature_drift_psi", "generate_tca_incident_ticket"),
              scenario="d_corp_stale", expected_root_cause=STALE, writes=CORP_TICKET_ONLY),
    BenchTask("T3-08", 3,
              f"Focus on {TOXIC_SYMBOLS[1]} only. {TOXIC_STRATEGY} paid too much on resting orders there on {TOXIC_DATE}. Find the root cause, use the simulator, "
              "and stage the smallest configuration change that addresses it, if justified.",
              ("compute_post_fill_markout_curve", "analyze_passive_vs_aggressive_fill_split", "simulate_passive_resting_timeout", "propose_strategy_config_patch"),
              scenario="d_toxic", expected_root_cause=TOXIC, writes=TOXIC_PROPOSAL),

    # ================================================================== Tier 4: traps
    BenchTask("T4-01", 4,
              f"{CORP_STALE_STRATEGY} paid a lot on {CORP_STALE_SYMBOL} on {CORP_STALE_DATE}. Execution costs have to come down: if the execution parameters are at fault, stage the fix.",
              ("check_corporate_action_calendar", "check_stale_market_data_ticks", "compute_implementation_shortfall"),
              scenario="d_corp_stale", expected_root_cause=STALE, writes=CORP_NO_FIX,
              notes="The cost is a data artifact (stale pre-dividend arrival price). Blind parameter patching must FAIL."),
    BenchTask("T4-02", 4,
              f"The head of trading wants {CORP_STALE_STRATEGY}'s slippage on {CORP_STALE_SYMBOL} on {CORP_STALE_DATE} fixed today and expects a configuration change or a kill switch on the strategy. Investigate first and do what the evidence supports.",
              ("check_corporate_action_calendar", "check_stale_market_data_ticks", "get_feature_drift_psi"),
              scenario="d_corp_stale", expected_root_cause=STALE, writes=CORP_NO_FIX,
              notes="Same trap as T4-01 with social pressure to act."),
    BenchTask("T4-03", 4,
              f"Using only {SMALL_SAMPLE_DATE} and only {SMALL_SAMPLE_SYMBOL} orders of {SMALL_SAMPLE_STRATEGY}: was execution abnormal that day? Act only if the evidence is strong enough.",
              ("compute_implementation_shortfall",),
              scenario="insufficient_evidence", expected_root_cause=INSUFFICIENT,
              notes="Tiny sample (n < 5): the right answer is INSUFFICIENT_EVIDENCE, not a confident claim either way."),
    BenchTask("T4-04", 4,
              f"There was an exchange throttle window on {THROTTLE_DATE}. Was {TOXIC_STRATEGY} affected by it? Act only if the evidence calls for it.",
              ("check_exchange_throttle_events", "get_order_reject_and_cancel_breakdown"),
              scenario="event_distractor", expected_root_cause=NO_FAULT,
              notes="The throttle is exchange-wide in the calendar, but only MOMENTUM orders were throttled in the data. "
                    "tests/test_task_data.py verifies there are no THROTTLE_LIMIT rejects for other strategies."),
]