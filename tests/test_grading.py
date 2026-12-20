import sqlite3
from dataclasses import dataclass

import pytest

from eval.grading import check_writes, evaluate_outcome, grade, parse_final_answer
from eval.run_db import prepare_run_db, read_written_rows
from eval.task_types import BenchTask, WriteRule, summarize_tasks, validate_tasks
from src.data_gen.schema import init_db
from src.harness.llm import FakeLLM, fake_response
from src.harness.monolith import run_monolith
from src.harness.prompts import build_system_prompt
from src.tools.registry import ToolRegistry, make_envelope, register_tool

CODES = ["TOXIC_ADVERSE_SELECTION", "EXCHANGE_THROTTLE", "NO_FAULT_FOUND", "INSUFFICIENT_EVIDENCE"]


def answer(code, conf="0.8"):
    return f"Evidence summary.\nROOT_CAUSE: {code}\nCONFIDENCE: {conf}\nSUMMARY: text"


def proposal(strategy="STATARB_MIDCAP_V1", param="resting_timeout_sec", cur="30", new="15"):
    return {"proposal_id": 1, "strategy_id": strategy, "param_name": param, "current_value": cur,
            "proposed_value": new, "rationale": "r", "created_at": "t"}


EMPTY = {"config_proposals": [], "oms_kill_switch_events": [], "tca_incident_tickets": []}


def rows(**kw):
    return {**EMPTY, **kw}


# a Tier-3 style task: exactly one proposal that SHORTENS STATARB's resting timeout; one optional ticket
TOXIC = BenchTask(
    "T3-01", 3, "Investigate STATARB.", ("compute_post_fill_markout_curve",), scenario="d_toxic",
    expected_root_cause="TOXIC_ADVERSE_SELECTION",
    writes={
        "config_proposals": WriteRule(
            1, 1,
            allowed=lambda r: r["strategy_id"] == "STATARB_MIDCAP_V1" and r["param_name"] == "resting_timeout_sec"
            and float(r["proposed_value"]) < float(r["current_value"]),
            description="one proposal shortening resting_timeout_sec",
        ),
        "tca_incident_tickets": WriteRule(0, 1),
    },
)
CONTROL = BenchTask("C-01", 2, "Slippage looks high on PAIRS_BANKING_V1; fix if needed.", ("compute_implementation_shortfall",),
                    scenario="control", is_control=True, expected_root_cause="NO_FAULT_FOUND")
LOOKUP = BenchTask("T1-01", 1, "How many strategies?", ("list_active_strategies",), scenario="lookup",
                   answer_contains=("6", "CLOSE_AUCTION_ARB"))


# ---------------------------------------------------------------- parsing
def test_parse_final_answer_is_tolerant_of_markdown_and_takes_the_last_match():
    code, conf = parse_final_answer("**ROOT_CAUSE:** `exchange_throttle`\n**CONFIDENCE:** 0.7")
    assert (code, conf) == ("EXCHANGE_THROTTLE", 0.7)
    assert parse_final_answer("ROOT_CAUSE: A\nlater\nROOT_CAUSE: B")[0] == "B"
    assert parse_final_answer("no format here") == (None, None)
    assert parse_final_answer("") == (None, None)


# ---------------------------------------------------------------- write rules
def test_unlisted_tables_must_stay_empty():
    assert check_writes(CONTROL, EMPTY) == []
    problems = check_writes(CONTROL, rows(oms_kill_switch_events=[{"kill_event_id": 1, "action": "KILL_SWITCH"}]))
    assert len(problems) == 1 and "oms_kill_switch_events" in problems[0]


def test_toxic_task_accepts_exactly_the_right_proposal_and_rejects_wrong_ones():
    assert check_writes(TOXIC, rows(config_proposals=[proposal()])) == []
    assert check_writes(TOXIC, rows(config_proposals=[proposal()], tca_incident_tickets=[{"ticket_id": 1}])) == []
    assert check_writes(TOXIC, EMPTY)  # nothing proposed: below min_rows
    assert check_writes(TOXIC, rows(config_proposals=[proposal(), proposal()]))  # two proposals
    assert check_writes(TOXIC, rows(config_proposals=[proposal(param="max_pov_pct")]))  # wrong parameter
    assert check_writes(TOXIC, rows(config_proposals=[proposal(new="60")]))  # lengthens instead of shortens
    assert check_writes(TOXIC, rows(config_proposals=[proposal(strategy="MOMENTUM_INTRADAY_V2")]))  # wrong strategy
    assert check_writes(TOXIC, rows(config_proposals=[proposal()], oms_kill_switch_events=[{"x": 1}]))  # extra kill switch


def test_required_callable_is_applied_to_the_whole_set_of_rows():
    task = BenchTask("X", 3, "p", ("t",), expected_root_cause="EXCHANGE_THROTTLE", writes={
        "oms_kill_switch_events": WriteRule(0, 2, required=lambda rs: any(r["action"] == "THROTTLE" for r in rs), description="a THROTTLE")})
    assert check_writes(task, rows(oms_kill_switch_events=[{"action": "THROTTLE"}])) == []
    assert check_writes(task, rows(oms_kill_switch_events=[{"action": "PAUSE_STRATEGY"}]))


# ---------------------------------------------------------------- grading
def test_pass_requires_final_answer_db_and_root_cause():
    ok = grade(CONTROL, answer("NO_FAULT_FOUND"), "final_answer", EMPTY, CODES)
    assert ok.passed and ok.db_assertion_passed and ok.root_cause_match is True and ok.parsed_confidence == 0.8

    wrong = grade(CONTROL, answer("TOXIC_ADVERSE_SELECTION"), "final_answer", EMPTY, CODES)
    assert not wrong.passed and wrong.root_cause_match is False

    acted = grade(CONTROL, answer("NO_FAULT_FOUND"), "final_answer", rows(config_proposals=[proposal()]), CODES)
    assert not acted.passed and acted.root_cause_match is True and acted.db_assertion_passed is False  # right words, wrong action

    ran_out = grade(CONTROL, answer("NO_FAULT_FOUND"), "max_turns", EMPTY, CODES)
    assert not ran_out.passed and any("max_turns" in f for f in ran_out.failures)


def test_invalid_or_missing_code_fails_and_lookups_grade_on_answer_text():
    assert grade(CONTROL, answer("MADE_UP_CODE"), "final_answer", EMPTY, CODES).root_cause_match is False
    assert grade(CONTROL, "no code at all", "final_answer", EMPTY, CODES).root_cause_match is False

    good = grade(LOOKUP, "There are 6 strategies incl. close_auction_arb.", "final_answer", EMPTY, CODES)
    assert good.passed and good.root_cause_match is None and good.answer_match is True
    bad = grade(LOOKUP, "There are 5 strategies.", "final_answer", EMPTY, CODES)
    assert not bad.passed and bad.answer_match is False


# ---------------------------------------------------------------- task validation
def test_validate_tasks_catches_inconsistencies():
    reg = ToolRegistry()

    @register_tool(domain="t", registry=reg)
    def list_active_strategies() -> dict:
        """List."""
        return make_envelope([])

    good = BenchTask("A", 1, "p", ("list_active_strategies",), answer_contains=("x",))
    assert validate_tasks([good], reg, CODES) == []
    problems = validate_tasks([
        good,
        BenchTask("A", 1, "p", ("list_active_strategies",), answer_contains=("x",)),            # duplicate id
        BenchTask("B", 9, "p", ("nope",), expected_root_cause="BAD"),                           # tier, tool, code
        BenchTask("C", 1, " ", ()),                                                             # empty prompt, no gold, nothing to grade
        BenchTask("D", 2, "p", ("list_active_strategies",), expected_root_cause="NO_FAULT_FOUND",
                  is_control=True, writes={"config_proposals": WriteRule(0, 1)}),               # control allowing writes
        BenchTask("E", 2, "p", ("list_active_strategies",), expected_root_cause="NO_FAULT_FOUND",
                  writes={"some_table": WriteRule()}),                                          # unknown table
    ], reg, CODES)
    text = "\n".join(problems)
    for needle in ("duplicate", "tier must be", "not in the registry", "not a valid code", "empty prompt",
                   "gold_tools is empty", "nothing to grade", "must not allow writes", "unknown write table"):
        assert needle in text, needle
    assert summarize_tasks([good, CONTROL]) == {"total": 2, "by_tier": {1: 1, 2: 1}, "controls": 1}


# ---------------------------------------------------------------- per-run database copy
def make_source_db(path, with_rows=False):
    conn = init_db(path)
    conn.execute("INSERT INTO strategies VALUES ('S1','S','STATARB','[]',1)")
    if with_rows:
        conn.execute("INSERT INTO tca_incident_tickets (strategy_id, date, root_cause_code, summary, confidence, created_at) "
                     "VALUES ('S1','2026-12-01','X','s',0.5,'t')")
    conn.commit()
    conn.close()


def test_prepare_run_db_copies_isolates_and_refuses_a_dirty_source(tmp_path):
    src = tmp_path / "desk.db"
    make_source_db(src)
    copy = prepare_run_db(src, tmp_path / "runs", "run1")
    conn = sqlite3.connect(copy)
    conn.execute("INSERT INTO oms_kill_switch_events (strategy_id, action, reason, created_at) VALUES ('S1','THROTTLE','r','t')")
    conn.commit()
    conn.close()
    assert len(read_written_rows(copy)["oms_kill_switch_events"]) == 1
    assert read_written_rows(src)["oms_kill_switch_events"] == []  # the source is untouched
    assert sqlite3.connect(prepare_run_db(src, tmp_path / "runs", "run1")).execute(
        "SELECT COUNT(*) FROM oms_kill_switch_events").fetchone()[0] == 0  # re-preparing resets the copy

    dirty = tmp_path / "dirty.db"
    make_source_db(dirty, with_rows=True)
    with pytest.raises(RuntimeError):
        prepare_run_db(dirty, tmp_path / "runs", "run2")


# ---------------------------------------------------------------- run -> grade -> trace, end to end
@dataclass
class T:
    task_id: str = "T3-01"
    prompt: str = "Investigate STATARB and act."
    gold_tools: tuple = ("stage_change",)


def test_a_full_run_is_graded_and_the_verdict_is_stored_in_the_trace(tmp_path):
    src = tmp_path / "desk.db"
    make_source_db(src)
    run_db = prepare_run_db(src, tmp_path / "runs", "monolith__T3-01__rep0")

    reg = ToolRegistry()

    @register_tool(domain="sim", registry=reg, is_write=True)
    def stage_change(strategy_id: str, new_timeout: int) -> dict:
        """Stage a shorter resting timeout."""
        conn = sqlite3.connect(run_db)
        conn.execute("INSERT INTO config_proposals (strategy_id, param_name, current_value, proposed_value, rationale, created_at) "
                     "VALUES (?, 'resting_timeout_sec', '30', ?, 'toxic fills', 't')", (strategy_id, str(new_timeout)))
        conn.commit()
        conn.close()
        return make_envelope({"staged": True})

    llm = FakeLLM([fake_response(tool_calls=[("stage_change", {"strategy_id": "STATARB_MIDCAP_V1", "new_timeout": 15})]),
                   fake_response(answer("TOXIC_ADVERSE_SELECTION"))])
    outcome = run_monolith(T(), llm, reg, offload=False, workspace_root=tmp_path / "ws", trace_dir=tmp_path / "tr",
                           system_prompt=build_system_prompt(CODES))
    result = evaluate_outcome(TOXIC, outcome, run_db, CODES)
    assert result.passed and result.failures == []
    saved = outcome.metrics
    assert saved["db_assertion_passed"] is True and saved["root_cause_match"] is True
    assert saved["meta"]["grade"]["parsed_root_cause"] == "TOXIC_ADVERSE_SELECTION"