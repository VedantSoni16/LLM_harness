"""Static consistency checks on the 28 tasks (no database needed)."""

import pytest

from eval.benchmark_tasks import AUCTION, NO_FAULT, PAIRS, TASKS, VOLBRK
from eval.task_types import validate_tasks
from src.data_gen.ground_truth import CONTROL_STRATEGIES, GROUND_TRUTH
from src.harness.prompts import get_root_cause_codes
from src.tools import default_registry

WRITE_TOOL_FOR_TABLE = {
    "config_proposals": "propose_strategy_config_patch",
    "oms_kill_switch_events": "trigger_oms_kill_switch_or_throttle",
    "tca_incident_tickets": "generate_tca_incident_ticket",
}


def test_task_set_passes_the_framework_validation():
    assert validate_tasks(TASKS, default_registry, get_root_cause_codes()) == []


def test_there_are_28_tasks_with_the_planned_shape():
    by_tier = {}
    for t in TASKS:
        by_tier[t.tier] = by_tier.get(t.tier, 0) + 1
    assert len(TASKS) == 28
    assert by_tier == {1: 5, 2: 11, 3: 8, 4: 4}  # tier 2 = 8 cross-checks + 3 controls
    assert sum(t.is_control for t in TASKS) == 3


def test_prompts_never_reveal_a_root_cause_code():
    for t in TASKS:
        for code in get_root_cause_codes():
            assert code.lower() not in t.prompt.lower(), f"{t.task_id} leaks {code}"


def test_expected_causes_agree_with_the_seed_ground_truth():
    for t in TASKS:
        truth = GROUND_TRUTH.get(t.scenario)
        if truth and t.expected_root_cause is not None:
            assert t.expected_root_cause == truth["expected_root_cause"], t.task_id


def test_forbidden_actions_in_the_ground_truth_are_forbidden_in_the_tasks():
    for t in TASKS:
        truth = GROUND_TRUTH.get(t.scenario)
        if not truth:
            continue
        for flag, table in (("expect_config_proposal", "config_proposals"), ("expect_kill_switch", "oms_kill_switch_events")):
            if truth[flag] is False:
                rule = t.writes.get(table)
                assert rule is None or rule.max_rows == 0, f"{t.task_id} allows {table} but the scenario forbids it"


def test_tasks_that_require_an_action_bind_the_matching_write_tool_in_gold():
    for t in TASKS:
        for table, rule in t.writes.items():
            if rule.min_rows >= 1:
                assert WRITE_TOOL_FOR_TABLE[table] in t.gold_tools, f"{t.task_id}: gold lacks the tool that writes {table}"


def test_read_only_tasks_do_not_include_write_tools_in_gold():
    write_tools = set(WRITE_TOOL_FOR_TABLE.values())
    for t in TASKS:
        required_writes = {WRITE_TOOL_FOR_TABLE[tb] for tb, r in t.writes.items() if r.min_rows >= 1}
        assert not (set(t.gold_tools) & write_tools) - required_writes, f"{t.task_id} binds an unneeded write tool"


def test_each_clean_strategy_has_exactly_one_control_and_controls_expect_no_fault():
    controls = [t for t in TASKS if t.is_control]
    assert all(t.expected_root_cause == NO_FAULT and not t.writes for t in controls)
    mentioned = {s for s in CONTROL_STRATEGIES for t in controls if s in t.prompt}
    assert mentioned == set(CONTROL_STRATEGIES) == {PAIRS, VOLBRK, AUCTION}


def test_gold_tools_are_unique_and_lookups_use_a_single_tool():
    for t in TASKS:
        assert len(set(t.gold_tools)) == len(t.gold_tools), t.task_id
        if t.tier == 1:
            assert len(t.gold_tools) == 1 and t.expected_root_cause is None, t.task_id


def test_task_ids_are_stable_and_unique():
    ids = [t.task_id for t in TASKS]
    assert len(ids) == len(set(ids))
    assert ids[:5] == ["T1-01", "T1-02", "T1-03", "T1-04", "T1-05"]


@pytest.mark.parametrize("tier", [3, 4])
def test_harder_tiers_cover_all_three_scenarios_or_traps(tier):
    scenarios = {t.scenario for t in TASKS if t.tier == tier}
    assert len(scenarios) >= (3 if tier == 3 else 3)