"""Checks that the data-dependent tasks are valid against the seeded database.

Helper tests run on a tiny hand-built database. The assertions about the real desk.db are skipped when
the file is missing. If one fails, run `python -m scripts.probe_n` for candidate replacements.
"""

import sqlite3
from pathlib import Path

import pytest

from eval.benchmark_tasks import (
    AUCTION,
    PAIRS,
    ROUTINE_WINDOW,
    SMALL_SAMPLE_DATE,
    SMALL_SAMPLE_STRATEGY,
    SMALL_SAMPLE_SYMBOL,
)
from eval.data_checks import count_rejects, filled_parent_count, mean_is_by_strategy, small_sample_candidates
from src.data_gen.ground_truth import ROUTINE_BLOCK_DEAL_SYMBOL, THROTTLE_DATE, THROTTLE_STRATEGY
from src.data_gen.schema import init_db

DB = Path(__file__).resolve().parents[1] / "data" / "desk.db"
needs_db = pytest.mark.skipif(not DB.exists(), reason="data/desk.db not generated")

COLS = ("order_id, parent_algo_id, strategy_id, symbol, side, order_type, limit_px, arrival_mid_px, fill_px, order_qty, "
        "filled_qty, status, reject_reason, submit_ts, ack_ts, fill_ts, venue")


def order(oid, parent, strat, sym, day, side="BUY", arrival=100.0, fill=100.1, filled=100, status="FILLED", reason=None):
    return (oid, parent, strat, sym, side, "LIMIT", None, arrival, fill if filled else None, 100, filled, status, reason,
            f"{day}T10:00:00", f"{day}T10:00:01", f"{day}T10:00:05" if filled else None, "NSE_MAIN")


@pytest.fixture
def toy_db(tmp_path):
    path = tmp_path / "toy.db"
    conn = init_db(path)
    for sid in ("A", "B"):
        conn.execute("INSERT INTO strategies VALUES (?, ?, 'STATARB', '[]', 1)", (sid, sid))
    rows = [
        order("1", "P1", "A", "X.NS", "2026-12-01"),                                   # +10 bps (buy above arrival)
        order("2", "P1", "A", "X.NS", "2026-12-01"),                                   # same parent: still one parent
        order("3", "P2", "A", "X.NS", "2026-12-01", side="SELL", arrival=200, fill=199.9),  # +5 bps
        order("4", "P3", "A", "X.NS", "2026-12-02", filled=0, status="REJECTED", reason="THROTTLE_LIMIT"),
        order("5", "P4", "B", "Y.NS", "2026-12-02", fill=100.02),                        # +2 bps
        order("6", "P5", "B", "Y.NS", "2026-12-02", filled=0, status="REJECTED", reason="THROTTLE_LIMIT"),
    ]
    conn.executemany(f"INSERT INTO fix_order_logs ({COLS}) VALUES ({','.join('?' * 17)})", rows)
    conn.commit()
    conn.close()
    return path


def test_filled_parent_count_counts_parents_not_child_orders(toy_db):
    assert filled_parent_count(toy_db, "A", "X.NS", "2026-12-01", "2026-12-01") == 2  # P1 (two children) and P2
    assert filled_parent_count(toy_db, "A", "X.NS", "2026-12-02", "2026-12-02") == 0  # only a rejected parent
    assert filled_parent_count(toy_db, "A", "X.NS", "2026-12-01", "2026-12-02") == 2


def test_count_rejects_can_exclude_a_strategy(toy_db):
    assert count_rejects(toy_db, "THROTTLE_LIMIT", "2026-12-02") == 2
    assert count_rejects(toy_db, "THROTTLE_LIMIT", "2026-12-02", exclude_strategy="A") == 1
    assert count_rejects(toy_db, "OTHER", "2026-12-02") == 0


def test_mean_is_by_strategy_matches_hand_computation(toy_db):
    means = mean_is_by_strategy(toy_db)
    assert means["A"] == pytest.approx(7.5, abs=1e-3)  # (10 + 5) / 2
    assert means["B"] == pytest.approx(2.0, abs=1e-3)


def test_small_sample_candidates_respects_bounds_and_exclusions(toy_db):
    found = small_sample_candidates(toy_db, ("A", "B"), exclude_dates=set(), lo=1, hi=2)
    assert ("A", "X.NS", "2026-12-01", 2) in found and ("B", "Y.NS", "2026-12-02", 1) in found
    assert not small_sample_candidates(toy_db, ("A",), exclude_dates={"2026-12-01"}, lo=1, hi=2)


# ---------------------------------------------------------------- the real database
@needs_db
def test_t2_01_the_ranking_task_expects_the_true_worst_strategy():
    means = mean_is_by_strategy(DB)
    assert max(means, key=means.get) == PAIRS, f"worst strategy is now {max(means, key=means.get)}; update T2-01 and C-01"


@needs_db
def test_t4_03_small_sample_task_really_has_a_tiny_sample():
    n = filled_parent_count(DB, SMALL_SAMPLE_STRATEGY, SMALL_SAMPLE_SYMBOL, SMALL_SAMPLE_DATE, SMALL_SAMPLE_DATE)
    assert 1 <= n <= 4, f"n={n}; pick another combination with `python -m scripts.probe_n`"


@needs_db
def test_c_03_routine_block_deal_window_has_enough_orders_to_conclude_no_fault():
    n = filled_parent_count(DB, AUCTION, ROUTINE_BLOCK_DEAL_SYMBOL, *ROUTINE_WINDOW)
    assert n >= 5, f"only {n} filled parents; widen ROUTINE_WINDOW or change the symbol"


@needs_db
def test_t4_04_only_the_momentum_strategy_was_throttled():
    assert count_rejects(DB, "THROTTLE_LIMIT", THROTTLE_DATE, exclude_strategy=THROTTLE_STRATEGY) == 0


@needs_db
def test_the_throttled_strategy_really_has_throttle_rejects():
    assert count_rejects(DB, "THROTTLE_LIMIT", THROTTLE_DATE) > 0