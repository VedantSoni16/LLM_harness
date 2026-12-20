"""Check the data assumptions behind the data-dependent benchmark tasks, and suggest fixes.

Run from the repo root (venv active):   python -m scripts.probe_n
Read-only. Prints what the tests in tests/test_task_data.py will assert, plus candidate values when a
check fails.
"""

from pathlib import Path

from eval.benchmark_tasks import (
    AUCTION,
    PAIRS,
    ROUTINE_WINDOW,
    SMALL_SAMPLE_DATE,
    SMALL_SAMPLE_STRATEGY,
    SMALL_SAMPLE_SYMBOL,
)
from eval.data_checks import count_rejects, filled_parent_count, mean_is_by_strategy, small_sample_candidates
from src.data_gen.ground_truth import (
    CONTROL_STRATEGIES,
    CORP_STALE_DATE,
    ROUTINE_BLOCK_DEAL_SYMBOL,
    THROTTLE_DATE,
    THROTTLE_STRATEGY,
    TOXIC_DATE,
)

DB = Path(__file__).resolve().parents[1] / "data" / "desk.db"


def main() -> None:
    if not DB.exists():
        raise SystemExit(f"{DB} not found")

    print("== T2-01 ranking: mean parent-level IS by strategy (bps), worst first ==")
    for name, value in sorted(mean_is_by_strategy(DB).items(), key=lambda kv: -kv[1]):
        print(f"   {name:<24}{value:8.3f}")
    print(f"   the task expects {PAIRS} on top\n")

    n = filled_parent_count(DB, SMALL_SAMPLE_STRATEGY, SMALL_SAMPLE_SYMBOL, SMALL_SAMPLE_DATE, SMALL_SAMPLE_DATE)
    print(f"== T4-03 small sample: {SMALL_SAMPLE_STRATEGY} / {SMALL_SAMPLE_SYMBOL} / {SMALL_SAMPLE_DATE}: n = {n}  (need 1..4) ==")
    if not 1 <= n <= 4:
        scenario_days = {CORP_STALE_DATE, THROTTLE_DATE, TOXIC_DATE}
        print("   candidates (strategy, symbol, date, n):")
        for row in small_sample_candidates(DB, CONTROL_STRATEGIES, scenario_days)[:12]:
            print("    ", row)
        print("   -> copy one into SMALL_SAMPLE_* at the top of eval/benchmark_tasks.py")
    print()

    n = filled_parent_count(DB, AUCTION, ROUTINE_BLOCK_DEAL_SYMBOL, *ROUTINE_WINDOW)
    print(f"== C-03 routine block deal window: {AUCTION} / {ROUTINE_BLOCK_DEAL_SYMBOL} / {ROUTINE_WINDOW}: n = {n}  (need >= 5) ==\n")

    n = count_rejects(DB, "THROTTLE_LIMIT", THROTTLE_DATE, exclude_strategy=THROTTLE_STRATEGY)
    print(f"== T4-04 throttle rejects on {THROTTLE_DATE} for strategies other than {THROTTLE_STRATEGY}: {n}  (need 0) ==")


if __name__ == "__main__":
    main()