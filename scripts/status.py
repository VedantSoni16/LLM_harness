"""Show progress of every experiment and today's request count. Spends no requests.

    python -m scripts.status
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "workspace"
BENCH = ROOT / "benchmark"


def count(folder: Path) -> int:
    return len(list(folder.glob("*.json"))) if folder.exists() else 0


def main() -> None:
    if not BENCH.exists():
        raise SystemExit(f"{BENCH} not found")
    print(f"{'experiment':<14}{'tools':>6}{'completed runs':>16}{'api-error runs':>16}   configs seen")
    for exp in sorted(p for p in BENCH.iterdir() if p.is_dir()):
        freeze = exp / "FREEZE.json"
        tools = json.loads(freeze.read_text(encoding="utf-8")).get("n_tools", "?") if freeze.exists() else "?"
        configs = sorted({p.name.split("__")[0] for p in (exp / "traces").glob("*.json")}) if (exp / "traces").exists() else []
        print(f"{exp.name:<14}{tools!s:>6}{count(exp / 'traces'):>16}{count(exp / 'failed'):>16}   {', '.join(configs)}")
    ledger = ROOT / "usage_ledger.json"
    print("\nrequests per quota day (limit set in .env as LLM_RPD_LIMIT):")
    print("  " + (ledger.read_text(encoding="utf-8").replace("\n", " ") if ledger.exists() else "no ledger yet"))


if __name__ == "__main__":
    main()