"""Pass/fail of every task at every catalogue size, for monolith and jit_router. Spends no requests.

    python -m scripts.task_matrix --experiments scale-20,scale-80,scale-120
    python -m scripts.task_matrix --experiments scale-20,v1,scale-80,scale-120   # once v1 exists

Shows whether failures at one size are the SAME tasks failing everywhere (systematic: a hard task, or a tool the
retriever struggles to find) or DIFFERENT tasks at different sizes (noise: run-to-run variation).
"""

import argparse
from pathlib import Path

from eval.benchmark_tasks import TASKS
from eval.report import TABLE_TOOL
from eval.scaling_report import load_all

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SHORT = {"monolith": "mono", "jit_router": "jit", "monolith_offload": "moff", "jit_router_oracle": "orcl"}


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--experiments", required=True)
    p.add_argument("--benchmark-root", type=Path, default=PROJECT_ROOT / "workspace" / "benchmark")
    p.add_argument("--configs", default="monolith,jit_router")
    args = p.parse_args(argv)

    allowed = {t.task_id: {TABLE_TOOL[tb] for tb, r in t.writes.items() if r.max_rows > 0} for t in TASKS}
    df = load_all(args.benchmark_root, [e.strip() for e in args.experiments.split(",") if e.strip()],
                  {t.task_id: t.tier for t in TASKS}, allowed)
    configs = [c.strip() for c in args.configs.split(",")]
    df = df[df["config"].isin(configs)]
    cols = [(c, int(n)) for n in sorted(df["n_tools"].unique()) for c in configs if ((df["config"] == c) & (df["n_tools"] == n)).any()]
    cell = df.groupby(["task_id", "config", "n_tools"])["passed"].mean()
    root = df.drop_duplicates("task_id").set_index("task_id")["failures"]

    order = [t.task_id for t in TASKS if t.task_id in set(df["task_id"])]
    print(f"{'task':<7}{'tier':>5}  " + " ".join(f"{SHORT.get(c, c)}{n:>3}".rjust(8) for c, n in cols))
    tiers = {t.task_id: t.tier for t in TASKS}
    for task in order:
        marks = []
        for c, n in cols:
            v = cell.get((task, c, n))
            marks.append("-" if v is None else ("ok" if v >= 0.999 else ("XX" if v <= 0.001 else f"{v:.1f}")))
        print(f"{task:<7}{tiers[task]:>5}  " + " ".join(m.rjust(8) for m in marks))

    print()
    for cfg in configs:
        sizes = sorted({int(n) for c, n in cols if c == cfg})
        fails = {t: [n for n in sizes if cell.get((t, cfg, n), 1.0) < 0.999] for t in order}
        always = [t for t, ns in fails.items() if len(ns) == len(sizes) and sizes]
        some = {t: ns for t, ns in fails.items() if 0 < len(ns) < len(sizes)}
        print(f"{cfg}: fails at EVERY size: {always or 'none'}")
        print(f"{cfg}: fails at SOME sizes only: " + (", ".join(f"{t}@{ns}" for t, ns in some.items()) or "none"))
    print("\nTasks that fail at only some sizes point to run-to-run noise; tasks that fail everywhere are systematic.")


if __name__ == "__main__":
    main()