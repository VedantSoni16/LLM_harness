"""Live smoke test for the JIT configurations (jit_router, jit_router_oracle) with the real model.

Run from the repo root (venv active):
    python -m scripts.smoke_jit --task throttle                 # jit_router (retrieval)
    python -m scripts.smoke_jit --task throttle --oracle        # jit_router_oracle (gold tools bound)

First run loads the embedding model (cached after the first download). Uses about 3-10 API requests.
Compare the printed tokens and peak context with `python -m scripts.smoke_monolith --task throttle`.
"""

import argparse

from scripts.smoke_monolith import TASKS, TRACE_DIR, report
from src.harness.jit_router import run_jit_router, run_jit_router_oracle
from src.harness.llm import make_gemini_client
from src.retrieval.hybrid_router import FastEmbedder, HybridToolRouter, docs_from_registry
from src.tools import default_registry


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=sorted(TASKS), default="throttle")
    parser.add_argument("--oracle", action="store_true", help="bind the gold tools instead of discovering them")
    args = parser.parse_args()

    client = make_gemini_client()
    task = TASKS[args.task]
    if args.oracle:
        outcome = run_jit_router_oracle(task, client, default_registry, trace_dir=TRACE_DIR, max_turns=12)
    else:
        router = HybridToolRouter(docs_from_registry(default_registry), FastEmbedder())
        outcome = run_jit_router(task, client, default_registry, router, trace_dir=TRACE_DIR, max_turns=12)
        print("\ndiscovery log:")
        for entry in outcome.tracer.meta.get("discover_log", []):
            print("  ", entry["action_intent"], "->", entry["surfaced"], "| evicted:", entry["evicted"])
    report(outcome, client)


if __name__ == "__main__":
    main()