"""Print recall@3 / recall@4 for BM25-only, dense-only and hybrid RRF on the held-out queries.

Run from the project root:   python -m eval.retrieval_report
First run downloads the embedding model (about 130 MB) and caches document vectors on disk.
"""

from __future__ import annotations

from eval.retrieval_queries import as_test_queries
from src.retrieval.hybrid_router import FastEmbedder, HybridToolRouter, docs_from_registry
from src.tools import default_registry


def main() -> None:
    router = HybridToolRouter(docs_from_registry(default_registry), FastEmbedder())
    queries = as_test_queries()
    modes = ["bm25", "dense", "hybrid"]

    print(f"{len(router.names)} tools, {len(queries)} held-out queries\n")
    print(f"{'retriever':<10} {'recall@3':>9} {'recall@4':>9}")
    results = {}
    for mode in modes:
        r3 = router.evaluate_recall_at_k(queries, k=3, mode=mode)
        r4 = router.evaluate_recall_at_k(queries, k=4, mode=mode)
        results[mode] = (r3, r4)
        print(f"{mode:<10} {r3['recall']:>9.3f} {r4['recall']:>9.3f}")

    misses = results["hybrid"][1]["misses"]
    print(f"\nHybrid misses at k=4: {len(misses)}")
    for m in misses:
        print(f"- gold={m['gold'][0]}\n    query: {m['query']}\n    got:   {m['retrieved']}")


if __name__ == "__main__":
    main()