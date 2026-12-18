import hashlib

import numpy as np
import pytest

from eval.retrieval_queries import HELD_OUT, as_test_queries
from src.retrieval.hybrid_router import HybridToolRouter, ToolDoc, rrf_fuse, tokenize


# ---------------------------------------------------------------- fake embedder (no model download)
class FakeEmbedder:
    """Hashed bag-of-words vectors. Deterministic and offline; good enough to test the plumbing."""

    model_name = "fake-bow"

    def __init__(self):
        self.doc_calls = 0

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(64, dtype=np.float32)
        for tok in tokenize(text):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 64] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts):
        self.doc_calls += 1
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


DOCS = [
    ToolDoc("check_exchange_throttle_events", "rules", "exchange throttle message rate limit window rejected orders"),
    ToolDoc("get_bid_ask_spread_regime", "l2", "bid ask spread wide narrow regime quoted spread"),
    ToolDoc("compute_signal_decay_ic", "alpha", "signal information coefficient decay forward returns predictive power"),
    ToolDoc("check_corporate_action_calendar", "rules", "dividend split bonus corporate action ex date calendar"),
]


def make_router(**kw):
    return HybridToolRouter(DOCS, FakeEmbedder(), cache_dir=None, **kw)


# ---------------------------------------------------------------- RRF
def test_rrf_rewards_consensus_over_a_single_first_place():
    # doc 0 is first in one list but third in the other; doc 1 is near the top of both
    fused = rrf_fuse([[0, 1, 2, 3], [1, 2, 0, 3]], n_docs=4, k=60)
    assert fused[0] == 1


def test_rrf_drops_docs_in_no_ranking_and_is_stable():
    fused = rrf_fuse([[2], [2]], n_docs=4)
    assert fused == [2]
    assert rrf_fuse([[0, 1], [1, 0]], n_docs=2) == [0, 1]  # exact tie -> lower index first


# ---------------------------------------------------------------- router behaviour
def test_bm25_finds_lexical_match_and_ignores_zero_overlap():
    r = make_router()
    assert r.search("was the exchange limiting our message rate", k=3, mode="bm25")[0] == "check_exchange_throttle_events"
    assert r.search("zzzz qqqq", k=3, mode="bm25") == []


def test_search_is_deterministic_and_respects_k():
    r = make_router()
    q = "did a dividend explain the price drop"
    first = r.search(q, k=2)
    assert first == r.search(q, k=2)
    assert len(first) <= 2
    assert first[0] == "check_corporate_action_calendar"


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        make_router().search("x", mode="nope")


def test_discover_uses_domain_as_soft_hint_not_filter():
    r = make_router()
    # wrong domain hint must not hide the right tool
    out = r.discover(action_intent="spread wide bid ask", domain="alpha", k=4)
    assert "get_bid_ask_spread_regime" in out


def test_recall_evaluation_reports_misses():
    r = make_router()
    queries = [
        ("exchange throttle rate limit", ["check_exchange_throttle_events"]),
        ("zzzz qqqq", ["compute_signal_decay_ic"]),
    ]
    res = r.evaluate_recall_at_k(queries, k=2, mode="bm25")
    assert res["recall"] == 0.5 and res["n_queries"] == 2
    assert res["misses"][0]["gold"] == ["compute_signal_decay_ic"]


def test_duplicate_tool_names_rejected():
    with pytest.raises(ValueError):
        HybridToolRouter([DOCS[0], DOCS[0]], FakeEmbedder(), cache_dir=None)


def test_document_embeddings_are_cached_and_invalidated_on_change(tmp_path):
    e1 = FakeEmbedder()
    HybridToolRouter(DOCS, e1, cache_dir=tmp_path)
    assert e1.doc_calls == 1
    e2 = FakeEmbedder()
    HybridToolRouter(DOCS, e2, cache_dir=tmp_path)
    assert e2.doc_calls == 0  # loaded from disk
    changed = DOCS[:-1] + [ToolDoc("check_corporate_action_calendar", "rules", "completely different text")]
    e3 = FakeEmbedder()
    HybridToolRouter(changed, e3, cache_dir=tmp_path)
    assert e3.doc_calls == 1  # text changed -> new cache key


# ---------------------------------------------------------------- held-out query hygiene
def shared_phrases(a: str, b: str, n: int = 5) -> set[tuple[str, ...]]:
    def grams(text):
        toks = tokenize(text)
        return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}

    return grams(a) & grams(b)


def test_shared_phrases_helper():
    assert shared_phrases("a b c d e f", "x b c d e f y") == {("b", "c", "d", "e", "f")}
    assert shared_phrases("a b c d", "a b c d") == set()  # shorter than n: no 5-grams at all


def test_held_out_set_shape():
    for tool, queries in HELD_OUT.items():
        assert 3 <= len(queries) <= 5, tool
        assert len(set(queries)) == len(queries), f"duplicate query for {tool}"
        for q in queries:
            assert len(tokenize(q)) >= 6, f"query too short to test for leakage: {q!r}"
    assert len(as_test_queries()) == sum(len(v) for v in HELD_OUT.values())


def _registry_docs():
    tools = pytest.importorskip("src.tools")
    return tools.default_registry.get_retrieval_docs()


def test_held_out_covers_exactly_the_registered_tools():
    names = {d["name"] for d in _registry_docs()}
    assert set(HELD_OUT) == names


def test_held_out_queries_do_not_leak_from_docstrings_or_examples():
    by_name = {d["name"]: d for d in _registry_docs()}
    violations = []
    for tool, queries in HELD_OUT.items():
        source = by_name[tool]["description"] + " " + " ".join(by_name[tool]["examples"])
        for q in queries:
            overlap = shared_phrases(q, source)
            if overlap:
                violations.append(f"{tool}: {q!r} shares {sorted(overlap)}")
    assert not violations, "\n" + "\n".join(violations)