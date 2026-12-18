"""Hybrid tool retriever: BM25 + dense embeddings, fused with Reciprocal Rank Fusion (RRF).

This is NOT document RAG. The "corpus" is the tool catalog: one short retrieval document per
tool (name + domain + description + example queries), 42 documents in total. So:
  - chunking: none. One tool = one document = one vector. Splitting would only separate a tool's
    name from its description.
  - vector store: none. 42 vectors live in a numpy matrix; cosine similarity is a dot product.
    The matrix is cached on disk (keyed by a hash of the documents and model name).
  - determinism: stable sorts everywhere, tie-breaking by document order (documents are sorted by name).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal, Protocol, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # change the model in ONE place only
RRF_K = 60  # standard RRF constant; larger = flatter fusion
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "workspace" / "_embedding_cache"  # workspace/ is gitignored

Mode = Literal["bm25", "dense", "hybrid"]

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens. Underscores split, so 'compute_signal_decay_ic' -> 4 words."""
    return _TOKEN.findall(text.lower())


@dataclass(frozen=True)
class ToolDoc:
    name: str
    domain: str
    text: str  # the retrieval document: this is what gets indexed


def docs_from_registry(registry) -> list[ToolDoc]:
    """Adapter from your registry. ASSUMES registry.get_retrieval_docs() returns dicts with keys
    'name', 'domain', 'text'. If your registry differs, fix it here and nowhere else."""
    return [ToolDoc(d["name"], d["domain"], d["text"]) for d in registry.get_retrieval_docs()]


# ----------------------------------------------------------------------------------------
# Embedders (swappable; tests use a fake one so they never download a model)
# ----------------------------------------------------------------------------------------
class Embedder(Protocol):
    model_name: str

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.clip(norms, 1e-12, None)


class FastEmbedder:
    """Local ONNX embedding model via fastembed (CPU, no PyTorch). Downloads the model on first use."""

    def __init__(self, model_name: str = EMBED_MODEL):
        from fastembed import TextEmbedding  # imported lazily so tests do not need it

        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        vecs = np.array(list(self._model.passage_embed(list(texts))), dtype=np.float32)
        return _normalize(vecs)

    def embed_query(self, text: str) -> np.ndarray:
        # query_embed adds the model's query instruction prefix where the model needs one
        vec = np.array(next(iter(self._model.query_embed(text))), dtype=np.float32)
        return _normalize(vec)


# ----------------------------------------------------------------------------------------
# Rank fusion
# ----------------------------------------------------------------------------------------
def rrf_fuse(orders: Sequence[Sequence[int]], n_docs: int, k: int = RRF_K) -> list[int]:
    """
    Reciprocal Rank Fusion. Each ranking is a list of doc indices, best first.
    score(doc) = sum over rankings of 1 / (k + rank), rank starting at 1.
    Docs absent from every ranking are dropped. Ties break by doc index (stable).
    """
    scores = np.zeros(n_docs, dtype=np.float64)
    seen = np.zeros(n_docs, dtype=bool)
    for order in orders:
        for rank, idx in enumerate(order, start=1):
            scores[idx] += 1.0 / (k + rank)
            seen[idx] = True
    fused = np.argsort(-scores, kind="stable")
    return [int(i) for i in fused if seen[i]]


# ----------------------------------------------------------------------------------------
# Router
# ----------------------------------------------------------------------------------------
class HybridToolRouter:
    def __init__(
        self,
        docs: Sequence[ToolDoc],
        embedder: Embedder,
        cache_dir: Path | None = CACHE_DIR,
        rrf_k: int = RRF_K,
    ):
        if len({d.name for d in docs}) != len(docs):
            raise ValueError("Duplicate tool names in retrieval documents.")
        self.docs = sorted(docs, key=lambda d: d.name)  # fixed order = deterministic tie-breaks
        self.names = [d.name for d in self.docs]
        self.embedder = embedder
        self.cache_dir = cache_dir
        self.rrf_k = rrf_k

        self._bm25 = BM25Okapi([tokenize(d.text) for d in self.docs])
        self._doc_vecs = self._load_or_build_doc_matrix()
        self._query_cache: dict[str, np.ndarray] = {}

    # -- indexing -------------------------------------------------------------------
    def _load_or_build_doc_matrix(self) -> np.ndarray:
        payload = self.embedder.model_name + "\x00" + "\x00".join(d.text for d in self.docs)
        key = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        path = self.cache_dir / f"docs_{key}.npy" if self.cache_dir else None
        if path is not None and path.exists():
            return np.load(path)
        matrix = self.embedder.embed_documents([d.text for d in self.docs])
        if path is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(path, matrix)
        return matrix

    # -- single-retriever rankings (lists of doc indices, best first) ------------------
    def _bm25_order(self, query: str) -> list[int]:
        scores = self._bm25.get_scores(tokenize(query))
        order = np.argsort(-scores, kind="stable")
        return [int(i) for i in order if scores[i] > 0]  # zero-overlap docs are not "ranked"

    def _dense_order(self, query: str) -> list[int]:
        if query not in self._query_cache:
            self._query_cache[query] = self.embedder.embed_query(query)
        sims = self._doc_vecs @ self._query_cache[query]  # cosine: all vectors are unit length
        return [int(i) for i in np.argsort(-sims, kind="stable")]

    # -- public API -----------------------------------------------------------------
    def search(self, query: str, k: int = 4, mode: Mode = "hybrid") -> list[str]:
        if mode == "bm25":
            order = self._bm25_order(query)
        elif mode == "dense":
            order = self._dense_order(query)
        elif mode == "hybrid":
            order = rrf_fuse([self._bm25_order(query), self._dense_order(query)], len(self.docs), self.rrf_k)
        else:
            raise ValueError(f"Unknown mode {mode!r}")
        return [self.names[i] for i in order[:k]]

    def discover(
        self,
        action_intent: str,
        domain: str | None = None,
        entities_involved: Sequence[str] = (),
        k: int = 4,
    ) -> list[str]:
        """Structured discovery query used by the agent's discover_tools call.
        The domain is a soft hint added to the query text, not a hard filter: an agent that guesses
        the wrong domain should still be able to find the right tool."""
        parts = [action_intent, *entities_involved]
        if domain:
            parts.append(domain)
        return self.search(" ".join(parts), k=k)

    def evaluate_recall_at_k(
        self,
        test_queries: Sequence[tuple[str, Iterable[str]]],
        k: int,
        mode: Mode = "hybrid",
    ) -> dict:
        """test_queries: (query, gold tool names). Recall per query = |gold ∩ top-k| / |gold|."""
        recalls: list[float] = []
        misses: list[dict] = []
        for query, gold in test_queries:
            gold_set = set(gold)
            retrieved = self.search(query, k=k, mode=mode)
            recall = len(gold_set & set(retrieved)) / len(gold_set)
            recalls.append(recall)
            if recall < 1.0:
                misses.append({"query": query, "gold": sorted(gold_set), "retrieved": retrieved})
        return {
            "k": k,
            "mode": mode,
            "n_queries": len(recalls),
            "recall": float(np.mean(recalls)) if recalls else None,
            "misses": misses,
        }