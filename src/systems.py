"""Builds every retrieval system from the config, plus the hybrid and a ranking helper."""
from __future__ import annotations

import numpy as np

from .dense import DenseRetriever
from .lexical import BM25Retriever, TfidfRetriever


def minmax(x: np.ndarray) -> np.ndarray:
    """Rescale scores to [0, 1] per query. BM25 is unbounded and cosine is in [-1, 1],
    so raw scores cannot be added directly."""
    lo, hi = float(np.min(x)), float(np.max(x))
    return np.zeros_like(x, dtype=float) if hi - lo < 1e-12 else (x - lo) / (hi - lo)


class HybridRetriever:
    """alpha * dense + (1 - alpha) * BM25, after per-query min-max normalization."""

    name = "hybrid"

    def __init__(self, lexical, dense, alpha: float):
        self.lexical, self.dense, self.alpha = lexical, dense, alpha

    def fit(self, doc_ids, texts):  # components are fitted separately and shared
        self.doc_ids = list(doc_ids)
        return self

    def fuse(self, lex_scores, dense_scores, alpha=None):
        a = self.alpha if alpha is None else alpha
        return a * minmax(dense_scores) + (1 - a) * minmax(lex_scores)

    def score(self, query: str) -> np.ndarray:
        return self.fuse(self.lexical.score(query), self.dense.score(query))

    def score_texts(self, query: str, texts) -> np.ndarray:
        # Not meaningful: min-max depends on the whole candidate list.
        raise NotImplementedError("hybrid is excluded from the substitution diagnostic")


def build_systems(cfg: dict, doc_ids, texts, names=None) -> dict:
    names = list(names or cfg["systems"])
    need = set(names)
    if "hybrid" in need:
        need |= {"bm25", "sbert_chunk"}
    d = cfg["dense"]
    dense_kw = dict(
        model_name=d["model_name"], revision=d["revision"], batch_size=d["batch_size"],
        max_seq_length=d["max_seq_length"], chunk_words=d["chunk_words"],
        chunk_overlap=d["chunk_overlap"], aggregation=d["aggregation"], cache_dir=cfg["paths"]["cache_dir"],
    )
    systems: dict = {}
    if "tfidf" in need:
        systems["tfidf"] = TfidfRetriever(**cfg["lexical"]["tfidf"]).fit(doc_ids, texts)
    if "bm25" in need:
        systems["bm25"] = BM25Retriever(**cfg["lexical"]["bm25"]).fit(doc_ids, texts)
    if "sbert_trunc" in need:
        systems["sbert_trunc"] = DenseRetriever(mode="truncate", **dense_kw).fit(doc_ids, texts)
    if "sbert_chunk" in need:
        systems["sbert_chunk"] = DenseRetriever(mode="chunk", **dense_kw).fit(doc_ids, texts)
    if "hybrid" in need:
        systems["hybrid"] = HybridRetriever(systems["bm25"], systems["sbert_chunk"], cfg["hybrid"]["alpha"]).fit(doc_ids, texts)
    return {n: systems[n] for n in names}


def rank(doc_ids: list[str], scores: np.ndarray, depth: int | None = None) -> list[tuple[str, float]]:
    """Sort by score (desc); ties broken by resume_id so rankings are deterministic."""
    ids = np.asarray(doc_ids)
    order = np.lexsort((ids, -np.asarray(scores)))
    if depth:
        order = order[:depth]
    return [(str(ids[i]), float(scores[i])) for i in order]
