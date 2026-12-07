"""Ranking metrics (textbook Ch. 11). Scoring conventions, stated once for the report:

- Labels are graded: 0 not relevant, 1 partial, 2 strong (see data/labels/rubric_v1.md).
- Unjudged resumes count as grade 0 (standard pooled-evaluation convention; see pool bias in README).
- nDCG@k uses gain 2^grade - 1 and discount 1/log2(rank + 1). The ideal ranking is built from
  ALL judged resumes for the query, so nDCG is in [0, 1].
- P@k, R@k and reciprocal rank use binary relevance: grade >= relevance_threshold.
- R@k is undefined (NaN) for a query with no relevant resumes; such queries are reported and
  excluded from the R@k / MRR mean.
"""
from __future__ import annotations

import math


def dcg(grades: list[int]) -> float:
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(grades))


def ndcg_at_k(ranked: list[str], judged: dict[str, int], k: int) -> float:
    gains = [judged.get(doc, 0) for doc in ranked[:k]]
    ideal = sorted(judged.values(), reverse=True)[:k]
    idcg = dcg(ideal)
    return dcg(gains) / idcg if idcg > 0 else float("nan")


def precision_at_k(ranked: list[str], judged: dict[str, int], k: int, thr: int = 1) -> float:
    return sum(judged.get(doc, 0) >= thr for doc in ranked[:k]) / k


def recall_at_k(ranked: list[str], judged: dict[str, int], k: int, thr: int = 1) -> float:
    total = sum(g >= thr for g in judged.values())
    if total == 0:
        return float("nan")
    return sum(judged.get(doc, 0) >= thr for doc in ranked[:k]) / total


def reciprocal_rank(ranked: list[str], judged: dict[str, int], thr: int = 1) -> float:
    if not any(g >= thr for g in judged.values()):
        return float("nan")
    for i, doc in enumerate(ranked):
        if judged.get(doc, 0) >= thr:
            return 1.0 / (i + 1)
    return 0.0


def evaluate_query(ranked: list[str], judged: dict[str, int], k_values, thr: int) -> dict[str, float]:
    row: dict[str, float] = {}
    for k in k_values:
        row[f"ndcg@{k}"] = ndcg_at_k(ranked, judged, k)
        row[f"p@{k}"] = precision_at_k(ranked, judged, k, thr)
        row[f"r@{k}"] = recall_at_k(ranked, judged, k, thr)
    row["mrr"] = reciprocal_rank(ranked, judged, thr)
    return row
