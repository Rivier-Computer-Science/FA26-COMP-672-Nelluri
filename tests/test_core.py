"""Unit tests for metrics, preprocessing, lexical retrieval and boundary cases (no model download)."""
import math

import numpy as np
import pytest

from src.bootstrap import paired_bootstrap
from src.dense import chunk_words
from src.lexical import BM25Retriever, TfidfRetriever
from src.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from src.preprocess import normalize, tokenize
from src.systems import minmax, rank

DOCS = ["python sql etl airflow pipelines", "react javascript front-end ui", "payroll recruiting onboarding"]
IDS = ["a", "b", "c"]


# ---------------------------------------------------------------- metrics
def test_ndcg_perfect_and_worst():
    judged = {"a": 2, "b": 1, "c": 0}
    assert ndcg_at_k(["a", "b", "c"], judged, 3) == pytest.approx(1.0)
    assert ndcg_at_k(["c", "x", "y"], judged, 3) == pytest.approx(0.0)


def test_ndcg_known_value():
    judged = {"a": 2, "b": 1}
    # ranking b, a: dcg = 1/log2(2) + 3/log2(3); ideal = 3 + 1/log2(3)
    expected = (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3))
    assert ndcg_at_k(["b", "a"], judged, 2) == pytest.approx(expected)


def test_unjudged_counts_as_zero_and_no_relevant_is_nan():
    assert precision_at_k(["x", "a"], {"a": 1}, 2) == 0.5
    assert math.isnan(recall_at_k(["a"], {"a": 0}, 1))
    assert math.isnan(reciprocal_rank(["a"], {"a": 0}))
    assert reciprocal_rank(["x", "y", "a"], {"a": 2}) == pytest.approx(1 / 3)


def test_paired_bootstrap_detects_consistent_gain():
    base = np.array([0.2, 0.3, 0.4, 0.5, 0.6] * 4)
    r = paired_bootstrap(base, base + 0.1, n_samples=2000, seed=0)
    assert r["mean_diff"] == pytest.approx(0.1)
    assert r["ci_low"] > 0 and r["wins"] == 20


# ---------------------------------------------------------------- preprocessing
def test_tokenizer_keeps_technical_tokens():
    toks = tokenize("Skilled in C++, C#, Node.js and CI/CD; the python.")
    assert {"c++", "c#", "node.js", "ci/cd", "python"} <= set(toks)
    assert "the" not in toks


def test_normalize_scrubs_pii_but_keeps_dates():
    t = normalize("Email jane.doe@example.com, call (603) 555-1234. Worked 2015 - 2019 at www.acme.com")
    assert "example.com" not in t and "555" not in t and "acme" not in t
    assert "2015 - 2019" in t


@pytest.mark.parametrize("bad", [None, float("nan"), 42, ""])
def test_normalize_handles_non_text(bad):
    assert normalize(bad) == ""


# ---------------------------------------------------------------- retrieval + boundary cases
@pytest.mark.parametrize("cls", [TfidfRetriever, BM25Retriever])
def test_lexical_ranks_matching_doc_first(cls):
    r = cls().fit(IDS, DOCS)
    assert rank(IDS, r.score("airflow etl engineer"))[0][0] == "a"


@pytest.mark.parametrize("cls", [TfidfRetriever, BM25Retriever])
@pytest.mark.parametrize("query", ["", "zzzz qqqq unseenword"])
def test_lexical_empty_or_oov_query_gives_zeros_not_nan(cls, query):
    s = cls().fit(IDS, DOCS).score(query)
    assert s.shape == (3,) and not np.isnan(s).any() and not s.any()


def test_score_texts_matches_index_scores():
    r = BM25Retriever().fit(IDS, DOCS)
    assert r.score_texts("etl airflow", [DOCS[0]])[0] == pytest.approx(r.score("etl airflow")[0])


def test_rank_ties_are_deterministic():
    assert [d for d, _ in rank(["b", "a", "c"], np.array([1.0, 1.0, 0.5]))] == ["a", "b", "c"]


def test_minmax_constant_scores():
    assert not minmax(np.array([3.0, 3.0])).any()


def test_chunking_covers_all_words_and_handles_empty():
    words = [f"w{i}" for i in range(23)]
    chunks = chunk_words(" ".join(words), size=10, overlap=3)
    assert chunks[0].split()[0] == "w0" and chunks[-1].split()[-1] == "w22"
    assert all(len(c.split()) <= 10 for c in chunks)
    assert chunk_words("   ", 10, 3) == []
