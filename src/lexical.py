"""Lexical baselines: TF-IDF + cosine and BM25 (textbook Ch. 5 and Ch. 11).

Both represent a document as a sparse vector over the vocabulary, so a resume only gets credit
for words it shares with the job description. That is exactly the weakness the project tests:
"ETL" and "data pipeline" share no tokens and score 0 against each other.

All retrievers share one interface:
    fit(doc_ids, texts)          build the index over the frozen corpus
    score(query) -> np.ndarray   one score per corpus document (same order as doc_ids)
    score_texts(query, texts)    score new documents with the SAME fitted statistics
                                 (used by the diagnostic; IDF etc. are not refit)
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .preprocess import tokenize


class TfidfRetriever:
    """TF-IDF vectors (L2-normalized), scored by cosine similarity = dot product."""

    name = "tfidf"

    def __init__(self, sublinear_tf: bool = True, min_df: int = 1, ngram_range=(1, 2)):
        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenize,
            lowercase=False,  # tokenize() already lowercases
            token_pattern=None,
            sublinear_tf=sublinear_tf,  # 1 + log(tf): ten mentions of "python" != 10x the evidence
            min_df=min_df,
            ngram_range=tuple(ngram_range),  # bigrams capture "machine learning", "project management"
        )

    def fit(self, doc_ids, texts):
        self.doc_ids = list(doc_ids)
        self.X = self.vectorizer.fit_transform(texts)  # IDF comes from the resume corpus only
        return self

    def _score_matrix(self, query: str, X) -> np.ndarray:
        q = self.vectorizer.transform([query])
        if q.nnz == 0:
            # Boundary case: empty query or no query word in the vocabulary.
            # Cosine is undefined (zero vector); every document gets 0 instead of NaN.
            return np.zeros(X.shape[0])
        return np.asarray((X @ q.T).todense()).ravel()

    def score(self, query: str) -> np.ndarray:
        return self._score_matrix(query, self.X)

    def score_texts(self, query: str, texts) -> np.ndarray:
        return self._score_matrix(query, self.vectorizer.transform(texts))


class BM25Retriever:
    """Okapi BM25 implemented directly so every term is visible and explainable.

    score(d, q) = sum over query terms t of
        idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
    k1 controls term-frequency saturation; b controls length normalization (long resumes
    should not win just by mentioning more words).
    """

    name = "bm25"

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.counter = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)

    def fit(self, doc_ids, texts):
        self.doc_ids = list(doc_ids)
        tf = self.counter.fit_transform(texts).tocsr().astype(np.float64)
        n_docs = tf.shape[0]
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        self.idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        self.avgdl = max(float(tf.sum(axis=1).mean()), 1e-9)
        self.W = self._weights(tf)
        return self

    def _weights(self, tf: sparse.csr_matrix) -> sparse.csr_matrix:
        tf = tf.tocsr().astype(np.float64)
        doc_len = np.asarray(tf.sum(axis=1)).ravel()
        rows = np.repeat(np.arange(tf.shape[0]), np.diff(tf.indptr))
        denom = tf.data + self.k1 * (1 - self.b + self.b * doc_len[rows] / self.avgdl)
        data = self.idf[tf.indices] * tf.data * (self.k1 + 1) / denom
        return sparse.csr_matrix((data, tf.indices, tf.indptr), shape=tf.shape)

    def _query_vector(self, query: str):
        q = self.counter.transform([query])  # words unseen in the corpus are dropped
        q.data = np.ones_like(q.data)  # each distinct query term counted once
        return q

    def score(self, query: str) -> np.ndarray:
        q = self._query_vector(query)
        if q.nnz == 0:
            return np.zeros(self.W.shape[0])
        return np.asarray((self.W @ q.T).todense()).ravel()

    def score_texts(self, query: str, texts) -> np.ndarray:
        q = self._query_vector(query)
        W = self._weights(self.counter.transform(texts))
        if q.nnz == 0:
            return np.zeros(W.shape[0])
        return np.asarray((W @ q.T).todense()).ravel()
