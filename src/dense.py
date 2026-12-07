"""Dense retrieval with a pretrained Sentence-BERT bi-encoder (textbook Ch. 11 + encoder chapters).

The encoder (used unchanged, not fine-tuned) maps text to a 384-dim vector by running a
transformer over WordPiece tokens and mean-pooling the contextual token vectors. Similar meanings
land close together even with different words, which is the hypothesis under test.

Key limitation, and the project's ablation: the encoder reads at most `max_seq_length` word
pieces (256 for all-MiniLM-L6-v2). A typical resume is longer, so:
    mode="truncate"  encode the resume as one input; everything after the limit is ignored
    mode="chunk"     split the resume into overlapping word windows, encode each window, and
                     score the resume by the max (or mean) chunk similarity
Job descriptions are always chunked and averaged, identically in both modes, so the ablation
changes only resume coverage.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from .common import resolve


def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    if len(words) <= size:
        return [" ".join(words)]
    step = max(1, size - overlap)
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks


class DenseRetriever:
    def __init__(
        self,
        mode: str,
        model_name: str,
        revision: str = "main",
        batch_size: int = 32,
        max_seq_length: int = 256,
        chunk_words: int = 150,
        chunk_overlap: int = 30,
        aggregation: str = "max",
        cache_dir: str = "cache",
        device: str = "cpu",
    ):
        if mode not in {"truncate", "chunk"}:
            raise ValueError(f"mode must be 'truncate' or 'chunk', got {mode!r}")
        if aggregation not in {"max", "mean"}:
            raise ValueError(f"aggregation must be 'max' or 'mean', got {aggregation!r}")
        self.mode, self.model_name, self.revision = mode, model_name, revision
        self.batch_size, self.max_seq_length = batch_size, max_seq_length
        self.chunk_size, self.chunk_overlap, self.aggregation = chunk_words, chunk_overlap, aggregation
        self.cache_dir = resolve(cache_dir)
        self.device = device
        self.name = "sbert_trunc" if mode == "truncate" else "sbert_chunk"
        self._model = None

    # ---------------------------------------------------------------- model
    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, revision=self.revision, device=self.device)
            self._model.max_seq_length = self.max_seq_length
        return self._model

    def resolved_revision(self) -> str:
        """Exact model commit hash, to record in the README/report."""
        try:
            from huggingface_hub import model_info

            return model_info(self.model_name, revision=self.revision).sha
        except Exception:
            return self.revision

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.model.get_sentence_embedding_dimension()), dtype=np.float32)
        return self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=len(texts) > 200
        ).astype(np.float32)

    def token_lengths(self, texts: list[str]) -> np.ndarray:
        """Word-piece counts BEFORE truncation (diagnostic: how much of each resume is cut off)."""
        tok = self.model.tokenizer
        return np.array([len(tok(t, add_special_tokens=True, truncation=False)["input_ids"]) for t in texts])

    # ---------------------------------------------------------------- units
    def _units(self, text: str) -> list[str]:
        if self.mode == "truncate":
            return [text] if text.strip() else []
        return chunk_words(text, self.chunk_size, self.chunk_overlap)

    def _cache_path(self, texts) -> "Path":
        key = json.dumps(
            [self.model_name, self.revision, self.mode, self.max_seq_length, self.chunk_size, self.chunk_overlap],
        ) + hashlib.sha256("\x00".join(texts).encode("utf-8")).hexdigest()
        return self.cache_dir / f"{self.name}_{hashlib.sha256(key.encode()).hexdigest()[:16]}.npz"

    def _embed_docs(self, texts: list[str]):
        units, owner = [], []
        for i, t in enumerate(texts):
            u = self._units(t)
            units.extend(u)
            owner.extend([i] * len(u))
        return self.encode(units), np.array(owner, dtype=np.int64)

    # ---------------------------------------------------------------- API
    def fit(self, doc_ids, texts):
        self.doc_ids = list(doc_ids)
        texts = list(texts)
        path = self._cache_path(texts)
        if path.exists():
            data = np.load(path)
            self.E, self.owner = data["E"], data["owner"]
        else:
            self.E, self.owner = self._embed_docs(texts)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, E=self.E, owner=self.owner)
        self.n_docs = len(texts)
        return self

    def query_vector(self, query: str) -> np.ndarray | None:
        chunks = chunk_words(query, self.chunk_size, self.chunk_overlap)
        if not chunks:
            return None
        v = self.encode(chunks).mean(axis=0)
        return v / max(np.linalg.norm(v), 1e-12)

    def _aggregate(self, sims: np.ndarray, owner: np.ndarray, n_docs: int) -> np.ndarray:
        # Documents with no text get the minimum possible cosine (-1) so they rank last.
        out = np.full(n_docs, -1.0)
        if self.aggregation == "max":
            np.maximum.at(out, owner, sims)
        else:
            sums = np.bincount(owner, weights=sims, minlength=n_docs)
            counts = np.bincount(owner, minlength=n_docs)
            has = counts > 0
            out[has] = sums[has] / counts[has]
        return out

    def score(self, query: str) -> np.ndarray:
        q = self.query_vector(query)
        if q is None:
            return np.zeros(self.n_docs)  # boundary case: empty query
        return self._aggregate(self.E @ q, self.owner, self.n_docs)

    def score_texts(self, query: str, texts) -> np.ndarray:
        texts = list(texts)
        q = self.query_vector(query)
        if q is None:
            return np.zeros(len(texts))
        E, owner = self._embed_docs(texts)
        return self._aggregate(E @ q, owner, len(texts))
