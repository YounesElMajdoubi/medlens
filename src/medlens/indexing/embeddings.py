"""Embedding backends.

* `SentenceTransformerEmbedder` — real models (E5 / BGE / GTE…), handles the query/passage
  instruction prefixes these models were trained with. Multilingual E5 lets a question in
  French retrieve English abstracts.
* `HashingEmbedder` — deterministic, dependency-free signed feature hashing. Used in tests and
  CI so the whole pipeline runs without downloading a model.
"""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

from medlens.textutils import tokenize


class Embedder(Protocol):
    dim: int
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, batch_size: int = 64, device: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, device=device)
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = int(get_dim())
        lname = model_name.lower()
        if "e5" in lname:
            self._q_prefix, self._d_prefix = "query: ", "passage: "
        elif "bge" in lname and "m3" not in lname:
            self._q_prefix, self._d_prefix = "Represent this sentence for searching relevant passages: ", ""
        else:
            self._q_prefix, self._d_prefix = "", ""

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(
            [self._d_prefix + t for t in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 500,
            convert_to_numpy=True,
        )
        return vecs.astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode(
            self._q_prefix + text, normalize_embeddings=True, convert_to_numpy=True
        ).astype(np.float32)


class HashingEmbedder:
    """Signed hashing of unigrams + bigrams into a fixed-dimensional, L2-normalised space."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        toks = tokenize(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        v = np.zeros(self.dim, dtype=np.float32)
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


def build_embedder(backend: str, model_name: str, batch_size: int = 64, device: str | None = None) -> Embedder:
    if backend == "hashing":
        return HashingEmbedder()
    return SentenceTransformerEmbedder(model_name, batch_size=batch_size, device=device)
