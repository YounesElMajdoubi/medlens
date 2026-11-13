"""Okapi BM25 implemented from scratch on an inverted index (NumPy).

Query cost is O(sum of posting-list lengths of the query terms) instead of O(corpus size) per
term, so it stays in the millisecond range on ~10^5 chunks. Persisted as a single .npz file.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from medlens.textutils import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.ids: list[str] = []
        self.vocab: dict[str, int] = {}
        self.idf = np.zeros(0, dtype=np.float32)
        self.doc_len = np.zeros(0, dtype=np.float32)
        self.post_ptr = np.zeros(1, dtype=np.int64)  # CSR-style pointers per term
        self.post_doc = np.zeros(0, dtype=np.int32)
        self.post_tf = np.zeros(0, dtype=np.float32)

    # ------------------------------------------------------------------ build
    def build(self, ids: list[str], texts: list[str]) -> BM25Index:
        if len(ids) != len(texts):
            raise ValueError("ids and texts must have the same length")
        self.ids = list(ids)
        postings: dict[str, list[tuple[int, int]]] = {}
        lengths = np.zeros(len(texts), dtype=np.float32)
        for d, text in enumerate(texts):
            toks = tokenize(text)
            lengths[d] = len(toks)
            for term, tf in Counter(toks).items():
                postings.setdefault(term, []).append((d, tf))
        terms = sorted(postings)
        self.vocab = {t: i for i, t in enumerate(terms)}
        n_docs = max(len(texts), 1)
        df = np.array([len(postings[t]) for t in terms], dtype=np.float32)
        # BM25+-style non-negative IDF (Lucene variant)
        self.idf = np.log1p((n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        ptr = np.zeros(len(terms) + 1, dtype=np.int64)
        ptr[1:] = np.cumsum([len(postings[t]) for t in terms])
        self.post_ptr = ptr
        self.post_doc = np.fromiter((d for t in terms for d, _ in postings[t]), dtype=np.int32, count=int(ptr[-1]))
        self.post_tf = np.fromiter((tf for t in terms for _, tf in postings[t]), dtype=np.float32, count=int(ptr[-1]))
        self.doc_len = lengths
        return self

    # ----------------------------------------------------------------- search
    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.ids), dtype=np.float32)
        if not self.ids:
            return scores
        avgdl = float(self.doc_len.mean()) or 1.0
        for term in set(tokenize(query)):
            ti = self.vocab.get(term)
            if ti is None:
                continue
            s, e = self.post_ptr[ti], self.post_ptr[ti + 1]
            docs, tf = self.post_doc[s:e], self.post_tf[s:e]
            denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[docs] / avgdl)
            scores[docs] += self.idf[ti] * tf * (self.k1 + 1) / denom
        return scores

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        scores = self.scores(query)
        if not len(scores):
            return []
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.ids[i], float(scores[i])) for i in top if scores[i] > 0]

    # ------------------------------------------------------------ persistence
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            idf=self.idf,
            doc_len=self.doc_len,
            post_ptr=self.post_ptr,
            post_doc=self.post_doc,
            post_tf=self.post_tf,
            meta=np.array(json.dumps({"ids": self.ids, "vocab": list(self.vocab), "k1": self.k1, "b": self.b})),
        )

    @classmethod
    def load(cls, path: Path) -> BM25Index:
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        idx = cls(k1=meta["k1"], b=meta["b"])
        idx.ids = meta["ids"]
        idx.vocab = {t: i for i, t in enumerate(meta["vocab"])}
        idx.idf, idx.doc_len = z["idf"], z["doc_len"]
        idx.post_ptr, idx.post_doc, idx.post_tf = z["post_ptr"], z["post_doc"], z["post_tf"]
        return idx
