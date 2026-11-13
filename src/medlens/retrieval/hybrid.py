"""Hybrid retrieval: BM25 + dense, fused with Reciprocal Rank Fusion (Cormack et al., 2009).

RRF only uses ranks, so it needs no score calibration between lexical and semantic retrievers,
and it naturally supports *multi-query* fusion (RAG-Fusion): every (query × retriever) ranked
list contributes 1 / (k + rank).
"""

from __future__ import annotations

import threading
from collections import defaultdict
from collections.abc import Sequence
from typing import Literal

from medlens.indexing.index import KnowledgeBase
from medlens.schemas import Chunk, ScoredChunk

Mode = Literal["bm25", "dense", "hybrid"]


def reciprocal_rank_fusion(
    ranked_lists: Sequence[tuple[str, Sequence[str]]], k: int = 60
) -> tuple[dict[str, float], dict[str, dict[str, int]]]:
    """Fuse ranked id lists. Each entry is (retriever_name, ids_in_rank_order).

    Returns fused scores and, per id, the best rank it obtained in each retriever.
    """
    scores: dict[str, float] = defaultdict(float)
    best_ranks: dict[str, dict[str, int]] = defaultdict(dict)
    for name, ids in ranked_lists:
        for rank, item in enumerate(ids, start=1):
            scores[item] += 1.0 / (k + rank)
            prev = best_ranks[item].get(name)
            if prev is None or rank < prev:
                best_ranks[item][name] = rank
    return dict(scores), dict(best_ranks)


class HybridRetriever:
    def __init__(self, kb: KnowledgeBase, k_sparse: int = 40, k_dense: int = 40, rrf_k: int = 60) -> None:
        self.kb = kb
        self.k_sparse, self.k_dense, self.rrf_k = k_sparse, k_dense, rrf_k
        self._lock = threading.Lock()  # embedded Qdrant / models are not guaranteed thread-safe

    def retrieve(
        self,
        queries: str | Sequence[str],
        k: int = 30,
        mode: Mode = "hybrid",
        extra_dense_texts: Sequence[str] = (),
    ) -> list[ScoredChunk]:
        """`extra_dense_texts` are searched only densely (e.g. HyDE hypothetical abstracts)."""
        with self._lock:
            return self._retrieve(queries, k, mode, extra_dense_texts)

    def _retrieve(self, queries: str | Sequence[str], k: int, mode: Mode, extra_dense_texts: Sequence[str]) -> list[ScoredChunk]:
        queries = [queries] if isinstance(queries, str) else [q for q in queries if q.strip()]
        lists: list[tuple[str, list[str]]] = []
        for q in queries:
            if mode in ("bm25", "hybrid"):
                lists.append(("bm25", [cid for cid, _ in self.kb.bm25.search(q, self.k_sparse)]))
            if mode in ("dense", "hybrid"):
                vec = self.kb.embedder.embed_query(q)
                lists.append(("dense", [cid for cid, _ in self.kb.vectors.search(vec, self.k_dense)]))
        if mode in ("dense", "hybrid"):
            for passage in extra_dense_texts:
                # a hypothetical *document* is embedded as a passage, not as a query
                vec = self.kb.embedder.embed_documents([passage])[0]
                lists.append(("hyde", [cid for cid, _ in self.kb.vectors.search(vec, self.k_dense)]))

        scores, ranks = reciprocal_rank_fusion(lists, self.rrf_k)
        ordered = sorted(scores, key=scores.__getitem__, reverse=True)[:k]
        out: list[ScoredChunk] = []
        for cid in ordered:
            chunk = self.kb.chunks.get(cid)
            if chunk is not None:
                out.append(ScoredChunk(chunk=chunk, score=scores[cid], ranks=ranks[cid]))
        return out


def limit_per_document(items: Sequence[ScoredChunk], max_per_doc: int) -> list[ScoredChunk]:
    """Diversify the context window: keep at most `max_per_doc` chunks of any single article."""
    counts: dict[str, int] = defaultdict(int)
    kept = []
    for it in items:
        if counts[it.chunk.doc_id] < max_per_doc:
            kept.append(it)
            counts[it.chunk.doc_id] += 1
    return kept


def expand_to_documents(
    items: Sequence[ScoredChunk], chunk_store, max_docs: int, max_words: int = 700
) -> list[ScoredChunk]:
    """Small-to-big: replace the retrieved chunks of each top document by the full document
    (all sections in reading order) when it is short enough; otherwise keep its best chunks.
    Order and scores follow the best-ranked chunk of each document."""
    groups: dict[str, list[ScoredChunk]] = {}
    for it in items:
        groups.setdefault(it.chunk.doc_id, []).append(it)
    out: list[ScoredChunk] = []
    for doc_id, hits in list(groups.items())[:max_docs]:
        best = hits[0]
        if best.chunk.chunk_id.endswith("#doc"):  # already expanded (corrective loop)
            out.append(best)
            continue
        parts = chunk_store.by_doc(doc_id) if chunk_store is not None else []
        n_words = sum(len(c.text.split()) for c in parts)
        if not parts or n_words > max_words:
            out.extend(hits)
            continue
        text = "\n".join(f"{c.section}: {c.text}" if c.section else c.text for c in _dedupe_overlap(parts))
        merged = Chunk(
            chunk_id=f"{doc_id}#doc", doc_id=doc_id, text=text, title=best.chunk.title, section="",
            position=0, url=best.chunk.url, year=best.chunk.year, journal=best.chunk.journal,
        )
        out.append(best.model_copy(update={"chunk": merged}))
    return out


def _dedupe_overlap(parts: Sequence[Chunk]) -> list[Chunk]:
    """Chunks of one section overlap by design; drop sentences already emitted."""
    seen: set[str] = set()
    out = []
    for c in parts:
        sents = [s for s in c.text.split(". ") if s not in seen]
        seen.update(sents)
        if sents:
            out.append(c.model_copy(update={"text": ". ".join(sents)}))
    return out
