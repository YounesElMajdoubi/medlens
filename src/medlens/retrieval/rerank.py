"""Second-stage reranking with a cross-encoder (query and passage attended jointly)."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Protocol

from medlens.schemas import ScoredChunk


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, items: Sequence[ScoredChunk], top_n: int) -> list[ScoredChunk]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str, device: str | None = None, max_length: int = 512) -> None:
        from sentence_transformers import CrossEncoder

        self.name = model_name
        self.model = CrossEncoder(model_name, device=device, max_length=max_length)
        self._lock = threading.Lock()

    def rerank(self, query: str, items: Sequence[ScoredChunk], top_n: int) -> list[ScoredChunk]:
        if not items:
            return []
        with self._lock:
            scores = self.model.predict(
                [(query, it.chunk.contextualized()) for it in items], show_progress_bar=False
            )
        rescored = [it.model_copy(update={"rerank_score": float(s)}) for it, s in zip(items, scores)]
        rescored.sort(key=lambda x: x.rerank_score or 0.0, reverse=True)
        return rescored[:top_n]


class IdentityReranker:
    """No-op reranker (keeps first-stage order) — baseline for ablations and for CI."""

    name = "none"

    def rerank(self, query: str, items: Sequence[ScoredChunk], top_n: int) -> list[ScoredChunk]:
        return list(items)[:top_n]


def build_reranker(backend: str, model_name: str, device: str | None = None) -> Reranker:
    if backend == "none":
        return IdentityReranker()
    return CrossEncoderReranker(model_name, device=device)
