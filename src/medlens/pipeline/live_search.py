"""Live literature search tool: queries Europe PMC at answer time when the local index lacks
evidence (the "web search" branch of Corrective RAG), and turns results into candidate chunks."""

from __future__ import annotations

import logging

from medlens.indexing.embeddings import Embedder
from medlens.ingestion.chunking import chunk_documents
from medlens.ingestion.europepmc import EuropePMCClient
from medlens.schemas import ScoredChunk

log = logging.getLogger(__name__)


class LiveSearchTool:
    name = "europepmc_live_search"

    def __init__(self, embedder: Embedder, client: EuropePMCClient | None = None,
                 max_results: int = 15, chunk_size: int = 180, overlap: int = 40) -> None:
        self.embedder = embedder
        self.client = client or EuropePMCClient(timeout=15)
        self.max_results, self.chunk_size, self.overlap = max_results, chunk_size, overlap

    def __call__(self, query: str) -> list[ScoredChunk]:
        try:
            docs = list(self.client.search(query, max_results=self.max_results))
        except Exception as exc:  # network issues must never break answering
            log.warning("Live search failed for %r: %s", query, exc)
            return []
        chunks = list(chunk_documents(docs, self.chunk_size, self.overlap))
        if not chunks:
            return []
        q = self.embedder.embed_query(query)
        sims = self.embedder.embed_documents([c.contextualized() for c in chunks]) @ q
        ranked = sorted(zip(chunks, sims), key=lambda x: -float(x[1]))
        return [
            ScoredChunk(chunk=c, score=float(s), ranks={"live": r})
            for r, (c, s) in enumerate(ranked, start=1)
        ]
