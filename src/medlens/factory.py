"""Wiring: builds the full pipeline from settings (single place for dependency injection)."""

from __future__ import annotations

from medlens.config import Settings
from medlens.indexing.embeddings import Embedder, build_embedder
from medlens.indexing.index import KnowledgeBase
from medlens.llm.client import LLMClient, build_llm
from medlens.pipeline.graph import RAGPipeline
from medlens.pipeline.live_search import LiveSearchTool
from medlens.retrieval.hybrid import HybridRetriever
from medlens.retrieval.rerank import Reranker, build_reranker


def make_embedder(settings: Settings) -> Embedder:
    return build_embedder(settings.embedding_backend, settings.embedding_model,
                          settings.embedding_batch_size, settings.device)


def make_retriever(settings: Settings, kb: KnowledgeBase) -> HybridRetriever:
    return HybridRetriever(kb, settings.top_k_sparse, settings.top_k_dense, settings.rrf_k)


def build_pipeline(
    settings: Settings,
    llm: LLMClient | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    kb: KnowledgeBase | None = None,
) -> RAGPipeline:
    embedder = embedder or make_embedder(settings)
    kb = kb or KnowledgeBase.load(settings, embedder)
    reranker = reranker or build_reranker(settings.reranker_backend, settings.reranker_model, settings.device)
    live = (
        LiveSearchTool(embedder, max_results=settings.live_search_max_results,
                       chunk_size=settings.chunk_size_words, overlap=settings.chunk_overlap_words)
        if settings.enable_live_search else None
    )
    return RAGPipeline(settings, llm or build_llm(settings), make_retriever(settings, kb), reranker, live)
