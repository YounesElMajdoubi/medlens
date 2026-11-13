"""Centralised, typed configuration (12-factor: everything overridable via env / .env)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="MEDLENS_", extra="ignore", protected_namespaces=()
    )

    # --- LLM (any OpenAI-compatible endpoint; DeepSeek by default) -----------------------
    deepseek_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("DEEPSEEK_API_KEY", "MEDLENS_LLM_API_KEY")
    )
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-v4-flash"
    llm_judge_model: str = "deepseek-v4-flash"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1200
    llm_timeout_s: float = 60.0
    # DeepSeek V4 enables "thinking" by default: slow, ignores temperature, and can spend the
    # whole max_tokens budget on reasoning (empty answer). The pipeline is designed for the
    # fast non-thinking mode; set {} to restore the provider default.
    llm_extra_body: dict[str, Any] = Field(default_factory=lambda: {"thinking": {"type": "disabled"}})
    llm_cache: bool = True
    # USD per 1M tokens — used only for cost reporting (check the provider's pricing page).
    price_input_per_mtok: float = 0.14
    price_input_cached_per_mtok: float = 0.0028
    price_output_per_mtok: float = 0.28

    # --- Embeddings / reranking ---------------------------------------------------------
    embedding_backend: Literal["sentence-transformers", "hashing"] = "sentence-transformers"
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_batch_size: int = 64
    reranker_backend: Literal["cross-encoder", "none"] = "cross-encoder"
    reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    device: str | None = None

    # --- Storage --------------------------------------------------------------------------
    data_dir: Path = Path("data")
    vector_backend: Literal["qdrant", "numpy"] = "qdrant"
    qdrant_url: str | None = None  # None -> embedded local mode (no server needed)
    qdrant_collection: str = "medlens"

    # --- Chunking -------------------------------------------------------------------------
    chunk_size_words: int = 180
    chunk_overlap_words: int = 40

    # --- Retrieval ------------------------------------------------------------------------
    top_k_sparse: int = 40
    top_k_dense: int = 40
    rrf_k: int = 60
    top_k_rerank_candidates: int = 30
    top_k_context: int = 6
    max_chunks_per_doc: int = 2
    # Parent-document ("small-to-big") retrieval: search on small section chunks, but give the
    # LLM the whole parent document (all its chunks, in reading order) when it is short enough.
    expand_to_document: bool = True
    expand_max_words: int = 700
    max_context_docs: int = 5

    # --- Agentic loop ---------------------------------------------------------------------
    max_corrective_rounds: int = 2
    enable_live_search: bool = True
    live_search_max_results: int = 15
    enable_verification: bool = True

    # --- Serving --------------------------------------------------------------------------
    api_token: SecretStr | None = None  # if set, the API requires "Authorization: Bearer <token>"
    api_url: str = "http://localhost:8000"  # used by the Streamlit UI

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def corpus_dir(self) -> Path:
        return self.data_dir / "corpus"

    @property
    def cache_path(self) -> Path:
        return self.data_dir / "llm_cache.sqlite"


@lru_cache
def get_settings() -> Settings:
    return Settings()
