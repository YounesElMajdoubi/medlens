"""Domain models shared across ingestion, retrieval, generation, API and evaluation."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class Section(BaseModel):
    title: str = ""
    text: str


class Document(BaseModel):
    doc_id: str  # e.g. "PMID:12345678" or "PMC:PMC123"
    title: str = ""
    sections: list[Section]
    source: str = "unknown"  # europepmc | pubmedqa | ...
    url: str | None = None
    year: int | None = None
    journal: str | None = None
    authors: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n\n".join(s.text for s in self.sections)


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    title: str = ""
    section: str = ""
    position: int = 0
    url: str | None = None
    year: int | None = None
    journal: str | None = None

    def contextualized(self) -> str:
        """Text with a contextual header (title / section) — what gets embedded and indexed."""
        header = " | ".join(p for p in (self.title, self.section) if p)
        return f"{header}\n{self.text}" if header else self.text


class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float
    ranks: dict[str, int] = Field(default_factory=dict)  # rank per retriever (1-based)
    rerank_score: float | None = None
    relevant: bool | None = None  # set by the LLM grader


class Citation(BaseModel):
    index: int
    chunk_id: str
    doc_id: str
    title: str
    url: str | None = None
    year: int | None = None
    snippet: str


class TraceStep(BaseModel):
    node: str
    detail: dict[str, Any] = Field(default_factory=dict)
    duration_ms: float = 0.0


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0
    calls: int = 0
    cost_usd: float = 0.0


class Answer(BaseModel):
    question: str
    answer: str
    language: str = "en"
    decision: Literal["yes", "no", "maybe"] | None = None
    citations: list[Citation] = Field(default_factory=list)
    contexts: list[ScoredChunk] = Field(default_factory=list)
    grounded: bool | None = None
    unsupported_claims: list[str] = Field(default_factory=list)
    citation_coverage: float | None = None
    trace: list[TraceStep] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float = 0.0
