"""FastAPI service: JSON and Server-Sent-Events endpoints over the RAG pipeline.

    uvicorn medlens.api.main:app --port 8000
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from medlens import __version__
from medlens.config import Settings, get_settings
from medlens.pipeline.graph import PipelineOptions, RAGPipeline
from medlens.schemas import Answer, Usage

log = logging.getLogger("medlens.api")


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)
    options: PipelineOptions | None = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    k: int = Field(default=10, ge=1, le=50)
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"
    rerank: bool = True


class _Stats:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests = 0
        self.usage = Usage()
        self.started = time.time()

    def add(self, u: Usage) -> None:
        with self.lock:
            self.requests += 1
            for f in ("prompt_tokens", "completion_tokens", "cached_prompt_tokens", "calls"):
                setattr(self.usage, f, getattr(self.usage, f) + getattr(u, f))
            self.usage.cost_usd += u.cost_usd


def create_app(pipeline: RAGPipeline | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if pipeline is None:
            from medlens.factory import build_pipeline

            app.state.pipeline = build_pipeline(settings)
        else:
            app.state.pipeline = pipeline
        app.state.stats = _Stats()
        yield

    app = FastAPI(title="MedLens API", version=__version__, lifespan=lifespan,
                  description="Agentic RAG over the biomedical literature, with grounded citations.")
    bearer = HTTPBearer(auto_error=False)

    def auth(creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> None:
        if settings.api_token is None:
            return
        if creds is None or creds.credentials != settings.api_token.get_secret_value():
            raise HTTPException(status_code=401, detail="Invalid or missing bearer token")

    def get_pipeline(request: Request) -> RAGPipeline:
        return request.app.state.pipeline

    @app.get("/health")
    def health(p: RAGPipeline = Depends(get_pipeline)) -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "n_chunks": len(p.retriever.kb.chunks),
                "llm": p.llm.model, "embedder": p.retriever.kb.embedder.name, "reranker": p.reranker.name}

    @app.get("/stats", dependencies=[Depends(auth)])
    def stats(request: Request) -> dict[str, Any]:
        s: _Stats = request.app.state.stats
        return {"requests": s.requests, "uptime_s": round(time.time() - s.started), "usage": s.usage.model_dump()}

    @app.post("/search", dependencies=[Depends(auth)])
    def search(req: SearchRequest, p: RAGPipeline = Depends(get_pipeline)) -> list[dict[str, Any]]:
        items = p.retriever.retrieve(req.query, k=max(req.k, settings.top_k_rerank_candidates), mode=req.mode)
        if req.rerank:
            items = p.reranker.rerank(req.query, items, top_n=req.k)
        return [it.model_dump(mode="json") for it in items[: req.k]]

    @app.post("/ask", response_model=Answer, dependencies=[Depends(auth)])
    def ask(req: AskRequest, request: Request, p: RAGPipeline = Depends(get_pipeline)) -> Answer:
        answer = p.run(req.question, [t.model_dump() for t in req.history], req.options)
        request.app.state.stats.add(answer.usage)
        return answer

    @app.post("/ask/stream", dependencies=[Depends(auth)])
    def ask_stream(req: AskRequest, request: Request, p: RAGPipeline = Depends(get_pipeline)) -> StreamingResponse:
        stats: _Stats = request.app.state.stats

        def events() -> Iterator[str]:
            try:
                for ev in p.stream(req.question, [t.model_dump() for t in req.history], req.options):
                    if ev["type"] == "answer":
                        stats.add(ev["answer"].usage)
                        ev = {"type": "answer", "answer": ev["answer"].model_dump(mode="json")}
                    yield f"data: {json.dumps(ev, ensure_ascii=False, default=str)}\n\n"
            except Exception as exc:  # surface errors to the client instead of a broken stream
                log.exception("stream failed")
                yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


def __getattr__(name: str) -> Any:  # lazy `app` so importing this module never loads models
    if name == "app":
        return create_app()
    raise AttributeError(name)
