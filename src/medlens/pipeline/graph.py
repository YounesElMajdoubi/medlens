"""The agentic, self-correcting RAG pipeline.

    question ──► analyze ──► retrieve (BM25 ⊕ dense ⊕ HyDE, RRF) ──► rerank ──► grade ─┐
                  │                                                     ▲            │
                  │ (no retrieval needed)                    refine ◄───┘ insufficient│
                  ▼                                (rewrite + local + live Europe PMC)│
               direct reply                                                sufficient ▼
                                               generate (cited) ──► verify ──► revise? ──► answer

Every node is timed and emitted as an event, so the same code path powers the CLI, the batch
evaluator (``run``) and token-level streaming to the UI (``stream``).
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel

from medlens.config import Settings
from medlens.llm.client import LLMClient, parse_json
from medlens.llm.prompts import (
    DIRECT_SYSTEM,
    LANG_NAMES,
    REVISE_INSTRUCTION,
    analyze_messages,
    answer_messages,
    decision_messages,
    grade_messages,
    verify_messages,
)
from medlens.pipeline.citations import citation_coverage, finalize_citations
from medlens.pipeline.live_search import LiveSearchTool
from medlens.retrieval.hybrid import HybridRetriever, expand_to_documents, limit_per_document
from medlens.retrieval.rerank import IdentityReranker, Reranker
from medlens.schemas import Answer, ScoredChunk, TraceStep, Usage
from medlens.textutils import guess_language

Event = dict[str, Any]


class PipelineOptions(BaseModel):
    mode: Literal["chat", "decision"] = "chat"
    retrieval_mode: Literal["bm25", "dense", "hybrid"] = "hybrid"
    query_analysis: bool = True
    hyde: bool = True
    rerank: bool = True
    corrective: bool = True
    live_search: bool | None = None  # None -> use settings
    verify: bool | None = None  # None -> use settings
    revise: bool = True
    top_k_context: int | None = None
    expand_to_document: bool | None = None  # None -> use settings


@dataclass
class _State:
    question: str
    history: Sequence[dict[str, str]]
    opts: PipelineOptions
    usage: Usage = field(default_factory=Usage)
    trace: list[TraceStep] = field(default_factory=list)
    language: str = "en"
    standalone: str = ""
    english_question: str = ""
    queries: list[str] = field(default_factory=list)
    hyde: str = ""
    needs_retrieval: bool = True
    context: list[ScoredChunk] = field(default_factory=list)
    low_evidence: bool = False


class RAGPipeline:
    def __init__(
        self,
        settings: Settings,
        llm: LLMClient,
        retriever: HybridRetriever,
        reranker: Reranker | None = None,
        live_search: LiveSearchTool | None = None,
    ) -> None:
        self.s = settings
        self.llm = llm
        self.retriever = retriever
        self.reranker = reranker or IdentityReranker()
        self.live_search = live_search

    # =================================================================== public API
    def run(self, question: str, history: Sequence[dict[str, str]] = (), options: PipelineOptions | None = None) -> Answer:
        answer: Answer | None = None
        for ev in self.stream(question, history, options, stream_tokens=False):
            if ev["type"] == "answer":
                answer = ev["answer"]
        assert answer is not None
        return answer

    def retrieve_context(self, question: str, options: PipelineOptions | None = None) -> tuple[list[ScoredChunk], _State]:
        """Run only the retrieval stages (used by the retrieval benchmark)."""
        st = _State(question=question, history=(), opts=options or PipelineOptions())
        for _ in self._analyze(st):
            pass
        for _ in self._retrieval_stages(st):
            pass
        return st.context, st

    def stream(
        self,
        question: str,
        history: Sequence[dict[str, str]] = (),
        options: PipelineOptions | None = None,
        stream_tokens: bool = True,
    ) -> Iterator[Event]:
        t_start = time.perf_counter()
        st = _State(question=question.strip(), history=history, opts=options or PipelineOptions())
        yield from self._analyze(st)

        if not st.needs_retrieval and st.opts.mode == "chat":
            text = yield from self._direct_reply(st, stream_tokens)
            yield {"type": "answer", "answer": self._answer(st, text, t_start)}
            return

        yield from self._retrieval_stages(st)

        if st.opts.mode == "decision":
            yield {"type": "answer", "answer": (yield from self._decide(st, t_start))}
            return

        text = yield from self._generate(st, stream_tokens)
        text, grounded, unsupported = yield from self._verify_and_revise(st, text)
        answer = self._answer(st, text, t_start)
        answer.grounded, answer.unsupported_claims = grounded, unsupported
        yield {"type": "answer", "answer": answer}

    # ====================================================================== nodes
    def _step(self, st: _State, node: str, t0: float, **detail: Any) -> Event:
        ms = (time.perf_counter() - t0) * 1000
        st.trace.append(TraceStep(node=node, detail=detail, duration_ms=round(ms, 1)))
        return {"type": "step", "node": node, "detail": detail, "duration_ms": round(ms, 1)}

    def _analyze(self, st: _State) -> Iterator[Event]:
        t0 = time.perf_counter()
        st.standalone = st.question
        st.language = guess_language(st.question)
        if st.opts.query_analysis:
            data = parse_json(
                self.llm.complete(analyze_messages(st.question, st.history), json_mode=True,
                                  usage=st.usage, tag="analyze")
            )
            st.standalone = str(data.get("standalone_question") or st.question)
            st.language = str(data.get("language") or st.language)[:2].lower()
            st.needs_retrieval = bool(data.get("needs_retrieval", True))
            st.english_question = str(data.get("english_question") or "")
            st.queries = [q for q in data.get("search_queries", []) if isinstance(q, str) and q.strip()][:3]
            if st.opts.hyde:
                st.hyde = str(data.get("hypothetical_abstract") or "")
        st.english_question = st.english_question or (st.standalone if st.language == "en" else (st.queries[0] if st.queries else st.standalone))
        yield self._step(st, "analyze", t0, language=st.language, standalone=st.standalone,
                         queries=st.queries, hyde=bool(st.hyde), needs_retrieval=st.needs_retrieval)

    def _retrieval_stages(self, st: _State) -> Iterator[Event]:
        k_ctx = st.opts.top_k_context or self.s.top_k_context
        reranker = self.reranker if st.opts.rerank else IdentityReranker()
        all_queries = list(dict.fromkeys([st.standalone, st.english_question, *st.queries]))

        t0 = time.perf_counter()
        candidates = self.retriever.retrieve(
            all_queries, k=self.s.top_k_rerank_candidates, mode=st.opts.retrieval_mode,
            extra_dense_texts=[st.hyde] if st.hyde else [],
        )
        yield self._step(st, "retrieve", t0, n_queries=len(all_queries), n_candidates=len(candidates),
                         mode=st.opts.retrieval_mode)

        t0 = time.perf_counter()
        st.context = self._select(reranker, st.english_question, candidates, k_ctx, st.opts)
        yield self._step(st, "rerank", t0, reranker=reranker.name,
                         top=[c.chunk.chunk_id for c in st.context])

        if not st.opts.corrective or not st.context:
            return
        use_live = self.s.enable_live_search if st.opts.live_search is None else st.opts.live_search
        rounds = 0
        while True:
            t0 = time.perf_counter()
            g = parse_json(self.llm.complete(grade_messages(st.english_question, st.context),
                                             json_mode=True, usage=st.usage, tag="grade"))
            relevant = {int(i) for i in g.get("relevant", []) if str(i).isdigit()}
            st.context = [c.model_copy(update={"relevant": (i + 1) in relevant}) for i, c in enumerate(st.context)]
            sufficient = bool(g.get("sufficient", False))
            yield self._step(st, "grade", t0, round=rounds, n_relevant=len(relevant), sufficient=sufficient,
                             missing=g.get("missing_information", ""))
            if sufficient or rounds >= self.s.max_corrective_rounds:
                break
            rounds += 1

            t0 = time.perf_counter()
            follow_up = str(g.get("follow_up_query") or "").strip() or st.english_question
            fresh = self.retriever.retrieve([follow_up], k=self.s.top_k_rerank_candidates, mode=st.opts.retrieval_mode)
            live = self.live_search(follow_up) if (use_live and self.live_search) else []
            kept = [c for c in st.context if c.relevant]
            pool: dict[str, ScoredChunk] = {c.chunk.chunk_id: c for c in kept}
            for c in [*fresh, *live]:
                pool.setdefault(c.chunk.chunk_id, c)
            st.context = self._select(reranker, st.english_question, list(pool.values()), k_ctx, st.opts)
            yield self._step(st, "refine", t0, follow_up_query=follow_up, n_local=len(fresh), n_live=len(live))

        relevant_ctx = [c for c in st.context if c.relevant]
        st.low_evidence = not relevant_ctx
        if relevant_ctx:
            st.context = relevant_ctx

    def _select(self, reranker: Reranker, query: str, items: list[ScoredChunk], k: int,
                opts: PipelineOptions) -> list[ScoredChunk]:
        ranked = reranker.rerank(query, items, top_n=len(items))
        selected = limit_per_document(ranked, self.s.max_chunks_per_doc)
        expand = self.s.expand_to_document if opts.expand_to_document is None else opts.expand_to_document
        if expand:
            return expand_to_documents(selected[: k * self.s.max_chunks_per_doc], self.retriever.kb.chunks,
                                       max_docs=self.s.max_context_docs, max_words=self.s.expand_max_words)
        return selected[:k]

    def _direct_reply(self, st: _State, stream_tokens: bool) -> Iterator[Event]:
        t0 = time.perf_counter()
        msgs = [{"role": "system", "content": DIRECT_SYSTEM.format(language=LANG_NAMES.get(st.language, "English"))},
                *st.history[-4:], {"role": "user", "content": st.question}]
        text = yield from self._emit_text(msgs, st, stream_tokens, tag="direct")
        yield self._step(st, "direct_reply", t0)
        return text

    def _generate(self, st: _State, stream_tokens: bool) -> Iterator[Event]:
        t0 = time.perf_counter()
        msgs = answer_messages(st.standalone, st.context, st.language, st.history)
        text = yield from self._emit_text(msgs, st, stream_tokens, tag="generate")
        yield self._step(st, "generate", t0, n_passages=len(st.context), low_evidence=st.low_evidence)
        return text

    def _emit_text(self, msgs: list[dict[str, str]], st: _State, stream_tokens: bool, tag: str) -> Iterator[Event]:
        if not stream_tokens:
            return self.llm.complete(msgs, usage=st.usage, tag=tag)
        parts: list[str] = []
        for tok in self.llm.stream(msgs, usage=st.usage, tag=tag):
            parts.append(tok)
            yield {"type": "token", "text": tok}
        return "".join(parts)

    def _verify_and_revise(self, st: _State, text: str) -> Iterator[Event]:
        do_verify = self.s.enable_verification if st.opts.verify is None else st.opts.verify
        if not do_verify or not st.context:
            return text, None, []
        t0 = time.perf_counter()
        unsupported = self._unsupported_claims(st, text)
        revised = False
        if unsupported and st.opts.revise:
            msgs = answer_messages(st.standalone, st.context, st.language, st.history)
            msgs += [{"role": "assistant", "content": text},
                     {"role": "user", "content": REVISE_INSTRUCTION.format(claims="\n".join(f"- {c}" for c in unsupported))}]
            text = self.llm.complete(msgs, usage=st.usage, tag="revise")
            unsupported = self._unsupported_claims(st, text)
            revised = True
            yield {"type": "replace", "text": text}
        yield self._step(st, "verify", t0, n_unsupported=len(unsupported), revised=revised)
        return text, not unsupported, unsupported

    def _unsupported_claims(self, st: _State, text: str) -> list[str]:
        data = parse_json(self.llm.complete(verify_messages(text, st.context), json_mode=True,
                                            usage=st.usage, tag="verify"))
        return [str(c.get("claim", "")) for c in data.get("claims", [])
                if isinstance(c, dict) and c.get("supported") is False]

    def _decide(self, st: _State, t_start: float) -> Iterator[Event]:
        t0 = time.perf_counter()
        data = parse_json(self.llm.complete(decision_messages(st.english_question or st.standalone, st.context),
                                            json_mode=True, usage=st.usage, tag="decide"))
        decision = normalize_decision(data.get("decision"))
        yield self._step(st, "decide", t0, decision=decision)
        answer = self._answer(st, str(data.get("reasoning", "")), t_start)
        answer.decision = decision
        return answer

    def _answer(self, st: _State, text: str, t_start: float) -> Answer:
        clean, citations, n_invalid = finalize_citations(text, st.context)
        if n_invalid:
            st.trace.append(TraceStep(node="citations", detail={"invalid_removed": n_invalid}))
        return Answer(
            question=st.question,
            answer=clean,
            language=st.language,
            citations=citations,
            contexts=st.context,
            citation_coverage=citation_coverage(clean) if st.context else None,
            trace=st.trace,
            usage=st.usage,
            latency_ms=round((time.perf_counter() - t_start) * 1000, 1),
        )


def normalize_decision(value: Any) -> Literal["yes", "no", "maybe"]:
    v = str(value or "").strip().lower()
    if v.startswith("yes") or v == "oui":
        return "yes"
    if v.startswith("no") or v == "non":
        return "no"
    return "maybe"
