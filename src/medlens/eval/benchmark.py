"""Benchmarks on PubMedQA.

1. Retrieval ablation — BM25 vs dense vs hybrid vs +rerank vs +LLM query analysis/HyDE:
   Recall@k, MRR@10, nDCG@10 (gold = the source abstract), with bootstrap 95% CIs.
2. End-to-end QA — closed-book LLM vs naive RAG vs MedLens vs oracle context:
   accuracy and macro-F1 (yes/no/maybe) with bootstrap CIs, paired exact McNemar tests,
   evidence recall, LLM-judge faithfulness, latency percentiles and cost per question.

Live Europe PMC search is disabled here: PubMedQA questions are article titles, so a live
search would trivially retrieve the gold article and leak the answer.
"""

from __future__ import annotations

import json
import logging
import random
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from medlens.eval import metrics as M
from medlens.eval.judge import faithfulness
from medlens.ingestion.pubmedqa import QAExample
from medlens.llm.client import parse_json
from medlens.llm.prompts import closed_book_messages, decision_messages
from medlens.pipeline.graph import PipelineOptions, RAGPipeline, normalize_decision
from medlens.schemas import Chunk, ScoredChunk, Usage

log = logging.getLogger(__name__)

RETRIEVAL_CONFIGS: dict[str, PipelineOptions] = {
    "BM25": PipelineOptions(retrieval_mode="bm25", query_analysis=False, hyde=False, rerank=False, corrective=False),
    "Dense": PipelineOptions(retrieval_mode="dense", query_analysis=False, hyde=False, rerank=False, corrective=False),
    "Hybrid (RRF)": PipelineOptions(retrieval_mode="hybrid", query_analysis=False, hyde=False, rerank=False, corrective=False),
    "Hybrid + rerank": PipelineOptions(retrieval_mode="hybrid", query_analysis=False, hyde=False, rerank=True, corrective=False),
    "Hybrid + rerank + LLM query/HyDE": PipelineOptions(retrieval_mode="hybrid", query_analysis=True, hyde=True, rerank=True, corrective=False),
}

QA_SYSTEMS = ("closed_book", "naive_rag", "medlens", "oracle")


def sample_examples(examples: Sequence[QAExample], n: int | None, seed: int = 42) -> list[QAExample]:
    ex = list(examples)
    if n is None or n >= len(ex):
        return ex
    return random.Random(seed).sample(ex, n)


def split_examples(examples: Sequence[QAExample], test_size: int = 300, seed: int = 42) -> tuple[list[QAExample], list[QAExample]]:
    """Fixed held-out test set + disjoint dev set (for prompt tuning without touching the test set)."""
    test = sample_examples(examples, test_size, seed)
    test_ids = {e.qid for e in test}
    dev = [e for e in examples if e.qid not in test_ids]
    return test, dev


def _ci(values: Sequence[float]) -> dict[str, float]:
    est, lo, hi = M.bootstrap_ci(values)
    return {"mean": round(est, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}


def _map(fn: Callable[[Any], Any], items: Sequence[Any], workers: int) -> list[Any]:
    if workers <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(fn, items))


# =============================================================================== retrieval
def run_retrieval_benchmark(
    pipeline: RAGPipeline,
    examples: Sequence[QAExample],
    configs: dict[str, PipelineOptions] | None = None,
    include_llm: bool = True,
    ks: Sequence[int] = (1, 5, 10, 20),
    workers: int = 4,
) -> dict[str, Any]:
    configs = dict(configs or RETRIEVAL_CONFIGS)
    if not include_llm:
        configs = {k: v for k, v in configs.items() if not v.query_analysis}
    results: dict[str, Any] = {"n_questions": len(examples), "configs": {}}
    for name, opts in configs.items():
        # rank chunks, not expanded documents, so Recall@k is measured on the full ranking
        opts = opts.model_copy(update={"top_k_context": max(ks) * 2, "expand_to_document": False})
        log.info("Retrieval benchmark: %s", name)

        def one(ex: QAExample, opts: PipelineOptions = opts) -> dict[str, Any]:
            t0 = time.perf_counter()
            ctx, st = pipeline.retrieve_context(ex.question, opts)
            ranked = M.dedupe_docs([c.chunk.doc_id for c in ctx])
            gold = {ex.gold_doc_id}
            row = {f"recall@{k}": M.recall_at_k(ranked, gold, k) for k in ks}
            row["mrr@10"] = M.reciprocal_rank(ranked, gold, 10)
            row["ndcg@10"] = M.ndcg_at_k(ranked, gold, 10)
            row["latency_ms"] = (time.perf_counter() - t0) * 1000
            row["cost_usd"] = st.usage.cost_usd
            return row

        rows = _map(one, examples, workers if opts.query_analysis else 1)
        summary = {m: _ci([r[m] for r in rows]) for m in rows[0] if m not in ("latency_ms", "cost_usd")}
        lat = [r["latency_ms"] for r in rows]
        summary["latency_ms_p50"] = round(M.percentile(lat, 50), 1)
        summary["latency_ms_p95"] = round(M.percentile(lat, 95), 1)
        summary["cost_usd_per_query"] = round(float(np.mean([r["cost_usd"] for r in rows])), 6)
        results["configs"][name] = summary
    return results


# ===================================================================================== QA
def run_qa_benchmark(
    pipeline: RAGPipeline,
    examples: Sequence[QAExample],
    systems: Sequence[str] = QA_SYSTEMS,
    n_judge: int = 100,
    workers: int = 8,
    predictions_dir: Path | None = None,
) -> dict[str, Any]:
    llm = pipeline.llm
    judge_model = pipeline.s.llm_judge_model
    y_true = [ex.decision for ex in examples]
    out: dict[str, Any] = {"n_questions": len(examples), "label_distribution": {
        lab: y_true.count(lab) for lab in M.LABELS}, "systems": {}}
    correct: dict[str, list[bool]] = {}

    def closed_book(ex: QAExample) -> dict[str, Any]:
        u, t0 = Usage(), time.perf_counter()
        data = parse_json(llm.complete(closed_book_messages(ex.question), json_mode=True, usage=u, tag="closed_book"))
        return {"pred": normalize_decision(data.get("decision")), "reasoning": data.get("reasoning", ""),
                "contexts": [], "usage": u, "latency_ms": (time.perf_counter() - t0) * 1000}

    def oracle(ex: QAExample) -> dict[str, Any]:
        u, t0 = Usage(), time.perf_counter()
        ctx = [ScoredChunk(chunk=Chunk(chunk_id=f"{ex.gold_doc_id}#gold", doc_id=ex.gold_doc_id, text=ex.gold_context), score=1.0)]
        data = parse_json(llm.complete(decision_messages(ex.question, ctx), json_mode=True, usage=u, tag="oracle"))
        return {"pred": normalize_decision(data.get("decision")), "reasoning": data.get("reasoning", ""),
                "contexts": ctx, "usage": u, "latency_ms": (time.perf_counter() - t0) * 1000}

    def rag(opts: PipelineOptions) -> Callable[[QAExample], dict[str, Any]]:
        def run(ex: QAExample) -> dict[str, Any]:
            a = pipeline.run(ex.question, options=opts)
            return {"pred": a.decision or "maybe", "reasoning": a.answer, "contexts": a.contexts,
                    "usage": a.usage, "latency_ms": a.latency_ms,
                    "trace": [t.node for t in a.trace]}
        return run

    runners: dict[str, Callable[[QAExample], dict[str, Any]]] = {
        "closed_book": closed_book,
        "naive_rag": rag(PipelineOptions(mode="decision", query_analysis=False, hyde=False, rerank=False,
                                         corrective=False, live_search=False, verify=False)),
        "medlens": rag(PipelineOptions(mode="decision", query_analysis=True, hyde=True, rerank=True,
                                       corrective=True, live_search=False, verify=False)),
        "oracle": oracle,
    }

    for name in systems:
        log.info("QA benchmark: %s", name)
        rows = _map(runners[name], examples, workers)
        preds = [r["pred"] for r in rows]
        corr = [p == t for p, t in zip(preds, y_true)]
        correct[name] = corr
        summary: dict[str, Any] = {
            "accuracy": _ci([float(c) for c in corr]),
            "macro_f1": _ci_pairs(y_true, preds),
            "confusion_matrix(rows=gold yes/no/maybe)": M.confusion_matrix(y_true, preds),
        }
        if name in ("naive_rag", "medlens"):
            hits = [float(any(c.chunk.doc_id == ex.gold_doc_id for c in r["contexts"])) for r, ex in zip(rows, examples)]
            summary["evidence_recall"] = _ci(hits)
            j_usage = Usage()
            judged = _map(lambda r, u=j_usage: faithfulness(llm, r["reasoning"], r["contexts"], judge_model, u),
                          rows[:n_judge], workers)
            judged = [x for x in judged if x is not None]
            if judged:
                summary["faithfulness_llm_judge"] = _ci(judged) | {"n": len(judged)}
        lat = [r["latency_ms"] for r in rows]
        summary["latency_ms_p50"] = round(M.percentile(lat, 50), 1)
        summary["latency_ms_p95"] = round(M.percentile(lat, 95), 1)
        summary["llm_calls_per_question"] = round(float(np.mean([r["usage"].calls for r in rows])), 2)
        summary["cost_usd_per_question"] = round(float(np.mean([r["usage"].cost_usd for r in rows])), 6)
        out["systems"][name] = summary
        if predictions_dir is not None:
            predictions_dir.mkdir(parents=True, exist_ok=True)
            with (predictions_dir / f"predictions_{name}.jsonl").open("w", encoding="utf-8") as fh:
                for ex, r in zip(examples, rows):
                    fh.write(json.dumps({"qid": ex.qid, "question": ex.question, "gold": ex.decision,
                                         "pred": r["pred"], "reasoning": r["reasoning"],
                                         "context_doc_ids": [c.chunk.doc_id for c in r["contexts"]]},
                                        ensure_ascii=False) + "\n")

    tests = {}
    pairs = [("medlens", "closed_book"), ("medlens", "naive_rag"), ("naive_rag", "closed_book"), ("oracle", "medlens")]
    for a, b in pairs:
        if a in correct and b in correct:
            tests[f"{a} vs {b}"] = M.mcnemar_exact(correct[a], correct[b])
    out["mcnemar"] = tests
    return out


def _ci_pairs(y_true: Sequence[str], y_pred: Sequence[str]) -> dict[str, float]:
    est, lo, hi = M.bootstrap_ci(list(zip(y_true, y_pred)), stat=lambda v: M.macro_f1([t for t, _ in v], [p for _, p in v]))
    return {"mean": round(est, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}
