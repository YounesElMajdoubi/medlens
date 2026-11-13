"""Command-line interface: `medlens --help`."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from medlens.config import get_settings

app = typer.Typer(add_completion=False, help="MedLens — agentic RAG over the biomedical literature.")
eval_app = typer.Typer(help="Benchmarks on PubMedQA.")
app.add_typer(eval_app, name="eval")
console = Console()


@app.callback()
def _main(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "httpcore", "openai", "sentence_transformers", "urllib3", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ================================================================================ ingestion
@app.command("ingest-pubmedqa")
def ingest_pubmedqa(distractors: int = typer.Option(5000, help="Extra abstracts from pqa_artificial used as distractors.")) -> None:
    """Download PubMedQA, write the corpus and the 1,000 labelled evaluation questions."""
    from medlens.ingestion.pubmedqa import load_pubmedqa, save_jsonl

    s = get_settings()
    docs, examples = load_pubmedqa(n_distractors=distractors)
    save_jsonl(docs, s.corpus_dir / "pubmedqa.jsonl")
    save_jsonl(examples, s.data_dir / "eval" / "pubmedqa_questions.jsonl")
    console.print(f"[green]✓[/] {len(docs)} documents, {len(examples)} questions")


@app.command("ingest-europepmc")
def ingest_europepmc(
    query: str = typer.Argument(..., help='Europe PMC query, e.g. "diabetic macular edema AND anti-VEGF"'),
    name: str = typer.Option("europepmc", help="Corpus file name (data/corpus/<name>.jsonl)."),
    max_results: int = typer.Option(300, "--max"),
    fulltext: bool = typer.Option(False, help="Also download open-access full texts (sections)."),
    min_year: int | None = typer.Option(None),
) -> None:
    """Build a corpus from Europe PMC (abstracts, optionally full text)."""
    from medlens.ingestion.europepmc import EuropePMCClient
    from medlens.ingestion.pubmedqa import save_jsonl

    s = get_settings()
    client = EuropePMCClient()
    it = (client.search_with_fulltext(query, max_results, min_year=min_year) if fulltext
          else client.search(query, max_results, min_year=min_year))
    docs = []
    with console.status("Downloading…"):
        for d in it:
            docs.append(d)
    save_jsonl(docs, s.corpus_dir / f"{name}.jsonl")
    n_sections = sum(len(d.sections) for d in docs)
    console.print(f"[green]✓[/] {len(docs)} documents ({n_sections} sections) → {s.corpus_dir / f'{name}.jsonl'}")


@app.command("index")
def build_index(corpus: list[Path] = typer.Option(None, help="Corpus JSONL files (default: all in data/corpus).")) -> None:
    """Chunk, embed and index the corpus (BM25 + dense vectors)."""
    from medlens.factory import make_embedder
    from medlens.indexing.index import KnowledgeBase
    from medlens.ingestion.pubmedqa import read_documents

    s = get_settings()
    files = corpus or sorted(s.corpus_dir.glob("*.jsonl"))
    if not files:
        raise typer.BadParameter("No corpus found — run an ingest command first.")
    docs = {d.doc_id: d for f in files for d in read_documents(f)}  # dedupe across corpora
    console.print(f"Indexing {len(docs)} documents from {[f.name for f in files]}")
    kb = KnowledgeBase.build(docs.values(), s, make_embedder(s))
    console.print(f"[green]✓[/] {len(kb.chunks)} chunks indexed in {s.index_dir}")


# ================================================================================== query
@app.command()
def search(query: str, k: int = 8, mode: str = "hybrid", rerank: bool = True) -> None:
    """Retrieval only (no LLM)."""
    from medlens.factory import make_embedder, make_retriever
    from medlens.indexing.index import KnowledgeBase
    from medlens.retrieval.rerank import build_reranker

    s = get_settings()
    retriever = make_retriever(s, KnowledgeBase.load(s, make_embedder(s)))
    items = retriever.retrieve(query, k=s.top_k_rerank_candidates, mode=mode)  # type: ignore[arg-type]
    if rerank:
        items = build_reranker(s.reranker_backend, s.reranker_model, s.device).rerank(query, items, k)
    table = Table("#", "doc", "section", "rrf", "rerank", "text")
    for i, it in enumerate(items[:k], 1):
        table.add_row(str(i), it.chunk.doc_id, it.chunk.section, f"{it.score:.4f}",
                      f"{it.rerank_score:.2f}" if it.rerank_score is not None else "-", it.chunk.text[:140] + "…")
    console.print(table)


@app.command()
def ask(
    question: str,
    stream: bool = typer.Option(True, help="Stream tokens."),
    trace: bool = typer.Option(True, help="Show the agent trace."),
    live: bool | None = typer.Option(None, help="Force live Europe PMC search on/off."),
) -> None:
    """Ask a question; prints a cited answer."""
    from medlens.factory import build_pipeline
    from medlens.pipeline.graph import PipelineOptions

    pipeline = build_pipeline(get_settings())
    opts = PipelineOptions(live_search=live)
    answer = None
    for ev in pipeline.stream(question, options=opts, stream_tokens=stream):
        if ev["type"] == "step" and trace:
            console.print(f"[dim]▸ {ev['node']:<12} {ev['duration_ms']:>7.0f} ms  {json.dumps(ev['detail'], ensure_ascii=False)[:150]}[/]")
        elif ev["type"] == "token":
            console.print(ev["text"], end="", markup=False, highlight=False)
        elif ev["type"] == "replace":
            console.print("\n[yellow]↻ answer revised after verification[/]")
        elif ev["type"] == "answer":
            answer = ev["answer"]
    assert answer is not None
    console.print()
    console.rule("Answer")
    console.print(Markdown(answer.answer))
    console.rule("Sources")
    for c in answer.citations:
        console.print(f"[{c.index}] {c.title} ({c.year or 'n.d.'}) — {c.url or c.doc_id}")
    u = answer.usage
    console.print(f"[dim]{answer.latency_ms / 1000:.1f}s · {u.calls} LLM calls · {u.prompt_tokens}+{u.completion_tokens} tokens · "
                  f"${u.cost_usd:.5f} · grounded={answer.grounded} · citation coverage={answer.citation_coverage}[/]")


@app.command()
def serve(host: str = "0.0.0.0", port: int = 8000) -> None:
    """Run the REST/SSE API."""
    import uvicorn

    uvicorn.run("medlens.api.main:create_app", factory=True, host=host, port=port)


# =================================================================================== eval
def _load_eval(n: int | None, seed: int):
    from medlens.eval.benchmark import sample_examples
    from medlens.ingestion.pubmedqa import read_examples

    s = get_settings()
    path = s.data_dir / "eval" / "pubmedqa_questions.jsonl"
    if not path.exists():
        raise typer.BadParameter("Run `medlens ingest-pubmedqa` and `medlens index` first.")
    return s, sample_examples(read_examples(path), n, seed)


def _meta(s, n: int, seed: int) -> dict:
    from medlens.llm.prompts import PROMPT_VERSION

    return {"date": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "llm": s.llm_model, "embedder": s.embedding_model,
            "reranker": s.reranker_model, "n_questions": n, "seed": seed, "prompt_version": PROMPT_VERSION,
            "chunk_size/overlap": f"{s.chunk_size_words}/{s.chunk_overlap_words}"}


def _save(out: Path, name: str, data: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False))


@eval_app.command("retrieval")
def eval_retrieval(n: int = 500, seed: int = 42, llm: bool = typer.Option(True, help="Include the LLM query-analysis config."),
                   out: Path = Path("results")) -> None:
    from medlens.eval.benchmark import run_retrieval_benchmark
    from medlens.eval.report import retrieval_table, write_report
    from medlens.factory import build_pipeline

    s, examples = _load_eval(n, seed)
    pipeline = build_pipeline(s) if llm else _offline_pipeline(s)
    res = run_retrieval_benchmark(pipeline, examples, include_llm=llm)
    _save(out, "retrieval_benchmark", res)
    qa = json.loads((out / "qa_benchmark.json").read_text()) if (out / "qa_benchmark.json").exists() else None
    write_report(out, res, qa, _meta(s, len(examples), seed))
    console.print(Markdown(retrieval_table(res)))


@eval_app.command("qa")
def eval_qa(n: int = 300, seed: int = 42, n_judge: int = 100, workers: int = 8,
            systems: str = "closed_book,naive_rag,medlens,oracle", out: Path = Path("results"),
            split: str = typer.Option("test", help="test = held-out set reported in RESULTS.md; dev = disjoint set for prompt tuning."),
            test_size: int = typer.Option(300, help="Size of the fixed held-out test set.")) -> None:
    from medlens.eval.benchmark import run_qa_benchmark, sample_examples, split_examples
    from medlens.eval.report import qa_table, write_report
    from medlens.factory import build_pipeline

    if split not in ("test", "dev"):
        raise typer.BadParameter("--split must be 'test' or 'dev'")
    s, all_examples = _load_eval(None, seed)
    test, dev = split_examples(all_examples, test_size, seed)
    examples = test[:n] if split == "test" else sample_examples(dev, n, seed)
    if split == "dev":
        out = out / "dev"
    console.print(f"[bold]{split}[/] split · {len(examples)} questions · prompt {_meta(s, 0, seed)['prompt_version']}")
    res = run_qa_benchmark(build_pipeline(s), examples, systems.split(","), n_judge=n_judge, workers=workers,
                           predictions_dir=out / "predictions")
    _save(out, "qa_benchmark", res)
    rr = json.loads((out / "retrieval_benchmark.json").read_text()) if (out / "retrieval_benchmark.json").exists() else None
    write_report(out, rr, res, _meta(s, len(examples), seed))
    console.print(Markdown(qa_table(res)))


def _offline_pipeline(s):
    """Retrieval-only pipeline (no API key needed)."""
    from medlens.factory import make_embedder, make_retriever
    from medlens.indexing.index import KnowledgeBase
    from medlens.llm.client import FakeLLM
    from medlens.pipeline.graph import RAGPipeline
    from medlens.retrieval.rerank import build_reranker

    kb = KnowledgeBase.load(s, make_embedder(s))
    return RAGPipeline(s, FakeLLM(lambda *_: "{}"), make_retriever(s, kb),
                       build_reranker(s.reranker_backend, s.reranker_model, s.device))


if __name__ == "__main__":
    app()
