import json

from fastapi.testclient import TestClient

from medlens.api.main import create_app
from medlens.eval import metrics as M
from medlens.eval.benchmark import run_qa_benchmark, run_retrieval_benchmark, split_examples
from medlens.eval.report import write_report
from medlens.ingestion.europepmc import parse_jats_sections, parse_search_record
from medlens.ingestion.pubmedqa import QAExample


def test_ranking_metrics():
    ranked = ["a", "b", "c"]
    assert M.recall_at_k(ranked, {"b"}, 1) == 0 and M.recall_at_k(ranked, {"b"}, 2) == 1
    assert M.reciprocal_rank(ranked, {"c"}) == 1 / 3
    assert abs(M.ndcg_at_k(ranked, {"b"}, 10) - 1 / 1.5849625) < 1e-6


def test_classification_and_stats():
    t = ["yes", "no", "maybe", "yes"]
    p = ["yes", "no", "yes", "yes"]
    assert M.accuracy(t, p) == 0.75
    assert 0 < M.macro_f1(t, p) < 1
    est, lo, hi = M.bootstrap_ci([1, 0, 1, 1, 0, 1, 1, 1])
    assert lo <= est <= hi
    res = M.mcnemar_exact([True] * 10 + [False] * 2, [False] * 10 + [True] * 2)
    assert res["b"] == 10 and res["c"] == 2 and res["p_value"] < 0.05
    assert M.mcnemar_exact([True, False], [True, False])["p_value"] == 1.0


def test_benchmarks_and_report(pipeline, tmp_path):
    examples = [QAExample(qid="1", question="Does faricimab allow 16-week dosing intervals?", gold_doc_id="PMID:1",
                          decision="yes", long_answer="", gold_context="Faricimab reached 16-week intervals.")]
    r = run_retrieval_benchmark(pipeline, examples, include_llm=False, workers=1)
    assert r["configs"]["BM25"]["recall@5"]["mean"] == 1.0
    q = run_qa_benchmark(pipeline, examples, n_judge=1, workers=1, predictions_dir=tmp_path / "pred")
    assert q["systems"]["medlens"]["accuracy"]["mean"] == 1.0
    assert q["systems"]["medlens"]["evidence_recall"]["mean"] == 1.0
    assert "medlens vs closed_book" in q["mcnemar"]
    report = write_report(tmp_path, r, q, {"llm": "fake"}).read_text()
    assert "Hybrid (RRF)" in report and "MedLens" in report


def test_europepmc_parsers():
    rec = {"pmid": "42", "title": "A <i>trial</i>", "abstractText": "<h4>Purpose</h4>Test abstract.", "pubYear": "2024",
           "journalInfo": {"journal": {"title": "Ophthalmology"}}, "pmcid": "PMC9"}
    doc = parse_search_record(rec)
    assert doc.doc_id == "PMID:42" and doc.title == "A trial" and doc.year == 2024
    assert doc.sections[0].text == "Purpose Test abstract."
    assert parse_search_record({"title": "no abstract"}) is None
    xml = ("<article><body><sec><title>Methods</title><p>We did <b>X</b>.</p></sec>"
           "<sec><title>Funding</title><p>Money.</p></sec><sec><title>Results</title><p>Y.</p></sec></body></article>")
    secs = parse_jats_sections(xml)
    assert [s.title for s in secs] == ["Methods", "Results"] and secs[0].text == "We did X."


def test_api(pipeline, settings):
    with TestClient(create_app(pipeline=pipeline, settings=settings)) as client:
        assert client.get("/health").json()["n_chunks"] > 0
        r = client.post("/ask", json={"question": "faricimab intervals?"})
        assert r.status_code == 200 and r.json()["citations"]
        hits = client.post("/search", json={"query": "glaucoma", "k": 2, "rerank": False}).json()
        assert hits[0]["chunk"]["doc_id"] == "PMID:2"
        with client.stream("POST", "/ask/stream", json={"question": "faricimab intervals?"}) as s:
            events = [json.loads(line[6:]) for line in s.iter_lines() if line.startswith("data: ")]
        assert events[-1]["type"] == "answer" and any(e["type"] == "token" for e in events)
        assert client.get("/stats").json()["requests"] == 2
        assert client.post("/ask", json={"question": "x"}).status_code == 422


def test_api_auth(pipeline, settings):
    s = settings.model_copy(update={"api_token": __import__("pydantic").SecretStr("secret")})
    with TestClient(create_app(pipeline=pipeline, settings=s)) as client:
        assert client.post("/ask", json={"question": "faricimab?"}).status_code == 401
        ok = client.post("/ask", json={"question": "faricimab?"}, headers={"Authorization": "Bearer secret"})
        assert ok.status_code == 200


def test_dev_and_test_splits_are_disjoint_and_stable():
    ex = [QAExample(qid=str(i), question="q", gold_doc_id="d", decision="yes", long_answer="", gold_context="")
          for i in range(1000)]
    test, dev = split_examples(ex, 300, seed=42)
    assert len(test) == 300 and len(dev) == 700
    assert not {e.qid for e in test} & {e.qid for e in dev}
    assert [e.qid for e in split_examples(ex, 300, seed=42)[0]] == [e.qid for e in test]
