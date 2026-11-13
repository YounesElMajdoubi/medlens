import json

from medlens.llm.client import FakeLLM, StreamSanitizer, parse_json, strip_provider_artifacts
from medlens.pipeline.citations import citation_coverage, cited_indices, finalize_citations
from medlens.pipeline.graph import PipelineOptions, RAGPipeline
from medlens.retrieval.hybrid import HybridRetriever
from medlens.schemas import Chunk, ScoredChunk

from .conftest import default_handler


def _ctx(n):
    return [ScoredChunk(chunk=Chunk(chunk_id=f"D{i}#0", doc_id=f"D{i}", text=f"text {i}", title=f"T{i}"), score=1.0) for i in range(n)]


def test_citations_validated_and_renumbered():
    clean, cites, invalid = finalize_citations("A [3]. B [1, 3]. C [9]. D [2-3].", _ctx(3))
    assert clean == "A [1]. B [2][1]. C. D [3][1]."
    assert [c.doc_id for c in cites] == ["D2", "D0", "D1"]
    assert invalid == 1
    assert cited_indices("x [1-3] y [2]") == [1, 2, 3]


def test_citation_coverage():
    assert citation_coverage("This sentence has a citation here [1]. This one has none at all.") == 0.5
    assert citation_coverage("Short.") is None


def test_parse_json_is_tolerant():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! {"a": 2} hope it helps') == {"a": 2}
    assert parse_json("nope") == {}


def test_full_pipeline_streams_and_cites(pipeline):
    events = list(pipeline.stream("Faricimab: can intervals be extended in DME?"))
    nodes = [e["node"] for e in events if e["type"] == "step"]
    assert nodes == ["analyze", "retrieve", "rerank", "grade", "generate", "verify"]
    assert any(e["type"] == "token" for e in events)
    answer = events[-1]["answer"]
    assert answer.citations and answer.citations[0].doc_id == "PMID:1"
    assert answer.grounded is True and answer.citation_coverage == 1.0
    assert answer.usage.calls == 4  # analyze, grade, generate, verify


def test_corrective_loop_refines_then_answers(settings, kb):
    state = {"grades": 0}

    def handler(tag, messages, json_mode):
        if tag == "grade":
            state["grades"] += 1
            if state["grades"] == 1:
                return json.dumps({"relevant": [], "sufficient": False, "follow_up_query": "glaucoma intraocular pressure"})
            return json.dumps({"relevant": [1], "sufficient": True})
        return default_handler(tag, messages, json_mode)

    p = RAGPipeline(settings, FakeLLM(handler), HybridRetriever(kb))
    ans = p.run("unrelated question about cooking pasta")
    nodes = [t.node for t in ans.trace]
    assert nodes.count("grade") == 2 and "refine" in nodes
    assert all(c.relevant for c in ans.contexts)


def test_verification_triggers_revision(settings, kb):
    calls = {"verify": 0}

    def handler(tag, messages, json_mode):
        if tag == "verify":
            calls["verify"] += 1
            ok = calls["verify"] > 1
            return json.dumps({"claims": [{"claim": "It cures blindness", "supported": ok}]})
        if tag == "revise":
            return "Faricimab allowed 16-week intervals in over half of patients [1]."
        return default_handler(tag, messages, json_mode)

    p = RAGPipeline(settings, FakeLLM(handler), HybridRetriever(kb))
    events = list(p.stream("faricimab interval?", stream_tokens=True))
    assert any(e["type"] == "replace" for e in events)
    ans = events[-1]["answer"]
    assert ans.grounded is True and "16-week" in ans.answer


def test_decision_mode_and_no_retrieval_mode(settings, kb):
    p = RAGPipeline(settings, FakeLLM(default_handler), HybridRetriever(kb))
    ans = p.run("Does faricimab extend intervals?", options=PipelineOptions(mode="decision", corrective=False))
    assert ans.decision == "yes" and ans.citations

    def chit_chat(tag, m, j):
        if tag == "analyze":
            return json.dumps({"standalone_question": "Bonjour", "language": "fr", "needs_retrieval": False})
        return "Bonjour ! Posez-moi une question médicale."

    ans = RAGPipeline(settings, FakeLLM(chit_chat), HybridRetriever(kb)).run("Bonjour")
    assert ans.contexts == [] and ans.language == "fr" and [t.node for t in ans.trace][-1] == "direct_reply"


def test_ablation_without_llm_query_analysis(pipeline):
    ctx, st = pipeline.retrieve_context("glaucoma pressure", PipelineOptions(query_analysis=False, corrective=False, retrieval_mode="bm25"))
    assert ctx[0].chunk.doc_id == "PMID:2" and st.usage.calls == 0


def test_provider_safety_tags_are_stripped():
    leaked = "Bonjour, n'h<ds_safety>[用户未成年]否 [规则]无</ds_safety>ésitez pas. Use a < b."
    expected = "Bonjour, n'hésitez pas. Use a < b."
    assert strip_provider_artifacts(leaked) == expected
    for size in (1, 2, 3, 5, 7, 11, len(leaked)):
        san = StreamSanitizer()
        out = "".join(san.feed(leaked[i : i + size]) for i in range(0, len(leaked), size)) + san.flush()
        assert out == expected, size
