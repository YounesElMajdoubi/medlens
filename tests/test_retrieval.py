import numpy as np

from medlens.indexing.embeddings import HashingEmbedder
from medlens.indexing.index import ChunkStore, KnowledgeBase
from medlens.indexing.sparse import BM25Index
from medlens.indexing.vector_store import NumpyStore
from medlens.retrieval.hybrid import (
    HybridRetriever,
    expand_to_documents,
    limit_per_document,
    reciprocal_rank_fusion,
)
from medlens.schemas import Chunk, ScoredChunk


def test_bm25_ranks_and_persists(tmp_path):
    idx = BM25Index().build(["a", "b", "c"], ["glaucoma pressure eye", "macular edema faricimab", "cat dog"])
    assert idx.search("faricimab edema", 2)[0][0] == "b"
    assert idx.search("unknownterm", 3) == []
    idx.save(tmp_path / "bm25.npz")
    idx2 = BM25Index.load(tmp_path / "bm25.npz")
    np.testing.assert_allclose(idx.scores("glaucoma"), idx2.scores("glaucoma"))


def test_bm25_matches_reference_formula():
    texts = ["iris lens cornea", "iris iris retina", "lens uvea sclera choroid"]
    idx = BM25Index(k1=1.2, b=0.75).build(["0", "1", "2"], texts)
    # manual BM25 for term "iris" in doc 1 (tf=2, dl=3, avgdl=10/3, N=3, df=2)
    idf = np.log1p((3 - 2 + 0.5) / (2 + 0.5))
    expected = idf * 2 * 2.2 / (2 + 1.2 * (1 - 0.75 + 0.75 * 3 / (10 / 3)))
    assert abs(idx.scores("iris")[1] - expected) < 1e-5


def test_rrf_rewards_agreement():
    scores, ranks = reciprocal_rank_fusion([("bm25", ["x", "y", "z"]), ("dense", ["y", "x", "w"])], k=60)
    assert set(scores) == {"x", "y", "z", "w"}
    assert scores["x"] == scores["y"] > scores["z"] == scores["w"]
    assert ranks["y"] == {"bm25": 2, "dense": 1}


def test_numpy_store_exact_cosine(tmp_path):
    emb = HashingEmbedder(64)
    store = NumpyStore(tmp_path)
    store.add(["a", "b"], emb.embed_documents(["glaucoma pressure", "retina edema"]))
    assert store.search(emb.embed_query("glaucoma"), 1)[0][0] == "a"
    store.save()
    assert NumpyStore(tmp_path).count() == 2


def test_hybrid_retriever_end_to_end(kb: KnowledgeBase, settings):
    r = HybridRetriever(kb)
    for mode in ("bm25", "dense", "hybrid"):
        top = r.retrieve("faricimab dosing interval diabetic macular edema", k=3, mode=mode)
        assert top[0].chunk.doc_id == "PMID:1", mode
    hyb = r.retrieve(["glaucoma intraocular pressure", "prostaglandin"], k=2, extra_dense_texts=["IOP lowering slows glaucoma"])
    assert hyb[0].chunk.doc_id == "PMID:2"
    assert {"bm25", "dense"} <= set(hyb[0].ranks)
    # the index reloads from disk identically
    kb2 = KnowledgeBase.load(settings, HashingEmbedder())
    assert len(kb2.chunks) == len(kb.chunks)


def test_limit_per_document():
    mk = lambda d, i: ScoredChunk(chunk=Chunk(chunk_id=f"{d}#{i}", doc_id=d, text="t"), score=1.0)  # noqa: E731
    items = [mk("A", 0), mk("A", 1), mk("A", 2), mk("B", 0)]
    assert [c.chunk.chunk_id for c in limit_per_document(items, 2)] == ["A#0", "A#1", "B#0"]


def test_small_to_big_expansion_restores_full_abstract():
    parts = [Chunk(chunk_id=f"A#{i}", doc_id="A", text=t, section=sec, position=i, title="T")
             for i, (sec, t) in enumerate([("Background", "Why we did it."), ("Methods", "How."), ("Results", "It worked.")])]
    other = Chunk(chunk_id="B#0", doc_id="B", text=" ".join(["w"] * 900), position=0)
    store = ChunkStore([*parts, other])
    hits = [ScoredChunk(chunk=parts[0], score=0.9), ScoredChunk(chunk=other, score=0.8), ScoredChunk(chunk=parts[1], score=0.7)]
    out = expand_to_documents(hits, store, max_docs=5, max_words=700)
    assert [o.chunk.chunk_id for o in out] == ["A#doc", "B#0"]  # long doc B is not expanded
    assert "Results: It worked." in out[0].chunk.text and out[0].score == 0.9
    assert expand_to_documents(out, store, max_docs=1)[0].chunk.chunk_id == "A#doc"  # idempotent
