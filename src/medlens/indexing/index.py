"""The on-disk knowledge base: chunk store + BM25 + dense vectors, built and loaded together."""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Iterable
from pathlib import Path

from medlens.config import Settings
from medlens.indexing.embeddings import Embedder
from medlens.indexing.sparse import BM25Index
from medlens.indexing.vector_store import NumpyStore, QdrantStore, VectorStore
from medlens.ingestion.chunking import chunk_documents
from medlens.schemas import Chunk, Document

log = logging.getLogger(__name__)


class ChunkStore:
    def __init__(self, chunks: Iterable[Chunk] = ()) -> None:
        self._by_id: dict[str, Chunk] = {}
        self._doc_index: dict[str, list[Chunk]] | None = None
        self._doc_index_size = -1
        self.add(chunks)

    def add(self, chunks: Iterable[Chunk]) -> None:
        for c in chunks:
            self._by_id[c.chunk_id] = c

    def get(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(chunk_id)

    def by_doc(self, doc_id: str) -> list[Chunk]:
        """All chunks of a document, in reading order."""
        if getattr(self, "_doc_index", None) is None or self._doc_index_size != len(self._by_id):
            idx: dict[str, list[Chunk]] = {}
            for c in self._by_id.values():
                idx.setdefault(c.doc_id, []).append(c)
            for v in idx.values():
                v.sort(key=lambda c: c.position)
            self._doc_index, self._doc_index_size = idx, len(self._by_id)
        return self._doc_index.get(doc_id, [])

    def __len__(self) -> int:
        return len(self._by_id)

    def __iter__(self):
        return iter(self._by_id.values())

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for c in self._by_id.values():
                fh.write(c.model_dump_json() + "\n")

    @classmethod
    def load(cls, path: Path) -> ChunkStore:
        with path.open(encoding="utf-8") as fh:
            return cls(Chunk.model_validate(json.loads(line)) for line in fh if line.strip())


class KnowledgeBase:
    """Bundles the three synchronised views of the corpus."""

    def __init__(self, chunks: ChunkStore, bm25: BM25Index, vectors: VectorStore, embedder: Embedder):
        self.chunks, self.bm25, self.vectors, self.embedder = chunks, bm25, vectors, embedder

    # ------------------------------------------------------------------ factory
    @staticmethod
    def _make_vector_store(settings: Settings, dim: int, fresh: bool) -> VectorStore:
        if settings.vector_backend == "numpy":
            path = settings.index_dir / "dense"
            if fresh and path.exists():
                shutil.rmtree(path)
            return NumpyStore(path, dim)
        store = QdrantStore(
            settings.qdrant_collection, dim, path=settings.index_dir / "qdrant", url=settings.qdrant_url
        )
        if fresh:
            store.recreate()
        return store

    @classmethod
    def build(cls, docs: Iterable[Document], settings: Settings, embedder: Embedder) -> KnowledgeBase:
        chunks = list(chunk_documents(docs, settings.chunk_size_words, settings.chunk_overlap_words))
        if not chunks:
            raise ValueError("No chunks produced — is the corpus empty?")
        log.info("Indexing %d chunks", len(chunks))
        ids = [c.chunk_id for c in chunks]
        texts = [c.contextualized() for c in chunks]
        bm25 = BM25Index().build(ids, texts)
        vectors = cls._make_vector_store(settings, embedder.dim, fresh=True)
        bs = 2048
        for s in range(0, len(texts), bs):
            vectors.add(ids[s : s + bs], embedder.embed_documents(texts[s : s + bs]))
        kb = cls(ChunkStore(chunks), bm25, vectors, embedder)
        kb.save(settings)
        return kb

    def save(self, settings: Settings) -> None:
        d = settings.index_dir
        d.mkdir(parents=True, exist_ok=True)
        self.chunks.save(d / "chunks.jsonl")
        self.bm25.save(d / "bm25.npz")
        self.vectors.save()
        (d / "manifest.json").write_text(
            json.dumps(
                {"n_chunks": len(self.chunks), "embedder": self.embedder.name, "dim": self.embedder.dim,
                 "vector_backend": settings.vector_backend},
                indent=2,
            )
        )

    @classmethod
    def load(cls, settings: Settings, embedder: Embedder) -> KnowledgeBase:
        d = settings.index_dir
        if not (d / "manifest.json").exists():
            raise FileNotFoundError(f"No index in {d}. Run `medlens index` first.")
        manifest = json.loads((d / "manifest.json").read_text())
        if manifest["embedder"] != embedder.name:
            log.warning("Index built with %s but querying with %s", manifest["embedder"], embedder.name)
        return cls(
            ChunkStore.load(d / "chunks.jsonl"),
            BM25Index.load(d / "bm25.npz"),
            cls._make_vector_store(settings, embedder.dim, fresh=False),
            embedder,
        )

