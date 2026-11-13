"""Dense vector stores behind one small interface.

* `QdrantStore` — production path: embedded local mode (no server) or a remote Qdrant URL.
* `NumpyStore`  — exact cosine search with a single matrix product; ideal for tests / small corpora.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Protocol

import numpy as np


class VectorStore(Protocol):
    def add(self, ids: list[str], vectors: np.ndarray) -> None: ...
    def search(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]: ...
    def count(self) -> int: ...
    def save(self) -> None: ...


class NumpyStore:
    def __init__(self, path: Path | None = None, dim: int | None = None) -> None:
        self.path = path
        self.ids: list[str] = []
        self.matrix = np.zeros((0, dim or 0), dtype=np.float32)
        if path is not None and (path / "vectors.npy").exists():
            self.matrix = np.load(path / "vectors.npy")
            self.ids = json.loads((path / "ids.json").read_text())

    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        self.matrix = vectors if self.matrix.size == 0 else np.vstack([self.matrix, vectors])
        self.ids.extend(ids)

    def search(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        sims = self.matrix @ np.asarray(vector, dtype=np.float32)
        k = min(k, len(sims))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return [(self.ids[i], float(sims[i])) for i in top]

    def count(self) -> int:
        return len(self.ids)

    def save(self) -> None:
        if self.path is None:
            return
        self.path.mkdir(parents=True, exist_ok=True)
        np.save(self.path / "vectors.npy", self.matrix)
        (self.path / "ids.json").write_text(json.dumps(self.ids))


class QdrantStore:
    def __init__(self, collection: str, dim: int, path: Path | None = None, url: str | None = None) -> None:
        from qdrant_client import QdrantClient, models

        self._models = models
        self.collection = collection
        self.dim = dim
        self.client = QdrantClient(url=url) if url else QdrantClient(path=str(path), force_disable_check_same_thread=True)
        if not self.client.collection_exists(collection):
            self._create()

    def _create(self) -> None:
        m = self._models
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=m.VectorParams(size=self.dim, distance=m.Distance.COSINE),
        )

    def recreate(self) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self._create()

    @staticmethod
    def _point_id(chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))

    def add(self, ids: list[str], vectors: np.ndarray, batch: int = 256) -> None:
        m = self._models
        for s in range(0, len(ids), batch):
            self.client.upsert(
                collection_name=self.collection,
                points=[
                    m.PointStruct(id=self._point_id(cid), vector=vec.tolist(), payload={"chunk_id": cid})
                    for cid, vec in zip(ids[s : s + batch], vectors[s : s + batch])
                ],
                wait=True,
            )

    def search(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        res = self.client.query_points(
            collection_name=self.collection, query=np.asarray(vector).tolist(), limit=k, with_payload=True
        )
        return [(p.payload["chunk_id"], float(p.score)) for p in res.points]

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    def save(self) -> None:  # Qdrant persists on write
        return None

    def close(self) -> None:
        self.client.close()
