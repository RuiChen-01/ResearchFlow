"""Immutable per-library BM25 sparse snapshots in the existing local Qdrant."""

import asyncio
import json
import uuid

from researchflow.retrieval.chunking import Chunk, digest
from researchflow.retrieval.fusion import RankedChunk, SourceRanking
from researchflow.retrieval.index import SearchOptions
from researchflow.retrieval.qdrant import IndexFailure, QdrantRest

SPARSE_SETTINGS = {
    "model": "qdrant/bm25",
    "options": {"k": 1.2, "b": 0.75, "avg_len": 256.0},
    "modifier": "idf",
    "language_policy": "Qdrant-1.20.2-default-English-stemming-stopwords-no-query-translation",
}


def corpus_fingerprint(chunks: tuple[Chunk, ...]) -> str:
    return digest(
        [
            c.model_dump(mode="json")
            for c in sorted(chunks, key=lambda c: (c.document_id, c.chunk_id))
        ]
    )


class SparseSnapshot:
    """A full-ID integrity gate blocks partial snapshots; current-corpus checks are caller-owned."""

    def __init__(self, chunks: tuple[Chunk, ...], rest: QdrantRest) -> None:
        if (
            not 1 <= len(chunks) <= rest.limits.max_points
            or len({c.library_id for c in chunks}) != 1
            or len({c.chunk_id for c in chunks}) != len(chunks)
        ):
            raise ValueError("one bounded library snapshot with unique chunks required")
        self.chunks = {c.chunk_id: c for c in chunks}
        self.library_id = chunks[0].library_id
        self.snapshot = corpus_fingerprint(chunks)
        self.settings = json.loads(json.dumps(SPARSE_SETTINGS))
        self.retriever = digest(self.settings)
        self.rest = rest
        self.collection = (
            f"rfs_{digest(self.library_id)[:16]}_{self.snapshot}_{self.retriever[:16]}"
        )

    def point_id(self, chunk: Chunk) -> str:
        return str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"researchflow:sparse:{self.library_id}:{self.snapshot}:{self.retriever}:{chunk.chunk_id}",
            )
        )

    def scope(self) -> dict:
        return {
            "must": [
                {"key": key, "match": {"value": value}}
                for key, value in (
                    ("library_id", self.library_id),
                    ("snapshot", self.snapshot),
                    ("retriever", self.retriever),
                )
            ]
        }

    def metadata(self) -> dict:
        if (
            digest(self.settings) != self.retriever
            or corpus_fingerprint(tuple(self.chunks.values())) != self.snapshot
        ):
            raise IndexFailure("sparse_snapshot_configuration_changed")
        return {
            "schema_version": 1,
            "kind": "researchflow_bm25_snapshot",
            "library_id": self.library_id,
            "snapshot": self.snapshot,
            "settings": self.settings,
        }

    async def verify(self) -> None:
        info = await self.rest.request("GET", f"/collections/{self.collection}")
        try:
            if (
                info["config"]["metadata"] != self.metadata()
                or info["config"]["params"]["sparse_vectors"]["bm25"]["modifier"]
                != "idf"
                or info["config"]["params"]["vectors"] != {}
            ):
                raise IndexFailure("sparse_collection_mismatch")
        except (TypeError, KeyError):
            raise IndexFailure("sparse_collection_mismatch") from None
        if await self.rest.point_ids(self.collection, self.scope()) != {
            self.point_id(c) for c in self.chunks.values()
        }:
            raise IndexFailure("sparse_snapshot_incomplete")

    async def build(self) -> None:
        try:
            async with asyncio.timeout(self.rest.limits.operation_seconds):
                await self._build()
        except TimeoutError:
            raise IndexFailure("sparse_operation_timeout") from None

    async def _build(self) -> None:
        """Idempotently fill one new snapshot; never mutate the Dense collection."""
        info = await self.rest.request(
            "GET", f"/collections/{self.collection}", missing_ok=True
        )
        if info is None:
            if (
                await self.rest.request(
                    "PUT",
                    f"/collections/{self.collection}",
                    {
                        "vectors": {},
                        "sparse_vectors": {"bm25": {"modifier": "idf"}},
                        "metadata": self.metadata(),
                    },
                )
                is not True
            ):
                raise IndexFailure("sparse_collection_create_failed")
        elif info.get("config", {}).get("metadata") != self.metadata():
            raise IndexFailure("sparse_collection_mismatch")
        chunks = list(self.chunks.values())
        size = self.rest.limits.batch_size
        for start in range(0, len(chunks), size):
            points = [
                {
                    "id": self.point_id(c),
                    "vector": {
                        "bm25": {
                            "text": c.text,
                            "model": self.settings["model"],
                            "options": self.settings["options"],
                        }
                    },
                    "payload": {
                        "library_id": c.library_id,
                        "snapshot": self.snapshot,
                        "retriever": self.retriever,
                        "chunk_id": c.chunk_id,
                        "document_id": c.document_id,
                        "document_revision": c.document_revision,
                        "page_number": c.page_number,
                        "chunk_fingerprint": digest(c.model_dump(mode="json")),
                    },
                }
                for c in chunks[start : start + size]
            ]
            await self.rest.mutate(
                self.collection, "", {"points": points}, method="PUT"
            )
        await self.verify()

    async def search(
        self, query: str, *, limit: int = 20, options: SearchOptions | None = None
    ) -> SourceRanking:
        try:
            async with asyncio.timeout(self.rest.limits.operation_seconds):
                return await self._search(query, limit=limit, options=options)
        except TimeoutError:
            raise IndexFailure("sparse_operation_timeout") from None

    async def _search(
        self, query: str, *, limit: int = 20, options: SearchOptions | None = None
    ) -> SourceRanking:
        if (
            not query.strip()
            or len(query) > 1000
            or type(limit) is not int
            or not 1 <= limit <= 20
        ):
            raise ValueError("bounded query and candidates required")
        await self.verify()
        filters = (
            options.model_dump(exclude={"limit"}, exclude_none=True) if options else {}
        )
        scope = self.scope()
        scope["must"].extend(
            {"key": key, "match": {"value": value}} for key, value in filters.items()
        )
        result = await self.rest.request(
            "POST",
            f"/collections/{self.collection}/points/query",
            {
                "query": {
                    "text": query,
                    "model": self.settings["model"],
                    "options": self.settings["options"],
                },
                "using": "bm25",
                "filter": scope,
                "limit": limit,
                "with_payload": True,
                "with_vector": False,
            },
        )
        try:
            points = result["points"]
            if not isinstance(points, list) or len(points) > limit:
                raise IndexFailure("sparse_invalid_response")
            rows = []
            for point in points:
                payload = point["payload"]
                chunk = self.chunks[payload["chunk_id"]]
                expected = {
                    "library_id": chunk.library_id,
                    "snapshot": self.snapshot,
                    "retriever": self.retriever,
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "document_revision": chunk.document_revision,
                    "page_number": chunk.page_number,
                    "chunk_fingerprint": digest(chunk.model_dump(mode="json")),
                }
                if payload != expected or point["id"] != self.point_id(chunk):
                    raise IndexFailure("sparse_hit_evidence_mismatch")
                if any(getattr(chunk, key) != value for key, value in filters.items()):
                    raise IndexFailure("sparse_hit_filter_mismatch")
                rows.append(
                    RankedChunk(
                        document_id=chunk.document_id,
                        document_revision=chunk.document_revision,
                        chunk_id=chunk.chunk_id,
                        score=point["score"],
                    )
                )
            return SourceRanking(
                source="sparse",
                library_id=self.library_id,
                snapshot_fingerprint=self.snapshot,
                retriever_fingerprint=self.retriever,
                items=tuple(rows),
            )
        except (TypeError, KeyError, ValueError):
            raise IndexFailure("sparse_invalid_response") from None
