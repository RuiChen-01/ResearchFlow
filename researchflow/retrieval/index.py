"""Recoverable file-manifest / vector-index synchronization for one library/profile."""

import asyncio
from contextlib import asynccontextmanager
import math
import os
from pathlib import Path
import tempfile
from typing import Any, AsyncIterator, Callable, Literal, TypeVar
import uuid

from pydantic import Field

from researchflow.retrieval.chunking import Chunk, Model, digest
from researchflow.retrieval.embedding import (
    EmbeddingProfile,
    EmbeddingResult,
    QueryEmbeddingResult,
)
from researchflow.retrieval.library import LocalLibrary

from researchflow.retrieval.qdrant import IndexFailure, QdrantRest

T = TypeVar("T")


class DocumentIndexState(Model):
    document_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    generation: int = Field(strict=True, ge=0)
    artifact_fingerprint: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    status: Literal["pending", "ready", "deleted"]
    points: int = Field(strict=True, ge=0, le=10000)


class IndexState(Model):
    schema_version: Literal[1] = 1
    collection_initialized: bool = Field(default=False, strict=True)
    library_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    profile_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    documents: tuple[DocumentIndexState, ...] = ()


class IndexMutation(Model):
    action: Literal["indexed", "deleted"]
    document_id: str
    generation: int
    points: int


class SearchHit(Model):
    chunk: Chunk
    score: float = Field(allow_inf_nan=False)
    method: Literal["dense_cosine"] = "dense_cosine"


class SearchOptions(Model):
    limit: int = Field(default=5, strict=True, ge=1, le=20)
    document_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    document_revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    page_number: int | None = Field(default=None, strict=True, ge=1)


async def _io(function: Callable[..., T], *args: Any) -> T:
    """Finish owned filesystem work before releasing locks, even during cancellation."""
    task = asyncio.create_task(asyncio.to_thread(function, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
        task.result()
        raise


def _match(key: str, value: str | int) -> dict[str, Any]:
    return {"key": key, "match": {"value": value}}


class VectorIndex:
    """One local writer/read lock; pending or stale documents fail closed.

    The state directory is required persistent companion data, not a rebuildable cache.
    Use this API for reads; raw Qdrant requests bypass journal and provenance checks.
    """

    def __init__(
        self,
        library: LocalLibrary,
        profile: EmbeddingProfile,
        state_dir: Path,
        rest: QdrantRest,
    ) -> None:
        self.library = library
        self.profile = profile
        self.rest = rest
        self.collection = f"rf_{digest(library.library_id)[:16]}_{profile.fingerprint}"
        self.root = Path(state_dir).resolve() / self.collection
        self._gate = asyncio.Lock()

    def _initialize(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)

    def _read_state(self) -> IndexState:
        path = self.root / "state.json"
        if not path.exists():
            return IndexState(
                library_id=self.library.library_id,
                profile_fingerprint=self.profile.fingerprint,
            )
        if path.stat().st_size > 4_000_000:
            raise IndexFailure("index_state_size_limit")
        state = IndexState.model_validate_json(path.read_bytes())
        if (
            state.library_id != self.library.library_id
            or state.profile_fingerprint != self.profile.fingerprint
            or len({d.document_id for d in state.documents}) != len(state.documents)
            or len(state.documents) > 1000
        ):
            raise IndexFailure("index_state_mismatch")
        return state

    def _write_state(self, state: IndexState) -> None:
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self.root, prefix=".pending-", delete=False
            ) as out:
                temporary = Path(out.name)
                out.write(state.model_dump_json().encode())
                out.flush()
                os.fsync(out.fileno())
            os.replace(temporary, self.root / "state.json")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @asynccontextmanager
    async def _locked(self) -> AsyncIterator[None]:
        try:
            async with asyncio.timeout(self.rest.limits.operation_seconds):
                async with self._gate:
                    await _io(self._initialize)
                    # Short, non-blocking OS advisory acquisition; never wait on another process.
                    with (self.root / ".index.lock").open("a+b") as handle:
                        handle.seek(0, 2)
                        if handle.tell() == 0:
                            handle.write(b"0")
                            handle.flush()
                        handle.seek(0)
                        try:
                            if os.name == "nt":
                                import msvcrt

                                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                            else:
                                import fcntl

                                fcntl.flock(
                                    handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB
                                )
                        except OSError:
                            raise IndexFailure("index_busy") from None
                        try:
                            yield
                        finally:
                            handle.seek(0)
                            if os.name == "nt":
                                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                            else:
                                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except TimeoutError:
            raise IndexFailure("index_operation_timeout") from None

    def _scope(self, document_id: str | None = None) -> dict[str, Any]:
        conditions = [
            _match("library_id", self.library.library_id),
            _match("profile_fingerprint", self.profile.fingerprint),
        ]
        if document_id is not None:
            conditions.append(_match("document_id", document_id))
        return {"must": conditions}

    def point_id(self, chunk: Chunk) -> str:
        return str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"researchflow:{chunk.library_id}:{self.profile.fingerprint}:{chunk.document_id}:{chunk.document_revision}:{chunk.chunk_id}",
            )
        )

    async def _mark(self, state: IndexState, entry: DocumentIndexState) -> IndexState:
        documents = tuple(
            d for d in state.documents if d.document_id != entry.document_id
        ) + (entry,)
        if len(documents) > 1000:
            raise IndexFailure("index_document_limit")
        updated = state.model_copy(update={"documents": documents})
        await _io(self._write_state, updated)
        return updated

    async def sync_document(
        self, document_id: str, embedding: EmbeddingResult
    ) -> IndexMutation:
        """Full idempotent replacement; failure leaves durable pending state for retry."""
        async with self._locked():
            manifest = await _io(self.library.read, document_id)
            if not manifest or not manifest.artifact or manifest.deleted:
                raise IndexFailure("index_document_not_live")
            chunks = manifest.artifact.chunks
            if (
                embedding.status != "embedded"
                or embedding.profile != self.profile
                or not chunks
                or len(chunks) > self.rest.limits.max_points
            ):
                raise IndexFailure("index_embedding_mismatch")
            if [r.chunk_id for r in embedding.records] != [
                c.chunk_id for c in chunks
            ] or any(
                (r.library_id, r.document_id, r.document_revision)
                != (c.library_id, c.document_id, c.document_revision)
                for r, c in zip(embedding.records, chunks, strict=True)
            ):
                raise IndexFailure("index_evidence_mismatch")
            state = await _io(self._read_state)
            pending = DocumentIndexState(
                document_id=document_id,
                generation=manifest.generation,
                artifact_fingerprint=manifest.artifact.fingerprint,
                status="pending",
                points=len(chunks),
            )
            allow_create = not state.collection_initialized
            state = await self._mark(state, pending)
            await self.rest.ensure_collection(
                self.collection,
                self.profile,
                self.library.library_id,
                allow_create=allow_create,
            )
            state = state.model_copy(update={"collection_initialized": True})
            await _io(self._write_state, state)
            points = [
                {
                    "id": self.point_id(c),
                    "vector": r.values,
                    "payload": {
                        "library_id": c.library_id,
                        "document_id": c.document_id,
                        "document_revision": c.document_revision,
                        "chunk_id": c.chunk_id,
                        "profile_fingerprint": self.profile.fingerprint,
                        "generation": manifest.generation,
                        "page_number": c.page_number,
                        "chunk_fingerprint": digest(c.model_dump(mode="json")),
                    },
                }
                for c, r in zip(chunks, embedding.records, strict=True)
            ]
            expected = {p["id"] for p in points}
            size = self.rest.limits.batch_size
            for start in range(0, len(points), size):
                await self.rest.mutate(
                    self.collection,
                    "",
                    {"points": points[start : start + size]},
                    method="PUT",
                )
            # Delete every stale ID in this document's own library/model scope.
            delete_filter = self._scope(document_id)
            delete_filter["must_not"] = [{"has_id": sorted(expected)}]
            await self.rest.mutate(
                self.collection, "/delete", {"filter": delete_filter}
            )
            if (
                await self.rest.point_ids(self.collection, self._scope(document_id))
                != expected
            ):
                raise IndexFailure("index_write_incomplete")
            current = await _io(self.library.read, document_id)
            if current != manifest:
                raise IndexFailure("index_manifest_changed")
            await self._mark(state, pending.model_copy(update={"status": "ready"}))
            return IndexMutation(
                action="indexed",
                document_id=document_id,
                generation=manifest.generation,
                points=len(points),
            )

    async def delete_document(self, document_id: str) -> IndexMutation:
        """Only accept an existing manifest tombstone, preserving accidental-delete safety."""
        async with self._locked():
            manifest = await _io(self.library.read, document_id)
            if not manifest or not manifest.deleted:
                raise IndexFailure("index_delete_requires_tombstone")
            state = await _io(self._read_state)
            pending = DocumentIndexState(
                document_id=document_id,
                generation=manifest.generation,
                artifact_fingerprint=None,
                status="pending",
                points=0,
            )
            state = await self._mark(state, pending)
            await self.rest.ensure_collection(
                self.collection,
                self.profile,
                self.library.library_id,
                allow_create=False,
            )
            await self.rest.mutate(
                self.collection, "/delete", {"filter": self._scope(document_id)}
            )
            if await self.rest.point_ids(self.collection, self._scope(document_id)):
                raise IndexFailure("index_delete_incomplete")
            if await _io(self.library.read, document_id) != manifest:
                raise IndexFailure("index_manifest_changed")
            await self._mark(state, pending.model_copy(update={"status": "deleted"}))
            return IndexMutation(
                action="deleted",
                document_id=document_id,
                generation=manifest.generation,
                points=0,
            )

    async def search(
        self, query: QueryEmbeddingResult, options: SearchOptions | None = None
    ) -> tuple[SearchHit, ...]:
        """Return current provenance only; inconsistencies are failures, never empty success."""
        options = options or SearchOptions()
        if query.status != "embedded" or query.profile != self.profile:
            raise IndexFailure("index_query_profile_mismatch")
        async with self._locked():
            state = await _io(self._read_state)
            eligible = []
            manifests = {}
            for entry in state.documents:
                if options.document_id and entry.document_id != options.document_id:
                    continue
                current = await _io(self.library.read, entry.document_id)
                if entry.status == "pending":
                    raise IndexFailure("index_document_pending")
                if entry.status == "deleted":
                    if current and not current.deleted:
                        raise IndexFailure("index_manifest_stale")
                    continue
                if (
                    not current
                    or not current.artifact
                    or current.generation != entry.generation
                    or current.artifact.fingerprint != entry.artifact_fingerprint
                ):
                    raise IndexFailure("index_manifest_stale")
                manifests[entry.document_id] = current
                eligible.append(
                    {
                        "must": [
                            _match("document_id", entry.document_id),
                            _match("generation", entry.generation),
                        ]
                    }
                )
            # Check DB availability/config even for an empty or excluded library.
            info = await self.rest.request(
                "GET", f"/collections/{self.collection}", missing_ok=True
            )
            if info is None:
                if state.documents:
                    raise IndexFailure("index_collection_missing")
                return ()
            await self.rest.ensure_collection(
                self.collection,
                self.profile,
                self.library.library_id,
                allow_create=False,
            )
            if not state.documents and info.get("points_count", 0):
                raise IndexFailure("index_state_missing")
            if not eligible:
                return ()
            scope = self._scope()
            scope["should"] = eligible
            for key in ("document_id", "document_revision", "page_number"):
                value = getattr(options, key)
                if value is not None:
                    scope["must"].append(_match(key, value))
            result = await self.rest.request(
                "POST",
                f"/collections/{self.collection}/points/query",
                {
                    "query": query.values,
                    "filter": scope,
                    "limit": options.limit,
                    "with_payload": True,
                    "with_vector": False,
                },
            )
            if (
                not isinstance(result, dict)
                or not isinstance(result.get("points"), list)
                or len(result["points"]) > options.limit
            ):
                raise IndexFailure("index_invalid_response")
            hits = []
            seen = set()
            try:
                for point in result["points"]:
                    payload = point["payload"]
                    manifest = manifests[payload["document_id"]]
                    chunk = next(
                        c
                        for c in manifest.artifact.chunks
                        if c.chunk_id == payload["chunk_id"]
                    )
                    if (
                        point["id"] in seen
                        or point["id"] != self.point_id(chunk)
                        or payload
                        != {
                            "library_id": chunk.library_id,
                            "document_id": chunk.document_id,
                            "document_revision": chunk.document_revision,
                            "chunk_id": chunk.chunk_id,
                            "profile_fingerprint": self.profile.fingerprint,
                            "generation": manifest.generation,
                            "page_number": chunk.page_number,
                            "chunk_fingerprint": digest(chunk.model_dump(mode="json")),
                        }
                    ):
                        raise IndexFailure("index_hit_evidence_mismatch")
                    if any(
                        getattr(options, key) is not None
                        and getattr(options, key) != getattr(chunk, key)
                        for key in ("document_id", "document_revision", "page_number")
                    ):
                        raise IndexFailure("index_hit_filter_mismatch")
                    score = point["score"]
                    if (
                        isinstance(score, bool)
                        or not isinstance(score, (int, float))
                        or not math.isfinite(score)
                    ):
                        raise IndexFailure("index_invalid_score")
                    seen.add(point["id"])
                    hits.append(SearchHit(chunk=chunk, score=score))
            except (KeyError, TypeError, StopIteration):
                raise IndexFailure("index_hit_evidence_mismatch") from None
            for document_id, manifest in manifests.items():
                if await _io(self.library.read, document_id) != manifest:
                    raise IndexFailure("index_manifest_changed")
            return tuple(hits)

    async def get_evidence(
        self, document_id: str, chunk_id: str, document_revision: str
    ) -> Chunk | None:
        """Read one current indexed chunk without a new embedding or similarity query."""
        async with self._locked():
            state = await _io(self._read_state)
            entry = next(
                (d for d in state.documents if d.document_id == document_id), None
            )
            if entry is None:
                return None
            if entry.status == "pending":
                raise IndexFailure("index_document_pending")
            manifest = await _io(self.library.read, document_id)
            if not manifest or not manifest.artifact or entry.status == "deleted":
                return None
            if (
                manifest.generation != entry.generation
                or manifest.artifact.fingerprint != entry.artifact_fingerprint
            ):
                raise IndexFailure("index_manifest_stale")
            if manifest.artifact.pdf.document_revision != document_revision:
                return None
            chunk = next(
                (c for c in manifest.artifact.chunks if c.chunk_id == chunk_id), None
            )
            if chunk is None:
                return None
            await self.rest.ensure_collection(
                self.collection,
                self.profile,
                self.library.library_id,
                allow_create=False,
            )
            if self.point_id(chunk) not in await self.rest.point_ids(
                self.collection, self._scope(document_id)
            ):
                raise IndexFailure("index_evidence_missing")
            if await _io(self.library.read, document_id) != manifest:
                raise IndexFailure("index_manifest_changed")
            return chunk

    async def snapshot_chunks(self) -> tuple[Chunk, ...]:
        """Read a bounded, fully indexed current corpus for cross-retriever comparison."""
        async with self._locked():
            state = await _io(self._read_state)
            manifests, chunks = {}, []
            for entry in state.documents:
                if entry.status == "pending":
                    raise IndexFailure("index_document_pending")
                manifest = await _io(self.library.read, entry.document_id)
                if entry.status == "deleted":
                    if manifest and not manifest.deleted:
                        raise IndexFailure("index_manifest_stale")
                    continue
                if (
                    not manifest
                    or not manifest.artifact
                    or manifest.generation != entry.generation
                    or manifest.artifact.fingerprint != entry.artifact_fingerprint
                ):
                    raise IndexFailure("index_manifest_stale")
                manifests[entry.document_id] = manifest
                chunks.extend(manifest.artifact.chunks)
                if len(chunks) > self.rest.limits.max_points:
                    raise IndexFailure("index_point_limit")
            await self.rest.ensure_collection(
                self.collection,
                self.profile,
                self.library.library_id,
                allow_create=False,
            )
            if await self.rest.point_ids(self.collection, self._scope()) != {
                self.point_id(c) for c in chunks
            }:
                raise IndexFailure("index_snapshot_incomplete")
            for document_id, manifest in manifests.items():
                if await _io(self.library.read, document_id) != manifest:
                    raise IndexFailure("index_manifest_changed")
            return tuple(sorted(chunks, key=lambda c: (c.document_id, c.chunk_id)))
