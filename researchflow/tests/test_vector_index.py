"""Synthetic HTTP/database faults; live Qdrant evidence is collected separately."""

import asyncio
import copy
import hashlib
import json

import httpx
import pytest
import pytest_asyncio
from pydantic import ValidationError

from researchflow.retrieval.chunking import ChunkConfig
from researchflow.retrieval.contracts import PdfResult
from researchflow.retrieval.embedding import (
    EmbeddingProfile,
    EmbeddingResult,
    QueryEmbeddingResult,
    VectorRecord,
)
from researchflow.retrieval.index import SearchOptions, VectorIndex
from researchflow.retrieval.library import LocalLibrary
from researchflow.retrieval.qdrant import IndexFailure, QdrantLimits, QdrantRest


def pdf(text="synthetic evidence " * 10, *, library="fixture"):
    return PdfResult(
        library_id=library,
        relative_path="fixture.pdf",
        document_id="a" * 64,
        document_revision=hashlib.sha256(text.encode()).hexdigest(),
        parser_version="synthetic",
        status="parsed",
        pages=({"page_number": 1, "text": text},),
    )


def vectors(library, profile):
    manifest = library.read("a" * 64)
    return EmbeddingResult(
        status="embedded",
        profile=profile,
        records=tuple(
            VectorRecord(
                library_id=c.library_id,
                document_id=c.document_id,
                document_revision=c.document_revision,
                chunk_id=c.chunk_id,
                profile_fingerprint=profile.fingerprint,
                values=(1.0, 0.0),
                token_count=5,
            )
            for c in manifest.artifact.chunks
        ),
    )


def matches(point, scope):
    def condition(c):
        if "has_id" in c:
            return point["id"] in c["has_id"]
        if "key" in c:
            return point["payload"].get(c["key"]) == c["match"]["value"]
        return matches(point, c)

    return (
        all(condition(c) for c in scope.get("must", []))
        and not any(condition(c) for c in scope.get("must_not", []))
        and (not scope.get("should") or any(condition(c) for c in scope["should"]))
    )


class SyntheticQdrant:
    def __init__(self):
        self.collections = {}
        self.requests = []
        self.mode = None
        self.hook = None

    async def __call__(self, request):
        path = request.url.path.split("/")
        body = json.loads(request.content) if request.content else None
        self.requests.append(
            (request.method, request.url.path, body, dict(request.url.params))
        )
        name = path[2]
        result = True
        if request.method == "GET":
            if name not in self.collections:
                return httpx.Response(404)
            collection = self.collections[name]
            result = {
                "config": {
                    "params": {"vectors": collection["vectors"]},
                    "metadata": collection["metadata"],
                },
                "points_count": len(collection["points"]),
            }
        elif len(path) == 3:
            self.collections[name] = {**body, "points": {}}
        elif len(path) == 4 and request.method == "PUT":
            batch = body["points"]
            if self.mode == "drop_last":
                batch = batch[:-1]
            self.collections[name]["points"].update(
                {p["id"]: copy.deepcopy(p) for p in batch}
            )
            if self.mode == "fail_after_apply":
                return httpx.Response(503, json={"error": "private server text"})
            if self.mode == "cancel":
                raise asyncio.CancelledError
            if self.hook:
                self.hook()
            result = {
                "status": "acknowledged" if self.mode == "ack_only" else "completed"
            }
        elif path[-1] == "delete":
            points = self.collections[name]["points"]
            if self.mode != "ignore_delete":
                self.collections[name]["points"] = {
                    pid: p
                    for pid, p in points.items()
                    if not matches(p, body["filter"])
                }
            result = {"status": "completed"}
        elif path[-1] in ("scroll", "query"):
            points = [
                copy.deepcopy(p)
                for p in self.collections[name]["points"].values()
                if matches(p, body["filter"])
            ]
            if path[-1] == "query":
                points = [
                    {
                        **p,
                        "score": sum(
                            a * b
                            for a, b in zip(p["vector"], body["query"], strict=True)
                        ),
                    }
                    for p in points
                ]
                points.sort(key=lambda p: (-p["score"], p["id"]))
                points = points[: body["limit"]]
                if self.mode == "forge" and points:
                    points[0]["payload"]["library_id"] = "other"
                if self.mode == "duplicate" and points:
                    points = [points[0], points[0]]
                if self.hook:
                    self.hook()
            result = {"points": points, "next_page_offset": None}
        return httpx.Response(200, json={"status": "ok", "result": result})


@pytest_asyncio.fixture
async def env(tmp_path):
    library = LocalLibrary(tmp_path / "library", "fixture")
    library.replace(pdf(), ChunkConfig(max_chars=64, overlap=8))
    profile = EmbeddingProfile(
        model_id="synthetic",
        model_revision="0" * 40,
        weights_sha256="1" * 64,
        tokenizer_sha256="2" * 64,
        runtime="synthetic",
        runtime_version="1",
        dimensions=2,
    )
    server = SyntheticQdrant()
    rest = QdrantRest(transport=httpx.MockTransport(server))
    index = VectorIndex(library, profile, tmp_path / "index", rest)
    query = QueryEmbeddingResult(
        status="embedded", profile=profile, values=(1.0, 0.0), token_count=4
    )
    yield library, profile, server, rest, index, query
    await rest.aclose()


@pytest.mark.asyncio
async def test_roundtrip_idempotence_filters_and_new_client_state(env):
    library, profile, server, rest, index, query = env
    embedding = vectors(library, profile)
    await index.sync_document("a" * 64, embedding)
    ids = set(server.collections[index.collection]["points"])
    await index.sync_document("a" * 64, embedding)
    assert set(server.collections[index.collection]["points"]) == ids
    fresh = VectorIndex(library, profile, index.root.parent, rest)
    hits = await fresh.search(query, SearchOptions(document_id="a" * 64, page_number=1))
    assert hits and all(
        h.chunk.library_id == "fixture" and h.chunk.page_number == 1 for h in hits
    )
    assert not await index.search(query, SearchOptions(page_number=99))
    assert not await index.search(query, SearchOptions(document_revision="f" * 64))
    assert not await index.search(query, SearchOptions(document_id="b" * 64))
    searches = [r for r in server.requests if r[1].endswith("/query")]
    assert all(
        {"key": "library_id", "match": {"value": "fixture"}} in r[2]["filter"]["must"]
        for r in searches
    )
    writes = [r for r in server.requests if r[0] == "PUT" and r[1].endswith("/points")]
    assert all(r[3]["wait"] == "true" for r in writes)


@pytest.mark.asyncio
async def test_update_removes_old_chunks_and_delete_requires_tombstone(env):
    library, profile, server, rest, index, query = env
    await index.sync_document("a" * 64, vectors(library, profile))
    old_ids = set(server.collections[index.collection]["points"])
    with pytest.raises(IndexFailure, match="requires_tombstone"):
        await index.delete_document("a" * 64)
    library.replace(pdf("new evidence " * 20), ChunkConfig(max_chars=64, overlap=8))
    with pytest.raises(IndexFailure, match="manifest_stale"):
        await index.search(query)
    await index.sync_document("a" * 64, vectors(library, profile))
    assert not old_ids.intersection(server.collections[index.collection]["points"])
    library.delete("a" * 64)
    with pytest.raises(IndexFailure, match="manifest_stale"):
        await index.search(query)
    await index.delete_document("a" * 64)
    await index.delete_document("a" * 64)
    assert not server.collections[index.collection]["points"]
    assert not await index.search(query)
    library.replace(pdf("restored"))
    with pytest.raises(IndexFailure, match="manifest_stale"):
        await index.search(query)
    await index.sync_document("a" * 64, vectors(library, profile))
    assert await index.search(query)


@pytest.mark.parametrize(
    "mode,code",
    [
        ("drop_last", "write_incomplete"),
        ("fail_after_apply", "unavailable"),
        ("ack_only", "write_unconfirmed"),
    ],
)
@pytest.mark.asyncio
async def test_partial_or_unconfirmed_write_stays_pending_then_recovers(
    env, mode, code
):
    library, profile, server, rest, index, query = env
    server.mode = mode
    with pytest.raises(IndexFailure, match=code):
        await index.sync_document("a" * 64, vectors(library, profile))
    assert (
        json.loads((index.root / "state.json").read_bytes())["documents"][0]["status"]
        == "pending"
    )
    with pytest.raises(IndexFailure, match="document_pending"):
        await VectorIndex(library, profile, index.root.parent, rest).search(query)
    server.mode = None
    await index.sync_document("a" * 64, vectors(library, profile))
    assert await index.search(query)


@pytest.mark.asyncio
async def test_cancel_is_not_swallowed_and_pending_can_be_recovered(env):
    library, profile, server, rest, index, query = env
    server.mode = "cancel"
    with pytest.raises(asyncio.CancelledError):
        await index.sync_document("a" * 64, vectors(library, profile))
    server.mode = None
    with pytest.raises(IndexFailure, match="document_pending"):
        await index.search(query)
    await index.sync_document("a" * 64, vectors(library, profile))


@pytest.mark.parametrize("mode", ["forge", "duplicate"])
@pytest.mark.asyncio
async def test_rejects_forged_or_duplicate_hits(env, mode):
    library, profile, server, rest, index, query = env
    await index.sync_document("a" * 64, vectors(library, profile))
    server.mode = mode
    with pytest.raises(IndexFailure, match="evidence_mismatch"):
        await index.search(query)


@pytest.mark.asyncio
async def test_manifest_change_during_write_and_during_search_is_explicit(env):
    library, profile, server, rest, index, query = env
    server.hook = lambda: library.replace(pdf("changed while writing"))
    with pytest.raises(IndexFailure, match="manifest_changed"):
        await index.sync_document("a" * 64, vectors(library, profile))
    server.hook = None
    await index.sync_document("a" * 64, vectors(library, profile))
    server.hook = lambda: library.delete("a" * 64)
    with pytest.raises(IndexFailure, match="manifest_changed"):
        await index.search(query)


@pytest.mark.asyncio
async def test_missing_journal_or_collection_and_incompatible_collection(env):
    library, profile, server, rest, index, query = env
    await index.sync_document("a" * 64, vectors(library, profile))
    server.collections[index.collection]["vectors"]["size"] = 3
    with pytest.raises(IndexFailure, match="collection_mismatch"):
        await index.search(query)
    server.collections[index.collection]["vectors"]["size"] = 2
    (index.root / "state.json").unlink()
    with pytest.raises(IndexFailure, match="state_missing"):
        await index.search(query)
    await index.sync_document("a" * 64, vectors(library, profile))
    server.collections.clear()
    with pytest.raises(IndexFailure, match="collection_missing"):
        await index.search(query)
    with pytest.raises(IndexFailure, match="collection_missing"):
        await index.sync_document("a" * 64, vectors(library, profile))
    assert not server.collections
    with pytest.raises(IndexFailure, match="collection_missing"):
        await index.sync_document("a" * 64, vectors(library, profile))
    assert not server.collections


@pytest.mark.asyncio
async def test_failed_old_vector_cleanup_and_delete_do_not_become_ready(env):
    library, profile, server, rest, index, query = env
    await index.sync_document("a" * 64, vectors(library, profile))
    library.replace(pdf("updated"))
    server.mode = "ignore_delete"
    with pytest.raises(IndexFailure, match="write_incomplete"):
        await index.sync_document("a" * 64, vectors(library, profile))
    library.delete("a" * 64)
    with pytest.raises(IndexFailure, match="delete_incomplete"):
        await index.delete_document("a" * 64)
    with pytest.raises(IndexFailure, match="document_pending"):
        await index.search(query)


@pytest.mark.asyncio
async def test_cross_library_and_query_profile_rejected_without_writes(env, tmp_path):
    library, profile, server, rest, index, query = env
    other = LocalLibrary(tmp_path / "other", "other")
    other.replace(pdf(library="other"))
    with pytest.raises(IndexFailure, match="evidence_mismatch"):
        await index.sync_document("a" * 64, vectors(other, profile))
    different = profile.model_copy(update={"runtime_version": "different"})
    with pytest.raises(IndexFailure, match="query_profile_mismatch"):
        await index.search(
            QueryEmbeddingResult(
                status="embedded", profile=different, values=(1.0, 0.0), token_count=4
            )
        )
    assert not server.requests
    assert (
        VectorIndex(other, profile, index.root.parent, rest).collection
        != index.collection
    )


@pytest.mark.asyncio
async def test_os_lock_blocks_independent_index_instance(env):
    library, profile, server, rest, index, query = env
    other = VectorIndex(library, profile, index.root.parent, rest)
    async with index._locked():
        with pytest.raises(IndexFailure, match="index_busy"):
            await other.search(query)
    assert not await other.search(query)


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://127.0.0.1:6333",
        "http://localhost:6333",
        "http://1.2.3.4:6333",
        "http://user:pass@127.0.0.1:6333",
        "http://127.0.0.1:6333/path",
    ],
)
def test_endpoint_is_fixed_local_without_secrets(endpoint):
    with pytest.raises(ValueError):
        QdrantRest(QdrantLimits(endpoint=endpoint))


@pytest.mark.parametrize(
    "options",
    [
        {"limit": 0},
        {"limit": 21},
        {"limit": True},
        {"page_number": 0},
        {"document_id": "../escape"},
    ],
)
def test_bounded_query_options(options):
    with pytest.raises(ValidationError):
        SearchOptions(**options)


@pytest.mark.parametrize(
    "kind,code",
    [
        ("connect", "unavailable"),
        ("timeout", "timeout"),
        ("html", "invalid_response"),
        ("large", "response_size_limit"),
        ("redirect", "unexpected_status"),
        ("server", "unavailable"),
    ],
)
@pytest.mark.asyncio
async def test_transport_faults_are_bounded_and_sanitized(kind, code):
    async def handler(request):
        if kind == "connect":
            raise httpx.ConnectError("secret", request=request)
        if kind == "timeout":
            raise httpx.ReadTimeout("secret", request=request)
        if kind == "html":
            return httpx.Response(200, text="private html")
        if kind == "large":
            return httpx.Response(200, content=b"x" * 2048)
        if kind == "redirect":
            return httpx.Response(302, headers={"location": "http://external.invalid"})
        return httpx.Response(503, text="private server text")

    async with QdrantRest(
        QdrantLimits(max_response_bytes=1024), transport=httpx.MockTransport(handler)
    ) as rest:
        with pytest.raises(IndexFailure, match=code) as error:
            await rest.request("GET", "/collections/test")
        assert "secret" not in str(error.value) and "private" not in str(error.value)
    with pytest.raises(IndexFailure, match="client_closed"):
        await rest.request("GET", "/collections/test")


@pytest.mark.asyncio
async def test_scroll_nonadvancing_cursor_and_point_limit():
    async def handler(request):
        body = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "result": {
                    "points": [{"id": "one" if not body.get("offset") else "two"}],
                    "next_page_offset": "same",
                },
            },
        )

    async with QdrantRest(transport=httpx.MockTransport(handler)) as rest:
        with pytest.raises(IndexFailure, match="invalid_cursor"):
            await rest.point_ids("test", {})
    async with QdrantRest(
        QdrantLimits(max_points=1), transport=httpx.MockTransport(handler)
    ) as rest:
        with pytest.raises(IndexFailure, match="point_limit"):
            await rest.point_ids("test", {})


@pytest.mark.asyncio
async def test_operation_timeout_covers_queue_wait(env):
    _, _, _, rest, index, query = env
    rest.limits = rest.limits.model_copy(update={"operation_seconds": 0.02})
    await index._gate.acquire()
    try:
        with pytest.raises(IndexFailure, match="operation_timeout"):
            await index.search(query)
    finally:
        index._gate.release()


@pytest.mark.asyncio
async def test_repeated_cancellation_waits_for_owned_filesystem_thread():
    import threading
    from researchflow.retrieval.index import _io

    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def operation():
        started.set()
        assert release.wait(3)
        finished.set()

    task = asyncio.create_task(_io(operation))
    try:
        assert await asyncio.to_thread(started.wait, 1)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert finished.is_set()


@pytest.mark.asyncio
async def test_failed_atomic_pending_write_preserves_previous_state(env, monkeypatch):
    from researchflow.retrieval import index as module

    library, profile, server, _, index, query = env
    await index.sync_document("a" * 64, vectors(library, profile))
    previous = (index.root / "state.json").read_bytes()
    requests = len(server.requests)

    def fail_replace(*args):
        raise OSError("controlled atomic replacement failure")

    with monkeypatch.context() as scoped:
        scoped.setattr(module.os, "replace", fail_replace)
        with pytest.raises(OSError, match="controlled"):
            await index.sync_document("a" * 64, vectors(library, profile))
    assert (index.root / "state.json").read_bytes() == previous
    assert len(server.requests) == requests
    assert not list(index.root.glob(".pending-*"))
    assert await index.search(query)


@pytest.mark.asyncio
async def test_metadata_and_journal_scope_tampering_are_rejected(env):
    library, profile, server, _, index, query = env
    await index.sync_document("a" * 64, vectors(library, profile))
    server.collections[index.collection]["metadata"]["profile_fingerprint"] = "f" * 64
    with pytest.raises(IndexFailure, match="collection_mismatch"):
        await index.search(query)
    state = json.loads((index.root / "state.json").read_bytes())
    state["library_id"] = "other"
    (index.root / "state.json").write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(IndexFailure, match="state_mismatch"):
        await index.search(query)


@pytest.mark.asyncio
async def test_scope_of_pending_document_does_not_block_targeted_other_document(env):
    library, profile, server, _, index, query = env
    await index.sync_document("a" * 64, vectors(library, profile))
    second = pdf("second document").model_copy(update={"document_id": "b" * 64})
    library.replace(second)
    chunks = library.read("b" * 64).artifact.chunks
    embedding = EmbeddingResult(
        status="embedded",
        profile=profile,
        records=tuple(
            VectorRecord(
                library_id=c.library_id,
                document_id=c.document_id,
                document_revision=c.document_revision,
                chunk_id=c.chunk_id,
                profile_fingerprint=profile.fingerprint,
                values=(1.0, 0.0),
                token_count=3,
            )
            for c in chunks
        ),
    )
    await index.sync_document("b" * 64, embedding)
    server.mode = "fail_after_apply"
    with pytest.raises(IndexFailure):
        await index.sync_document("a" * 64, vectors(library, profile))
    server.mode = None
    with pytest.raises(IndexFailure, match="document_pending"):
        await index.search(query)
    hits = await index.search(query, SearchOptions(document_id="b" * 64))
    assert hits and all(h.chunk.document_id == "b" * 64 for h in hits)


@pytest.mark.asyncio
async def test_scroll_advances_to_next_page():
    calls = []

    async def handler(request):
        body = json.loads(request.content)
        calls.append(body.get("offset"))
        ids = range(128) if not body.get("offset") else range(128, 130)
        result = {
            "points": [{"id": str(i)} for i in ids],
            "next_page_offset": "cursor" if not body.get("offset") else None,
        }
        return httpx.Response(200, json={"status": "ok", "result": result})

    async with QdrantRest(transport=httpx.MockTransport(handler)) as rest:
        assert len(await rest.point_ids("test", {})) == 130
    assert calls == [None, "cursor"]


@pytest.mark.asyncio
async def test_direct_evidence_read_rejects_deleted_stale_and_missing_index_point(env):
    library, profile, server, rest, index, query = env
    await index.sync_document("a" * 64, vectors(library, profile))
    chunk = (await index.search(query))[0].chunk
    assert (
        await index.get_evidence(
            chunk.document_id, chunk.chunk_id, chunk.document_revision
        )
        == chunk
    )
    assert (
        await index.get_evidence(chunk.document_id, "f" * 64, chunk.document_revision)
        is None
    )
    assert await index.get_evidence(chunk.document_id, chunk.chunk_id, "f" * 64) is None
    saved = server.collections[index.collection]["points"].pop(index.point_id(chunk))
    with pytest.raises(IndexFailure, match="evidence_missing"):
        await index.get_evidence(
            chunk.document_id, chunk.chunk_id, chunk.document_revision
        )
    server.collections[index.collection]["points"][index.point_id(chunk)] = saved
    library.replace(pdf("new text"))
    with pytest.raises(IndexFailure, match="manifest_stale"):
        await index.get_evidence(
            chunk.document_id, chunk.chunk_id, chunk.document_revision
        )
    library.delete(chunk.document_id)
    assert (
        await index.get_evidence(
            chunk.document_id, chunk.chunk_id, chunk.document_revision
        )
        is None
    )
