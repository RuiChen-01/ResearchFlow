"""Synthetic sparse/model faults, real filesystem scope and owned process cleanup."""

import asyncio
import copy
import math
import sys
from types import SimpleNamespace

import pytest

from researchflow.retrieval.hybrid import HybridRetriever
from researchflow.retrieval.qdrant import IndexFailure, QdrantLimits
from researchflow.retrieval.reranker import RerankConfig, Reranker
from researchflow.retrieval.reranker_worker import Worker
from researchflow.retrieval.sparse import SparseSnapshot
from researchflow.retrieval.search_modes import SearchModes
from researchflow.retrieval.evidence import LibraryTools, SearchLibraryRequest
from researchflow.retrieval.index import SearchOptions
from researchflow.tests.test_embedding import chunk
from researchflow.tests import test_vector_index as index_fixtures

vectors = index_fixtures.vectors
env = index_fixtures.env


class SparseFixture:
    limits = QdrantLimits()

    def __init__(self):
        self.config = None
        self.points = {}
        self.drop = False
        self.forge = False
        self.empty = False
        self.requests = []

    async def request(self, method, path, body=None, **kwargs):
        self.requests.append((method, path, copy.deepcopy(body)))
        if method == "GET":
            return (
                {"config": {"metadata": self.config["metadata"], "params": self.config}}
                if self.config
                else None
            )
        if method == "PUT":
            self.config = copy.deepcopy(body)
            return True
        points = [
            p
            for p in copy.deepcopy(self.points).values()
            if all(
                p["payload"].get(f["key"]) == f["match"]["value"]
                for f in body["filter"]["must"]
            )
        ][: body["limit"]]
        if self.forge and points:
            points[0]["payload"]["library_id"] = "other"
        return {"points": [] if self.empty else [{**p, "score": 3.0} for p in points]}

    async def mutate(self, collection, suffix, body, **kwargs):
        rows = body["points"][:-1] if self.drop else body["points"]
        self.points.update({p["id"]: copy.deepcopy(p) for p in rows})

    async def point_ids(self, collection, scope):
        return set(self.points)


@pytest.mark.asyncio
async def test_sparse_filter_is_applied_before_topk_and_forged_filter_hit_rejected():
    rest = SparseFixture()
    sparse = SparseSnapshot((chunk("one"),), rest)
    await sparse.build()
    result = await sparse.search("one", options=SearchOptions(page_number=999))
    assert not result.items
    assert {"key": "page_number", "match": {"value": 999}} in rest.requests[-1][2][
        "filter"
    ]["must"]
    original = rest.request

    async def ignore_filter(method, path, body=None, **kwargs):
        if method == "POST":
            body = copy.deepcopy(body)
            body["filter"]["must"] = body["filter"]["must"][:3]
        return await original(method, path, body, **kwargs)

    rest.request = ignore_filter
    with pytest.raises(IndexFailure, match="filter_mismatch"):
        await sparse.search("one", options=SearchOptions(page_number=999))


@pytest.mark.parametrize("mode", ["dense", "hybrid", "reranked"])
@pytest.mark.asyncio
async def test_library_search_modes_share_scope_and_read_only_database(env, mode):
    library, profile, server, rest, index, query = env
    await index.sync_document("a" * 64, vectors(library, profile))
    sparse_rest = SparseFixture()
    await SparseSnapshot(await index.snapshot_chunks(), sparse_rest).build()
    closed = []

    class FakeReranker:
        profile = SimpleNamespace(fingerprint="f" * 64)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            closed.append(True)

        async def rank(self, question, chunks):
            return tuple(SimpleNamespace(chunk=c, rerank_score=-2.5) for c in chunks)

    async def embed_query(text):
        return query

    tools = LibraryTools(
        "fixture",
        profile,
        embed_query,
        index,
        advanced_search=SearchModes(index, sparse_rest, reranker_factory=FakeReranker),
    )
    before_sparse = len(sparse_rest.requests)
    before_dense = len(server.requests)
    result = await tools.search_library(
        SearchLibraryRequest(
            library_id="fixture", query="synthetic", mode=mode, page_number=1
        )
    )
    assert result.status == "found" and all(
        e.chunk.page_number == 1 for e in result.evidence
    )
    assert result.retrieval_mode == mode
    for evidence in result.evidence:
        if mode == "dense":
            assert evidence.method == "dense_cosine" and evidence.ranking_scores is None
        else:
            assert evidence.ranking_scores.sparse_bm25_score == 3.0
            assert evidence.ranking_scores.rrf_score > 0
            assert evidence.score == (
                -2.5 if mode == "reranked" else evidence.ranking_scores.rrf_score
            )
    assert bool(closed) == (mode == "reranked")
    assert all(
        m not in ("PUT", "DELETE") for m, *_ in sparse_rest.requests[before_sparse:]
    )
    assert all(m not in ("PUT", "DELETE") for m, *_ in server.requests[before_dense:])
    empty = await tools.search_library(
        SearchLibraryRequest(
            library_id="fixture", query="x", mode=mode, page_number=999
        )
    )
    assert empty.status == "no_evidence"


@pytest.mark.asyncio
async def test_mode_search_never_builds_missing_sparse_snapshot(env):
    library, profile, server, rest, index, query = env
    await index.sync_document("a" * 64, vectors(library, profile))
    sparse_rest = SparseFixture()
    with pytest.raises(IndexFailure, match="collection_mismatch"):
        await SearchModes(index, sparse_rest)(
            SearchLibraryRequest(library_id="fixture", query="x", mode="hybrid"), query
        )
    assert all(method == "GET" for method, *_ in sparse_rest.requests)


@pytest.mark.asyncio
async def test_sparse_snapshot_idempotent_and_distinct_score_scale():
    rest = SparseFixture()
    index = SparseSnapshot((chunk("one candidate"), chunk("second candidate")), rest)
    await index.build()
    await index.build()
    assert len(rest.points) == 2
    result = await index.search("candidate")
    assert result.source == "sparse" and result.items[0].score == 3.0
    rest.empty = True
    assert not (await index.search("candidate")).items


@pytest.mark.asyncio
async def test_partial_sparse_snapshot_cannot_be_queried_then_can_resume():
    rest = SparseFixture()
    rest.drop = True
    index = SparseSnapshot((chunk("one"), chunk("two")), rest)
    with pytest.raises(IndexFailure, match="incomplete"):
        await index.build()
    with pytest.raises(IndexFailure, match="incomplete"):
        await index.search("one")
    rest.drop = False
    await index.build()
    assert len((await index.search("one")).items) == 2


@pytest.mark.asyncio
async def test_sparse_config_or_scope_mismatch_rejected():
    rest = SparseFixture()
    index = SparseSnapshot((chunk(),), rest)
    await index.build()
    rest.forge = True
    with pytest.raises(IndexFailure, match="evidence_mismatch"):
        await index.search("query")
    rest.config["metadata"]["library_id"] = "wrong"
    with pytest.raises(IndexFailure, match="collection_mismatch"):
        await index.build()


@pytest.mark.asyncio
async def test_current_snapshot_reads_and_missing_point_failure(env):
    library, profile, server, rest, index, query = env
    await index.sync_document("a" * 64, vectors(library, profile))
    chunks = await index.snapshot_chunks()
    assert len(chunks) == len(library.read("a" * 64).artifact.chunks)
    sparse = SparseSnapshot(chunks, SparseFixture())
    retriever = HybridRetriever(index, sparse)
    library.delete("a" * 64)
    with pytest.raises(IndexFailure, match="manifest_stale"):
        await retriever.compare("query", query, Reranker())


@pytest.mark.asyncio
async def test_snapshot_rejects_unindexed_missing_point(env):
    library, profile, server, rest, index, query = env
    await index.sync_document("a" * 64, vectors(library, profile))
    server.collections[index.collection]["points"].popitem()
    with pytest.raises(IndexFailure, match="snapshot_incomplete"):
        await index.snapshot_chunks()


def test_pair_count_does_not_load_weights_and_overflow_is_rejected(tmp_path):
    worker = Worker(RerankConfig(model_dir=tmp_path))
    worker.verify = lambda: None
    worker.tokenizer = SimpleNamespace(
        encode=lambda *args, **kwargs: SimpleNamespace(ids=list(range(513)))
    )
    assert worker.dispatch("count", ("query", "passage"))["tokens"] == 513
    with pytest.raises(IndexFailure, match="pair_token_limit"):
        worker.dispatch("score", ("query", "passage"))
    assert worker.model is None


def test_missing_approved_weights_is_an_explicit_error(tmp_path):
    with pytest.raises(IndexFailure, match="model_file_mismatch"):
        Worker(RerankConfig(model_dir=tmp_path)).dispatch("count", ("query", "passage"))


@pytest.mark.asyncio
async def test_all_pairs_preflight_before_first_score():
    model = Reranker()
    calls = []

    async def request(op, texts=()):
        calls.append(op)
        return {"tokens": 513 if "long" in texts[1] else 10}

    model._request = request
    with pytest.raises(IndexFailure, match="pair_token_limit"):
        await model.rank("query", (chunk("short"), chunk("long")))
    assert calls == ["count", "count"]


@pytest.mark.parametrize("score", [math.nan, math.inf, True])
@pytest.mark.asyncio
async def test_nonfinite_model_output_cannot_become_ranked_result(score):
    model = Reranker()

    async def request(op, texts=()):
        return {"tokens": 10} if op == "count" else {"score": score}

    model._request = request
    with pytest.raises(IndexFailure, match="invalid_score"):
        await model.rank("query", (chunk(),))


@pytest.mark.asyncio
async def test_score_ties_have_stable_chunk_order():
    model = Reranker()

    async def request(op, texts=()):
        return {"tokens": 10} if op == "count" else {"score": -4.0}

    model._request = request
    rows = await model.rank("query", (chunk("one"), chunk("two")))
    assert [r.chunk.chunk_id for r in rows] == sorted(r.chunk.chunk_id for r in rows)
    assert all(r.rerank_score == -4.0 for r in rows)


@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.asyncio
async def test_native_timeout_or_cancellation_reaps_owned_worker(cancel):
    model = Reranker(RerankConfig(request_seconds=0.05 if not cancel else 30))
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-u",
        "-c",
        "import sys,time; sys.stdin.readline(); time.sleep(30)",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )
    model._process = process
    if cancel:
        task = asyncio.create_task(model._request("info"))
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        with pytest.raises(TimeoutError):
            await model._request("info")
    assert process.returncode is not None and model._process is None


@pytest.mark.asyncio
async def test_sparse_total_deadline_is_enforced():
    rest = SparseFixture()
    rest.limits = QdrantLimits(operation_seconds=0.02)

    async def slow(*args, **kwargs):
        await asyncio.sleep(10)

    rest.request = slow
    snapshot = SparseSnapshot((chunk(),), rest)
    with pytest.raises(IndexFailure, match="sparse_operation_timeout"):
        await snapshot.build()


@pytest.mark.asyncio
async def test_comparison_deadline_covers_integrity_reads():
    async def slow():
        await asyncio.sleep(10)

    dense = SimpleNamespace(
        library=SimpleNamespace(library_id="fixture"), snapshot_chunks=slow
    )
    sparse = SparseSnapshot((chunk(),), SparseFixture())
    with pytest.raises(IndexFailure, match="hybrid_operation_timeout"):
        await HybridRetriever(dense, sparse).compare(
            "query", None, Reranker(), seconds=0.02
        )


@pytest.mark.asyncio
async def test_changed_sparse_parameters_cannot_reuse_original_fingerprint():
    rest = SparseFixture()
    snapshot = SparseSnapshot((chunk(),), rest)
    snapshot.settings["options"]["b"] = 0.1
    with pytest.raises(IndexFailure, match="configuration_changed"):
        await snapshot.build()
    assert not rest.points and rest.config is None
