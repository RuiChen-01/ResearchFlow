"""Synthetic collector boundary faults; no GPU, database or real human labels."""

import asyncio
import json

import pytest

from researchflow.evaluation import retrieval_collector as collector
from researchflow.tests.test_embedding import profile
from researchflow.tests.test_rag_benchmark import dataset


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def inputs(tmp_path, **updates):
    metadata = tmp_path / "metadata.json"
    write(metadata, {"scope": "synthetic fixture only"})
    raw = dataset().model_dump(mode="json")
    raw["metadata_snapshot_path"] = str(metadata)
    raw["metadata_snapshot_sha256"] = collector._hash(metadata)
    dataset_path = tmp_path / "dataset.json"
    write(dataset_path, raw)
    protocol = dict(
        schema_version=1,
        status="executable_retrieval_only",
        scope="one_query_smoke_not_formal_matrix",
        dataset_sha256=collector._hash(dataset_path),
        corpus_fingerprint=raw["corpus_fingerprint"],
        metadata_snapshot_sha256=raw["metadata_snapshot_sha256"],
        library_id=raw["library_id"],
        library_root=str(tmp_path / "library"),
        index_root=str(tmp_path / "index"),
        embedding_profile=profile().model_dump(mode="json"),
        bge={},
        reranker={},
        reranker_identity={
            "model_id": "synthetic",
            "revision": "1" * 40,
            "weights_sha256": "1" * 64,
            "tokenizer_sha256": "2" * 64,
            "max_tokens": 512,
            "dtype": "float16",
            "device": "cuda:0",
            "score_kind": "synthetic",
        },
        case_ids=["R01"],
        top_k=5,
        query_seconds=1.0,
        attempt_seconds=5.0,
        cleanup_seconds=1.0,
        source_hashes={
            p.relative_to(collector.ROOT).as_posix(): collector._hash(p)
            for p in (collector.ROOT / "researchflow").rglob("*.py")
            if "tests" not in p.relative_to(collector.ROOT).parts
        },
    )
    protocol.update(updates)
    protocol_path = tmp_path / "protocol.json"
    write(protocol_path, protocol)
    return dataset_path, protocol_path


def comparison(data, protocol):
    first = data.chunks[0]
    row = {
        "chunk_id": first.chunk_id,
        "document_id": first.document_id,
        "document_revision": first.document_revision,
        "page_number": first.page_number,
    }
    return {
        "library_id": data.library_id,
        "snapshot_fingerprint": data.corpus_fingerprint,
        "top_k": 5,
        "candidate_limit_per_retriever": 20,
        "dense_profile": protocol.embedding_profile.fingerprint,
        "seconds": {name: 0.1 for name in collector.TIMERS.values()},
        **{method: [dict(row)] for method in collector.METHODS},
    }


def test_load_inputs_binds_dataset_metadata_source_and_selects_known_case(tmp_path):
    paths = inputs(tmp_path)
    data, protocol, checksum, _ = collector.load_inputs(*paths)
    assert len(data.retrieval) == 15 and protocol.case_ids == ("R01",)
    assert checksum == collector._hash(paths[0])
    write(tmp_path / "metadata.json", {"changed": True})
    with pytest.raises(ValueError, match="metadata snapshot changed"):
        collector.load_inputs(*paths)


@pytest.mark.parametrize(
    "updates",
    [
        {"dataset_sha256": "0" * 64},
        {"case_ids": ["missing"]},
        {"scope": "retrieval_matrix"},
        {"source_hashes": {}},
        {"case_ids": ["R01", "R01"]},
        {"attempt_seconds": 1.0, "cleanup_seconds": 2.0},
        {"query_seconds": True},
        {"reranker_identity": {"max_tokens": 512}},
    ],
)
def test_preflight_rejects_incomplete_or_inconsistent_protocol(tmp_path, updates):
    with pytest.raises(ValueError):
        collector.load_inputs(*inputs(tmp_path, **updates))


def test_source_drift_and_path_traversal_rejected_before_resource_start(tmp_path):
    paths = inputs(tmp_path)
    raw = json.loads(paths[1].read_bytes())
    raw["source_hashes"]["researchflow/evaluation/retrieval_collector.py"] = "0" * 64
    write(paths[1], raw)
    with pytest.raises(ValueError, match="source binding changed"):
        collector.load_inputs(*paths)
    raw["source_hashes"]["researchflow/evaluation/retrieval_collector.py"] = (
        collector._hash(
            collector.ROOT / "researchflow/evaluation/retrieval_collector.py"
        )
    )
    raw["source_hashes"]["../outside.py"] = "a" * 64
    write(paths[1], raw)
    with pytest.raises(ValueError, match="source binding changed"):
        collector.load_inputs(*paths)


@pytest.mark.parametrize(
    "change", ["foreign_chunk", "wrong_page", "duplicate", "profile", "nonfinite_time"]
)
def test_observed_rankings_reject_foreign_or_invalid_data(tmp_path, change):
    data, protocol, checksum, _ = collector.load_inputs(*inputs(tmp_path))
    report = comparison(data, protocol)
    if change == "foreign_chunk":
        report["dense"][0]["chunk_id"] = "0" * 64
    elif change == "wrong_page":
        report["dense"][0]["page_number"] = 99
    elif change == "duplicate":
        report["dense"] *= 2
    elif change == "profile":
        report["dense_profile"] = "0" * 64
    else:
        report["seconds"]["dense_search"] = float("nan")
    with pytest.raises(ValueError):
        collector.ranking_rows(report, data, checksum, "R01", protocol)


class Resource:
    def __init__(self, fail=False):
        self.closed = False
        self.fail = fail

    async def aclose(self):
        self.closed = True
        if self.fail:
            raise RuntimeError("synthetic cleanup failure")


@pytest.mark.asyncio
async def test_success_publishes_four_cells_only_after_final_verification(
    tmp_path, monkeypatch
):
    paths = inputs(tmp_path)
    resource = Resource()

    async def work(data, protocol, checksum, output, result, resources):
        resources.append(resource)
        result["pending_rankings"] = collector.ranking_rows(
            comparison(data, protocol), data, checksum, "R01", protocol
        )
        result["corpus_and_sources_postflight_verified"] = True

    monkeypatch.setattr(collector, "_work", work)
    output = tmp_path / "success"
    result = await collector.collect(*paths, output)
    assert result["status"] == "succeeded" and len(result["rankings"]) == 4
    assert result["pending_rankings"] == [] and resource.closed
    assert result["cleanup_completed"] and result["quality_metrics"] is None
    assert result["timings"]["attempt_total"] >= result["timings"]["cleanup"]
    with pytest.raises(FileExistsError):
        await collector.collect(*paths, output)


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", ["exception", "unverified"])
async def test_partial_results_quarantined_when_work_or_final_check_fails(
    tmp_path, monkeypatch, fail
):
    paths = inputs(tmp_path)
    resource = Resource()

    async def work(data, protocol, checksum, output, result, resources):
        resources.append(resource)
        result["pending_rankings"] = collector.ranking_rows(
            comparison(data, protocol), data, checksum, "R01", protocol
        )
        if fail == "exception":
            raise RuntimeError("synthetic pipeline failure")

    monkeypatch.setattr(collector, "_work", work)
    output = tmp_path / "failed"
    result = await collector.collect(*paths, output)
    assert result["status"] == "failed" and result["rankings"] == []
    assert len(result["pending_rankings"]) == 4 and resource.closed
    assert json.loads((output / "rankings.json").read_bytes()) == result


@pytest.mark.asyncio
async def test_deadline_cancels_work_then_closes_resource_and_records_failure(
    tmp_path, monkeypatch
):
    paths = inputs(tmp_path, attempt_seconds=0.1, cleanup_seconds=0.05)
    resource = Resource()

    async def work(data, protocol, checksum, output, result, resources):
        resources.append(resource)
        await asyncio.sleep(10)

    monkeypatch.setattr(collector, "_work", work)
    result = await collector.collect(*paths, tmp_path / "timeout")
    assert result["status"] == "failed" and result["error_type"] == "TimeoutError"
    assert resource.closed and result["cleanup_completed"] and result["rankings"] == []


@pytest.mark.asyncio
async def test_external_cancellation_is_recorded_and_propagated_after_cleanup(
    tmp_path, monkeypatch
):
    paths = inputs(tmp_path)
    resource = Resource()
    entered = asyncio.Event()

    async def work(data, protocol, checksum, output, result, resources):
        resources.append(resource)
        entered.set()
        await asyncio.sleep(10)

    monkeypatch.setattr(collector, "_work", work)
    output = tmp_path / "cancelled"
    task = asyncio.create_task(collector.collect(*paths, output))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    result = json.loads((output / "rankings.json").read_bytes())
    assert (
        result["status"] == "cancelled"
        and result["cleanup_completed"]
        and resource.closed
    )


@pytest.mark.asyncio
async def test_cleanup_failure_still_attempts_other_resources_and_is_not_success(
    tmp_path, monkeypatch
):
    paths = inputs(tmp_path)
    first, last = Resource(), Resource(fail=True)

    async def work(data, protocol, checksum, output, result, resources):
        resources.extend([first, last])
        result["corpus_and_sources_postflight_verified"] = True

    monkeypatch.setattr(collector, "_work", work)
    result = await collector.collect(*paths, tmp_path / "cleanup")
    assert result["status"] == "failed_cleanup" and not result["cleanup_completed"]
    assert (
        first.closed
        and last.closed
        and result["cleanup_error_types"] == ["RuntimeError"]
    )


@pytest.mark.asyncio
async def test_bad_bindings_do_not_create_output_or_start_worker(tmp_path, monkeypatch):
    paths = inputs(tmp_path, dataset_sha256="0" * 64)

    async def never_run(*args):
        pytest.fail("bad bindings must be rejected before runtime")

    monkeypatch.setattr(collector, "_work", never_run)
    output = tmp_path / "bad"
    with pytest.raises(ValueError):
        await collector.collect(*paths, output)
    assert not output.exists()


@pytest.mark.asyncio
async def test_input_mutation_at_postflight_quarantines_completed_observations(
    tmp_path, monkeypatch
):
    paths = inputs(tmp_path)

    async def work(data, protocol, checksum, output, result, resources):
        result["pending_rankings"] = collector.ranking_rows(
            comparison(data, protocol), data, checksum, "R01", protocol
        )
        result["corpus_and_sources_postflight_verified"] = True
        write(tmp_path / "metadata.json", {"synthetic_mutation": True})

    monkeypatch.setattr(collector, "_work", work)
    result = await collector.collect(*paths, tmp_path / "mutated")
    assert result["status"] == "failed" and result["rankings"] == []
    assert len(result["pending_rankings"]) == 4
    assert result["failed_phase"] == "input_postflight"
    assert not result["final_bindings_verified"]
