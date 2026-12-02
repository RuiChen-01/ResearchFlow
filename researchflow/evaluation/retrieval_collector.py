"""Pinned read-only retrieval collection; model rankings never become human labels."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import time
from typing import Literal

from pydantic import Field, model_validator

from researchflow.evaluation.rag_benchmark import (
    BenchmarkDataset,
    Digest,
    METHODS,
    Name,
    Ranking,
)
from researchflow.evaluation.review import read_bound
from researchflow.retrieval.bge import BgeBackend, BgeConfig
from researchflow.retrieval.chunking import Model
from researchflow.retrieval.embedding import (
    EmbeddingLimits,
    EmbeddingPipeline,
    EmbeddingProfile,
)
from researchflow.retrieval.hybrid import HybridRetriever
from researchflow.retrieval.index import VectorIndex
from researchflow.retrieval.library import LocalLibrary
from researchflow.retrieval.qdrant import QdrantRest
from researchflow.retrieval.reranker import Reranker, RerankConfig
from researchflow.retrieval.sparse import SparseSnapshot, corpus_fingerprint

ROOT = Path(__file__).resolve().parents[2]
TIMERS = dict(
    zip(METHODS, ("dense_search", "sparse_search", "rrf_only", "reranker"), strict=True)
)


class RetrievalProtocol(Model):
    schema_version: int = Field(strict=True, ge=1, le=1)
    status: Literal["executable_retrieval_only"]
    scope: Literal["one_query_smoke_not_formal_matrix", "retrieval_matrix"]
    dataset_sha256: Digest
    corpus_fingerprint: Digest
    metadata_snapshot_sha256: Digest
    library_id: Name
    library_root: Path
    index_root: Path
    embedding_profile: EmbeddingProfile
    bge: BgeConfig
    reranker: RerankConfig
    reranker_identity: dict = Field(min_length=1, max_length=20)
    case_ids: tuple[Name, ...] = Field(min_length=1, max_length=100)
    top_k: Literal[5]
    query_seconds: float = Field(strict=True, gt=0, le=600, allow_inf_nan=False)
    attempt_seconds: float = Field(strict=True, gt=0, le=3600, allow_inf_nan=False)
    cleanup_seconds: float = Field(strict=True, gt=0, le=30, allow_inf_nan=False)
    source_hashes: dict[str, Digest] = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def coherent(self):
        if (
            len(set(self.case_ids)) != len(self.case_ids)
            or self.attempt_seconds <= self.cleanup_seconds
        ):
            raise ValueError("invalid case list or deadline reservation")
        if (
            self.scope == "one_query_smoke_not_formal_matrix"
            and len(self.case_ids) != 1
        ):
            raise ValueError("smoke protocol needs exactly one case")
        required = {
            "model_id",
            "revision",
            "weights_sha256",
            "tokenizer_sha256",
            "max_tokens",
            "dtype",
            "device",
            "score_kind",
        }
        if set(self.reranker_identity) != required:
            raise ValueError(
                "full reranker identity required; runtime is observed separately"
            )
        if self.reranker_identity["max_tokens"] != self.reranker.max_tokens:
            raise ValueError("reranker token limit mismatch")
        if self.bge.max_tokens != self.embedding_profile.max_tokens:
            raise ValueError("embedding token limit mismatch")
        if not self.library_root.is_absolute() or not self.index_root.is_absolute():
            raise ValueError("explicit absolute corpus roots required")
        return self


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sources(protocol: RetrievalProtocol, root: Path = ROOT) -> None:
    root = root.resolve()
    required = {
        p.relative_to(root).as_posix()
        for p in (root / "researchflow").rglob("*.py")
        if "tests" not in p.relative_to(root).parts
    }
    required.add("researchflow/evaluation/retrieval_collector.py")
    if not required.issubset(protocol.source_hashes):
        raise ValueError("retrieval source coverage incomplete")
    for relative, expected in protocol.source_hashes.items():
        target = (root / relative).resolve()
        if (
            Path(relative).is_absolute()
            or not target.is_relative_to(root)
            or not target.is_file()
            or _hash(target) != expected
        ):
            raise ValueError("retrieval source binding changed")


def load_inputs(dataset_path: Path, protocol_path: Path):
    raw, dataset_sha = read_bound(dataset_path)
    dataset = BenchmarkDataset.model_validate(raw)
    raw_protocol, protocol_sha = read_bound(protocol_path)
    protocol = RetrievalProtocol.model_validate(raw_protocol)
    if (
        dataset_sha,
        dataset.corpus_fingerprint,
        dataset.library_id,
        dataset.metadata_snapshot_sha256,
    ) != (
        protocol.dataset_sha256,
        protocol.corpus_fingerprint,
        protocol.library_id,
        protocol.metadata_snapshot_sha256,
    ):
        raise ValueError("dataset/protocol binding mismatch")
    _, metadata_sha = read_bound(Path(dataset.metadata_snapshot_path))
    if metadata_sha != dataset.metadata_snapshot_sha256:
        raise ValueError("metadata snapshot changed")
    case_ids = {c.case_id for c in dataset.retrieval}
    if not set(protocol.case_ids).issubset(case_ids):
        raise ValueError("unknown collection case")
    if protocol.scope == "retrieval_matrix" and set(protocol.case_ids) != case_ids:
        raise ValueError("formal matrix must include every frozen query")
    verify_sources(protocol)
    return dataset, protocol, dataset_sha, protocol_sha


def _write(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def ranking_rows(
    report: dict,
    dataset: BenchmarkDataset,
    dataset_sha: str,
    case_id: str,
    protocol: RetrievalProtocol,
) -> list[dict]:
    if (
        report["library_id"] != dataset.library_id
        or report["snapshot_fingerprint"] != dataset.corpus_fingerprint
        or report["top_k"] != protocol.top_k
        or report["candidate_limit_per_retriever"] != 20
        or report["dense_profile"] != protocol.embedding_profile.fingerprint
    ):
        raise ValueError("observed comparison scope mismatch")
    known = {c.chunk_id: c for c in dataset.chunks}
    rows = []
    for method in METHODS:
        observed = report[method]
        if len(observed) > protocol.top_k:
            raise ValueError("observed ranking exceeds frozen top-k")
        for row in observed:
            chunk = known.get(row["chunk_id"])
            if chunk is None or (
                row["document_id"],
                row["document_revision"],
                row["page_number"],
            ) != (chunk.document_id, chunk.document_revision, chunk.page_number):
                raise ValueError("observed chunk identity mismatch")
        rows.append(
            Ranking(
                dataset_sha256=dataset_sha,
                corpus_fingerprint=dataset.corpus_fingerprint,
                case_id=case_id,
                method=method,
                status="ok",
                chunk_ids=tuple(r["chunk_id"] for r in observed),
                elapsed_seconds=report["seconds"][TIMERS[method]],
            ).model_dump(mode="json")
        )
    return rows


async def _work(dataset, protocol, dataset_sha, output, result, resources):
    result["phase"] = "corpus_preflight"
    rest = QdrantRest()
    resources.append(rest)
    index = VectorIndex(
        LocalLibrary(protocol.library_root, dataset.library_id),
        protocol.embedding_profile,
        protocol.index_root,
        rest,
    )
    chunks = await index.snapshot_chunks()
    if corpus_fingerprint(chunks) != dataset.corpus_fingerprint:
        raise ValueError("current corpus differs from frozen snapshot")
    sparse = SparseSnapshot(chunks, rest)
    await sparse.verify()  # Read-only: no collection build, sync or delete.
    result["corpus_preflight_verified"] = True
    cases = {c.case_id: c for c in dataset.retrieval}
    backend = BgeBackend(protocol.bge)
    resources.append(backend)
    stage = time.perf_counter()
    result["phase"] = "embedding_startup"
    await backend.__aenter__()
    if backend.profile != protocol.embedding_profile:
        raise ValueError("actual embedding profile changed")
    pipeline = EmbeddingPipeline(
        backend.profile, backend, EmbeddingLimits(call_timeout_seconds=60)
    )
    embeddings = {}
    for key in protocol.case_ids:
        started = time.perf_counter()
        result["phase"], result["current_case_id"] = "query_embedding", key
        embedding = await pipeline.embed_query(cases[key].query)
        if embedding.status != "embedded":
            raise ValueError("query embedding failed")
        embeddings[key] = embedding
        _write(
            output / f"{key}-query-vector-private.json",
            embedding.model_dump(mode="json"),
        )
        result["query_embedding_seconds"][key] = time.perf_counter() - started
        result["events"].append({"case_id": key, "phase": "query_embedded"})
        _write(output / "checkpoint.json", result)
    await backend.aclose()  # Release BGE GPU memory before loading the cross-encoder.
    result["timings"]["embedding_with_startup_and_close"] = time.perf_counter() - stage
    reranker = Reranker(protocol.reranker)
    resources.append(reranker)
    result["phase"], result["current_case_id"] = "reranker_startup", None
    await reranker.__aenter__()
    actual = reranker.profile.model_dump(mode="json")
    if any(actual.get(k) != v for k, v in protocol.reranker_identity.items()):
        raise ValueError("actual reranker identity changed")
    result["observed_reranker_profile"] = actual
    retriever = HybridRetriever(index, sparse)
    for key in protocol.case_ids:
        result["events"].append({"case_id": key, "phase": "comparison_started"})
        _write(output / "checkpoint.json", result)
        stage = time.perf_counter()
        result["phase"], result["current_case_id"] = "comparison", key
        report = await retriever.compare(
            cases[key].query,
            embeddings[key],
            reranker,
            limit=protocol.top_k,
            seconds=protocol.query_seconds,
        )
        if report["query"] != cases[key].query:
            raise ValueError("observed query changed")
        _write(output / f"{key}-comparison.json", report)
        rows = ranking_rows(report, dataset, dataset_sha, key, protocol)
        result["pending_rankings"].extend(rows)
        result["query_timings"].append(
            {
                "case_id": key,
                "comparison_wall_seconds": time.perf_counter() - stage,
                "stage_seconds": report["seconds"],
                "reranker_model_loaded_before": report["reranker_model_loaded_before"],
                "raw_sha256": _hash(output / f"{key}-comparison.json"),
            }
        )
        result["events"].append({"case_id": key, "phase": "comparison_completed"})
        _write(output / "checkpoint.json", result)
    result["phase"], result["current_case_id"] = "corpus_postflight", None
    if corpus_fingerprint(await index.snapshot_chunks()) != dataset.corpus_fingerprint:
        raise ValueError("corpus changed during collection")
    verify_sources(protocol)
    result["corpus_and_sources_postflight_verified"] = True


async def collect(dataset_path: Path, protocol_path: Path, output: Path) -> dict:
    started = time.perf_counter()
    dataset, protocol, dataset_sha, protocol_sha = load_inputs(
        dataset_path, protocol_path
    )
    output.mkdir(parents=True, exist_ok=False)
    result = {
        "schema_version": 1,
        "scope": protocol.scope,
        "dataset_sha256": dataset_sha,
        "protocol_sha256": protocol_sha,
        "corpus_fingerprint": dataset.corpus_fingerprint,
        "selected_case_ids": list(protocol.case_ids),
        "status": "running",
        "rankings": [],
        "pending_rankings": [],
        "events": [],
        "query_embedding_seconds": {},
        "query_timings": [],
        "timings": {"preflight": time.perf_counter() - started},
        "corpus_preflight_verified": False,
        "final_bindings_verified": False,
        "cleanup_completed": False,
        "error_type": None,
        "human_labels": None,
        "quality_metrics": None,
        "new_llm_calls": 0,
        "database_mutations": 0,
        "timing_scope": {
            "dense": "search+integrity",
            "sparse": "BM25+snapshot_verify",
            "hybrid": "RRF_arithmetic_only",
            "reranked": "cross_encoder_stage; first includes loading",
            "attempt": "preflight+startup+embedding+comparisons+final_verification+bounded_cleanup; cooperative asyncio deadline, not OS preemption; excludes final summary hashing/serialization",
        },
    }
    _write(output / "checkpoint.json", result)
    resources = []
    cancelled = False
    work_started = time.perf_counter()
    try:
        # Reserve bounded cleanup inside the overall attempt budget.
        remaining = (
            protocol.attempt_seconds
            - protocol.cleanup_seconds
            - (time.perf_counter() - started)
        )
        async with asyncio.timeout(max(0, remaining)):
            await _work(dataset, protocol, dataset_sha, output, result, resources)
        result["phase"], result["current_case_id"] = "input_postflight", None
        _, _, final_dataset_sha, final_protocol_sha = load_inputs(
            dataset_path, protocol_path
        )
        if (final_dataset_sha, final_protocol_sha) != (dataset_sha, protocol_sha):
            raise ValueError("input files changed during collection")
        if not result.get("corpus_and_sources_postflight_verified", False):
            raise ValueError("collection did not verify final bindings")
        result["final_bindings_verified"] = True
        result["rankings"] = result["pending_rankings"]
        result["pending_rankings"] = []
        result["status"] = "succeeded"
    except BaseException as error:
        if not isinstance(error, (Exception, asyncio.CancelledError)):
            raise
        result["status"] = (
            "cancelled" if isinstance(error, asyncio.CancelledError) else "failed"
        )
        result["error_type"] = type(error).__name__
        result["failed_phase"] = result.get("phase", "work_startup")
        result["failed_case_id"] = result.get("current_case_id")
        cancelled = isinstance(error, asyncio.CancelledError)
    finally:
        result["timings"]["work"] = time.perf_counter() - work_started
        cleanup_started = time.perf_counter()
        cleanup_errors = []
        try:
            budget = min(
                protocol.cleanup_seconds,
                max(0.001, protocol.attempt_seconds - (time.perf_counter() - started)),
            )
            async with asyncio.timeout(budget):
                for resource in reversed(resources):
                    try:
                        await resource.aclose()
                    except Exception as error:
                        cleanup_errors.append(type(error).__name__)
            result["cleanup_completed"] = not cleanup_errors
            if cleanup_errors:
                result["cleanup_error_types"] = cleanup_errors
                result["status"] = "failed_cleanup"
        except BaseException as error:
            result["cleanup_error_type"] = type(error).__name__
            result["status"] = "failed_cleanup"
            cancelled = cancelled or isinstance(error, asyncio.CancelledError)
        result["timings"]["cleanup"] = time.perf_counter() - cleanup_started
        result["timings"]["attempt_total"] = time.perf_counter() - started
        result["raw_artifact_sha256"] = {
            p.name: _hash(p)
            for p in output.glob("*.json")
            if p.name != "checkpoint.json"
        }
        _write(output / "rankings.json", result)
    if cancelled:
        raise asyncio.CancelledError()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = asyncio.run(collect(args.dataset, args.protocol, args.output))
    print(
        json.dumps(
            {
                "status": result["status"],
                "scope": result["scope"],
                "ranking_cells": len(result["rankings"]),
                "quarantined_cells": len(result["pending_rankings"]),
                "error_type": result["error_type"],
                "cleanup_completed": result["cleanup_completed"],
            }
        )
    )
    raise SystemExit(0 if result["status"] == "succeeded" else 1)


if __name__ == "__main__":
    main()
