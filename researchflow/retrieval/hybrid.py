"""Comparable bounded Dense/BM25/RRF/cross-encoder runs over one current snapshot."""

import asyncio
import time
from typing import Any

from researchflow.retrieval.fusion import (
    FusionConfig,
    RankedChunk,
    SourceRanking,
    fuse_rankings,
)
from researchflow.retrieval.embedding import QueryEmbeddingResult
from researchflow.retrieval.index import SearchOptions, VectorIndex
from researchflow.retrieval.qdrant import IndexFailure
from researchflow.retrieval.reranker import Reranker
from researchflow.retrieval.sparse import SparseSnapshot, corpus_fingerprint


class HybridRetriever:
    """Rank computation only; answer generation and relevance labels are separate."""

    def __init__(self, dense: VectorIndex, sparse: SparseSnapshot) -> None:
        if dense.library.library_id != sparse.library_id:
            raise ValueError("retrievers must share one library")
        self.dense, self.sparse = dense, sparse

    async def compare(
        self,
        query: str,
        embedding: QueryEmbeddingResult,
        reranker: Reranker,
        *,
        limit: int = 5,
        seconds: float = 300,
    ) -> dict[str, Any]:
        if not 0 < seconds <= 600:
            raise ValueError("bounded comparison deadline required")
        try:
            async with asyncio.timeout(seconds):
                return await self._compare(query, embedding, reranker, limit=limit)
        except TimeoutError:
            await reranker.aclose()
            raise IndexFailure("hybrid_operation_timeout") from None

    async def _compare(
        self,
        query: str,
        embedding: QueryEmbeddingResult,
        reranker: Reranker,
        *,
        limit: int = 5,
    ) -> dict[str, Any]:
        if (
            type(limit) is not int
            or not 1 <= limit <= 5
            or not query.strip()
            or len(query) > 1000
        ):
            raise ValueError("bounded query and output limit required")
        started = time.perf_counter()
        chunks = await self.dense.snapshot_chunks()
        if corpus_fingerprint(chunks) != self.sparse.snapshot:
            raise IndexFailure("sparse_snapshot_stale")
        by_id = {c.chunk_id: c for c in chunks}
        stage = time.perf_counter()
        dense_hits = await self.dense.search(embedding, SearchOptions(limit=20))
        dense_seconds = time.perf_counter() - stage
        dense_rank = SourceRanking(
            source="dense",
            library_id=self.sparse.library_id,
            snapshot_fingerprint=self.sparse.snapshot,
            retriever_fingerprint=self.dense.profile.fingerprint,
            items=tuple(
                RankedChunk(
                    document_id=h.chunk.document_id,
                    document_revision=h.chunk.document_revision,
                    chunk_id=h.chunk.chunk_id,
                    score=h.score,
                )
                for h in dense_hits
            ),
        )
        stage = time.perf_counter()
        sparse_rank = await self.sparse.search(query, limit=20)
        sparse_seconds = time.perf_counter() - stage
        stage = time.perf_counter()
        fusion = fuse_rankings((dense_rank, sparse_rank), FusionConfig(limit=20))
        fusion_seconds = time.perf_counter() - stage
        before = await reranker.inspect()
        stage = time.perf_counter()
        reranked = (
            await reranker.rank(query, tuple(by_id[c.chunk_id] for c in fusion.items))
            if fusion.items
            else ()
        )
        rerank_seconds = time.perf_counter() - stage
        after = await reranker.inspect()
        if (
            corpus_fingerprint(await self.dense.snapshot_chunks())
            != self.sparse.snapshot
        ):
            raise IndexFailure("retrieval_snapshot_changed")

        def row(chunk_id: str, key: str, score: float) -> dict:
            chunk = by_id[chunk_id]
            return {
                "chunk_id": chunk_id,
                "document_id": chunk.document_id,
                "document_revision": chunk.document_revision,
                "page_number": chunk.page_number,
                key: score,
            }

        assert reranker.profile is not None
        return {
            "query": query,
            "library_id": self.sparse.library_id,
            "snapshot_fingerprint": self.sparse.snapshot,
            "dense_profile": self.dense.profile.fingerprint,
            "sparse_profile": self.sparse.retriever,
            "reranker_profile": reranker.profile.model_dump(),
            "top_k": limit,
            "candidate_limit_per_retriever": 20,
            "rerank_candidate_count": len(fusion.items),
            "dense": [
                row(i.chunk_id, "dense_cosine", i.score)
                for i in dense_rank.items[:limit]
            ],
            "sparse": [
                row(i.chunk_id, "sparse_bm25_score", i.score)
                for i in sparse_rank.items[:limit]
            ],
            "hybrid": [
                row(i.chunk_id, "rrf_score", i.rrf_score) for i in fusion.items[:limit]
            ],
            "reranked": [
                row(i.chunk.chunk_id, "cross_encoder_logit", i.rerank_score)
                for i in reranked[:limit]
            ],
            "fusion_candidates": fusion.model_dump(mode="json"),
            "seconds": {
                "dense_search": dense_seconds,
                "sparse_search": sparse_seconds,
                "rrf_only": fusion_seconds,
                "reranker": rerank_seconds,
                "comparison_with_integrity_checks": time.perf_counter() - started,
            },
            "reranker_model_loaded_before": before["model_loaded"],
            "reranker_runtime_after": after,
            "relevance_labels": None,
            "quality_metrics": None,
            "scope": "retrieval_comparison_not_answer_quality_or_Gateway",
        }
