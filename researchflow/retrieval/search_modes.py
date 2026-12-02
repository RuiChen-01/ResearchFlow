"""Read-only hybrid tool adapter over an already built current sparse snapshot."""

from collections.abc import Callable

from researchflow.retrieval.embedding import QueryEmbeddingResult
from researchflow.retrieval.evidence import (
    FullTextEvidence,
    LibrarySearchResult,
    RetrievalScores,
    SearchLibraryRequest,
    evidence_id,
    quote_candidates,
)
from researchflow.retrieval.fusion import (
    FusionConfig,
    RankedChunk,
    SourceRanking,
    fuse_rankings,
)
from researchflow.retrieval.index import SearchOptions, VectorIndex
from researchflow.retrieval.qdrant import IndexFailure, QdrantRest
from researchflow.retrieval.reranker import Reranker
from researchflow.retrieval.sparse import SparseSnapshot, corpus_fingerprint


class SearchModes:
    def __init__(
        self,
        dense: VectorIndex,
        rest: QdrantRest,
        *,
        reranker_factory: Callable[[], Reranker] = Reranker,
    ) -> None:
        self.dense, self.rest, self.reranker_factory = dense, rest, reranker_factory

    async def __call__(
        self, request: SearchLibraryRequest, query: QueryEmbeddingResult
    ) -> LibrarySearchResult:
        if request.library_id != self.dense.library.library_id:
            raise IndexFailure("library_not_allowed")
        if request.mode not in ("hybrid", "reranked"):
            raise IndexFailure("retrieval_mode_unavailable")
        chunks = await self.dense.snapshot_chunks()
        if not chunks:
            return LibrarySearchResult(
                status="no_evidence",
                library_id=request.library_id,
                retrieval_mode=request.mode,
            )
        sparse = SparseSnapshot(chunks, self.rest)
        # Search verifies the existing snapshot. Never build or repair it here.
        options = SearchOptions(
            **request.model_dump(exclude={"library_id", "query", "mode", "limit"}),
            limit=20,
        )
        dense_hits = await self.dense.search(query, options)
        dense_rank = SourceRanking(
            source="dense",
            library_id=request.library_id,
            snapshot_fingerprint=sparse.snapshot,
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
        sparse_rank = await sparse.search(request.query, limit=20, options=options)
        fusion = fuse_rankings((dense_rank, sparse_rank), FusionConfig(limit=20))
        by_id = {c.chunk_id: c for c in chunks}
        rerank_scores, reranker_profile = {}, None
        if request.mode == "reranked" and fusion.items:
            async with self.reranker_factory() as reranker:
                rows = await reranker.rank(
                    request.query, tuple(by_id[i.chunk_id] for i in fusion.items)
                )
                if {r.chunk.chunk_id for r in rows} != {
                    i.chunk_id for i in fusion.items
                } or len(rows) != len(fusion.items):
                    raise IndexFailure("reranker_candidate_mismatch")
                rerank_scores = {r.chunk.chunk_id: r.rerank_score for r in rows}
                assert reranker.profile is not None
                reranker_profile = reranker.profile.fingerprint
        ordered = list(fusion.items)
        if request.mode == "reranked":
            ordered.sort(key=lambda i: (-rerank_scores[i.chunk_id], i.chunk_id))
        if corpus_fingerprint(await self.dense.snapshot_chunks()) != sparse.snapshot:
            raise IndexFailure("retrieval_snapshot_changed")
        evidence = []
        for row in ordered[: request.limit]:
            chunk = by_id[row.chunk_id]
            contributions = {c.source: c.source_score for c in row.contributions}
            method = "rrf" if request.mode == "hybrid" else "cross_encoder_logit"
            evidence.append(
                FullTextEvidence(
                    evidence_id=evidence_id(chunk, self.dense.profile),
                    profile_fingerprint=self.dense.profile.fingerprint,
                    chunk=chunk,
                    score=row.rrf_score
                    if method == "rrf"
                    else rerank_scores[row.chunk_id],
                    method=method,
                    quote_candidates=quote_candidates(chunk.text),
                    ranking_scores=RetrievalScores(
                        dense_cosine=contributions.get("dense"),
                        sparse_bm25_score=contributions.get("sparse"),
                        rrf_score=row.rrf_score,
                        cross_encoder_logit=rerank_scores.get(row.chunk_id),
                        dense_profile=self.dense.profile.fingerprint,
                        sparse_profile=sparse.retriever,
                        reranker_profile=reranker_profile,
                    ),
                )
            )
        return LibrarySearchResult(
            status="found" if evidence else "no_evidence",
            library_id=request.library_id,
            evidence=tuple(evidence),
            retrieval_mode=request.mode,
            snapshot_fingerprint=sparse.snapshot,
        )
