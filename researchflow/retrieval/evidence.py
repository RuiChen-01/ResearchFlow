"""Bounded full-text evidence tools, independent of generation or online metadata."""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Literal, Protocol

from pydantic import Field, model_validator

from researchflow.retrieval.chunking import Chunk, Model, digest
from researchflow.retrieval.embedding import EmbeddingProfile, QueryEmbeddingResult
from researchflow.retrieval.index import SearchHit, SearchOptions
from researchflow.retrieval.qdrant import IndexFailure


class SearchLibraryRequest(Model):
    library_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    query: str = Field(min_length=1, max_length=1000)
    limit: int = Field(default=5, strict=True, ge=1, le=5)
    document_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    document_revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    page_number: int | None = Field(default=None, strict=True, ge=1)
    mode: Literal["dense", "hybrid", "reranked"] = "dense"

    @model_validator(mode="after")
    def nonblank_query(self) -> "SearchLibraryRequest":
        if not self.query.strip():
            raise ValueError("query must contain text")
        return self


class EvidenceRequest(Model):
    library_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    evidence_id: str = Field(pattern=r"^ev_[0-9a-f]{64}$")
    document_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    document_revision: str = Field(pattern=r"^[0-9a-f]{64}$")
    chunk_id: str = Field(pattern=r"^[0-9a-f]{64}$")


def evidence_id(chunk: Chunk, profile: EmbeddingProfile) -> str:
    return "ev_" + digest(
        [
            "fulltext-evidence-v1",
            chunk.library_id,
            chunk.document_id,
            chunk.document_revision,
            chunk.chunk_id,
            profile.fingerprint,
        ]
    )


def quote_candidates(text: str) -> tuple[str, ...]:
    """Sample bounded, contiguous original spans; never normalize or synthesize quotes."""
    stride = max(1, (len(text) + 7) // 8)
    return tuple(
        text[start : start + 160]
        for start in range(0, len(text), stride)
        if len(text[start : start + 160].strip()) >= 8
    )[:8]


class RetrievalScores(Model):
    """Different scales remain named; none is a correctness probability."""

    dense_cosine: float | None = Field(default=None, allow_inf_nan=False)
    sparse_bm25_score: float | None = Field(default=None, allow_inf_nan=False)
    rrf_score: float = Field(gt=0, allow_inf_nan=False)
    cross_encoder_logit: float | None = Field(default=None, allow_inf_nan=False)
    dense_profile: str = Field(pattern=r"^[0-9a-f]{64}$")
    sparse_profile: str = Field(pattern=r"^[0-9a-f]{64}$")
    reranker_profile: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class FullTextEvidence(Model):
    evidence_id: str = Field(pattern=r"^ev_[0-9a-f]{64}$")
    profile_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    chunk: Chunk
    score: float | None = Field(default=None, allow_inf_nan=False)
    method: Literal["dense_cosine", "direct_lookup", "rrf", "cross_encoder_logit"]
    ranking_scores: RetrievalScores | None = None
    scope: Literal["local_pdf_chunk"] = "local_pdf_chunk"
    quote_candidates: tuple[str, ...] = Field(default=(), max_length=8)

    @model_validator(mode="after")
    def coherent_identity(self) -> "FullTextEvidence":
        expected = "ev_" + digest(
            [
                "fulltext-evidence-v1",
                self.chunk.library_id,
                self.chunk.document_id,
                self.chunk.document_revision,
                self.chunk.chunk_id,
                self.profile_fingerprint,
            ]
        )
        if self.evidence_id != expected:
            raise ValueError("evidence identity mismatch")
        if self.quote_candidates and self.quote_candidates != quote_candidates(
            self.chunk.text
        ):
            raise ValueError(
                "quote candidates must be exact deterministic source spans"
            )
        if (self.method != "direct_lookup") != (self.score is not None):
            raise ValueError("retrieval score/method mismatch")
        scores = self.ranking_scores
        if self.method in ("rrf", "cross_encoder_logit"):
            if scores is None or scores.dense_profile != self.profile_fingerprint:
                raise ValueError("ranked evidence needs consistent named scores")
            expected_score = (
                scores.rrf_score if self.method == "rrf" else scores.cross_encoder_logit
            )
            if self.score != expected_score:
                raise ValueError("primary score/method mismatch")
            if (scores.cross_encoder_logit is not None) != (
                scores.reranker_profile is not None
            ):
                raise ValueError("reranker score/profile mismatch")
        elif scores is not None:
            raise ValueError("named fusion scores require ranked evidence")
        return self


class LibrarySearchResult(Model):
    status: Literal["found", "no_evidence"]
    library_id: str
    evidence: tuple[FullTextEvidence, ...] = ()
    warnings: tuple[str, ...] = ()
    relevance_verified: Literal[False] = False
    retrieval_mode: Literal["dense", "hybrid", "reranked"] = "dense"
    snapshot_fingerprint: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def coherent(self) -> "LibrarySearchResult":
        if bool(self.evidence) != (self.status == "found") or len(self.evidence) > 5:
            raise ValueError("inconsistent search result")
        if len({e.evidence_id for e in self.evidence}) != len(self.evidence) or any(
            e.chunk.library_id != self.library_id for e in self.evidence
        ):
            raise ValueError("inconsistent evidence scope")
        expected_method = {
            "dense": "dense_cosine",
            "hybrid": "rrf",
            "reranked": "cross_encoder_logit",
        }[self.retrieval_mode]
        if any(e.method != expected_method for e in self.evidence):
            raise ValueError("inconsistent retrieval method")
        return self


class EvidenceIndex(Protocol):
    async def search(
        self, query: QueryEmbeddingResult, options: SearchOptions | None = None
    ) -> tuple[SearchHit, ...]: ...
    async def get_evidence(
        self, document_id: str, chunk_id: str, document_revision: str
    ) -> Chunk | None: ...


class LibraryTools:
    """Bind one configured library; no caller-chosen paths or database mutations."""

    def __init__(
        self,
        library_id: str,
        profile: EmbeddingProfile,
        embed_query: Callable[[str], Awaitable[QueryEmbeddingResult]],
        index: EvidenceIndex,
        *,
        seconds: float = 90,
        max_context_chars: int = 6000,
        max_response_bytes: int = 128000,
        advanced_search: Callable[
            [SearchLibraryRequest, QueryEmbeddingResult], Awaitable[LibrarySearchResult]
        ]
        | None = None,
    ) -> None:
        SearchLibraryRequest(library_id=library_id, query="validate")
        if (
            not 0 < seconds <= 120
            or not 1 <= max_context_chars <= 10000
            or not 1024 <= max_response_bytes <= 256000
        ):
            raise ValueError("bounded tool limits required")
        self.library_id, self.profile = library_id, profile
        self.embed_query, self.index = embed_query, index
        self.advanced_search = advanced_search
        self._search_gate = asyncio.Lock()
        self.seconds, self.max_context_chars, self.max_response_bytes = (
            seconds,
            max_context_chars,
            max_response_bytes,
        )

    def _scope(self, library_id: str) -> None:
        if library_id != self.library_id:
            raise IndexFailure("library_not_allowed")

    def _item(
        self,
        chunk: Chunk,
        score: float | None,
        method: Literal["dense_cosine", "direct_lookup"],
    ) -> FullTextEvidence:
        self._scope(chunk.library_id)
        return FullTextEvidence(
            evidence_id=evidence_id(chunk, self.profile),
            profile_fingerprint=self.profile.fingerprint,
            chunk=chunk,
            score=score,
            method=method,
            quote_candidates=quote_candidates(chunk.text),
        )

    async def search_library(
        self, request: SearchLibraryRequest
    ) -> LibrarySearchResult:
        self._scope(request.library_id)
        try:
            async with asyncio.timeout(self.seconds), self._search_gate:
                query = await self.embed_query(request.query)
                if query.status != "embedded" or query.profile != self.profile:
                    raise IndexFailure("query_embedding_failed")
                if request.mode == "dense":
                    hits = await self.index.search(
                        query,
                        SearchOptions(
                            **request.model_dump(
                                exclude={"library_id", "query", "mode"}
                            )
                        ),
                    )
                    candidates = tuple(
                        self._item(hit.chunk, hit.score, "dense_cosine") for hit in hits
                    )
                    snapshot = None
                else:
                    if self.advanced_search is None:
                        raise IndexFailure("retrieval_mode_unavailable")
                    result = await self.advanced_search(request, query)
                    if (
                        result.library_id != self.library_id
                        or result.retrieval_mode != request.mode
                    ):
                        raise IndexFailure("retrieval_scope_mismatch")
                    candidates, snapshot = result.evidence, result.snapshot_fingerprint
                if len(candidates) > request.limit:
                    raise IndexFailure("retrieval_result_limit")
                selected, chars, size = [], 0, 512
                for item in candidates:
                    self._scope(item.chunk.library_id)
                    if item.profile_fingerprint != self.profile.fingerprint:
                        raise IndexFailure("retrieval_profile_mismatch")
                    count = len(item.model_dump_json().encode())
                    if (
                        chars + len(item.chunk.text) > self.max_context_chars
                        or size + count > self.max_response_bytes
                    ):
                        break
                    selected.append(item)
                    chars += len(item.chunk.text)
                    size += count
                if candidates and not selected:
                    raise IndexFailure("evidence_context_budget_exceeded")
                return LibrarySearchResult(
                    status="found" if selected else "no_evidence",
                    library_id=self.library_id,
                    evidence=tuple(selected),
                    retrieval_mode=request.mode,
                    snapshot_fingerprint=snapshot,
                    warnings=("whole_chunks_excluded_by_context_budget",)
                    if len(selected) < len(candidates)
                    else (),
                )
        except TimeoutError:
            raise IndexFailure("library_tool_timeout") from None

    async def get_evidence(self, request: EvidenceRequest) -> FullTextEvidence:
        self._scope(request.library_id)
        try:
            async with asyncio.timeout(self.seconds):
                chunk = await self.index.get_evidence(
                    request.document_id, request.chunk_id, request.document_revision
                )
                if chunk is None:
                    raise IndexFailure("evidence_not_current")
                item = self._item(chunk, None, "direct_lookup")
                if item.evidence_id != request.evidence_id:
                    raise IndexFailure("evidence_id_mismatch")
                if len(item.model_dump_json().encode()) > self.max_response_bytes:
                    raise IndexFailure("evidence_context_budget_exceeded")
                return item
        except TimeoutError:
            raise IndexFailure("library_tool_timeout") from None
