"""Rank-only fusion with explicit corpus scope and separate source score scales."""

import math

from pydantic import Field, model_validator

from researchflow.retrieval.chunking import Model


class RankedChunk(Model):
    document_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    document_revision: str = Field(pattern=r"^[0-9a-f]{64}$")
    chunk_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    score: float = Field(strict=True, allow_inf_nan=False)


class SourceRanking(Model):
    """Ordered candidates from one retriever and one frozen corpus snapshot."""

    source: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")
    library_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    snapshot_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    retriever_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    items: tuple[RankedChunk, ...] = Field(default=(), max_length=100)

    @model_validator(mode="after")
    def unique_candidates(self) -> "SourceRanking":
        if len({item.chunk_id for item in self.items}) != len(self.items):
            raise ValueError("duplicate candidate within one source")
        return self


class RankContribution(Model):
    source: str
    rank: int = Field(strict=True, ge=1, le=100)
    source_score: float = Field(strict=True, allow_inf_nan=False)
    retriever_fingerprint: str


class FusedChunk(Model):
    document_id: str
    document_revision: str
    chunk_id: str
    rrf_score: float = Field(gt=0, allow_inf_nan=False)
    contributions: tuple[RankContribution, ...]


class FusionConfig(Model):
    k: int = Field(default=60, strict=True, ge=1, le=1000)
    limit: int = Field(default=20, strict=True, ge=1, le=100)


class FusionResult(Model):
    library_id: str
    snapshot_fingerprint: str
    method: str = "reciprocal_rank_fusion"
    k: int
    sources: tuple[str, ...]
    items: tuple[FusedChunk, ...]


def fuse_rankings(
    rankings: tuple[SourceRanking, ...], config: FusionConfig | None = None
) -> FusionResult:
    """Use one-based ranks, never raw scores; ties resolve by stable chunk ID."""
    config = config or FusionConfig()
    if not 1 <= len(rankings) <= 4:
        raise ValueError("one to four source rankings required")
    if len({r.source for r in rankings}) != len(rankings):
        raise ValueError("duplicate retrieval source")
    if len({(r.library_id, r.snapshot_fingerprint) for r in rankings}) != 1:
        raise ValueError("rankings must share a library and corpus snapshot")
    entries: dict[str, tuple[RankedChunk, list[RankContribution]]] = {}
    for ranking in sorted(rankings, key=lambda r: r.source):
        for rank, item in enumerate(ranking.items, 1):
            if item.chunk_id not in entries:
                entries[item.chunk_id] = (item, [])
            previous, contributions = entries[item.chunk_id]
            if (previous.document_id, previous.document_revision) != (
                item.document_id,
                item.document_revision,
            ):
                raise ValueError("same chunk ID has conflicting document identity")
            contributions.append(
                RankContribution(
                    source=ranking.source,
                    rank=rank,
                    source_score=item.score,
                    retriever_fingerprint=ranking.retriever_fingerprint,
                )
            )
    fused = [
        FusedChunk(
            document_id=item.document_id,
            document_revision=item.document_revision,
            chunk_id=item.chunk_id,
            rrf_score=math.fsum(1 / (config.k + c.rank) for c in contributions),
            contributions=tuple(contributions),
        )
        for item, contributions in entries.values()
    ]
    fused.sort(key=lambda item: (-item.rrf_score, item.chunk_id))
    first = rankings[0]
    return FusionResult(
        library_id=first.library_id,
        snapshot_fingerprint=first.snapshot_fingerprint,
        k=config.k,
        sources=tuple(sorted(r.source for r in rankings)),
        items=tuple(fused[: config.limit]),
    )
