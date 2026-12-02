"""Synthetic rankings test only; no sparse retrieval, model or quality benchmark."""

import math

import pytest
from pydantic import ValidationError

from researchflow.retrieval.fusion import (
    FusionConfig,
    RankedChunk,
    SourceRanking,
    fuse_rankings,
)


def item(key, score=0.5, **changes):
    return RankedChunk(
        document_id="a" * 64,
        document_revision="b" * 64,
        chunk_id=key * 64,
        score=score,
        **changes,
    )


def ranking(name, items=(), **changes):
    return SourceRanking.model_validate(
        {
            "source": name,
            "library_id": "fixture",
            "snapshot_fingerprint": "c" * 64,
            "retriever_fingerprint": "d" * 64,
            "items": items,
            **changes,
        }
    )


def test_formula_uses_one_based_ranks_and_shared_chunk_identity():
    dense = ranking("dense", (item("1"), item("2")))
    sparse = ranking("sparse", (item("2", 800), item("3", 400)))
    result = fuse_rankings((dense, sparse))
    assert [hit.chunk_id for hit in result.items] == ["2" * 64, "1" * 64, "3" * 64]
    assert result.items[0].rrf_score == pytest.approx(1 / 62 + 1 / 61)
    assert [c.rank for c in result.items[0].contributions] == [2, 1]
    assert [c.source_score for c in result.items[0].contributions] == [0.5, 800]


def test_rescaling_scores_does_not_change_fused_ranking():
    dense = ranking("dense", (item("1", 0.9), item("2", 0.8)))
    first = fuse_rankings((dense, ranking("sparse", (item("2", 1), item("3", 0.2)))))
    second = fuse_rankings(
        (dense, ranking("sparse", (item("2", 100000), item("3", 20000))))
    )
    assert [(i.chunk_id, i.rrf_score) for i in first.items] == [
        (i.chunk_id, i.rrf_score) for i in second.items
    ]


def test_source_order_and_score_ties_are_deterministic():
    dense = ranking("dense", (item("1"), item("2")))
    sparse = ranking("sparse", (item("2"), item("1")))
    result = fuse_rankings((dense, sparse))
    assert result == fuse_rankings((sparse, dense))
    assert [i.chunk_id for i in result.items] == ["1" * 64, "2" * 64]
    assert len(fuse_rankings((dense, sparse), FusionConfig(limit=1)).items) == 1


def test_empty_candidates_and_missing_source_are_explicit():
    result = fuse_rankings((ranking("dense"), ranking("sparse")))
    assert not result.items and result.sources == ("dense", "sparse")
    only = fuse_rankings((ranking("dense", (item("1"),)),))
    assert only.sources == ("dense",)
    with pytest.raises(ValueError):
        fuse_rankings(())


@pytest.mark.parametrize(
    "changes", [{"library_id": "other"}, {"snapshot_fingerprint": "f" * 64}]
)
def test_cannot_mix_library_or_corpus_snapshots(changes):
    with pytest.raises(ValueError, match="snapshot"):
        fuse_rankings((ranking("dense"), ranking("sparse", **changes)))


def test_duplicates_and_identity_conflicts_are_rejected():
    with pytest.raises(ValidationError):
        ranking("dense", (item("1"), item("1")))
    with pytest.raises(ValueError, match="source"):
        fuse_rankings((ranking("dense"), ranking("dense")))
    bad = item("1").model_copy(update={"document_revision": "e" * 64})
    with pytest.raises(ValueError, match="identity"):
        fuse_rankings((ranking("dense", (item("1"),)), ranking("sparse", (bad,))))


@pytest.mark.parametrize(
    "config", [{"k": 0}, {"k": True}, {"k": 1001}, {"limit": 0}, {"limit": 101}]
)
def test_fusion_bounds(config):
    with pytest.raises(ValidationError):
        FusionConfig(**config)


@pytest.mark.parametrize("score", [math.inf, -math.inf, math.nan, True])
def test_nonfinite_source_score_is_rejected(score):
    with pytest.raises(ValidationError):
        item("1", score)


def test_candidate_and_source_count_limits():
    candidates = tuple(
        RankedChunk(
            document_id="a" * 64,
            document_revision="b" * 64,
            chunk_id=f"{i:064x}",
            score=0.5,
        )
        for i in range(101)
    )
    with pytest.raises(ValidationError):
        ranking("dense", candidates)
    with pytest.raises(ValueError):
        fuse_rankings(tuple(ranking(f"source{i}") for i in range(5)))
