"""Synthetic backend tests only; these vectors do not come from a real model."""

import asyncio
import hashlib

import pytest
from pydantic import ValidationError

from researchflow.retrieval.chunking import Chunk, SourceSpan
from researchflow.retrieval.embedding import (
    EmbeddingLimits,
    EmbeddingPipeline,
    EmbeddingProfile,
    EmbeddingResult,
    EmbeddingTransientError,
)


def profile(**overrides) -> EmbeddingProfile:
    return EmbeddingProfile.model_validate(
        {
            "model_id": "synthetic/test",
            "model_revision": "0" * 40,
            "weights_sha256": "1" * 64,
            "tokenizer_sha256": "2" * 64,
            "runtime": "synthetic",
            "runtime_version": "1",
            "dimensions": 2,
            **overrides,
        }
    )


def chunk(text: str = "Synthetic evidence") -> Chunk:
    return Chunk(
        chunk_id=hashlib.sha256(text.encode()).hexdigest(),
        library_id="fixture",
        document_id="a" * 64,
        document_revision="b" * 64,
        relative_path="synthetic.pdf",
        source_url=None,
        strategy_version="fixture",
        page_number=1,
        clean_start=0,
        clean_end=len(text),
        text=text,
        raw_text=text,
        source_spans=(
            SourceSpan(
                clean_start=0,
                clean_end=len(text),
                raw_start=0,
                raw_end=len(text),
                exact=True,
            ),
        ),
    )


class SyntheticBackend:
    def __init__(self):
        self.count = 5
        self.vector = (1.0, 0.0)
        self.calls = []
        self.failures = 0

    async def count_tokens(self, texts):
        self.calls.append(("tokenize", texts))
        return tuple(self.count for _ in texts)

    async def encode(self, texts):
        self.calls.append(("encode", texts))
        if self.failures:
            self.failures -= 1
            raise EmbeddingTransientError("simulated transient backend error")
        return tuple(self.vector for _ in texts)


@pytest.mark.asyncio
async def test_profile_prefix_all_preflight_before_encoding_and_evidence_ownership() -> (
    None
):
    backend = SyntheticBackend()
    config = profile()
    chunks = (chunk("one"), chunk("two"))
    result = await EmbeddingPipeline(config, backend).embed_chunks(chunks)
    assert result.status == "embedded"
    assert [c[0] for c in backend.calls] == ["tokenize", "tokenize", "encode", "encode"]
    assert all(
        text.startswith("passage: ") for _, texts in backend.calls for text in texts
    )
    assert [r.chunk_id for r in result.records] == [c.chunk_id for c in chunks]
    assert all(
        r.profile_fingerprint == config.fingerprint and r.token_count == 5
        for r in result.records
    )
    assert EmbeddingResult.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize(
    "overrides",
    [
        {"dimensions": 3},
        {"model_revision": "3" * 40},
        {"tokenizer_sha256": "4" * 64},
        {"passage_prefix": "different: "},
        {"runtime_version": "2"},
    ],
)
def test_changed_vector_space_requires_new_fingerprint(overrides) -> None:
    assert profile(**overrides).fingerprint != profile().fingerprint


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "count,code",
    [
        (513, "token_limit_exceeded_rechunk_required"),
        (0, "invalid_token_counts"),
        (True, "invalid_token_counts"),
    ],
)
async def test_token_limits_before_any_inference(count, code) -> None:
    backend = SyntheticBackend()
    backend.count = count
    result = await EmbeddingPipeline(profile(), backend).embed_chunks((chunk(),))
    assert (
        result.status == "failed" and result.error_code == code and not result.records
    )
    assert all(name != "encode" for name, _ in backend.calls)


@pytest.mark.asyncio
async def test_batch_token_budget() -> None:
    backend = SyntheticBackend()
    backend.count = 512
    result = await EmbeddingPipeline(
        profile(), backend, EmbeddingLimits(batch_size=2, max_batch_tokens=600)
    ).embed_chunks((chunk("one"), chunk("two")))
    assert result.error_code == "batch_token_limit"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "vector,code",
    [
        ((1.0,), "vector_dimension_mismatch"),
        ((0.0, 0.0), "invalid_vector"),
        ((float("nan"), 0.0), "invalid_vector"),
        ((float("inf"), 0.0), "invalid_vector"),
        ((2.0, 0.0), "invalid_vector"),
        ((True, 0.0), "invalid_vector"),
    ],
)
async def test_invalid_vectors_are_never_success(vector, code) -> None:
    backend = SyntheticBackend()
    backend.vector = vector
    result = await EmbeddingPipeline(profile(), backend).embed_chunks((chunk(),))
    assert result.error_code == code and not result.records


@pytest.mark.asyncio
async def test_duplicate_and_mixed_scope_rejected_without_calls() -> None:
    backend = SyntheticBackend()
    pipeline = EmbeddingPipeline(profile(), backend)
    original = chunk()
    assert (
        await pipeline.embed_chunks((original, original))
    ).error_code == "duplicate_chunk_id"
    other = chunk("other").model_copy(update={"library_id": "other"})
    assert (
        await pipeline.embed_chunks((original, other))
    ).error_code == "mixed_document_scope"
    assert not backend.calls


@pytest.mark.asyncio
async def test_empty_request_rejected() -> None:
    assert (
        await EmbeddingPipeline(profile(), SyntheticBackend()).embed_chunks(())
    ).error_code == "chunk_count_limit"


@pytest.mark.asyncio
@pytest.mark.parametrize("failures,expected", [(1, "embedded"), (2, "failed")])
async def test_bounded_transient_retries(failures, expected) -> None:
    backend = SyntheticBackend()
    backend.failures = failures
    result = await EmbeddingPipeline(profile(), backend).embed_chunks((chunk(),))
    assert result.status == expected
    assert len([c for c in backend.calls if c[0] == "encode"]) == 2


@pytest.mark.asyncio
async def test_partial_batch_failure_does_not_return_partial_vectors() -> None:
    backend = SyntheticBackend()
    original = backend.encode

    async def fail_second(texts):
        if texts == ("passage: two",):
            raise EmbeddingTransientError("fixture")
        return await original(texts)

    backend.encode = fail_second
    result = await EmbeddingPipeline(
        profile(), backend, EmbeddingLimits(max_retries=0)
    ).embed_chunks((chunk("one"), chunk("two")))
    assert result.status == "failed" and not result.records


@pytest.mark.asyncio
async def test_timeout_and_cancellation_propagation() -> None:
    backend = SyntheticBackend()
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def slow(texts):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    backend.encode = slow
    pipeline = EmbeddingPipeline(
        profile(), backend, EmbeddingLimits(call_timeout_seconds=0.02)
    )
    assert (await pipeline.embed_chunks((chunk(),))).error_code == "embedding_timeout"
    assert stopped.is_set()
    started.clear()
    task = asyncio.create_task(pipeline.embed_chunks((chunk(),)))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_profile_rejects_unversioned_weights() -> None:
    with pytest.raises(ValidationError):
        profile(model_revision="main")


@pytest.mark.asyncio
async def test_programming_errors_are_not_silenced() -> None:
    backend = SyntheticBackend()

    async def broken(texts):
        raise RuntimeError("synthetic programming failure")

    backend.encode = broken
    with pytest.raises(RuntimeError):
        await EmbeddingPipeline(profile(), backend).embed_chunks((chunk(),))
