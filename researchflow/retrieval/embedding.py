"""Backend-independent embedding contracts; no model download or runtime installed here."""

import asyncio
import math
from typing import Literal, Protocol

from pydantic import Field, field_validator, model_validator

from researchflow.retrieval.chunking import Chunk, Model, digest


class EmbeddingProfile(Model):
    """Bind vector space to immutable weights, tokenizer and preprocessing settings."""

    model_id: str = Field(min_length=1)
    model_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    tokenizer_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    runtime: str = Field(min_length=1)
    runtime_version: str = Field(min_length=1)
    dimensions: int = Field(strict=True, ge=1, le=4096)
    max_tokens: int = Field(default=512, strict=True, ge=1, le=512)
    pooling: Literal["attention-mask-mean", "cls"] = "attention-mask-mean"
    inference_dtype: Literal["float32", "float16"] = "float32"
    device: Literal["cpu", "cuda:0"] = "cpu"
    normalization: Literal["l2"] = "l2"
    distance: Literal["cosine"] = "cosine"
    query_prefix: str = "query: "
    passage_prefix: str = "passage: "

    @model_validator(mode="after")
    def model_preprocessing(self) -> "EmbeddingProfile":
        if self.model_id == "BAAI/bge-m3" and (
            self.pooling != "cls"
            or self.dimensions != 1024
            or self.query_prefix
            or self.passage_prefix
        ):
            raise ValueError(
                "BGE-M3 requires CLS pooling, 1024 dimensions and empty prefixes"
            )
        return self

    @property
    def fingerprint(self) -> str:
        return digest(self.model_dump())


class VectorRecord(Model):
    """A finite unit vector with explicit evidence and model-space ownership."""

    library_id: str
    document_id: str
    document_revision: str
    chunk_id: str
    profile_fingerprint: str
    values: tuple[float, ...] = Field(min_length=1, max_length=4096)
    token_count: int = Field(strict=True, ge=1, le=512)

    @field_validator("values", mode="before")
    @classmethod
    def finite_numbers(cls, values):
        if any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            for v in values
        ):
            raise ValueError("vector components must be finite numbers")
        return values

    @model_validator(mode="after")
    def unit_length(self) -> "VectorRecord":
        if not math.isclose(
            math.sqrt(sum(v * v for v in self.values)), 1.0, abs_tol=1e-5
        ):
            raise ValueError("vector must have unit L2 norm")
        return self


class EmbeddingResult(Model):
    status: Literal["embedded", "failed"]
    profile: EmbeddingProfile
    records: tuple[VectorRecord, ...] = ()
    error_code: str | None = None

    @model_validator(mode="after")
    def consistent(self) -> "EmbeddingResult":
        if self.status == "failed":
            if not self.error_code or self.records:
                raise ValueError("failed embedding must not expose partial vectors")
        elif self.error_code or not self.records:
            raise ValueError("embedded status requires records")
        if any(
            len(r.values) != self.profile.dimensions
            or r.profile_fingerprint != self.profile.fingerprint
            for r in self.records
        ):
            raise ValueError("vector space mismatch")
        return self


class EmbeddingLimits(Model):
    batch_size: int = Field(default=1, strict=True, ge=1, le=16)
    max_chunks: int = Field(default=10000, strict=True, ge=1, le=10000)
    max_batch_tokens: int = Field(default=2048, strict=True, ge=1, le=8192)
    call_timeout_seconds: float = Field(default=30, gt=0, le=60, allow_inf_nan=False)
    total_timeout_seconds: float = Field(default=300, gt=0, le=600, allow_inf_nan=False)
    max_retries: int = Field(default=1, strict=True, ge=0, le=2)


class QueryEmbeddingResult(Model):
    """A query belongs to a model space, not a fabricated document or chunk."""

    status: Literal["embedded", "failed"]
    profile: EmbeddingProfile
    values: tuple[float, ...] = ()
    token_count: int | None = Field(default=None, strict=True, ge=1, le=512)
    error_code: str | None = None

    @field_validator("values", mode="before")
    @classmethod
    def finite_values(cls, values):
        return VectorRecord.finite_numbers(values)

    @model_validator(mode="after")
    def consistent(self) -> "QueryEmbeddingResult":
        if self.status == "failed":
            if not self.error_code or self.values or self.token_count is not None:
                raise ValueError("failed query must not contain partial vectors")
        elif (
            self.error_code
            or self.token_count is None
            or self.token_count > self.profile.max_tokens
            or len(self.values) != self.profile.dimensions
            or not math.isclose(
                math.sqrt(sum(v * v for v in self.values)), 1, abs_tol=1e-5
            )
        ):
            raise ValueError("invalid query vector or model space")
        return self


class EmbeddingTransientError(Exception):
    """Only explicitly transient provider failures may be retried."""


class EmbeddingInputError(Exception):
    """Stable failure code for invalid request or provider output."""


class EmbeddingBackend(Protocol):
    """Implementations must count special tokens and never truncate encoded inputs.

    Native CPU execution must be isolated in a terminable worker by the real adapter;
    cancelling this async protocol alone does not prove native work has stopped.
    """

    async def count_tokens(self, texts: tuple[str, ...]) -> tuple[int, ...]: ...

    async def encode(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]: ...


class EmbeddingPipeline:
    """Validate all chunks before encoding; return all vectors or explicit failure."""

    def __init__(
        self,
        profile: EmbeddingProfile,
        backend: EmbeddingBackend,
        limits: EmbeddingLimits | None = None,
    ) -> None:
        self.profile = profile
        self.backend = backend
        self.limits = limits or EmbeddingLimits()
        self._lock = asyncio.Lock()

    async def _call(self, method, texts):
        for attempt in range(self.limits.max_retries + 1):
            try:
                return await asyncio.wait_for(
                    method(texts), self.limits.call_timeout_seconds
                )
            except EmbeddingTransientError:
                if attempt == self.limits.max_retries:
                    raise
                await asyncio.sleep(0.05 * 2**attempt)

    async def _embed(self, chunks: tuple[Chunk, ...]) -> EmbeddingResult:
        if not chunks or len(chunks) > self.limits.max_chunks:
            raise EmbeddingInputError("chunk_count_limit")
        if len({c.chunk_id for c in chunks}) != len(chunks):
            raise EmbeddingInputError("duplicate_chunk_id")
        if (
            len({(c.library_id, c.document_id, c.document_revision) for c in chunks})
            != 1
        ):
            raise EmbeddingInputError("mixed_document_scope")
        if any(not c.text.strip() for c in chunks):
            raise EmbeddingInputError("empty_chunk_text")
        counts = []
        # Preflight all inputs before any vector inference; bounded tokenizer batches.
        for start in range(0, len(chunks), self.limits.batch_size):
            batch = chunks[start : start + self.limits.batch_size]
            texts = tuple(self.profile.passage_prefix + c.text for c in batch)
            tokens = await self._call(self.backend.count_tokens, texts)
            if len(tokens) != len(texts) or any(
                type(n) is not int or n <= 0 for n in tokens
            ):
                raise EmbeddingInputError("invalid_token_counts")
            if any(n > self.profile.max_tokens for n in tokens):
                raise EmbeddingInputError("token_limit_exceeded_rechunk_required")
            if sum(tokens) > self.limits.max_batch_tokens:
                raise EmbeddingInputError("batch_token_limit")
            counts.extend(tokens)
        records = []
        for start in range(0, len(chunks), self.limits.batch_size):
            batch = chunks[start : start + self.limits.batch_size]
            vectors = await self._call(
                self.backend.encode,
                tuple(self.profile.passage_prefix + c.text for c in batch),
            )
            if len(vectors) != len(batch):
                raise EmbeddingInputError("vector_count_mismatch")
            for index, (chunk, vector) in enumerate(zip(batch, vectors, strict=True)):
                if len(vector) != self.profile.dimensions:
                    raise EmbeddingInputError("vector_dimension_mismatch")
                try:
                    record = VectorRecord(
                        library_id=chunk.library_id,
                        document_id=chunk.document_id,
                        document_revision=chunk.document_revision,
                        chunk_id=chunk.chunk_id,
                        profile_fingerprint=self.profile.fingerprint,
                        values=vector,
                        token_count=counts[start + index],
                    )
                except ValueError:
                    raise EmbeddingInputError("invalid_vector") from None
                records.append(record)
        return EmbeddingResult(
            status="embedded", profile=self.profile, records=tuple(records)
        )

    async def embed_chunks(self, chunks: tuple[Chunk, ...]) -> EmbeddingResult:
        """Cancellation propagates; unexpected programming failures are not hidden."""
        async with self._lock:
            try:
                return await asyncio.wait_for(
                    self._embed(chunks), self.limits.total_timeout_seconds
                )
            except EmbeddingInputError as exc:
                code = str(exc)
            except TimeoutError:
                code = "embedding_timeout"
            except EmbeddingTransientError:
                code = "transient_retries_exhausted"
            return EmbeddingResult(
                status="failed", profile=self.profile, error_code=code
            )

    async def _query(self, query: str) -> QueryEmbeddingResult:
        if not query.strip():
            raise EmbeddingInputError("empty_query")
        texts = (self.profile.query_prefix + query,)
        counts = await self._call(self.backend.count_tokens, texts)
        if len(counts) != 1 or type(counts[0]) is not int or counts[0] <= 0:
            raise EmbeddingInputError("invalid_token_counts")
        if counts[0] > self.profile.max_tokens:
            raise EmbeddingInputError("token_limit_exceeded_rechunk_required")
        if counts[0] > self.limits.max_batch_tokens:
            raise EmbeddingInputError("batch_token_limit")
        vectors = await self._call(self.backend.encode, texts)
        if len(vectors) != 1:
            raise EmbeddingInputError("vector_count_mismatch")
        if len(vectors[0]) != self.profile.dimensions:
            raise EmbeddingInputError("vector_dimension_mismatch")
        try:
            return QueryEmbeddingResult(
                status="embedded",
                profile=self.profile,
                values=vectors[0],
                token_count=counts[0],
            )
        except ValueError:
            raise EmbeddingInputError("invalid_vector") from None

    async def embed_query(self, query: str) -> QueryEmbeddingResult:
        """Count and encode a query with the same checked space as document vectors."""
        async with self._lock:
            try:
                return await asyncio.wait_for(
                    self._query(query), self.limits.total_timeout_seconds
                )
            except EmbeddingInputError as exc:
                code = str(exc)
            except TimeoutError:
                code = "embedding_timeout"
            except EmbeddingTransientError:
                code = "transient_retries_exhausted"
            return QueryEmbeddingResult(
                status="failed", profile=self.profile, error_code=code
            )
