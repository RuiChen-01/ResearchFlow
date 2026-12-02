"""Fixed multilingual cross-encoder in one owned, terminable CUDA worker."""

import asyncio
import json
import math
import os
from pathlib import Path
import sys

from pydantic import Field

from researchflow.retrieval.chunking import Chunk, Model, digest
from researchflow.retrieval.qdrant import IndexFailure

RERANK_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
RERANK_WEIGHTS_SHA = "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286"
RERANK_TOKENIZER_SHA = (
    "69564b696052886ed0ac63fa393e928384e0f8caada38c1f4864a9bfbf379c15"
)


class RerankConfig(Model):
    model_dir: Path = Field(
        default_factory=lambda: Path(
            os.environ.get(
                "RESEARCHFLOW_RERANKER_MODEL_DIR",
                "~/.cache/researchflow/bge-reranker-v2-m3",
            )
        ).expanduser()
        / RERANK_REVISION
    )
    max_tokens: int = Field(default=512, strict=True, ge=1, le=512)
    request_seconds: float = Field(default=60, gt=0, le=90, allow_inf_nan=False)
    total_seconds: float = Field(default=180, gt=0, le=300, allow_inf_nan=False)


class RerankProfile(Model):
    model_id: str = "BAAI/bge-reranker-v2-m3"
    revision: str = RERANK_REVISION
    weights_sha256: str = RERANK_WEIGHTS_SHA
    tokenizer_sha256: str = RERANK_TOKENIZER_SHA
    runtime: str
    max_tokens: int
    dtype: str = "float16"
    device: str = "cuda:0"
    score_kind: str = "raw_cross_encoder_logit"

    @property
    def fingerprint(self) -> str:
        return digest(self.model_dump())


class RerankedChunk(Model):
    chunk: Chunk
    rerank_score: float = Field(strict=True, allow_inf_nan=False)


class Reranker:
    """Preflight every pair before forward; failure exposes no partial ranking."""

    def __init__(self, config: RerankConfig | None = None) -> None:
        self.config = config or RerankConfig()
        self.profile: RerankProfile | None = None
        self._process = None
        self._gate = asyncio.Lock()

    async def __aenter__(self) -> "Reranker":
        if self._process is not None:
            raise RuntimeError("reranker already started")
        self._process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-B",
            "-m",
            "researchflow.retrieval.reranker_worker",
            self.config.model_dump_json(),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            limit=128000,
        )
        try:
            info = await self._request("info")
            self.profile = RerankProfile.model_validate(info["profile"])
            if (
                self.profile.model_id != "BAAI/bge-reranker-v2-m3"
                or self.profile.revision != RERANK_REVISION
                or self.profile.weights_sha256 != RERANK_WEIGHTS_SHA
                or self.profile.tokenizer_sha256 != RERANK_TOKENIZER_SHA
            ):
                raise IndexFailure("reranker_profile_mismatch")
            return self
        except BaseException:
            await self.aclose()
            raise

    async def __aexit__(self, *args) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        process, self._process = self._process, None
        if process is not None:
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
            await process.wait()

    async def _request(self, operation: str, texts: tuple[str, ...] = ()) -> dict:
        async with self._gate:
            process = self._process
            if process is None or process.returncode is not None:
                raise IndexFailure("reranker_worker_closed")
            raw = (
                json.dumps({"op": operation, "texts": texts}, ensure_ascii=True) + "\n"
            ).encode()
            if len(raw) > 128000:
                raise IndexFailure("reranker_input_size_limit")
            try:
                async with asyncio.timeout(self.config.request_seconds):
                    process.stdin.write(raw)
                    await process.stdin.drain()
                    line = await process.stdout.readline()
                    if not line:
                        raise IndexFailure("reranker_worker_exited")
                    reply = json.loads(line)
                    if reply.get("status") != "ok":
                        raise IndexFailure(reply.get("error_code", "reranker_failed"))
                    return reply
            except BaseException:
                await self.aclose()
                raise

    async def inspect(self) -> dict:
        return await self._request("info")

    async def rank(
        self, query: str, chunks: tuple[Chunk, ...]
    ) -> tuple[RerankedChunk, ...]:
        if not query.strip() or len(query) > 1000 or not 1 <= len(chunks) <= 20:
            raise IndexFailure("reranker_candidate_limit")
        if (
            len({c.chunk_id for c in chunks}) != len(chunks)
            or len({c.library_id for c in chunks}) != 1
        ):
            raise IndexFailure("reranker_candidate_scope")
        try:
            async with asyncio.timeout(self.config.total_seconds):
                for chunk in chunks:
                    response = await self._request("count", (query, chunk.text))
                    if (
                        type(response["tokens"]) is not int
                        or not 1 <= response["tokens"] <= self.config.max_tokens
                    ):
                        raise IndexFailure("reranker_pair_token_limit")
                rows = []
                for chunk in chunks:
                    response = await self._request("score", (query, chunk.text))
                    score = response["score"]
                    if (
                        isinstance(score, bool)
                        or not isinstance(score, (int, float))
                        or not math.isfinite(score)
                    ):
                        raise IndexFailure("reranker_invalid_score")
                    rows.append(RerankedChunk(chunk=chunk, rerank_score=score))
                return tuple(
                    sorted(
                        rows, key=lambda row: (-row.rerank_score, row.chunk.chunk_id)
                    )
                )
        except TimeoutError:
            await self.aclose()
            raise IndexFailure("reranker_timeout") from None
