"""BGE-M3 local CUDA adapter with one owned, terminable worker process."""

import asyncio
import json
import os
from pathlib import Path
import sys

from pydantic import Field

from researchflow.retrieval.chunking import Model
from researchflow.retrieval.embedding import EmbeddingInputError, EmbeddingProfile

BGE_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
BGE_WEIGHTS_SHA256 = "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38"
BGE_TOKENIZER_SHA256 = (
    "21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08"
)


class BgeConfig(Model):
    """Runtime limits approved for the first BGE GPU integration."""

    model_dir: Path = Field(
        default_factory=lambda: Path(
            os.environ.get("RESEARCHFLOW_BGE_MODEL_DIR", "~/.cache/researchflow/bge-m3")
        ).expanduser()
        / BGE_REVISION
    )
    enforce_ram_preflight: bool = Field(default=False, strict=True)
    max_tokens: int = Field(default=512, strict=True, ge=1, le=512)
    min_available_ram_bytes: int = Field(
        default=5 * 1024**3, strict=True, ge=5 * 1024**3
    )
    min_available_vram_bytes: int = Field(
        default=4 * 1024**3, strict=True, ge=4 * 1024**3
    )
    request_timeout_seconds: float = Field(default=30, gt=0, le=60, allow_inf_nan=False)


class BgeBackend:
    """Async context owns worker lifetime; cancellation kills and reaps native work."""

    def __init__(self, config: BgeConfig | None = None) -> None:
        self.config = config or BgeConfig()
        self.profile: EmbeddingProfile | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()

    async def __aenter__(self) -> "BgeBackend":
        if self._process is not None:
            raise RuntimeError("worker already started")
        self._process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-B",
            "-m",
            "researchflow.retrieval.bge_worker",
            self.config.model_dump_json(),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            limit=256 * 1024,
        )
        try:
            info = await self._request("info")
            self.profile = EmbeddingProfile.model_validate(info["profile"])
            if (
                self.profile.model_id != "BAAI/bge-m3"
                or self.profile.model_revision != BGE_REVISION
            ):
                raise ValueError("unexpected worker model")
        except BaseException:
            await self.aclose()
            raise
        return self

    async def __aexit__(self, *args) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Release GPU state by terminating the owned process; safe after failure."""
        process = self._process
        self._process = None
        if process is not None:
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
            await process.wait()

    async def _request(self, operation: str, texts: tuple[str, ...] = ()) -> dict:
        async with self._lock:
            process = self._process
            if process is None or process.returncode is not None:
                raise EmbeddingInputError("bge_worker_not_running")
            raw = (
                json.dumps({"op": operation, "texts": texts}, ensure_ascii=True) + "\n"
            ).encode()
            if len(raw) > 128 * 1024:
                raise EmbeddingInputError("embedding_input_size_limit")

            async def exchange():
                process.stdin.write(raw)
                await process.stdin.drain()
                line = await process.stdout.readline()
                if not line:
                    raise EmbeddingInputError("bge_worker_exited")
                return json.loads(line)

            try:
                reply = await asyncio.wait_for(
                    exchange(), self.config.request_timeout_seconds
                )
                if reply.get("status") == "failed":
                    raise EmbeddingInputError(reply["error_code"])
                return reply
            except BaseException:
                await self.aclose()
                raise

    async def count_tokens(self, texts: tuple[str, ...]) -> tuple[int, ...]:
        result = await self._request("count", texts)
        return tuple(result["counts"])

    async def encode(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        result = await self._request("encode", texts)
        return tuple(tuple(row) for row in result["vectors"])

    async def inspect(self) -> dict:
        """Expose runtime metadata without returning input text or loading the model."""
        return await self._request("info")
