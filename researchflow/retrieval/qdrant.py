"""Bounded local Qdrant REST transport; no SDK or model dependencies."""

import asyncio
import json
import re
from typing import Any

import httpx
from pydantic import Field

from researchflow.retrieval.chunking import Model
from researchflow.retrieval.embedding import EmbeddingProfile


class IndexFailure(Exception):
    """Stable, content-free database or consistency error code."""


class QdrantLimits(Model):
    endpoint: str = "http://127.0.0.1:6333"
    request_seconds: float = Field(default=15, gt=0, le=30, allow_inf_nan=False)
    operation_seconds: float = Field(default=120, gt=0, le=300, allow_inf_nan=False)
    max_response_bytes: int = Field(
        default=2_000_000, strict=True, ge=1024, le=4_000_000
    )
    batch_size: int = Field(default=32, strict=True, ge=1, le=64)
    max_points: int = Field(default=10000, strict=True, ge=1, le=10000)


class QdrantRest:
    """Own one connection pool; mutations are never blindly retried."""

    def __init__(
        self,
        limits: QdrantLimits | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.limits = limits or QdrantLimits()
        url = httpx.URL(self.limits.endpoint)
        if (
            url.scheme != "http"
            or url.host != "127.0.0.1"
            or not url.port
            or url.path != "/"
            or url.query
            or url.fragment
            or url.username
            or url.password
        ):
            raise ValueError(
                "only a local IPv4 HTTP endpoint without credentials is allowed"
            )
        self._client = httpx.AsyncClient(
            base_url=str(url),
            timeout=self.limits.request_seconds,
            trust_env=False,
            follow_redirects=False,
            transport=transport,
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
        )
        self._closed = False

    async def __aenter__(self) -> "QdrantRest":
        return self

    async def __aexit__(self, *args) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        self._closed = True
        await self._client.aclose()

    async def request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        missing_ok: bool = False,
    ) -> Any:
        """Bound total request time and streamed bytes; never expose server error text."""
        if self._closed:
            raise IndexFailure("index_client_closed")
        if not re.fullmatch(
            r"/collections/[a-z0-9_]+(?:/points(?:/(?:query|scroll|delete))?)?", path
        ):
            raise ValueError("unsupported database path")
        raw = json.dumps(body, allow_nan=False).encode() if body is not None else None
        if raw is not None and len(raw) > 4_000_000:
            raise IndexFailure("index_request_size_limit")
        try:
            async with asyncio.timeout(self.limits.request_seconds):
                async with self._client.stream(
                    method,
                    path,
                    content=raw,
                    headers={"content-type": "application/json"},
                    params={"wait": "true"}
                    if method != "GET" and not path.endswith(("query", "scroll"))
                    else None,
                ) as response:
                    if response.status_code == 404 and missing_ok:
                        return None
                    if response.status_code >= 400:
                        code = (
                            "index_unavailable"
                            if response.status_code >= 500
                            else "index_request_rejected"
                        )
                        raise IndexFailure(code)
                    if response.status_code != 200:
                        raise IndexFailure("index_unexpected_status")
                    data = bytearray()
                    async for part in response.aiter_bytes():
                        data.extend(part)
                        if len(data) > self.limits.max_response_bytes:
                            raise IndexFailure("index_response_size_limit")
            envelope = json.loads(data)
            if (
                not isinstance(envelope, dict)
                or envelope.get("status") != "ok"
                or "result" not in envelope
            ):
                raise IndexFailure("index_invalid_response")
            return envelope["result"]
        except (TimeoutError, httpx.TimeoutException):
            raise IndexFailure("index_timeout") from None
        except httpx.TransportError:
            raise IndexFailure("index_unavailable") from None
        except (ValueError, TypeError):
            raise IndexFailure("index_invalid_response") from None

    async def ensure_collection(
        self,
        collection: str,
        profile: EmbeddingProfile,
        library_id: str,
        *,
        allow_create: bool = True,
    ) -> None:
        path = f"/collections/{collection}"
        expected = {
            "schema_version": 1,
            "library_id": library_id,
            "profile": profile.model_dump(mode="json"),
            "profile_fingerprint": profile.fingerprint,
        }
        info = await self.request("GET", path, missing_ok=True)
        if info is None:
            if not allow_create:
                raise IndexFailure("index_collection_missing")
            created = await self.request(
                "PUT",
                path,
                {
                    "vectors": {"size": profile.dimensions, "distance": "Cosine"},
                    "metadata": expected,
                },
            )
            if created is not True:
                raise IndexFailure("index_collection_not_created")
            info = await self.request("GET", path)
        try:
            vectors = info["config"]["params"]["vectors"]
            metadata = info["config"]["metadata"]
            if (
                vectors["size"] != profile.dimensions
                or vectors["distance"] != "Cosine"
                or metadata != expected
            ):
                raise IndexFailure("index_collection_mismatch")
        except (KeyError, TypeError):
            raise IndexFailure("index_collection_mismatch") from None

    async def mutate(
        self,
        collection: str,
        suffix: str,
        body: dict[str, Any],
        *,
        method: str = "POST",
    ) -> None:
        result = await self.request(
            method, f"/collections/{collection}/points{suffix}", body
        )
        if not isinstance(result, dict) or result.get("status") != "completed":
            raise IndexFailure("index_write_unconfirmed")

    async def point_ids(self, collection: str, scope: dict[str, Any]) -> set[str]:
        """Scroll bounded IDs only; a non-advancing cursor or duplicates are errors."""
        ids = set()
        offset = None
        seen_offsets = set()
        for _ in range(self.limits.max_points // 128 + 2):
            body = {
                "filter": scope,
                "limit": 128,
                "with_payload": False,
                "with_vector": False,
            }
            if offset is not None:
                body["offset"] = offset
            result = await self.request(
                "POST", f"/collections/{collection}/points/scroll", body
            )
            if not isinstance(result, dict) or not isinstance(
                result.get("points"), list
            ):
                raise IndexFailure("index_invalid_response")
            try:
                batch = [p["id"] for p in result["points"]]
                if (
                    any(not isinstance(p, str) for p in batch)
                    or len(set(batch)) != len(batch)
                    or ids.intersection(batch)
                ):
                    raise IndexFailure("index_invalid_response")
                ids.update(batch)
                if len(ids) > self.limits.max_points:
                    raise IndexFailure("index_point_limit")
                offset = result["next_page_offset"]
                if offset is None:
                    return ids
                if not isinstance(offset, str) or offset in seen_offsets:
                    raise IndexFailure("index_invalid_cursor")
                seen_offsets.add(offset)
            except (KeyError, TypeError):
                raise IndexFailure("index_invalid_response") from None
        raise IndexFailure("index_page_limit")
