"""Cache complete, validated public metadata without changing provider errors."""

import asyncio
import json
import logging
import math
from collections.abc import Awaitable, Callable
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel

from researchflow.providers.base import AcademicProvider
from researchflow.reliability.cache import MAX_CACHE_VALUE_BYTES, ResultCache, make_cache_key
from researchflow.schemas import PaperDetailsRequest, PaperDetailsResult, PaperSearchRequest, PaperSearchResult

logger = logging.getLogger(__name__)


class CachedAcademicProvider:
    """Wrap a public-metadata provider; own its lifetime, not the cache backend.

    Each wrapper gets a private namespace, even if a backend is shared. This
    is not an authentication-aware cache for future private/user-scoped APIs.
    """

    def __init__(self, provider: AcademicProvider, *, cache: ResultCache, ttl_seconds: float = 300.0, cache_timeout: float = 0.2) -> None:
        if any(not math.isfinite(value) or value <= 0 for value in (ttl_seconds, cache_timeout)):
            raise ValueError("Cache TTL and timeout must be finite and positive")
        self._provider = provider
        self._cache = cache
        self._ttl_seconds = ttl_seconds
        self._cache_timeout = cache_timeout
        self._namespace = uuid4().hex
        self._closing = False

    @property
    def source(self) -> str:
        """Keep the underlying provider's provenance identifier."""
        return self._provider.source

    def _check_open(self) -> None:
        if self._closing:
            raise RuntimeError("Cached academic provider is closed")

    async def __aenter__(self) -> "CachedAcademicProvider":
        self._check_open()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the wrapped provider; shared backend lifetime belongs to caller."""
        self._closing = True
        await self._provider.aclose()

    async def _cache_call[T](self, label: str, action: Callable[[], Awaitable[T]]) -> T | None:
        try:
            async with asyncio.timeout(self._cache_timeout):
                return await action()
        except Exception as error:
            # Backend failures must not replace valid source data; cancellation escapes.
            logger.warning("Academic cache %s failed (%s)", label, type(error).__name__)
            return None

    def _validate_result[T: PaperSearchResult | PaperDetailsResult](self, value: object, model: type[T]) -> T:
        payload = value.model_dump(mode="python", warnings="error") if isinstance(value, BaseModel) else value
        result = model.model_validate(payload)
        if result.source != self.source:
            raise ValueError("Result source does not match provider")
        return result

    async def _read_cache[T: PaperSearchResult | PaperDetailsResult](self, key: str, model: type[T]) -> T | None:
        raw = await self._cache_call("read", lambda: self._cache.get(key))
        if raw is None:
            return None
        try:
            if not isinstance(raw, bytes) or len(raw) > MAX_CACHE_VALUE_BYTES:
                raise ValueError("Invalid cached payload size or type")
            record = json.loads(raw)
            if not isinstance(record, dict) or set(record) != {"key", "result"} or record["key"] != key:
                raise ValueError("Cached result does not match its request key")
            result = self._validate_result(record["result"], model)
            if result.warnings:
                raise ValueError("Warned results are not cacheable")
            return result
        except Exception as error:
            logger.warning("Academic cache payload rejected (%s)", type(error).__name__)
            await self._cache_call("delete", lambda: self._cache.delete(key))
            return None

    async def _read_through[T: PaperSearchResult | PaperDetailsResult](self, operation: Literal["search", "details"], request: BaseModel, load: Callable[[], Awaitable[T]], model: type[T]) -> T:
        """Read cache first, then store only validated, unqualified success."""
        self._check_open()
        key = make_cache_key(namespace=self._namespace, source=self.source, operation=operation, parameters=request.model_dump(mode="json"))
        hit = await self._read_cache(key, model)
        self._check_open()
        if hit is not None:
            return hit
        result = self._validate_result(await load(), model)
        if not result.warnings and not self._closing:
            raw = json.dumps({"key": key, "result": result.model_dump(mode="json")}, ensure_ascii=False, allow_nan=False).encode("utf-8")
            if len(raw) <= MAX_CACHE_VALUE_BYTES:
                await self._cache_call("write", lambda: self._cache.set(key, raw, ttl_seconds=self._ttl_seconds))
        return result

    async def search_papers(self, request: PaperSearchRequest) -> PaperSearchResult:
        """Cache successful complete searches, including successful empty results."""
        request = PaperSearchRequest.model_validate(request.model_dump(mode="python", warnings="error"))
        return await self._read_through("search", request, lambda: self._provider.search_papers(request), PaperSearchResult)

    async def get_paper_details(self, request: PaperDetailsRequest) -> PaperDetailsResult:
        """Keep versioned and unversioned requests distinct; never cache errors."""
        request = PaperDetailsRequest.model_validate(request.model_dump(mode="python", warnings="error"))
        return await self._read_through("details", request, lambda: self._provider.get_paper_details(request), PaperDetailsResult)
