"""Synthetic metadata only: TTL, key isolation, fallback and cancellation."""

import asyncio
import json
from typing import cast

import pytest
from pydantic import ValidationError

from researchflow.providers.cached import CachedAcademicProvider
from researchflow.reliability.cache import MAX_CACHE_VALUE_BYTES, MemoryTTLCache, make_cache_key
from researchflow.reliability.errors import AcademicError, ErrorCode
from researchflow.schemas import Paper, PaperDetailsRequest, PaperDetailsResult, PaperSearchRequest, PaperSearchResult


class FixtureProvider:
    source = "fixture"

    def __init__(self, *, empty: bool = False, warnings: list[str] | None = None) -> None:
        self.calls = 0
        self.closed = False
        self.empty = empty
        self.warnings = warnings or []
        self.error: Exception | None = None

    def paper(self) -> Paper:
        return Paper(paper_id="synthetic-id", source=self.source, title="Synthetic cached paper", authors=["Fixture Author"])

    async def search_papers(self, request: PaperSearchRequest) -> PaperSearchResult:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return PaperSearchResult(source=self.source, data=[] if self.empty else [self.paper()], warnings=self.warnings)

    async def get_paper_details(self, request: PaperDetailsRequest) -> PaperDetailsResult:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return PaperDetailsResult(source=self.source, data=self.paper(), warnings=self.warnings)

    async def aclose(self) -> None:
        self.closed = True


class RecordingCache(MemoryTTLCache):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.keys: list[str] = []
        self.writes: list[bytes] = []
        self.deletes = 0

    async def get(self, key: str) -> bytes | None:
        self.keys.append(key)
        return await super().get(key)

    async def set(self, key: str, value: bytes, *, ttl_seconds: float) -> None:
        self.writes.append(value)
        await super().set(key, value, ttl_seconds=ttl_seconds)

    async def delete(self, key: str) -> None:
        self.deletes += 1
        await super().delete(key)


def test_ttl_expires_at_the_boundary_and_reads_do_not_extend_it() -> None:
    clock = {"now": 0.0}

    async def run() -> None:
        cache = MemoryTTLCache(clock=lambda: clock["now"])
        await cache.set("fixture", b"metadata", ttl_seconds=2.0)
        clock["now"] = 1.0
        assert await cache.get("fixture") == b"metadata"
        clock["now"] = 2.0
        assert await cache.get("fixture") is None
        await cache.delete("fixture")

    asyncio.run(run())


def test_lru_evicts_the_least_recently_used_entry() -> None:
    async def run() -> None:
        cache = MemoryTTLCache(max_entries=2)
        await cache.set("a", b"a", ttl_seconds=10)
        await cache.set("b", b"b", ttl_seconds=10)
        assert await cache.get("a") == b"a"
        await cache.set("c", b"c", ttl_seconds=10)
        assert await cache.get("b") is None
        assert await cache.get("a") == b"a"
        assert await cache.get("c") == b"c"

    asyncio.run(run())


def test_payload_byte_budget_handles_replacement_eviction_and_oversize() -> None:
    async def run() -> None:
        cache = MemoryTTLCache(max_bytes=5, max_value_bytes=4)
        await cache.set("a", b"aaa", ttl_seconds=10)
        await cache.set("b", b"bb", ttl_seconds=10)
        await cache.set("a", b"aaaa", ttl_seconds=10)
        assert await cache.get("b") is None
        assert await cache.get("a") == b"aaaa"
        await cache.set("a", b"oversized", ttl_seconds=10)
        assert await cache.get("a") is None
        await cache.set("c", b"ccc", ttl_seconds=10)
        assert await cache.get("c") == b"ccc"

    asyncio.run(run())


@pytest.mark.parametrize("ttl", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_ttl_is_rejected_before_storage(ttl: float) -> None:
    async def run() -> None:
        cache = MemoryTTLCache()
        with pytest.raises(ValueError):
            await cache.set("fixture", b"value", ttl_seconds=ttl)
        with pytest.raises(ValueError):
            CachedAcademicProvider(FixtureProvider(), cache=cache, ttl_seconds=ttl)
        assert await cache.get("fixture") is None

    asyncio.run(run())


def test_key_canonicalizes_mapping_order_and_separates_source_operation_and_scope() -> None:
    arguments = dict(namespace="scope-a", source="fixture", operation="search", parameters={"query": "fixture-private-query", "limit": 1})
    key = make_cache_key(**arguments)
    assert key == make_cache_key(**{**arguments, "parameters": {"limit": 1, "query": "fixture-private-query"}})
    assert "fixture-private-query" not in key
    for changed in [{"source": "other"}, {"namespace": "scope-b"}, {"operation": "details"}]:
        assert key != make_cache_key(**{**arguments, **changed})


@pytest.mark.parametrize("operation", ["search", "details", "empty"])
def test_validated_search_details_and_successful_empty_results_hit_cache(operation: str) -> None:
    async def run() -> None:
        provider = FixtureProvider(empty=operation == "empty")
        cache = RecordingCache()
        async with CachedAcademicProvider(provider, cache=cache) as cached:

            async def call():
                if operation == "details":
                    return await cached.get_paper_details(PaperDetailsRequest(paper_id="synthetic-id"))
                return await cached.search_papers(PaperSearchRequest(query="fixture-private-query"))

            first, second = await call(), await call()
            assert first == second and first is not second
            assert provider.calls == 1 and len(cache.writes) == 1
            assert "fixture-private-query" not in cache.writes[0].decode()
        assert provider.closed

    asyncio.run(run())


def test_wrapper_refetches_after_ttl_expires() -> None:
    clock = {"now": 0.0}

    async def run() -> None:
        provider = FixtureProvider()
        async with CachedAcademicProvider(provider, cache=MemoryTTLCache(clock=lambda: clock["now"]), ttl_seconds=2) as cached:
            await cached.search_papers(PaperSearchRequest(query="all:fixture"))
            clock["now"] = 2.0
            await cached.search_papers(PaperSearchRequest(query="all:fixture"))
            assert provider.calls == 2

    asyncio.run(run())


def test_outer_whitespace_and_omitted_defaults_share_a_key() -> None:
    async def run() -> None:
        provider = FixtureProvider()
        async with CachedAcademicProvider(provider, cache=MemoryTTLCache()) as cached:
            await cached.search_papers(PaperSearchRequest(query='  all:"fixture phrase"  '))
            await cached.search_papers(PaperSearchRequest(query='all:"fixture phrase"', limit=10, year_from=None, year_to=None))
            assert provider.calls == 1

    asyncio.run(run())


@pytest.mark.parametrize("changed", [{"query": 'all:"fixture  phrase"'}, {"query": 'all:"Fixture phrase"'}, {"query": "all:fixture phrase"}, {"limit": 2}, {"year_from": 2020}, {"year_to": 2025}])
def test_query_meaning_and_every_filter_remain_distinct(changed: dict[str, object]) -> None:
    async def run() -> None:
        provider = FixtureProvider()
        arguments = {"query": 'all:"fixture phrase"'}
        async with CachedAcademicProvider(provider, cache=MemoryTTLCache()) as cached:
            await cached.search_papers(PaperSearchRequest(**arguments))
            await cached.search_papers(PaperSearchRequest(**{**arguments, **changed}))
            assert provider.calls == 2

    asyncio.run(run())


def test_explicit_versions_and_latest_detail_requests_have_distinct_keys() -> None:
    async def run() -> None:
        provider = FixtureProvider()
        async with CachedAcademicProvider(provider, cache=MemoryTTLCache()) as cached:
            for identifier in ["2611.00001", "2611.00001v1", "2611.00001v2"]:
                await cached.get_paper_details(PaperDetailsRequest(paper_id=identifier))
            assert provider.calls == 3

    asyncio.run(run())


def test_mutating_returned_metadata_does_not_mutate_cached_bytes() -> None:
    async def run() -> None:
        provider = FixtureProvider()
        async with CachedAcademicProvider(provider, cache=MemoryTTLCache()) as cached:
            first = await cached.search_papers(PaperSearchRequest(query="all:fixture"))
            first.data[0].title = "Caller changed title"
            first.data[0].authors.clear()
            first.warnings.append("Caller changed warnings")
            second = await cached.search_papers(PaperSearchRequest(query="all:fixture"))
            assert second.data[0].title == "Synthetic cached paper"
            assert second.data[0].authors == ["Fixture Author"] and second.warnings == []
            assert provider.calls == 1

    asyncio.run(run())


@pytest.mark.parametrize("error", [AcademicError(ErrorCode.NOT_FOUND, source="fixture"), RuntimeError("fixture-private-marker")])
def test_source_failures_are_not_cached_and_a_later_success_can_recover(error: Exception) -> None:
    async def run() -> None:
        provider = FixtureProvider()
        provider.error = error
        cache = RecordingCache()
        async with CachedAcademicProvider(provider, cache=cache) as cached:
            for _ in range(2):
                with pytest.raises(type(error)) as caught:
                    await cached.get_paper_details(PaperDetailsRequest(paper_id="synthetic-id"))
                assert caught.value is error
            assert provider.calls == 2 and cache.writes == []
            provider.error = None
            await cached.get_paper_details(PaperDetailsRequest(paper_id="synthetic-id"))
            await cached.get_paper_details(PaperDetailsRequest(paper_id="synthetic-id"))
            assert provider.calls == 3

    asyncio.run(run())


def test_warned_or_oversized_results_are_returned_without_caching() -> None:
    class LargeProvider(FixtureProvider):
        def paper(self) -> Paper:
            return super().paper().model_copy(update={"abstract": "x" * MAX_CACHE_VALUE_BYTES})

    async def run() -> None:
        for provider in [FixtureProvider(warnings=["Synthetic partial metadata warning"]), LargeProvider()]:
            cache = RecordingCache()
            async with CachedAcademicProvider(provider, cache=cache) as cached:
                await cached.search_papers(PaperSearchRequest(query="all:fixture"))
                await cached.search_papers(PaperSearchRequest(query="all:fixture"))
                assert provider.calls == 2 and cache.writes == []

    asyncio.run(run())


def test_invalid_source_output_is_not_written_to_cache() -> None:
    class BrokenProvider(FixtureProvider):
        async def search_papers(self, request: PaperSearchRequest) -> PaperSearchResult:
            self.calls += 1
            return cast(PaperSearchResult, {"source": self.source, "data": "fixture-private-marker"})

    async def run() -> None:
        provider, cache = BrokenProvider(), RecordingCache()
        async with CachedAcademicProvider(provider, cache=cache) as cached:
            with pytest.raises(ValidationError):
                await cached.search_papers(PaperSearchRequest(query="all:fixture"))
            assert cache.writes == []

    asyncio.run(run())


@pytest.mark.parametrize("operation", ["read", "write", "delete"])
def test_cache_io_failure_falls_back_without_leaking_backend_error(operation: str, caplog: pytest.LogCaptureFixture) -> None:
    class BrokenCache(RecordingCache):
        async def get(self, key: str) -> bytes | None:
            if operation == "read":
                raise RuntimeError("fixture-private-marker")
            return b"invalid JSON" if operation == "delete" else None

        async def set(self, key: str, value: bytes, *, ttl_seconds: float) -> None:
            if operation == "write":
                raise RuntimeError("fixture-private-marker")

        async def delete(self, key: str) -> None:
            raise RuntimeError("fixture-private-marker")

    async def run() -> None:
        provider = FixtureProvider()
        async with CachedAcademicProvider(provider, cache=BrokenCache()) as cached:
            result = await cached.search_papers(PaperSearchRequest(query="all:fixture"))
            assert result.data[0].title == "Synthetic cached paper" and provider.calls == 1

    asyncio.run(run())
    assert "fixture-private-marker" not in caplog.text
    assert f"cache {operation} failed (RuntimeError)" in caplog.text


@pytest.mark.parametrize("kind", ["bad_json", "wrong_key", "wrong_source", "invalid_fields", "oversize"])
def test_corrupt_cached_data_is_deleted_and_replaced(kind: str, caplog: pytest.LogCaptureFixture) -> None:
    class CorruptCache(RecordingCache):
        first = True

        async def get(self, key: str) -> bytes | None:
            if not self.first:
                return await super().get(key)
            self.first = False
            if kind == "bad_json":
                return b"fixture-private-marker"
            if kind == "oversize":
                return b"x" * (MAX_CACHE_VALUE_BYTES + 1)
            value = PaperSearchResult(source="fixture", data=[]).model_dump(mode="json")
            if kind == "wrong_source":
                value["source"] = "other"
            if kind == "invalid_fields":
                value["data"] = "fixture-private-marker"
            return json.dumps({"key": "wrong" if kind == "wrong_key" else key, "result": value}).encode()

    async def run() -> None:
        provider, cache = FixtureProvider(), CorruptCache()
        async with CachedAcademicProvider(provider, cache=cache) as cached:
            first = await cached.search_papers(PaperSearchRequest(query="all:fixture"))
            assert first == await cached.search_papers(PaperSearchRequest(query="all:fixture"))
            assert provider.calls == 1 and cache.deletes == 1

    asyncio.run(run())
    assert "fixture-private-marker" not in caplog.text


def test_two_wrappers_have_separate_namespaces_even_with_a_shared_backend() -> None:
    async def run() -> None:
        cache = RecordingCache()
        first, second = FixtureProvider(), FixtureProvider()
        async with CachedAcademicProvider(first, cache=cache) as a, CachedAcademicProvider(second, cache=cache) as b:
            await a.search_papers(PaperSearchRequest(query="all:fixture"))
            await b.search_papers(PaperSearchRequest(query="all:fixture"))
            await a.search_papers(PaperSearchRequest(query="all:fixture"))
            assert first.calls == second.calls == 1
            assert cache.keys[0] == cache.keys[2] and cache.keys[0] != cache.keys[1]

    asyncio.run(run())


@pytest.mark.parametrize("operation", ["read", "write"])
def test_slow_cache_io_is_bounded_and_falls_back(operation: str, caplog: pytest.LogCaptureFixture) -> None:
    class SlowCache(RecordingCache):
        async def get(self, key: str) -> bytes | None:
            if operation == "read":
                await asyncio.Event().wait()
            return None

        async def set(self, key: str, value: bytes, *, ttl_seconds: float) -> None:
            await asyncio.Event().wait()

    async def run() -> None:
        provider = FixtureProvider()
        async with CachedAcademicProvider(provider, cache=SlowCache(), cache_timeout=0.01) as cached:
            await cached.search_papers(PaperSearchRequest(query="all:fixture"))
            assert provider.calls == 1

    asyncio.run(asyncio.wait_for(run(), timeout=2))
    assert f"cache {operation} failed (TimeoutError)" in caplog.text


@pytest.mark.parametrize("operation", ["read", "write"])
def test_cancellation_during_cache_io_is_not_swallowed(operation: str) -> None:
    async def run() -> None:
        entered = asyncio.Event()

        class WaitingCache(RecordingCache):
            async def get(self, key: str) -> bytes | None:
                if operation == "read":
                    entered.set()
                    await asyncio.Event().wait()
                return None

            async def set(self, key: str, value: bytes, *, ttl_seconds: float) -> None:
                entered.set()
                await asyncio.Event().wait()

        provider = FixtureProvider()
        async with CachedAcademicProvider(provider, cache=WaitingCache(), cache_timeout=1) as cached:
            task = asyncio.create_task(cached.search_papers(PaperSearchRequest(query="all:fixture")))
            await entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert provider.calls == (0 if operation == "read" else 1)
        assert provider.closed

    asyncio.run(asyncio.wait_for(run(), timeout=2))


def test_a_closed_wrapper_cannot_serve_a_warm_cache() -> None:
    async def run() -> None:
        provider = FixtureProvider()
        cached = CachedAcademicProvider(provider, cache=MemoryTTLCache())
        await cached.search_papers(PaperSearchRequest(query="all:fixture"))
        await cached.aclose()
        with pytest.raises(RuntimeError, match="closed"):
            await cached.search_papers(PaperSearchRequest(query="all:fixture"))
        assert provider.closed and provider.calls == 1

    asyncio.run(run())


def test_expired_data_is_not_served_when_the_live_source_fails() -> None:
    clock = {"now": 0.0}

    async def run() -> None:
        provider = FixtureProvider()
        async with CachedAcademicProvider(provider, cache=MemoryTTLCache(clock=lambda: clock["now"]), ttl_seconds=2) as cached:
            await cached.search_papers(PaperSearchRequest(query="all:fixture"))
            clock["now"] = 2.0
            provider.error = AcademicError(ErrorCode.NETWORK_ERROR, source=provider.source)
            with pytest.raises(AcademicError) as caught:
                await cached.search_papers(PaperSearchRequest(query="all:fixture"))
            assert caught.value is provider.error and provider.calls == 2

    asyncio.run(run())


def test_close_while_cache_read_waits_prevents_returning_the_hit() -> None:
    async def run() -> None:
        entered, release = asyncio.Event(), asyncio.Event()

        class PausedCache(RecordingCache):
            pause = False

            async def get(self, key: str) -> bytes | None:
                value = await super().get(key)
                if self.pause:
                    entered.set()
                    await release.wait()
                return value

        provider, cache = FixtureProvider(), PausedCache()
        cached = CachedAcademicProvider(provider, cache=cache, cache_timeout=1)
        await cached.search_papers(PaperSearchRequest(query="all:fixture"))
        cache.pause = True
        task = asyncio.create_task(cached.search_papers(PaperSearchRequest(query="all:fixture")))
        await entered.wait()
        await cached.aclose()
        release.set()
        with pytest.raises(RuntimeError, match="closed"):
            await task
        assert provider.closed and provider.calls == 1

    asyncio.run(asyncio.wait_for(run(), timeout=2))
