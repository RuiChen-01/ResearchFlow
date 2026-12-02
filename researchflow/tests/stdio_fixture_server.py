"""Test-only stdio entrypoint: real MCP/arXiv code, synthetic HTTP responses."""

import asyncio
import json
import logging
import sys
import xml.etree.ElementTree as ET
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from copy import deepcopy

import httpx

from researchflow.providers import arxiv
from researchflow.providers.arxiv import ArxivProvider
from researchflow.providers.cached import CachedAcademicProvider
from researchflow.providers.deduplicated import DeduplicatingAcademicProvider
from researchflow.reliability import concurrency, retry
from researchflow.reliability.cache import MemoryTTLCache
from researchflow.schemas import PaperDetailsRequest, PaperDetailsResult, PaperSearchRequest, PaperSearchResult
from researchflow.server import create_server

logger = logging.getLogger(__name__)
FIXTURE_ID = "2611.00001v1"
OBSERVED_QUERIES = {
    "http_401": "all:fixture-401",
    "http_429": "all:fixture-429",
    "http_500": "all:fixture-500",
    "timeout": "all:fixture-timeout",
    "connection": "all:fixture-connection",
    "second_page_failure": "all:fixture-page-failure",
    "recover_429": "all:fixture-recover-429",
    "recover_503": "all:fixture-recover-503",
    "recover_connect_timeout": "all:fixture-recover-connect-timeout",
    "retry_after_over_budget": "all:fixture-long-retry-after",
    "cache_expiry": "all:fixture-cache-expiry",
    "cache_clock_advance": "all:fixture-cache-clock-advance",
    "cache_failure": "all:fixture-cache-failure",
    "dedup_duplicates": "all:fixture-dedup",
    "dedup_titles": "all:fixture-dedup-titles",
    "dedup_versions": "all:fixture-dedup-versions",
}


def fixture_feed(*, found: bool = True, total: int = 1, start: int = 0, api_error: bool = False) -> bytes:
    """Create explicitly synthetic Atom; none of these records are real papers."""
    root = ET.Element(f"{arxiv.ATOM}feed")
    ET.SubElement(root, f"{arxiv.OPENSEARCH}totalResults").text = str(total if found else 0)
    ET.SubElement(root, f"{arxiv.OPENSEARCH}startIndex").text = str(start)
    if found:
        node = ET.SubElement(root, f"{arxiv.ATOM}entry")
        ET.SubElement(node, f"{arxiv.ATOM}id").text = "http://arxiv.org/api/errors#synthetic_error" if api_error else f"http://arxiv.org/abs/{FIXTURE_ID}"
        ET.SubElement(node, f"{arxiv.ATOM}title").text = "Error" if api_error else "Synthetic stdio fixture paper"
        ET.SubElement(node, f"{arxiv.ATOM}published").text = "2026-01-02T00:00:00Z"
        ET.SubElement(node, f"{arxiv.ATOM}summary").text = "FIXTURE_PRIVATE_INPUT" if api_error else "Synthetic abstract for offline MCP verification."
        ET.SubElement(ET.SubElement(node, f"{arxiv.ATOM}author"), f"{arxiv.ATOM}name").text = "Fixture Author"
        ET.SubElement(node, f"{arxiv.ATOM}link", {"rel": "alternate", "href": f"https://arxiv.org/abs/{FIXTURE_ID}"})
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


class FixtureTransport(httpx.MockTransport):
    """Keep every HTTP operation in this child process inside MockTransport."""

    def __init__(self) -> None:
        self.requests = 0
        self.active = 0
        self.max_active = 0
        self.starts: dict[str, list[float]] = {case: [] for case in OBSERVED_QUERIES}
        super().__init__(self.respond)

    async def respond(self, request: httpx.Request) -> httpx.Response:
        """Expose overlapping transport handlers if the gate stops serializing."""
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(0)
            return self._respond(request)
        finally:
            self.active -= 1

    def _respond(self, request: httpx.Request) -> httpx.Response:
        """Inject success/failure cases; reject any unrecognized fixture query."""
        self.requests += 1
        query = request.url.params.get("search_query")
        identifier = request.url.params.get("id_list")
        for case, known_query in OBSERVED_QUERIES.items():
            if query == known_query:
                self.starts[case].append(arxiv.monotonic())
        dedup_ids = {
            "all:fixture-dedup": [FIXTURE_ID, FIXTURE_ID, FIXTURE_ID],
            "all:fixture-dedup-titles": [FIXTURE_ID, "2611.00002v1"],
            "all:fixture-dedup-versions": [FIXTURE_ID, "2611.00001v2"],
        }
        if query in dedup_ids:
            ids = dedup_ids[query]
            root = ET.fromstring(fixture_feed(total=len(ids)))
            template = root.find(f"{arxiv.ATOM}entry")
            assert template is not None
            root.remove(template)
            for paper_id in ids:
                node = deepcopy(template)
                node.find(f"{arxiv.ATOM}id").text = f"http://arxiv.org/abs/{paper_id}"
                for link in node.findall(f"{arxiv.ATOM}link"):
                    link.set("href", f"https://arxiv.org/abs/{paper_id}")
                root.append(node)
            return httpx.Response(200, content=ET.tostring(root, encoding="utf-8"))
        recovery_cases = {"all:fixture-recover-429": ("recover_429", 429), "all:fixture-recover-503": ("recover_503", 503), "all:fixture-recover-connect-timeout": ("recover_connect_timeout", None)}
        if query in recovery_cases:
            case, status = recovery_cases[query]
            if len(self.starts[case]) == 1:
                if status is None:
                    raise httpx.ConnectTimeout("FIXTURE_PRIVATE_INPUT", request=request)
                return httpx.Response(status, text="FIXTURE_PRIVATE_INPUT", headers={"Retry-After": "5"})
            return httpx.Response(200, content=fixture_feed())
        if query == "all:fixture-long-retry-after":
            return httpx.Response(429, text="FIXTURE_PRIVATE_INPUT", headers={"Retry-After": "86400"})
        if query in {"all:fixture", "all:fixture-concurrent", "all:fixture-cache-expiry", "all:fixture-cache-clock-advance", "all:fixture-cache-failure", "all:fixture-uncached"} or identifier in {FIXTURE_ID, "2611.00001"}:
            return httpx.Response(200, content=fixture_feed())
        if query == "all:fixture-empty" or identifier == "2611.99999":
            return httpx.Response(200, content=fixture_feed(found=False))
        status_cases = {"all:fixture-401": 401, "all:fixture-403": 403, "all:fixture-404": 404, "all:fixture-408": 408, "all:fixture-429": 429, "all:fixture-500": 500}
        if query in status_cases:
            return httpx.Response(status_cases[query], text="FIXTURE_PRIVATE_INPUT", headers={"X-Test-Secret": "FIXTURE_PRIVATE_INPUT"})
        if query == "all:fixture-timeout":
            raise httpx.ReadTimeout("FIXTURE_PRIVATE_INPUT", request=request)
        if query == "all:fixture-connection":
            raise httpx.ConnectError("FIXTURE_PRIVATE_INPUT", request=request)
        if query == "all:fixture-malformed":
            return httpx.Response(200, content=b"<malformed")
        if query == "all:fixture-api-error":
            return httpx.Response(200, content=fixture_feed(api_error=True))
        if query == "all:fixture-page-failure":
            if request.url.params["start"] == "0":
                return httpx.Response(200, content=fixture_feed(total=2))
            return httpx.Response(503)
        if query == "all:fixture-crash":
            raise RuntimeError("FIXTURE_PRIVATE_INPUT")
        raise AssertionError("Unrecognized offline HTTP fixture")

    async def aclose(self) -> None:
        await super().aclose()
        logger.warning("FIXTURE_TRANSPORT_CLOSED requests=%d", self.requests)
        logger.warning("FIXTURE_CONCURRENCY max_active=%d active_at_close=%d", self.max_active, self.active)
        # Only predeclared fixture labels/times; never log arbitrary input.
        logger.warning("FIXTURE_RETRY_STARTS %s", json.dumps(self.starts))


class ObservedArxivProvider(ArxivProvider):
    """Test-only entry barrier/counters; inherited HTTP/gate logic stays real."""

    def __init__(self, transport: FixtureTransport, clock: dict[str, float]) -> None:
        super().__init__(transport=transport)
        self.active_operations = 0
        self.max_active_operations = 0
        self._batch_entries = 0
        self._batch_ready = asyncio.Event()
        self._clock = clock

    @asynccontextmanager
    async def _observed_operation(self, *, parallel: bool) -> AsyncIterator[None]:
        self.active_operations += 1
        self.max_active_operations = max(self.max_active_operations, self.active_operations)
        try:
            if parallel:
                self._batch_entries += 1
                if self._batch_entries == 2:
                    self._batch_ready.set()
                async with asyncio.timeout(2):
                    await self._batch_ready.wait()
            yield
        finally:
            self.active_operations -= 1

    async def search_papers(self, request: PaperSearchRequest) -> PaperSearchResult:
        if request.query == "all:fixture-cache-clock-advance":
            self._clock["now"] += 300.0
        async with self._observed_operation(parallel=request.query == "all:fixture-concurrent"):
            return await super().search_papers(request)

    async def get_paper_details(self, request: PaperDetailsRequest) -> PaperDetailsResult:
        async with self._observed_operation(parallel=request.paper_id == "2611.00001"):
            return await super().get_paper_details(request)

    async def aclose(self) -> None:
        await super().aclose()
        logger.warning("FIXTURE_PROVIDER_OPERATIONS max_active=%d active_at_close=%d", self.max_active_operations, self.active_operations)


class FixtureCache(MemoryTTLCache):
    """Record observed cache operations; inject failures only in named cases."""

    def __init__(self, clock: dict[str, float]) -> None:
        super().__init__(clock=lambda: clock["now"])
        self.fail_io = False
        self.counts = {"hits": 0, "misses": 0, "read_failures": 0, "writes": 0, "write_failures": 0}

    async def get(self, key: str) -> bytes | None:
        if self.fail_io:
            self.counts["read_failures"] += 1
            raise RuntimeError("FIXTURE_PRIVATE_INPUT")
        value = await super().get(key)
        self.counts["misses" if value is None else "hits"] += 1
        return value

    async def set(self, key: str, value: bytes, *, ttl_seconds: float) -> None:
        if self.fail_io:
            self.counts["write_failures"] += 1
            raise RuntimeError("FIXTURE_PRIVATE_INPUT")
        await super().set(key, value, ttl_seconds=ttl_seconds)
        self.counts["writes"] += 1


class FixtureCachedProvider(CachedAcademicProvider):
    """The production cache wrapper with test-only backend fault selection."""

    def __init__(self, provider: ArxivProvider, cache: FixtureCache) -> None:
        super().__init__(provider, cache=cache)
        self._fixture_cache = cache

    async def search_papers(self, request: PaperSearchRequest) -> PaperSearchResult:
        fail = request.query == "all:fixture-cache-failure"
        if fail:
            self._fixture_cache.fail_io = True
        try:
            return await super().search_papers(request)
        finally:
            if fail:
                self._fixture_cache.fail_io = False

    async def aclose(self) -> None:
        await super().aclose()
        logger.warning("FIXTURE_CACHE_COUNTS %s", json.dumps(self._fixture_cache.counts))


def fixture_provider() -> DeduplicatingAcademicProvider:
    """Use virtual retry time and no pacing only inside the offline child."""
    clock = {"now": 0.0}

    async def virtual_sleep(delay: float) -> None:
        clock["now"] += delay
        await asyncio.sleep(0)

    arxiv.REQUEST_INTERVAL = 0.0
    arxiv.monotonic = lambda: clock["now"]
    retry.monotonic = lambda: clock["now"]
    concurrency.monotonic = lambda: clock["now"]
    concurrency.sleep = virtual_sleep
    retry.sleep = virtual_sleep
    retry.uniform = lambda lower, upper: (lower + upper) / 2
    logger.warning("FIXTURE_PROVIDER_CREATED")
    return DeduplicatingAcademicProvider(FixtureCachedProvider(ObservedArxivProvider(FixtureTransport(), clock), FixtureCache(clock)))


def main() -> None:
    """Run the production server factory with a test-only provider factory."""
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s", force=True)
    create_server(provider_factory=fixture_provider).run(transport="stdio")


if __name__ == "__main__":
    main()
