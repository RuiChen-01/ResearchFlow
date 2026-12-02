"""Isolated stdio recovery fixture: production retries, synthetic bounded HTTP."""

import asyncio
import json
import logging
import sys
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import ExitStack, asynccontextmanager, contextmanager
from unittest.mock import patch

import httpx

from researchflow.providers import arxiv
from researchflow.reliability import concurrency, retry
from researchflow.reliability.concurrency import RequestGate
from researchflow.reliability.errors import AcademicError, ErrorCode
from researchflow.schemas import PaperDetailsRequest, PaperDetailsResult, PaperSearchRequest, PaperSearchResult
from researchflow.server import create_server
from researchflow.tests.stdio_fixture_server import FIXTURE_ID, fixture_feed

MAX_PROVIDER_CALLS = 4
MAX_HTTP_ATTEMPTS = 8
WARNING = "Synthetic recovery fixture; not a real publication."
logger = logging.getLogger(__name__)


@contextmanager
def virtual_clock() -> Iterator[None]:
    """Scope all clock patches to this isolated fixture lifetime, restoring on exit."""
    now = [0.0]

    async def sleep(delay: float) -> None:
        now[0] += delay
        await asyncio.sleep(0)

    with ExitStack() as stack:
        for module in (arxiv, retry, concurrency):
            stack.enter_context(patch.object(module, "monotonic", lambda: now[0]))
        for module in (retry, concurrency):
            stack.enter_context(patch.object(module, "sleep", sleep))
        stack.enter_context(patch.object(arxiv, "REQUEST_INTERVAL", 0.0))
        stack.enter_context(patch.object(retry, "uniform", lambda lower, upper: 0.0))
        yield


class BudgetGate(RequestGate):
    """Reject the next attempt before HTTPX dispatch, inside the production gate."""

    def __init__(self) -> None:
        super().__init__(min_interval=0.0)
        self.reserved = 0
        self.rejections = 0

    @asynccontextmanager
    async def slot(self, *, deadline: float, check_open: Callable[[], None]) -> AsyncIterator[None]:
        async with super().slot(deadline=deadline, check_open=check_open):
            if self.reserved >= MAX_HTTP_ATTEMPTS:
                self.rejections += 1
                raise AcademicError(ErrorCode.INVALID_REQUEST, source="recovery_fixture")
            self.reserved += 1
            yield


class RecoveryProvider:
    """Cap admitted provider operations and transport attempts independently."""

    source = "arxiv"

    def __init__(self) -> None:
        self.provider_calls = 0
        self.provider_rejections = 0
        self.http_events: list[dict] = []
        self._recover_attempts = 0
        self._gate = BudgetGate()
        self._provider = arxiv.ArxivProvider(transport=httpx.MockTransport(self._respond), request_gate=self._gate)

    def snapshot(self) -> dict:
        return {
            "kind": "synthetic_recovery_fixture",
            "provider_calls": self.provider_calls,
            "provider_rejections": self.provider_rejections,
            "mock_http_attempts": len(self.http_events),
            "http_reserved_slots": self._gate.reserved,
            "http_rejections": self._gate.rejections,
            "http_events": list(self.http_events),
            "real_academic_http_requests": 0,
        }

    def _admit(self) -> None:
        # No await between check/increment: atomic within this fixture event loop.
        if self.provider_calls >= MAX_PROVIDER_CALLS:
            self.provider_rejections += 1
            raise AcademicError(ErrorCode.INVALID_REQUEST, source="recovery_fixture")
        self.provider_calls += 1

    def _respond(self, request: httpx.Request) -> httpx.Response:
        assert len(self.http_events) < MAX_HTTP_ATTEMPTS, "Fixture gate failed to cap dispatch"
        query = request.url.params.get("search_query")
        paper_id = request.url.params.get("id_list")
        tag = "timeout" if query == "all:recovery-timeout" else "recover_429" if query == "all:recovery-429" else "details" if paper_id == FIXTURE_ID else "unsupported"
        self.http_events.append({"attempt": len(self.http_events) + 1, "scenario": tag})
        if tag == "timeout":
            raise httpx.ReadTimeout("Synthetic recovery timeout", request=request)
        if tag == "recover_429":
            self._recover_attempts += 1
            if self._recover_attempts == 1:
                return httpx.Response(429, headers={"Retry-After": "3"})
        if tag == "unsupported":
            raise AcademicError(ErrorCode.INVALID_REQUEST, source="recovery_fixture")
        return httpx.Response(200, content=fixture_feed())

    async def search_papers(self, request: PaperSearchRequest) -> PaperSearchResult:
        try:
            self._admit()
            if request.query not in {"all:recovery-timeout", "all:recovery-429"} or request.limit != 1 or request.year_from is not None or request.year_to is not None:
                raise AcademicError(ErrorCode.INVALID_REQUEST, source="recovery_fixture")
            result = await self._provider.search_papers(request)
            return result.model_copy(update={"warnings": [*result.warnings, WARNING]})
        finally:
            logger.warning("RECOVERY_SNAPSHOT %s", json.dumps(self.snapshot()))

    async def get_paper_details(self, request: PaperDetailsRequest) -> PaperDetailsResult:
        try:
            self._admit()
            if request.paper_id != FIXTURE_ID:
                raise AcademicError(ErrorCode.INVALID_REQUEST, source="recovery_fixture")
            result = await self._provider.get_paper_details(request)
            return result.model_copy(update={"warnings": [*result.warnings, WARNING]})
        finally:
            logger.warning("RECOVERY_SNAPSHOT %s", json.dumps(self.snapshot()))

    async def aclose(self) -> None:
        await self._provider.aclose()
        logger.warning("RECOVERY_CLOSED %s", json.dumps(self.snapshot()))


def main() -> None:
    """Run only in an isolated subprocess; reserve stdout for MCP messages."""
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr, format="%(message)s", force=True)
    with virtual_clock():
        create_server(provider_factory=RecoveryProvider).run(transport="stdio")


if __name__ == "__main__":
    main()
