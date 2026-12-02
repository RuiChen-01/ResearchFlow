"""Registration/adapter unit tests; no MCP client, network or model requests."""

import asyncio
import json
import logging
import subprocess
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import cast

import httpx
import pytest
from mcp.server.fastmcp import Context
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.session import ServerSession
from mcp.shared.context import RequestContext

from researchflow import server as server_module
from researchflow.providers.arxiv import ArxivAPIError, ArxivIdentifierError, ArxivParseError, ArxivProvider, PaperNotFoundError
from researchflow.providers.base import AcademicProvider
from researchflow.reliability.errors import AcademicError, ErrorCode
from researchflow.schemas import Paper, PaperDetailsRequest, PaperDetailsResult, PaperSearchRequest, PaperSearchResult
from researchflow.server import AcademicMCP, create_server


class FixtureProvider:
    """Track calls and lifecycle while returning explicitly synthetic metadata."""

    source = "fixture"

    def __init__(self, *, error: Exception | None = None, empty: bool = False) -> None:
        self.error = error
        self.empty = empty
        self.calls: list[PaperSearchRequest | PaperDetailsRequest] = []
        self.closed = False
        self.paper = Paper(paper_id="fixture-mcp-001", source=self.source, title="Synthetic MCP fixture", published_at="2026-01-02")

    async def search_papers(self, request: PaperSearchRequest) -> PaperSearchResult:
        self.calls.append(request)
        if self.error is not None:
            raise self.error
        return PaperSearchResult(source=self.source, data=[] if self.empty else [self.paper])

    async def get_paper_details(self, request: PaperDetailsRequest) -> PaperDetailsResult:
        self.calls.append(request)
        if self.error is not None:
            raise self.error
        return PaperDetailsResult(source=self.source, data=self.paper)

    async def aclose(self) -> None:
        self.closed = True


@asynccontextmanager
async def running_server(provider: AcademicProvider, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[AcademicMCP]:
    """Inject request context for direct SDK dispatch without a protocol session."""
    server = create_server(provider_factory=lambda: provider)
    assert server.settings.lifespan is not None
    async with server.settings.lifespan(server) as app_context:
        request_context = RequestContext(request_id="unit-fixture", meta=None, session=cast(ServerSession, object()), lifespan_context=app_context)
        context = Context(request_context=request_context, fastmcp=server)
        monkeypatch.setattr(server, "get_context", lambda: context)
        yield server


def test_registration_is_lazy_and_exposes_flat_schemas_and_structured_outputs() -> None:
    def never_create() -> FixtureProvider:
        pytest.fail("registration must not initialize the provider")

    server = create_server(provider_factory=never_create)
    tools = {tool.name: tool for tool in asyncio.run(server.list_tools())}
    assert set(tools) == {"search_papers", "get_paper_details"}
    search = tools["search_papers"]
    assert set(search.inputSchema["properties"]) == {"query", "limit", "year_from", "year_to"}
    assert search.inputSchema["required"] == ["query"]
    assert search.inputSchema["properties"]["limit"]["default"] == 10
    assert search.inputSchema["properties"]["limit"]["minimum"] == 1
    assert search.inputSchema["properties"]["limit"]["maximum"] == 50
    assert tools["get_paper_details"].inputSchema["required"] == ["paper_id"]
    for tool in tools.values():
        assert tool.annotations.readOnlyHint is True
        assert tool.annotations.destructiveHint is False
        assert set(tool.outputSchema["properties"]) == {"source", "data", "warnings"}
        assert tool.description


def test_dispatch_preserves_result_contract_and_reuses_one_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = FixtureProvider()

    async def run() -> None:
        async with running_server(provider, monkeypatch) as server:
            for name, arguments in [("search_papers", {"query": " all:fixture ", "limit": 2, "year_from": 2020}), ("get_paper_details", {"paper_id": "fixture-mcp-001"})]:
                content, structured = await server.call_tool(name, arguments)
                assert json.loads(content[0].text) == structured
                assert structured["source"] == "fixture"
                assert structured["warnings"] == []
                data = structured["data"][0] if name == "search_papers" else structured["data"]
                assert data["published_at"] == "2026-01-02"
                assert data["doi"] is None
            assert not provider.closed
        assert provider.closed

    asyncio.run(run())
    assert provider.calls == [PaperSearchRequest(query="all:fixture", limit=2, year_from=2020), PaperDetailsRequest(paper_id="fixture-mcp-001")]


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("search_papers", {}),
        ("search_papers", {"query": " "}),
        ("search_papers", {"query": "fixture", "limti": 1}),
        ("search_papers", {"query": "fixture", "limit": True}),
        ("search_papers", {"query": "fixture", "limit": "2"}),
        ("search_papers", {"query": "fixture", "limit": 1.5}),
        ("search_papers", {"query": "fixture", "limit": 51}),
        ("search_papers", {"query": "fixture", "year_from": "2020"}),
        ("search_papers", {"query": "fixture", "year_from": 2026, "year_to": 2020}),
        ("get_paper_details", {"paper_id": " "}),
        ("get_paper_details", {"paper_id": "fixture", "unknown": "fixture-private-marker"}),
    ],
)
def test_raw_arguments_fail_before_provider_or_sdk_coercion(name: str, arguments: dict[str, object], monkeypatch: pytest.MonkeyPatch) -> None:
    provider = FixtureProvider()

    async def run() -> None:
        async with running_server(provider, monkeypatch) as server:
            with pytest.raises(ToolError, match="Invalid") as caught:
                await server.call_tool(name, arguments)
            assert "fixture-private-marker" not in str(caught.value)
        assert provider.closed

    asyncio.run(run())
    assert provider.calls == []


def test_unknown_tool_fails_without_echoing_untrusted_name(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = FixtureProvider()

    async def run() -> None:
        async with running_server(provider, monkeypatch) as server:
            with pytest.raises(ToolError, match="Unknown academic tool") as caught:
                await server.call_tool("fixture-private-marker", {})
            assert "fixture-private-marker" not in str(caught.value)

    asyncio.run(run())
    assert provider.calls == []


@pytest.mark.parametrize(
    "error, message",
    [
        (PaperNotFoundError(), "not_found"),
        (ArxivParseError(), "parse_error"),
        (ArxivAPIError(), "api_error"),
        (AcademicError(ErrorCode.TIMEOUT, source="fixture"), "timeout"),
        (AcademicError(ErrorCode.NETWORK_ERROR, source="fixture"), "network_error"),
        (ArxivIdentifierError(), "invalid_request"),
        (ValueError("fixture-private-marker"), "failed unexpectedly"),
        (RuntimeError("fixture-private-marker"), "failed unexpectedly"),
        (httpx.ReadTimeout("fixture-private-marker"), "internal_error"),
    ],
)
def test_provider_failures_raise_safe_tool_errors(error: Exception, message: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    provider = FixtureProvider(error=error)

    async def run() -> None:
        async with running_server(provider, monkeypatch) as server:
            with pytest.raises(ToolError, match=message) as caught:
                await server.call_tool("get_paper_details", {"paper_id": "fixture-mcp-001"})
            assert "fixture-private-marker" not in str(caught.value)
        assert provider.closed

    asyncio.run(run())
    assert "fixture-private-marker" not in caplog.text


def test_http_failure_reports_status_without_echoing_query_url(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = FixtureProvider(error=AcademicError(ErrorCode.RATE_LIMITED, source="fixture", http_status=429))

    async def run() -> None:
        async with running_server(provider, monkeypatch) as server:
            with pytest.raises(ToolError, match="rate_limited") as caught:
                await server.call_tool("search_papers", {"query": "all:fixture"})
            assert "fixture-private-marker" not in str(caught.value)
            payload = json.loads(str(caught.value)[str(caught.value).index("{") :])
            assert payload["http_status"] == 429

    asyncio.run(run())


def test_invalid_provider_output_is_internal_error_without_validation_input_leak(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    class BrokenProvider(FixtureProvider):
        async def get_paper_details(self, request: PaperDetailsRequest) -> PaperDetailsResult:
            return cast(PaperDetailsResult, {"source": "fixture", "data": "fixture-private-marker"})

    async def run() -> None:
        async with running_server(BrokenProvider(), monkeypatch) as server:
            with pytest.raises(ToolError, match="internal_error") as caught:
                await server.call_tool("get_paper_details", {"paper_id": "fixture-mcp-001"})
            assert "fixture-private-marker" not in str(caught.value)

    asyncio.run(run())
    assert "ValidationError" in caplog.text
    assert "fixture-private-marker" not in caplog.text


def test_mutated_nested_output_model_cannot_bypass_the_error_boundary(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    provider = FixtureProvider()
    # model_copy deliberately skips validation, simulating a provider defect.
    provider.paper = provider.paper.model_copy(update={"title": ["fixture-private-marker"]})

    async def run() -> None:
        async with running_server(provider, monkeypatch) as server:
            with pytest.raises(ToolError, match="internal_error") as caught:
                await server.call_tool("get_paper_details", {"paper_id": "fixture-mcp-001"})
            assert "fixture-private-marker" not in str(caught.value)

    asyncio.run(run())
    assert "fixture-private-marker" not in caplog.text


def test_invalid_arxiv_id_is_a_tool_error_before_http(monkeypatch: pytest.MonkeyPatch) -> None:
    def never_request(request: httpx.Request) -> httpx.Response:
        pytest.fail("invalid arXiv IDs must not make an HTTP request")

    async def run() -> None:
        provider = ArxivProvider(transport=httpx.MockTransport(never_request))
        async with running_server(provider, monkeypatch) as server:
            with pytest.raises(ToolError, match="invalid_request"):
                await server.call_tool("get_paper_details", {"paper_id": "not-an-arxiv-id"})

    asyncio.run(run())


def test_empty_search_remains_successful(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        async with running_server(FixtureProvider(empty=True), monkeypatch) as server:
            _, structured = await server.call_tool("search_papers", {"query": "all:fixture"})
            assert structured == {"source": "fixture", "data": [], "warnings": []}

    asyncio.run(run())


def test_cancellation_is_preserved_and_lifespan_closes(monkeypatch: pytest.MonkeyPatch) -> None:
    class CancelledProvider(FixtureProvider):
        async def search_papers(self, request: PaperSearchRequest) -> PaperSearchResult:
            raise asyncio.CancelledError()

    provider = CancelledProvider()

    async def run() -> None:
        with pytest.raises(asyncio.CancelledError):
            async with running_server(provider, monkeypatch) as server:
                await server.call_tool("search_papers", {"query": "all:fixture"})
        assert provider.closed

    asyncio.run(run())


def test_main_selects_stdio_and_writes_diagnostics_to_stderr(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    selected: list[str] = []

    class Runner:
        def run(self, *, transport: str) -> None:
            selected.append(transport)
            logging.getLogger("researchflow.fixture").warning("Synthetic startup diagnostic")

    with monkeypatch.context() as patch:
        # Keep pytest's logging handlers intact after exercising force=True.
        patch.setattr(logging.getLogger(), "handlers", [])
        patch.setattr(logging.getLogger(), "level", logging.getLogger().level)
        patch.setattr(server_module, "create_server", lambda: Runner())
        server_module.main()
    captured = capsys.readouterr()
    assert selected == ["stdio"]
    assert captured.out == ""
    assert "Synthetic startup diagnostic" in captured.err


def test_stdio_entrypoint_exits_on_eof_with_clean_stdout() -> None:
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run([sys.executable, "-m", "researchflow.server"], input="", capture_output=True, text=True, cwd=root, timeout=15)
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""


def test_default_lifespan_lazily_caches_and_deduplicates_public_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    class DuplicateFixture(FixtureProvider):
        async def search_papers(self, request: PaperSearchRequest) -> PaperSearchResult:
            result = await super().search_papers(request)
            result.data.append(result.data[0].model_copy(deep=True))
            return result

    provider = DuplicateFixture()
    creations: list[FixtureProvider] = []

    def fixture_factory() -> FixtureProvider:
        creations.append(provider)
        return provider

    monkeypatch.setattr(server_module, "ArxivProvider", fixture_factory)
    server = create_server()
    assert creations == []

    async def run() -> None:
        assert server.settings.lifespan is not None
        async with server.settings.lifespan(server) as context:
            first = await context.provider.search_papers(PaperSearchRequest(query="all:fixture"))
            second = await context.provider.search_papers(PaperSearchRequest(query="all:fixture"))
            assert first == second
            assert len(first.data) == 1 and first.warnings == ["Removed 1 duplicate paper records; kept first-seen metadata."]
            assert len(provider.calls) == len(creations) == 1
        assert provider.closed

    asyncio.run(run())
