"""Offline Atom fixtures only: IDs, authors and DOI below are synthetic."""

import asyncio
import json
import traceback
import xml.etree.ElementTree as ET
from datetime import UTC, date, datetime
from email.utils import format_datetime

import httpx
import pytest

from researchflow.providers import arxiv
from researchflow.providers.arxiv import ArxivAPIError, ArxivIdentifierError, ArxivParseError, ArxivProvider, PaperNotFoundError
from researchflow.reliability import concurrency, retry
from researchflow.reliability.concurrency import RequestGate
from researchflow.reliability.errors import AcademicError, ErrorCode
from researchflow.schemas import PaperDetailsRequest, PaperSearchRequest


def entry(identifier: str = "2611.00001v2", *, optional: bool = True) -> ET.Element:
    """Build synthetic metadata, never retrieve a real publication."""
    node = ET.Element(f"{arxiv.ATOM}entry")
    ET.SubElement(node, f"{arxiv.ATOM}id").text = f"http://arxiv.org/abs/{identifier}"
    ET.SubElement(node, f"{arxiv.ATOM}title").text = " Synthetic\n  paper & fixture "
    if optional:
        ET.SubElement(node, f"{arxiv.ATOM}published").text = "2026-01-01T00:30:00+01:00"
        ET.SubElement(node, f"{arxiv.ATOM}updated").text = "2026-11-20T00:00:00Z"
        ET.SubElement(node, f"{arxiv.ATOM}summary").text = " Synthetic\n abstract. "
        for name in ["Fixture Author A", "Fixture Author B"]:
            ET.SubElement(ET.SubElement(node, f"{arxiv.ATOM}author"), f"{arxiv.ATOM}name").text = name
        ET.SubElement(node, f"{arxiv.ARXIV}doi").text = "10.0000/synthetic-fixture"
        ET.SubElement(node, f"{arxiv.ATOM}link", {"rel": "alternate", "href": f"http://arxiv.org/abs/{identifier}"})
        ET.SubElement(node, f"{arxiv.ATOM}link", {"rel": "related", "title": "pdf", "href": f"http://arxiv.org/pdf/{identifier}"})
    return node


def feed(entries: list[ET.Element], *, total: int | str | None = None, start: int | str | None = 0) -> bytes:
    """Generate namespace-aware XML and pagination metadata for the mock API."""
    root = ET.Element(f"{arxiv.ATOM}feed")
    if total is not None:
        ET.SubElement(root, f"{arxiv.OPENSEARCH}totalResults").text = str(total)
    if start is not None:
        ET.SubElement(root, f"{arxiv.OPENSEARCH}startIndex").text = str(start)
    root.extend(entries)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


@pytest.fixture(autouse=True)
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Advance virtual time for pacing; no three-second wall-clock waits."""
    clock: dict[str, object] = {"now": 0.0, "sleeps": []}

    async def fake_sleep(delay: float) -> None:
        clock["sleeps"].append(delay)
        clock["now"] += delay
        await asyncio.sleep(0)

    monkeypatch.setattr(arxiv, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(concurrency, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(concurrency, "sleep", fake_sleep)
    monkeypatch.setattr(retry, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(retry, "sleep", fake_sleep)
    monkeypatch.setattr(retry, "uniform", lambda lower, upper: (lower + upper) / 2)
    return clock


def search_response(content: bytes) -> object:
    """Exercise the public search API through httpx, including the parser."""

    async def run() -> object:
        async with ArxivProvider(transport=httpx.MockTransport(lambda request: httpx.Response(200, content=content))) as provider:
            return await provider.search_papers(PaperSearchRequest(query="all:synthetic", limit=1))

    return asyncio.run(run())


def test_search_maps_atom_metadata_and_utc_first_publication_date() -> None:
    result = search_response(feed([entry()], total=1))
    paper = result.data[0]
    assert result.source == paper.source == "arxiv"
    assert paper.paper_id == "2611.00001v2"
    assert paper.title == "Synthetic paper & fixture"
    assert paper.abstract == "Synthetic abstract."
    assert paper.authors == ["Fixture Author A", "Fixture Author B"]
    assert paper.published_at == date(2025, 12, 31)
    assert paper.doi == "10.0000/synthetic-fixture"
    assert str(paper.url) == "http://arxiv.org/abs/2611.00001v2"
    assert str(paper.pdf_url) == "http://arxiv.org/pdf/2611.00001v2"


def test_missing_and_blank_optional_fields_remain_unknown() -> None:
    node = entry(optional=False)
    ET.SubElement(node, f"{arxiv.ATOM}summary").text = " \n "
    ET.SubElement(node, f"{arxiv.ATOM}updated").text = "2026-11-20T00:00:00Z"
    ET.SubElement(node, f"{arxiv.ATOM}author")
    paper = search_response(feed([node], total=1)).data[0]
    assert paper.authors == []
    assert paper.published_at is paper.abstract is paper.doi is paper.url is paper.pdf_url is None


@pytest.mark.parametrize("value, expected", [("2026-01-02T00:00:00Z", date(2026, 1, 2)), ("2026-01-02T23:30:00-02:00", date(2026, 1, 3))])
def test_publication_timestamps(value: str, expected: date) -> None:
    node = entry()
    node.find(f"{arxiv.ATOM}published").text = value
    assert search_response(feed([node], total=1)).data[0].published_at == expected


@pytest.mark.parametrize("value", ["2026-02-30T00:00:00Z", "2026-01-01", "2026-01-01T00:00:00", "invalid"])
def test_invalid_present_date_is_a_parse_failure(value: str) -> None:
    node = entry()
    node.find(f"{arxiv.ATOM}published").text = value
    with pytest.raises(ArxivParseError):
        search_response(feed([node], total=1))


@pytest.mark.parametrize("tag, value", [("title", " "), ("id", "https://example.org/abs/2611.00001"), ("id", "http://arxiv.org/abs/not-an-id")])
def test_invalid_required_metadata_fails_instead_of_skipping_paper(tag: str, value: str) -> None:
    node = entry()
    node.find(f"{arxiv.ATOM}{tag}").text = value
    with pytest.raises(ArxivParseError):
        search_response(feed([node], total=1))


def test_invalid_present_link_is_a_parse_failure() -> None:
    node = entry()
    node.find(f"{arxiv.ATOM}link").set("href", "javascript:synthetic")
    with pytest.raises(ArxivParseError):
        search_response(feed([node], total=1))


@pytest.mark.parametrize("content", [b"<feed", b"<html/>", b'<feed xmlns="http://www.w3.org/2005/Atom"/>', b'<!DOCTYPE feed [<!ENTITY fixture "expanded">]><feed>&fixture;</feed>'])
def test_malformed_non_atom_missing_pagination_and_dtd_fail(content: bytes) -> None:
    with pytest.raises(ArxivParseError):
        search_response(content)


def test_atom_error_entry_is_not_a_paper_even_on_http_200() -> None:
    node = entry()
    node.find(f"{arxiv.ATOM}id").text = "http://arxiv.org/api/errors#synthetic_error"
    node.find(f"{arxiv.ATOM}title").text = "Error"
    with pytest.raises(ArxivAPIError, match="API error"):
        search_response(feed([node], total=1))


@pytest.mark.parametrize("total, start", [("invalid", 0), (-1, 0), (1, -1), (0, 0), (3, 1)])
def test_invalid_or_mismatched_pagination_fails(total: int | str, start: int) -> None:
    with pytest.raises(ArxivParseError):
        search_response(feed([entry()], total=total, start=start))


def test_empty_search_success_and_premature_empty_page_failure() -> None:
    assert search_response(feed([], total=0)).data == []
    with pytest.raises(ArxivParseError):
        search_response(feed([], total=1))


def test_pagination_respects_remaining_limit_and_encoded_query() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        start = int(request.url.params["start"])
        count = int(request.url.params["max_results"])
        # Deliberately short first page: do not mistake a partial page for EOF.
        size = 3 if start == 0 else count
        return httpx.Response(200, content=feed([entry(f"2611.{index + 1:05d}v1") for index in range(start, start + size)], total=100, start=start))

    async def run() -> None:
        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            result = await provider.search_papers(PaperSearchRequest(query='ti:"synthetic & test" OR all:fixture', limit=12, year_from=2020, year_to=2021))
        assert len(result.data) == 12
        assert result.data[-1].paper_id == "2611.00012v1"

    asyncio.run(run())
    assert [(r.url.params["start"], r.url.params["max_results"]) for r in requests] == [("0", "10"), ("3", "9")]
    assert requests[0].url.params["search_query"] == '(ti:"synthetic & test" OR all:fixture) AND submittedDate:[202001010000 TO 202112312359]'
    assert requests[0].url.host == "export.arxiv.org"
    assert requests[0].url.params["sortBy"] == "relevance"
    assert requests[0].extensions["timeout"] == {"connect": 5.0, "read": 20.0, "write": 20.0, "pool": 20.0}


@pytest.mark.parametrize("bounds, expected", [({"year_from": 2020}, "202001010000 TO 999912312359"), ({"year_to": 2020}, "000101010000 TO 202012312359")])
def test_one_sided_year_range(bounds: dict[str, int], expected: str) -> None:
    seen: list[str] = []

    async def run() -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request.url.params["search_query"])
            return httpx.Response(200, content=feed([], total=0))

        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            await provider.search_papers(PaperSearchRequest(query="all:synthetic", **bounds))

    asyncio.run(run())
    assert seen == [f"(all:synthetic) AND submittedDate:[{expected}]"]


def test_maximum_limit_stops_without_fetching_an_extra_page() -> None:
    starts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        start = int(request.url.params["start"])
        starts.append(start)
        return httpx.Response(200, content=feed([entry(f"2611.{index + 1:05d}") for index in range(start, start + 10)], total=100, start=start))

    async def run() -> None:
        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            result = await provider.search_papers(PaperSearchRequest(query="all:synthetic", limit=50))
            assert len(result.data) == 50

    asyncio.run(run())
    assert starts == [0, 10, 20, 30, 40]


def test_overfull_page_is_rejected_instead_of_silently_truncated() -> None:
    with pytest.raises(ArxivParseError):
        search_response(feed([entry("2611.00001"), entry("2611.00002")], total=2))


def test_second_page_failure_does_not_return_partial_success() -> None:
    starts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        start = int(request.url.params["start"])
        starts.append(start)
        if start:
            return httpx.Response(503)
        return httpx.Response(200, content=feed([entry(f"2611.{index + 1:05d}") for index in range(10)], total=100))

    async def run() -> None:
        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            with pytest.raises(AcademicError) as caught:
                await provider.search_papers(PaperSearchRequest(query="all:synthetic", limit=12))
            assert caught.value.code == ErrorCode.SERVER_ERROR
            assert caught.value.http_status == 503

    asyncio.run(run())
    assert starts == [0, 10, 10, 10]


@pytest.mark.parametrize("identifier, returned", [("2611.00001", "2611.00001v2"), ("0704.0001v1", "0704.0001v1"), ("cs/9901001", "cs/9901001v3"), ("hep-th/9901001v1", "hep-th/9901001v1")])
def test_details_preserve_modern_legacy_and_explicit_versions(identifier: str, returned: str) -> None:
    async def run() -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.params["id_list"] == identifier
            assert "search_query" not in request.url.params
            return httpx.Response(200, content=feed([entry(returned)], total=1))

        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            result = await provider.get_paper_details(PaperDetailsRequest(paper_id=identifier))
            assert result.data.paper_id == returned
            assert result.source == "arxiv"

    asyncio.run(run())


@pytest.mark.parametrize("identifier", ["https://arxiv.org/abs/2611.00001", "2611.00001,2611.00002", "not-an-id", "2611.00001v0"])
def test_invalid_detail_id_fails_before_network(identifier: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        pytest.fail("invalid ID must not access the network")

    async def run() -> None:
        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            with pytest.raises(ArxivIdentifierError):
                await provider.get_paper_details(PaperDetailsRequest(paper_id=identifier))

    asyncio.run(run())


@pytest.mark.parametrize("identifier", ["2611.00002", "2611.00001v1"])
def test_details_reject_wrong_paper_or_version(identifier: str) -> None:
    async def run() -> None:
        async with ArxivProvider(transport=httpx.MockTransport(lambda request: httpx.Response(200, content=feed([entry()], total=1)))) as provider:
            with pytest.raises(ArxivParseError):
                await provider.get_paper_details(PaperDetailsRequest(paper_id=identifier))

    asyncio.run(run())


def test_missing_details_raise_instead_of_returning_null() -> None:
    async def run() -> None:
        async with ArxivProvider(transport=httpx.MockTransport(lambda request: httpx.Response(200, content=feed([], total=0)))) as provider:
            with pytest.raises(PaperNotFoundError):
                await provider.get_paper_details(PaperDetailsRequest(paper_id="2611.00001"))

    asyncio.run(run())


@pytest.mark.parametrize(
    "status, code",
    [
        (302, ErrorCode.HTTP_ERROR),
        (400, ErrorCode.INVALID_REQUEST),
        (401, ErrorCode.AUTHENTICATION),
        (403, ErrorCode.PERMISSION_DENIED),
        (404, ErrorCode.HTTP_ERROR),
        (408, ErrorCode.TIMEOUT),
        (422, ErrorCode.INVALID_REQUEST),
        (429, ErrorCode.RATE_LIMITED),
        (500, ErrorCode.SERVER_ERROR),
        (501, ErrorCode.SERVER_ERROR),
        (502, ErrorCode.SERVER_ERROR),
        (503, ErrorCode.SERVER_ERROR),
        (504, ErrorCode.TIMEOUT),
        (505, ErrorCode.SERVER_ERROR),
    ],
)
def test_http_errors_normalize_with_only_allowlisted_retries_and_no_redirect(status: int, code: ErrorCode) -> None:
    calls = 0

    async def run() -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(status, headers={"Location": "https://example.org/"})

        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            with pytest.raises(AcademicError) as caught:
                await provider.search_papers(PaperSearchRequest(query="all:synthetic"))
            assert caught.value.code == code
            assert caught.value.http_status == status
            assert caught.value.source == "arxiv"

    asyncio.run(run())
    assert calls == (3 if status in {429, 500, 502, 503, 504} else 1)


@pytest.mark.parametrize("status", [401, 403, 429, 503])
def test_http_error_contract_omits_url_body_headers_and_original_exception(status: int) -> None:
    marker = "fixture-private-query-and-credentials"

    def handler(request: httpx.Request) -> httpx.Response:
        assert marker in str(request.url)
        return httpx.Response(status, text=marker, headers={"WWW-Authenticate": marker, "Set-Cookie": marker})

    async def run() -> None:
        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            with pytest.raises(AcademicError) as caught:
                await provider.search_papers(PaperSearchRequest(query=marker))
            error = caught.value
            rendered = str(error) + repr(error) + json.dumps(error.to_dict()) + "".join(traceback.format_exception(error))
            assert marker not in rendered
            assert not hasattr(error, "request") and not hasattr(error, "response")
            assert error.http_status == status

    asyncio.run(run())


@pytest.mark.parametrize(
    "error, code",
    [
        (httpx.ConnectTimeout("fixture-private-marker"), ErrorCode.TIMEOUT),
        (httpx.ReadTimeout("fixture-private-marker"), ErrorCode.TIMEOUT),
        (httpx.WriteTimeout("fixture-private-marker"), ErrorCode.TIMEOUT),
        (httpx.PoolTimeout("fixture-private-marker"), ErrorCode.TIMEOUT),
        (httpx.ConnectError("fixture-private-marker"), ErrorCode.NETWORK_ERROR),
        (httpx.ProxyError("fixture-private-marker"), ErrorCode.NETWORK_ERROR),
        (httpx.RemoteProtocolError("fixture-private-marker"), ErrorCode.NETWORK_ERROR),
        (httpx.DecodingError("fixture-private-marker"), ErrorCode.PARSE_ERROR),
        (httpx.TooManyRedirects("fixture-private-marker"), ErrorCode.HTTP_ERROR),
    ],
)
def test_transport_errors_normalize_without_echoing_private_details(error: Exception, code: ErrorCode) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise error

    async def run() -> None:
        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            with pytest.raises(AcademicError) as caught:
                await provider.search_papers(PaperSearchRequest(query="all:synthetic"))
            assert caught.value.code == code
            assert caught.value.source == "arxiv"
            assert "fixture-private-marker" not in str(caught.value)
            assert "fixture-private-marker" not in repr(caught.value.to_dict())
            assert caught.value.__cause__ is None
            assert caught.value.__suppress_context__

    asyncio.run(run())


@pytest.mark.parametrize("error", [asyncio.CancelledError(), RuntimeError("fixture bug"), httpx.LocalProtocolError("fixture bug"), httpx.UnsupportedProtocol("fixture bug"), httpx.InvalidURL("fixture bug"), httpx.StreamConsumed()])
def test_cancellation_and_program_defects_are_not_reclassified(error: BaseException) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise error

    async def run() -> None:
        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            with pytest.raises(type(error)) as caught:
                await provider.search_papers(PaperSearchRequest(query="all:synthetic"))
            assert caught.value is error

    asyncio.run(run())


def test_cancellation_releases_lock_and_allows_a_later_request() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise asyncio.CancelledError()
        return httpx.Response(200, content=feed([], total=0))

    async def run() -> None:
        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            with pytest.raises(asyncio.CancelledError):
                await provider.search_papers(PaperSearchRequest(query="all:synthetic"))
            async with asyncio.timeout(1):
                assert (await provider.search_papers(PaperSearchRequest(query="all:synthetic"))).data == []

    asyncio.run(run())
    assert calls == 2


def test_total_request_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(arxiv, "REQUEST_DEADLINE", 0.0)

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0)
        pytest.fail("deadline should cancel the transport")

    async def run() -> None:
        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            with pytest.raises(AcademicError) as caught:
                await provider.search_papers(PaperSearchRequest(query="all:synthetic"))
            assert caught.value.code == ErrorCode.TIMEOUT

    asyncio.run(run())


def test_response_size_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(arxiv, "MAX_RESPONSE_BYTES", 10)
    with pytest.raises(ArxivParseError):
        search_response(feed([], total=0))


def test_concurrent_calls_are_serial_and_three_seconds_apart(fake_clock: dict[str, object]) -> None:
    starts: list[float] = []
    active = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal active
        assert active == 0
        active += 1
        starts.append(fake_clock["now"])
        await asyncio.sleep(0)
        active -= 1
        return httpx.Response(200, content=feed([], total=0))

    async def run() -> None:
        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            await asyncio.gather(*(provider.search_papers(PaperSearchRequest(query="all:synthetic")) for _ in range(3)))

    asyncio.run(run())
    assert starts == [0.0, 3.0, 6.0]
    assert fake_clock["sleeps"] == [3.0, 3.0]


def test_context_manager_closes_owned_transport_even_after_failure() -> None:
    class RecordingTransport(httpx.MockTransport):
        closed = False

        async def aclose(self) -> None:
            self.closed = True

    transport = RecordingTransport(lambda request: httpx.Response(503))

    async def run() -> None:
        provider = ArxivProvider(transport=transport)
        with pytest.raises(AcademicError):
            async with provider:
                await provider.search_papers(PaperSearchRequest(query="all:synthetic"))
        assert transport.closed
        await provider.aclose()
        with pytest.raises(RuntimeError, match="closed"):
            await provider.search_papers(PaperSearchRequest(query="all:synthetic"))

    asyncio.run(run())


@pytest.mark.parametrize("failure", [429, 500, 502, 503, 504, httpx.ConnectTimeout("fixture-private-marker"), httpx.ConnectError("fixture-private-marker")])
def test_transient_read_recovers_and_closes_each_failed_response(failure: int | Exception, fake_clock: dict[str, object]) -> None:
    calls: list[float] = []
    failed_responses: list[httpx.Response] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(fake_clock["now"])
        if len(calls) == 1:
            if isinstance(failure, Exception):
                raise failure
            response = httpx.Response(failure, content=b"fixture-private-marker")
            failed_responses.append(response)
            return response
        assert all(response.is_closed for response in failed_responses)
        return httpx.Response(200, content=feed([entry()], total=1))

    async def run() -> None:
        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            result = await provider.get_paper_details(PaperDetailsRequest(paper_id="2611.00001v2"))
            assert result.data.paper_id == "2611.00001v2"

    asyncio.run(run())
    assert calls == [0.0, 3.5]


def test_exhaustion_stops_at_three_attempts_and_logs_only_safe_fields(fake_clock: dict[str, object], caplog: pytest.LogCaptureFixture) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, text="fixture-private-marker", headers={"Retry-After": "fixture-private-marker"})

    async def run() -> None:
        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            with pytest.raises(AcademicError) as caught:
                await provider.search_papers(PaperSearchRequest(query="fixture-private-marker"))
            assert caught.value.code == ErrorCode.SERVER_ERROR and caught.value.http_status == 503
            assert "fixture-private-marker" not in json.dumps(caught.value.to_dict())

    asyncio.run(run())
    assert calls == 3
    assert fake_clock["sleeps"] == [3.5, 6.5]
    assert "fixture-private-marker" not in caplog.text
    assert caplog.text.count("Academic read retry") == 2


@pytest.mark.parametrize("jitter_fraction", [0.0, 0.25, 1.0])
def test_jitter_changes_request_start_times_within_bounded_backoff(monkeypatch: pytest.MonkeyPatch, fake_clock: dict[str, object], jitter_fraction: float) -> None:
    monkeypatch.setattr(retry, "uniform", lambda lower, upper: upper * jitter_fraction)
    starts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        starts.append(fake_clock["now"])
        return httpx.Response(503) if len(starts) < 3 else httpx.Response(200, content=feed([], total=0))

    async def run() -> None:
        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            await provider.search_papers(PaperSearchRequest(query="all:synthetic"))

    asyncio.run(run())
    assert starts == [0.0, 3.0 + jitter_fraction, 9.0 + 2 * jitter_fraction]


def test_exponential_backoff_is_capped(monkeypatch: pytest.MonkeyPatch, fake_clock: dict[str, object]) -> None:
    monkeypatch.setattr(retry, "BASE_BACKOFF", 6.0)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503)

    async def run() -> None:
        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            with pytest.raises(AcademicError):
                await provider.search_papers(PaperSearchRequest(query="all:synthetic"))

    asyncio.run(run())
    assert calls == 3
    assert fake_clock["sleeps"] == [6.5, 8.0]


@pytest.mark.parametrize(
    "value, expected", [(None, None), ("0", 0.0), (" 12\t", 12.0), ("-1", None), ("1.5", None), ("nan", None), ("inf", None), ("fixture-private-marker", None), ("Wed, 25 Nov 2026 00:00:08 GMT", 8.0), ("Tue, 24 Nov 2026 00:00:00 GMT", 0.0)]
)
def test_retry_after_seconds_dates_and_invalid_values(value: str | None, expected: float | None) -> None:
    assert retry.parse_retry_after(value, now=datetime(2026, 11, 25, tzinfo=UTC)) == expected


@pytest.mark.parametrize("header_kind", ["seconds", "date"])
def test_retry_after_delays_actual_retry_without_exposing_header(monkeypatch: pytest.MonkeyPatch, fake_clock: dict[str, object], header_kind: str) -> None:
    fixed_now = datetime(2026, 11, 25, tzinfo=UTC)
    original_parse = retry.parse_retry_after
    monkeypatch.setattr(arxiv, "parse_retry_after", lambda value: original_parse(value, now=fixed_now))
    value = "8" if header_kind == "seconds" else format_datetime(fixed_now.replace(second=8), usegmt=True)
    starts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        starts.append(fake_clock["now"])
        if len(starts) == 1:
            return httpx.Response(429, headers={"Retry-After": value})
        return httpx.Response(200, content=feed([], total=0))

    async def run() -> None:
        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            assert (await provider.search_papers(PaperSearchRequest(query="all:synthetic"))).data == []

    asyncio.run(run())
    assert starts == [0.0, 8.5]


@pytest.mark.parametrize("value", ["45", "86400", "9" * 5000])
def test_long_retry_after_fails_without_truncation_or_waiting(value: str, fake_clock: dict[str, object]) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, headers={"Retry-After": value})

    async def run() -> None:
        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            with pytest.raises(AcademicError) as caught:
                await provider.search_papers(PaperSearchRequest(query="all:synthetic"))
            assert caught.value.code == ErrorCode.RATE_LIMITED
            assert "retry_after_seconds" not in caught.value.to_dict()

    asyncio.run(run())
    assert calls == 1
    assert fake_clock["sleeps"] == []


def test_second_page_recovery_does_not_replay_or_duplicate_first_page() -> None:
    offsets: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params["start"])
        offsets.append(offset)
        if offset == 10 and offsets.count(10) == 1:
            return httpx.Response(503)
        count = 10 if offset == 0 else 2
        return httpx.Response(200, content=feed([entry(f"2611.{i + 1:05d}") for i in range(offset, offset + count)], total=12, start=offset))

    async def run() -> None:
        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            result = await provider.search_papers(PaperSearchRequest(query="all:synthetic", limit=12))
            assert len(result.data) == len({paper.paper_id for paper in result.data}) == 12

    asyncio.run(run())
    assert offsets == [0, 10, 10]


def test_operation_budget_is_shared_across_successful_pages(monkeypatch: pytest.MonkeyPatch, fake_clock: dict[str, object]) -> None:
    monkeypatch.setattr(arxiv, "OPERATION_DEADLINE", 5.0)
    offsets: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params["start"])
        offsets.append(offset)
        if offset:
            return httpx.Response(503, headers={"Retry-After": "3"})
        return httpx.Response(200, content=feed([entry(f"2611.{i + 1:05d}") for i in range(10)], total=12))

    async def run() -> None:
        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            with pytest.raises(AcademicError) as caught:
                await provider.search_papers(PaperSearchRequest(query="all:synthetic", limit=12))
            assert caught.value.code == ErrorCode.SERVER_ERROR

    asyncio.run(run())
    assert offsets == [0, 10]
    assert fake_clock["sleeps"] == [3.0]


def test_whole_operation_deadline_cancels_http_without_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(arxiv, "OPERATION_DEADLINE", 0.01)
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        await asyncio.Event().wait()
        raise AssertionError("Operation deadline should cancel the request")

    async def run() -> None:
        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            with pytest.raises(AcademicError) as caught:
                await provider.search_papers(PaperSearchRequest(query="all:synthetic"))
            assert caught.value.code == ErrorCode.TIMEOUT

    asyncio.run(run())
    assert calls == 1


def test_cancellation_during_backoff_closes_response_and_keeps_provider_usable(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0
    responses: list[httpx.Response] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        response = httpx.Response(503) if calls == 1 else httpx.Response(200, content=feed([], total=0))
        responses.append(response)
        return response

    async def run() -> None:
        waiting = asyncio.Event()

        async def blocked_backoff(delay: float) -> None:
            assert responses[0].is_closed
            waiting.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(retry, "sleep", blocked_backoff)
        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            task = asyncio.create_task(provider.search_papers(PaperSearchRequest(query="all:synthetic")))
            async with asyncio.timeout(1):
                await waiting.wait()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert calls == 1
                assert (await provider.search_papers(PaperSearchRequest(query="all:synthetic"))).data == []

    asyncio.run(run())
    assert calls == 2


@pytest.mark.parametrize("case", ["malformed", "api_error", "not_found"])
def test_metadata_errors_are_not_retried(case: str) -> None:
    node = entry()
    node.find(f"{arxiv.ATOM}id").text = "http://arxiv.org/api/errors#fixture-private-marker"
    content = {"malformed": b"<malformed", "api_error": feed([node], total=1), "not_found": feed([], total=0)}[case]
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, content=content)

    async def run() -> None:
        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            expected = {"malformed": ArxivParseError, "api_error": ArxivAPIError, "not_found": PaperNotFoundError}[case]
            with pytest.raises(expected):
                await provider.get_paper_details(PaperDetailsRequest(paper_id="2611.00001v2"))

    asyncio.run(run())
    assert calls == 1


def test_operation_deadline_also_interrupts_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(arxiv, "OPERATION_DEADLINE", 0.02)
    # Let the real asyncio deadline fire after the retry has entered its wait.
    monkeypatch.setattr(retry, "BASE_BACKOFF", 0.001)
    monkeypatch.setattr(retry, "uniform", lambda lower, upper: 0.0)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503)

    async def blocked_sleep(delay: float) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(retry, "sleep", blocked_sleep)

    async def run() -> None:
        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            with pytest.raises(AcademicError) as caught:
                await provider.search_papers(PaperSearchRequest(query="all:synthetic"))
            assert caught.value.code == ErrorCode.TIMEOUT

    asyncio.run(run())
    assert calls == 1


def test_midstream_timeout_discards_partial_bytes_and_closes_before_retry() -> None:
    class InterruptedStream(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            yield b"fixture-private-marker" * 4096
            raise httpx.ReadTimeout("fixture-private-marker")

        async def aclose(self) -> None:
            self.closed = True

    stream = InterruptedStream()
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(200, stream=stream)
        assert stream.closed
        return httpx.Response(200, content=feed([entry()], total=1))

    async def run() -> None:
        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            result = await provider.search_papers(PaperSearchRequest(query="all:synthetic", limit=1))
            assert result.data[0].paper_id == "2611.00001v2"
            assert "fixture-private-marker" not in result.model_dump_json()

    asyncio.run(run())
    assert calls == 2 and stream.closed


@pytest.mark.parametrize("interval", [-1.0, float("nan"), float("inf")])
def test_gate_rejects_invalid_intervals(interval: float) -> None:
    with pytest.raises(ValueError):
        RequestGate(min_interval=interval)


def test_arxiv_rejects_a_shared_gate_below_its_rate_limit() -> None:
    with pytest.raises(ValueError, match="provider minimum"):
        ArxivProvider(request_gate=RequestGate(min_interval=1.0))


def test_shared_gate_serializes_two_providers_and_spaces_their_starts(fake_clock: dict[str, object]) -> None:
    starts: list[float] = []
    active = peak = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        starts.append(fake_clock["now"])
        await asyncio.sleep(0)
        active -= 1
        return httpx.Response(200, content=feed([entry()], total=1))

    async def run() -> None:
        gate = RequestGate(min_interval=3.0)
        async with ArxivProvider(transport=httpx.MockTransport(handler), request_gate=gate) as first, ArxivProvider(transport=httpx.MockTransport(handler), request_gate=gate) as second:
            results = await asyncio.gather(first.search_papers(PaperSearchRequest(query="all:synthetic")), second.get_paper_details(PaperDetailsRequest(paper_id="2611.00001v2")))
            assert results[0].data[0].paper_id == results[1].data.paper_id
            await first.aclose()
            # Closing one client must not close the shared gate or the other client.
            await second.search_papers(PaperSearchRequest(query="all:synthetic"))

    asyncio.run(asyncio.wait_for(run(), timeout=2))
    assert peak == 1 and active == 0
    assert starts == [0.0, 3.0, 6.0]


def test_cancelling_a_queued_call_does_not_release_another_calls_slot() -> None:
    calls = 0
    active = peak = 0

    async def run() -> None:
        started, release, queued = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls, active, peak
            calls += 1
            active += 1
            peak = max(peak, active)
            try:
                if calls == 1:
                    started.set()
                    await release.wait()
                return httpx.Response(200, content=feed([], total=0))
            finally:
                active -= 1

        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            first = asyncio.create_task(provider.search_papers(PaperSearchRequest(query="all:synthetic")))
            await started.wait()

            async def queued_call() -> object:
                queued.set()
                return await provider.search_papers(PaperSearchRequest(query="all:synthetic"))

            second = asyncio.create_task(queued_call())
            await queued.wait()
            second.cancel()
            with pytest.raises(asyncio.CancelledError):
                await second
            assert calls == 1 and active == 1
            third = asyncio.create_task(provider.search_papers(PaperSearchRequest(query="all:synthetic")))
            release.set()
            await asyncio.gather(first, third)

    asyncio.run(asyncio.wait_for(run(), timeout=2))
    assert calls == 2 and peak == 1 and active == 0


def test_cancelling_pacing_does_not_reserve_a_future_request_start(monkeypatch: pytest.MonkeyPatch, fake_clock: dict[str, object]) -> None:
    starts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        starts.append(fake_clock["now"])
        return httpx.Response(200, content=feed([], total=0))

    async def run() -> None:
        pacing = asyncio.Event()
        original_sleep = concurrency.sleep

        async def blocked_sleep(delay: float) -> None:
            pacing.set()
            await asyncio.Event().wait()

        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            await provider.search_papers(PaperSearchRequest(query="all:synthetic"))
            monkeypatch.setattr(concurrency, "sleep", blocked_sleep)
            waiting = asyncio.create_task(provider.search_papers(PaperSearchRequest(query="all:synthetic")))
            await pacing.wait()
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
            monkeypatch.setattr(concurrency, "sleep", original_sleep)
            await provider.search_papers(PaperSearchRequest(query="all:synthetic"))

    asyncio.run(asyncio.wait_for(run(), timeout=2))
    assert starts == [0.0, 3.0]


def test_cancelling_response_consumption_closes_stream_and_releases_gate() -> None:
    class BlockingStream(httpx.AsyncByteStream):
        closed = False

        def __init__(self) -> None:
            self.started = asyncio.Event()

        async def __aiter__(self):
            self.started.set()
            await asyncio.Event().wait()
            yield b"unreachable"

        async def aclose(self) -> None:
            self.closed = True

    async def run() -> None:
        stream = BlockingStream()
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200, stream=stream) if calls == 1 else httpx.Response(200, content=feed([], total=0))

        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            reading = asyncio.create_task(provider.search_papers(PaperSearchRequest(query="all:synthetic")))
            await stream.started.wait()
            reading.cancel()
            with pytest.raises(asyncio.CancelledError):
                await reading
            assert stream.closed
            await provider.search_papers(PaperSearchRequest(query="all:synthetic"))
            assert calls == 2

    asyncio.run(asyncio.wait_for(run(), timeout=2))


@pytest.mark.parametrize("retry_after, second_succeeds", [(10, True), (120, False)])
def test_retry_after_applies_to_other_provider_even_after_first_operation_stops(monkeypatch: pytest.MonkeyPatch, fake_clock: dict[str, object], retry_after: int, second_succeeds: bool) -> None:
    starts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        starts.append(fake_clock["now"])
        if len(starts) == 1:
            return httpx.Response(429, headers={"Retry-After": str(retry_after)})
        return httpx.Response(200, content=feed([], total=0))

    async def run() -> None:
        gate = RequestGate(min_interval=3.0)
        async with ArxivProvider(transport=httpx.MockTransport(handler), request_gate=gate) as first, ArxivProvider(transport=httpx.MockTransport(handler), request_gate=gate) as second:
            monkeypatch.setattr(arxiv, "OPERATION_DEADLINE", 5.0)
            with pytest.raises(AcademicError) as caught:
                await first.search_papers(PaperSearchRequest(query="all:synthetic"))
            assert caught.value.code == ErrorCode.RATE_LIMITED
            monkeypatch.setattr(arxiv, "OPERATION_DEADLINE", 45.0)
            if second_succeeds:
                await second.search_papers(PaperSearchRequest(query="all:synthetic"))
            else:
                with pytest.raises(AcademicError) as waiting:
                    await second.search_papers(PaperSearchRequest(query="all:synthetic"))
                assert waiting.value.code == ErrorCode.TIMEOUT

    asyncio.run(asyncio.wait_for(run(), timeout=2))
    assert starts == ([0.0, 10.0] if second_succeeds else [0.0])


def test_a_new_cooldown_is_rechecked_after_pacing_sleep(monkeypatch: pytest.MonkeyPatch, fake_clock: dict[str, object]) -> None:
    starts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        starts.append(fake_clock["now"])
        return httpx.Response(200, content=feed([], total=0))

    async def run() -> None:
        gate = RequestGate(min_interval=3.0)
        entered, release = asyncio.Event(), asyncio.Event()
        original_sleep = concurrency.sleep

        async def controlled_sleep(delay: float) -> None:
            if not entered.is_set():
                entered.set()
                await release.wait()
            await original_sleep(delay)

        async with ArxivProvider(transport=httpx.MockTransport(handler), request_gate=gate) as provider:
            await provider.search_papers(PaperSearchRequest(query="all:synthetic"))
            monkeypatch.setattr(concurrency, "sleep", controlled_sleep)
            waiting = asyncio.create_task(provider.search_papers(PaperSearchRequest(query="all:synthetic")))
            await entered.wait()
            gate.defer_for(10.0)
            gate.defer_for(2.0)  # Must not shorten the previous server hint.
            release.set()
            await waiting

    asyncio.run(asyncio.wait_for(run(), timeout=2))
    assert starts == [0.0, 10.0]
    assert fake_clock["sleeps"] == [3.0, 7.0]


def test_budget_expiry_while_queued_leaves_inflight_call_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    async def run() -> None:
        started, release = asyncio.Event(), asyncio.Event()

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                started.set()
                await release.wait()
            return httpx.Response(200, content=feed([], total=0))

        async with ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
            first = asyncio.create_task(provider.search_papers(PaperSearchRequest(query="all:synthetic")))
            await started.wait()
            monkeypatch.setattr(arxiv, "OPERATION_DEADLINE", 0.02)
            with pytest.raises(AcademicError) as caught:
                await provider.search_papers(PaperSearchRequest(query="all:synthetic"))
            assert caught.value.code == ErrorCode.TIMEOUT
            assert calls == 1 and not first.done()
            monkeypatch.setattr(arxiv, "OPERATION_DEADLINE", 45.0)
            release.set()
            await first
            await provider.search_papers(PaperSearchRequest(query="all:synthetic"))

    asyncio.run(asyncio.wait_for(run(), timeout=2))
    assert calls == 2


def test_close_drains_inflight_http_and_rejects_already_queued_work() -> None:
    calls = 0

    async def run() -> None:
        started, release, queued = asyncio.Event(), asyncio.Event(), asyncio.Event()

        class RecordingTransport(httpx.MockTransport):
            closed = False

            async def aclose(self) -> None:
                self.closed = True

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            started.set()
            await release.wait()
            assert not transport.closed
            return httpx.Response(200, content=feed([], total=0))

        transport = RecordingTransport(handler)
        provider = ArxivProvider(transport=transport)
        first = asyncio.create_task(provider.search_papers(PaperSearchRequest(query="all:synthetic")))
        await started.wait()

        async def queued_call() -> object:
            queued.set()
            return await provider.search_papers(PaperSearchRequest(query="all:synthetic"))

        waiting = asyncio.create_task(queued_call())
        await queued.wait()
        closing = asyncio.create_task(provider.aclose())
        await asyncio.sleep(0)
        assert not transport.closed and not closing.done()
        release.set()
        await first
        with pytest.raises(RuntimeError, match="closed"):
            await waiting
        await closing
        assert transport.closed
        await asyncio.gather(provider.aclose(), provider.aclose())

    asyncio.run(asyncio.wait_for(run(), timeout=2))
    assert calls == 1


def test_close_during_backoff_prevents_a_later_http_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503)

    async def run() -> None:
        waiting, release = asyncio.Event(), asyncio.Event()

        async def paused_backoff(delay: float) -> None:
            waiting.set()
            await release.wait()

        monkeypatch.setattr(retry, "sleep", paused_backoff)
        provider = ArxivProvider(transport=httpx.MockTransport(handler))
        task = asyncio.create_task(provider.search_papers(PaperSearchRequest(query="all:synthetic")))
        await waiting.wait()
        await provider.aclose()
        release.set()
        with pytest.raises(RuntimeError, match="closed"):
            await task
        await provider.aclose()

    asyncio.run(asyncio.wait_for(run(), timeout=2))
    assert calls == 1
