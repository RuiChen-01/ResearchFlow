"""Bounded arXiv Atom client, independent of MCP and the DeerFlow runtime."""

import asyncio
import re
import xml.etree.ElementTree as ET
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime
from time import monotonic
from urllib.parse import urlsplit

import httpx
from pydantic import ValidationError

from researchflow.reliability.concurrency import RequestGate
from researchflow.reliability.errors import AcademicError, ErrorCode, error_for_http_status
from researchflow.reliability.retry import parse_retry_after, retry_read
from researchflow.schemas import Paper, PaperDetailsRequest, PaperDetailsResult, PaperSearchRequest, PaperSearchResult

API_URL = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
OPENSEARCH = "{http://a9.com/-/spec/opensearch/1.1/}"
PAGE_SIZE = 10
REQUEST_INTERVAL = 3.0
REQUEST_DEADLINE = 30.0
OPERATION_DEADLINE = 45.0
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
ID_PATTERN = re.compile(r"(?:[0-9]{4}\.[0-9]{4,5}|[A-Za-z][A-Za-z.-]*/[0-9]{7})(?:v[1-9][0-9]*)?")
TIMESTAMP_PATTERN = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?(?:Z|[+-][0-9]{2}:[0-9]{2})")


class ArxivParseError(AcademicError, ValueError):
    """The service returned invalid or inconsistent metadata."""

    def __init__(self) -> None:
        super().__init__(ErrorCode.PARSE_ERROR, source="arxiv")


class ArxivAPIError(AcademicError):
    """The service returned an Atom error entry, even if HTTP was successful."""

    def __init__(self) -> None:
        super().__init__(ErrorCode.API_ERROR, source="arxiv")


class ArxivIdentifierError(AcademicError, ValueError):
    """The caller supplied an unsupported arXiv identifier format."""

    def __init__(self) -> None:
        super().__init__(ErrorCode.INVALID_REQUEST, source="arxiv")


class PaperNotFoundError(AcademicError, LookupError):
    """A successful detail lookup returned no paper."""

    def __init__(self) -> None:
        super().__init__(ErrorCode.NOT_FOUND, source="arxiv")


class _AtomTreeBuilder(ET.TreeBuilder):
    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        """Atom responses have no need for DTDs or custom entities."""
        raise ArxivParseError()


def _text(element: ET.Element, tag: str) -> str | None:
    """Normalize layout whitespace while preserving the supplied text."""
    value = element.findtext(tag)
    if value is None:
        return None
    return " ".join(value.split()) or None


def _validate_id(paper_id: str) -> str:
    """Accept one bare modern/legacy ID, optionally with an explicit version."""
    if len(paper_id) > 80 or ID_PATTERN.fullmatch(paper_id) is None:
        raise ArxivIdentifierError()
    return paper_id


def _entry_id(entry: ET.Element) -> str:
    """Extract the ID from the abstract URL actually supplied by arXiv."""
    identifier = urlsplit(_text(entry, f"{ATOM}id") or "")
    if identifier.hostname == "arxiv.org" and identifier.path == "/api/errors":
        # Do not echo an upstream summary: it may contain caller input.
        raise ArxivAPIError()
    if identifier.scheme not in {"http", "https"} or identifier.hostname not in {"arxiv.org", "www.arxiv.org"} or not identifier.path.startswith("/abs/") or identifier.query or identifier.fragment:
        raise ArxivParseError()
    return _validate_id(identifier.path.removeprefix("/abs/"))


def _publication_date(value: str | None) -> date | None:
    """Use the first-submission timestamp in UTC; never substitute updated."""
    if value is None:
        return None
    if TIMESTAMP_PATTERN.fullmatch(value) is None:
        raise ArxivParseError()
    return datetime.fromisoformat(value).astimezone(UTC).date()


def _parse_paper(entry: ET.Element) -> Paper:
    """Map supplied Atom metadata into the validated provider-neutral contract."""
    paper_id = _entry_id(entry)
    title = _text(entry, f"{ATOM}title")
    if title is None:
        raise ArxivParseError()
    authors = [name for author in entry.findall(f"{ATOM}author") if (name := _text(author, f"{ATOM}name")) is not None]
    links = entry.findall(f"{ATOM}link")
    url = next((link.get("href") for link in links if link.get("rel") == "alternate"), None)
    pdf_url = next((link.get("href") for link in links if link.get("title") == "pdf" and link.get("rel") == "related"), None)
    return Paper(
        paper_id=paper_id,
        source="arxiv",
        title=title,
        authors=authors,
        published_at=_publication_date(_text(entry, f"{ATOM}published")),
        abstract=_text(entry, f"{ATOM}summary"),
        doi=_text(entry, f"{ARXIV}doi"),
        url=url,
        pdf_url=pdf_url,
    )


def _parse_feed(content: bytes) -> tuple[list[Paper], int, int]:
    """Reject malformed feeds instead of converting upstream failure to no hits."""
    try:
        root = ET.fromstring(content, parser=ET.XMLParser(target=_AtomTreeBuilder()))
        if root.tag != f"{ATOM}feed":
            raise ArxivParseError()
        papers = [_parse_paper(entry) for entry in root.findall(f"{ATOM}entry")]
        total = int(_text(root, f"{OPENSEARCH}totalResults") or "-1")
        start = int(_text(root, f"{OPENSEARCH}startIndex") or "-1")
        if total < 0 or start < 0 or start + len(papers) > total:
            raise ArxivParseError()
        return papers, total, start
    except ArxivParseError:
        raise
    except (ET.ParseError, ValueError, ValidationError):
        raise ArxivParseError() from None


def _search_query(request: PaperSearchRequest) -> str:
    """Pass arXiv query syntax through and append inclusive GMT year bounds."""
    if request.year_from is None and request.year_to is None:
        return request.query
    lower = request.year_from if request.year_from is not None else 1
    upper = request.year_to if request.year_to is not None else 9999
    return f"({request.query}) AND submittedDate:[{lower:04d}01010000 TO {upper:04d}12312359]"


class ArxivProvider:
    """Own one AsyncClient; share this provider within one async event loop.

    One gate controls concurrency, start spacing and upstream cooldown. Pass
    the same gate to coordinate multiple providers in the same event loop.
    Other processes/machines still need their own deployment coordination.
    The optional transport is for offline tests, not another URL.
    """

    def __init__(self, *, transport: httpx.AsyncBaseTransport | None = None, request_gate: RequestGate | None = None) -> None:
        self._request_gate = request_gate if request_gate is not None else RequestGate(min_interval=REQUEST_INTERVAL)
        if self._request_gate.min_interval < REQUEST_INTERVAL:
            raise ValueError("arXiv request interval is below the provider minimum")
        self._closing = False
        self._client = httpx.AsyncClient(
            transport=transport,
            timeout=httpx.Timeout(20.0, connect=5.0),
            limits=httpx.Limits(max_connections=1, max_keepalive_connections=1),
            headers={"User-Agent": "ResearchFlow/0.1 (academic metadata client)", "Accept": "application/atom+xml"},
            follow_redirects=False,
        )

    def _check_open(self) -> None:
        """Reject new/queued work once closing starts, before opening HTTP."""
        if self._closing or self._client.is_closed:
            raise RuntimeError("arXiv provider is closed")

    @property
    def source(self) -> str:
        """Return the provenance identifier used in every successful result."""
        return "arxiv"

    async def __aenter__(self) -> "ArxivProvider":
        self._check_open()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Stop admission and drain the slot before closing the owned client."""
        self._closing = True
        async with self._request_gate.drain():
            await self._client.aclose()

    @asynccontextmanager
    async def _operation_budget(self) -> AsyncIterator[float]:
        """Bound all pages, queueing, pacing, backoff and HTTP in one tool read."""
        self._check_open()
        deadline = monotonic() + OPERATION_DEADLINE
        try:
            async with asyncio.timeout(OPERATION_DEADLINE):
                yield deadline
        except TimeoutError:
            raise AcademicError(ErrorCode.TIMEOUT, source=self.source) from None

    async def _fetch_once(self, params: dict[str, str | int], *, deadline: float) -> bytes:
        """One paced HTTP attempt; close its response before backoff."""
        async with self._request_gate.slot(deadline=deadline, check_open=self._check_open):
            try:
                async with asyncio.timeout(REQUEST_DEADLINE):
                    async with self._client.stream("GET", API_URL, params=params) as response:
                        response.raise_for_status()
                        content = bytearray()
                        async for chunk in response.aiter_bytes(chunk_size=64 * 1024):
                            if len(content) + len(chunk) > MAX_RESPONSE_BYTES:
                                raise ArxivParseError()
                            content.extend(chunk)
            except httpx.HTTPStatusError as exc:
                delay = parse_retry_after(exc.response.headers.get("Retry-After"))
                if delay is not None:
                    self._request_gate.defer_for(delay)
                raise error_for_http_status(exc.response.status_code, source=self.source, retry_after_seconds=delay) from None
            except (httpx.TimeoutException, TimeoutError):
                raise AcademicError(ErrorCode.TIMEOUT, source=self.source) from None
            except httpx.DecodingError:
                raise AcademicError(ErrorCode.PARSE_ERROR, source=self.source) from None
            except (httpx.LocalProtocolError, httpx.UnsupportedProtocol):
                # Invalid client construction is a program defect, not bad API data.
                raise
            except httpx.TooManyRedirects:
                raise AcademicError(ErrorCode.HTTP_ERROR, source=self.source) from None
            except httpx.RequestError:
                raise AcademicError(ErrorCode.NETWORK_ERROR, source=self.source) from None
        return bytes(content)

    async def _fetch_feed(self, params: dict[str, str | int], *, deadline: float) -> tuple[list[Paper], int, int]:
        """Retry only this page's HTTP read; invalid Atom is not retried."""
        content = await retry_read(lambda: self._fetch_once(params, deadline=deadline), deadline=deadline, source=self.source)
        return _parse_feed(content)

    async def search_papers(self, request: PaperSearchRequest) -> PaperSearchResult:
        """Read at most limit entries within one shared operation deadline."""
        async with self._operation_budget() as deadline:
            return await self._search_pages(request, deadline=deadline)

    async def _search_pages(self, request: PaperSearchRequest, *, deadline: float) -> PaperSearchResult:
        """Keep successful pages; retry a failed page at the same offset."""
        papers: list[Paper] = []
        start = 0
        # Even a short page progresses by at least one entry, or fails below.
        for _ in range(request.limit):
            count = min(PAGE_SIZE, request.limit - len(papers))
            page, total, actual_start = await self._fetch_feed({"search_query": _search_query(request), "start": start, "max_results": count, "sortBy": "relevance", "sortOrder": "descending"}, deadline=deadline)
            if actual_start != start or len(page) > count:
                raise ArxivParseError()
            if not page:
                if start < total:
                    raise ArxivParseError()
                break
            papers.extend(page)
            start += len(page)
            if len(papers) == request.limit or start >= total:
                break
        return PaperSearchResult(source=self.source, data=papers)

    async def get_paper_details(self, request: PaperDetailsRequest) -> PaperDetailsResult:
        """Retrieve a bare ID; an omitted version requests the latest version."""
        async with self._operation_budget() as deadline:
            return await self._get_details(request, deadline=deadline)

    async def _get_details(self, request: PaperDetailsRequest, *, deadline: float) -> PaperDetailsResult:
        """Validate the ID and return one complete, consistent detail result."""
        identifier = _validate_id(request.paper_id)
        papers, _, start = await self._fetch_feed({"id_list": identifier, "start": 0, "max_results": 1}, deadline=deadline)
        if start != 0 or len(papers) > 1:
            raise ArxivParseError()
        if not papers:
            raise PaperNotFoundError()
        actual_id = papers[0].paper_id
        matches = actual_id == identifier if re.search(r"v[0-9]+$", identifier) else re.sub(r"v[0-9]+$", "", actual_id) == identifier
        if not matches:
            raise ArxivParseError()
        return PaperDetailsResult(source=self.source, data=papers[0])
