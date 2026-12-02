"""Bounded Crossref metadata reads, with DOI identity and publication dates."""

import asyncio
from datetime import date
from html.parser import HTMLParser
import json
import re
from time import monotonic
from urllib.parse import quote

import httpx
from pydantic import ValidationError

from researchflow.reliability.concurrency import RequestGate
from researchflow.reliability.errors import (
    AcademicError,
    ErrorCode,
    error_for_http_status,
)
from researchflow.reliability.retry import parse_retry_after, retry_read
from researchflow.research.identifiers import normalize_doi
from researchflow.schemas import (
    Paper,
    PaperDetailsRequest,
    PaperDetailsResult,
    PaperSearchRequest,
    PaperSearchResult,
)

API_URL = "https://api.crossref.org/works"
MAX_BYTES = 2 * 1024 * 1024
DATE_WARNING = "Crossref dates refer to publication, not arXiv first submission; metadata search is not PDF/fulltext verification."


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def _text(value):
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("invalid text")
    parser = _Text()
    parser.feed(value)
    parser.close()
    return " ".join(" ".join(parser.parts).split()) or None


def _paper(item):
    if not isinstance(item, dict):
        raise ValueError("invalid work")
    raw_doi = item.get("DOI")
    if not isinstance(raw_doi, str) or (doi := normalize_doi(raw_doi)) is None:
        raise ValueError("invalid DOI")
    titles = item.get("title")
    if not isinstance(titles, list) or not titles or not (title := _text(titles[0])):
        raise ValueError("missing title")
    authors = []
    for author in item.get("author", []):
        name = _text(author.get("name")) or " ".join(
            filter(None, [_text(author.get("given")), _text(author.get("family"))])
        )
        if name:
            authors.append(name)
    published = None
    warnings = [DATE_WARNING]
    # Never substitute created/indexed/deposited dates for publication.
    parts = item.get("published", {}).get("date-parts", [])
    if parts:
        if (
            not isinstance(parts, list)
            or len(parts) != 1
            or not isinstance(parts[0], list)
        ):
            raise ValueError("invalid publication date")
        fields = parts[0]
        if not 1 <= len(fields) <= 3 or any(type(v) is not int for v in fields):
            raise ValueError("invalid publication date")
        date(*fields, *([1] * (3 - len(fields))))  # Validate even partial dates.
        if len(fields) == 3:
            published = date(*fields)
        else:
            warnings.append(
                f"Publication date has year{'/month' if len(fields) == 2 else ''} precision for doi:{doi}; published_at remains null."
            )
    else:
        warnings.append(
            f"Publication date unavailable for doi:{doi}; published_at remains null."
        )
    return Paper(
        paper_id=f"doi:{doi}",
        source="crossref",
        title=title,
        authors=authors,
        published_at=published,
        abstract=_text(item.get("abstract")),
        doi=raw_doi,
        url=item.get("URL") or f"https://doi.org/{quote(doi, safe='/')}",
        pdf_url=None,
    ), warnings


class CrossrefProvider:
    def __init__(self, *, transport: httpx.AsyncBaseTransport | None = None):
        self._gate = RequestGate(min_interval=1.0)
        self._closing = False
        self._client = httpx.AsyncClient(
            transport=transport,
            timeout=httpx.Timeout(20, connect=5),
            follow_redirects=False,
            limits=httpx.Limits(max_connections=1),
            headers={
                "User-Agent": "ResearchFlow/0.1 (academic metadata client)",
                "Accept": "application/json",
            },
        )

    @property
    def source(self):
        return "crossref"

    def _check_open(self):
        if self._closing or self._client.is_closed:
            raise RuntimeError("Crossref provider is closed")

    async def aclose(self):
        self._closing = True
        async with self._gate.drain():
            await self._client.aclose()

    async def _fetch(self, url, params, deadline, *, details=False):
        async with self._gate.slot(deadline=deadline, check_open=self._check_open):
            try:
                async with self._client.stream("GET", url, params=params) as response:
                    if details and response.status_code == 404:
                        raise AcademicError(
                            ErrorCode.NOT_FOUND, source=self.source, http_status=404
                        )
                    response.raise_for_status()
                    content = bytearray()
                    async for chunk in response.aiter_bytes(chunk_size=65536):
                        if len(content) + len(chunk) > MAX_BYTES:
                            raise AcademicError(
                                ErrorCode.PARSE_ERROR, source=self.source
                            )
                        content.extend(chunk)
            except httpx.HTTPStatusError as error:
                delay = parse_retry_after(error.response.headers.get("Retry-After"))
                if delay is not None:
                    self._gate.defer_for(delay)
                raise error_for_http_status(
                    error.response.status_code,
                    source=self.source,
                    retry_after_seconds=delay,
                ) from None
            except httpx.TimeoutException:
                raise AcademicError(ErrorCode.TIMEOUT, source=self.source) from None
            except httpx.DecodingError:
                raise AcademicError(ErrorCode.PARSE_ERROR, source=self.source) from None
            except httpx.RequestError:
                raise AcademicError(
                    ErrorCode.NETWORK_ERROR, source=self.source
                ) from None
        try:
            payload = json.loads(content)
            if payload["status"] != "ok" or not isinstance(payload["message"], dict):
                raise ValueError("invalid envelope")
            return payload["message"]
        except (ValueError, TypeError, KeyError):
            raise AcademicError(ErrorCode.PARSE_ERROR, source=self.source) from None

    async def _read(self, url, params=None, *, details=False):
        self._check_open()
        deadline = monotonic() + 45
        try:
            async with asyncio.timeout(45):
                return await retry_read(
                    lambda: self._fetch(url, params, deadline, details=details),
                    deadline=deadline,
                    source=self.source,
                )
        except TimeoutError:
            raise AcademicError(ErrorCode.TIMEOUT, source=self.source) from None

    async def search_papers(self, request: PaperSearchRequest):
        self._check_open()
        # Refuse source-specific syntax rather than silently changing its meaning.
        if re.search(
            r"\b(?:ti|au|abs|all|cat|submittedDate):|\b(?:AND|OR|ANDNOT)\b",
            request.query,
        ):
            raise AcademicError(ErrorCode.INVALID_REQUEST, source=self.source)
        params = {"query.bibliographic": request.query, "rows": request.limit}
        filters = []
        if request.year_from is not None:
            filters.append(f"from-pub-date:{request.year_from:04d}-01-01")
        if request.year_to is not None:
            filters.append(f"until-pub-date:{request.year_to:04d}-12-31")
        if filters:
            params["filter"] = ",".join(filters)
        message = await self._read(API_URL, params)
        try:
            items = message["items"]
            if not isinstance(items, list) or len(items) > request.limit:
                raise ValueError("invalid result count")
            parsed = [_paper(item) for item in items]
            return PaperSearchResult(
                source=self.source,
                data=[p for p, _ in parsed],
                warnings=list(
                    dict.fromkeys(
                        [DATE_WARNING] + [w for _, warnings in parsed for w in warnings]
                    )
                ),
            )
        except (ValueError, TypeError, KeyError, AttributeError, ValidationError):
            raise AcademicError(ErrorCode.PARSE_ERROR, source=self.source) from None

    async def get_paper_details(self, request: PaperDetailsRequest):
        self._check_open()
        doi = normalize_doi(request.paper_id)
        if doi is None:
            raise AcademicError(ErrorCode.INVALID_REQUEST, source=self.source)
        message = await self._read(f"{API_URL}/{quote(doi, safe='')}", details=True)
        try:
            paper, warnings = _paper(message)
            if normalize_doi(paper.doi) != doi:
                raise ValueError("wrong DOI returned")
            return PaperDetailsResult(source=self.source, data=paper, warnings=warnings)
        except (ValueError, TypeError, KeyError, AttributeError, ValidationError):
            raise AcademicError(ErrorCode.PARSE_ERROR, source=self.source) from None
