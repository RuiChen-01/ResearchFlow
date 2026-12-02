"""Synthetic Crossref transport and source-selection contracts, no live I/O."""

import copy
from datetime import date

import httpx
import pytest

from researchflow.providers.crossref import CrossrefProvider
from researchflow.reliability.errors import AcademicError, ErrorCode
from researchflow.schemas import PaperDetailsRequest, PaperSearchRequest


def work():
    return {
        "DOI": "10.1234/Fixture",
        "title": ["Synthetic <i>optimization</i>"],
        "author": [{"given": "Fixture", "family": "Author"}],
        "published": {"date-parts": [[2023, 2, 28]]},
        "abstract": "<jats:p>Synthetic &amp; bounded.</jats:p>",
        "URL": "https://doi.org/10.1234/fixture",
    }


@pytest.mark.asyncio
async def test_search_plain_query_year_filter_and_missing_pdf():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(
            200, json={"status": "ok", "message": {"items": [work()]}}
        )

    p = CrossrefProvider(transport=httpx.MockTransport(handler))
    try:
        result = await p.search_papers(
            PaperSearchRequest(
                query="single objective multitask",
                limit=1,
                year_from=2020,
                year_to=2024,
            )
        )
        paper = result.data[0]
        assert paper.source == result.source == "crossref"
        assert (
            paper.paper_id == "doi:10.1234/fixture" and paper.doi == "10.1234/Fixture"
        )
        assert (
            paper.title == "Synthetic optimization"
            and paper.abstract == "Synthetic & bounded."
        )
        assert paper.published_at == date(2023, 2, 28) and paper.pdf_url is None
        assert "not arXiv first submission" in result.warnings[0]
        assert (
            seen[0].url.params["filter"]
            == "from-pub-date:2020-01-01,until-pub-date:2024-12-31"
        )
        assert seen[0].url.params["rows"] == "1"
    finally:
        await p.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("fields", [[2023], [2023, 2], []])
async def test_partial_dates_never_gain_invented_day(fields):
    item = work()
    item["published"] = {"date-parts": [fields]} if fields else {}
    item["created"] = {"date-parts": [[2000, 1, 1]]}
    p = CrossrefProvider(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json={"status": "ok", "message": item})
        )
    )
    try:
        result = await p.get_paper_details(
            PaperDetailsRequest(paper_id="https://doi.org/10.1234/fixture")
        )
        assert result.data.published_at is None and len(result.warnings) == 2
    finally:
        await p.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,code",
    [
        (403, ErrorCode.PERMISSION_DENIED),
        (401, ErrorCode.AUTHENTICATION),
        (404, ErrorCode.NOT_FOUND),
    ],
)
async def test_terminal_http_errors_no_retry_or_body_leak(status, code):
    calls = []

    def handler(r):
        calls.append(r)
        return httpx.Response(status, text="PRIVATE UPSTREAM ERROR")

    p = CrossrefProvider(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(AcademicError) as caught:
            await p.get_paper_details(
                PaperDetailsRequest(paper_id="doi:10.1234/fixture")
            )
        assert caught.value.code == code and caught.value.source == "crossref"
        assert "PRIVATE" not in str(caught.value) and len(calls) == 1
    finally:
        await p.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ['ti:"test"', "all:test", "test AND another"])
async def test_arxiv_query_syntax_rejected_before_http(query):
    def forbidden(r):
        pytest.fail("Unsupported query must not reach HTTP")

    p = CrossrefProvider(transport=httpx.MockTransport(forbidden))
    try:
        with pytest.raises(AcademicError) as caught:
            await p.search_papers(PaperSearchRequest(query=query))
        assert caught.value.code == ErrorCode.INVALID_REQUEST
    finally:
        await p.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["wrong_doi", "bad_date", "bad_title", "missing_doi", "bad_envelope"]
)
async def test_malformed_or_mismatched_metadata_not_accepted(case):
    item = copy.deepcopy(work())
    if case == "wrong_doi":
        item["DOI"] = "10.1234/another"
    if case == "bad_date":
        item["published"]["date-parts"] = [[2023, 2, 30]]
    if case == "bad_title":
        item["title"] = []
    if case == "missing_doi":
        item.pop("DOI")
    envelope = {"status": "error" if case == "bad_envelope" else "ok", "message": item}
    p = CrossrefProvider(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=envelope))
    )
    try:
        with pytest.raises(AcademicError) as caught:
            await p.get_paper_details(PaperDetailsRequest(paper_id="10.1234/fixture"))
        assert caught.value.code == ErrorCode.PARSE_ERROR
    finally:
        await p.aclose()


@pytest.mark.asyncio
async def test_empty_search_is_success_and_closed_provider_rejects():
    p = CrossrefProvider(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(
                200, json={"status": "ok", "message": {"items": []}}
            )
        )
    )
    result = await p.search_papers(PaperSearchRequest(query="synthetic"))
    assert result.data == []
    await p.aclose()
    with pytest.raises(RuntimeError):
        await p.search_papers(PaperSearchRequest(query="synthetic"))


@pytest.mark.asyncio
async def test_explicit_source_selection_and_unknown_rejection(monkeypatch):
    from researchflow.server import create_default_provider

    monkeypatch.delenv("RESEARCHFLOW_ACADEMIC_PROVIDER", raising=False)
    p = create_default_provider()
    assert p.source == "arxiv"
    await p.aclose()
    monkeypatch.setenv("RESEARCHFLOW_ACADEMIC_PROVIDER", "crossref")
    p = create_default_provider()
    assert p.source == "crossref"
    await p.aclose()
    monkeypatch.setenv("RESEARCHFLOW_ACADEMIC_PROVIDER", "unknown")
    with pytest.raises(ValueError):
        create_default_provider()
