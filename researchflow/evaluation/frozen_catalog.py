"""Hash-bound official metadata catalog for offline evaluation, never live search."""

import argparse
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import date
import json
from pathlib import Path
import re
from typing import Annotated, Literal

from mcp.server.fastmcp import Context
from mcp.types import ToolAnnotations
from pydantic import Field, HttpUrl, StringConstraints, model_validator

from researchflow.evaluation.review import read_bound
from researchflow.reliability.errors import AcademicError, ErrorCode
from researchflow.retrieval.chunking import Model
from researchflow.schemas import (
    Paper,
    PaperDetailsRequest,
    PaperDetailsResult,
    PaperSearchRequest,
    PaperSearchResult,
    Year,
)
from researchflow.server import (
    AcademicContext,
    AcademicMCP,
    _provider_result,
    _tool_error,
)

Text = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
]
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
RawField = Text | list[Text] | None


def _one(value: RawField) -> str | None:
    if isinstance(value, list):
        if len(value) > 1:
            raise ValueError("ambiguous repeated metadata field")
        return value[0] if value else None
    return value


def _date_parts(value: RawField) -> tuple[int | None, date | None, str]:
    raw = _one(value)
    if raw is None:
        return None, None, "unknown"
    if not re.fullmatch(
        r"[0-9]{4}(?:/[0-9]{1,2}(?:/[0-9]{1,2})?|-[0-9]{1,2}(?:-[0-9]{1,2})?)?", raw
    ):
        raise ValueError("unsupported date precision")
    parts = [int(part) for part in re.split(r"[-/]", raw)]
    validated = date(
        parts[0], parts[1] if len(parts) >= 2 else 1, parts[2] if len(parts) == 3 else 1
    )
    return (
        parts[0],
        validated if len(parts) == 3 else None,
        {1: "year", 2: "month", 3: "day"}[len(parts)],
    )


class CatalogRecord(Model):
    document_key: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]{0,63}$")]
    source_kind: Literal[
        "frozen_arxiv_API_capture", "official_publication_HTML_capture"
    ]
    source_capture_path: Text
    source_capture_sha256: Digest
    source_record_id: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
    ]
    title: Text
    authors: list[Text] = Field(max_length=100)
    date_raw: RawField
    date_semantics: Literal[
        "arxiv_first_submission",
        "publisher_citation_publication_date_not_arxiv_first_submission",
    ]
    doi: Text | None = None
    doi_raw: RawField = None
    venue_raw: RawField = None
    source_url: HttpUrl
    pdf_url: HttpUrl
    pdf_sha256: Digest
    license: Text
    human_metadata_review: None

    @property
    def namespace(self) -> str:
        return {
            "arxiv.org": "arxiv",
            "aclanthology.org": "acl",
            "proceedings.mlr.press": "pmlr",
        }[self.source_url.host]

    @property
    def paper_id(self) -> str:
        return f"{self.namespace}:{self.source_record_id}"

    @model_validator(mode="after")
    def consistent_source(self):
        host = self.source_url.host
        if host not in {"arxiv.org", "aclanthology.org", "proceedings.mlr.press"}:
            raise ValueError("unsupported frozen source")
        if (
            self.source_url.scheme != "https"
            or self.pdf_url.scheme != "https"
            or self.pdf_url.host != host
        ):
            raise ValueError("source and PDF origin mismatch")
        arxiv = self.source_kind == "frozen_arxiv_API_capture"
        if arxiv != (host == "arxiv.org") or arxiv != (
            self.date_semantics == "arxiv_first_submission"
        ):
            raise ValueError("source/date semantics mismatch")
        _, _, precision = _date_parts(self.date_raw)
        if arxiv and precision not in {"day", "unknown"}:
            raise ValueError("arXiv submission date must be exact or unknown")
        if self.doi is not None and self.doi_raw is not None:
            raise ValueError("ambiguous DOI fields")
        _one(self.doi_raw)
        _one(self.venue_raw)
        return self


class CatalogSnapshot(Model):
    schema_version: int = Field(strict=True, ge=1, le=1)
    scope: Literal[
        "ten_official_metadata_records_not_PaperDetailsResult_requires_new_adapter"
    ]
    record_count: int = Field(strict=True, ge=1, le=50)
    records: tuple[CatalogRecord, ...] = Field(min_length=1, max_length=50)
    human_review: None
    live_search: bool = Field(strict=True)

    @model_validator(mode="after")
    def unique(self):
        if self.live_search:
            raise ValueError("a frozen catalog cannot be live search")
        if self.record_count != len(self.records):
            raise ValueError("catalog count mismatch")
        if len({r.document_key for r in self.records}) != len(self.records) or len(
            {r.paper_id.casefold() for r in self.records}
        ) != len(self.records):
            raise ValueError("duplicate catalog identity")
        return self


def _normalize(value: str) -> str:
    return " ".join(value.casefold().split())


class FrozenCatalog:
    """Lookup only the bounded loaded bundle; never follow its capture paths or URLs."""

    source = "frozen_official_catalog"

    def __init__(self, path: Path, checksum: str):
        raw, actual = read_bound(path)
        if actual != checksum:
            raise ValueError("frozen catalog bytes changed")
        self.snapshot = CatalogSnapshot.model_validate(raw)
        self.checksum = actual
        self._papers = {}
        self._years = {}
        for record in self.snapshot.records:
            year, exact, _ = _date_parts(record.date_raw)
            self._papers[record.paper_id] = Paper(
                paper_id=record.paper_id,
                source=self.source,
                title=record.title,
                authors=record.authors.copy(),
                published_at=exact,
                doi=record.doi or _one(record.doi_raw),
                url=record.source_url,
                pdf_url=record.pdf_url,
            )
            self._years[record.paper_id] = year

    def _warnings(self, records: tuple[CatalogRecord, ...]) -> list[str]:
        return [
            "frozen_official_metadata_not_live_search; human_metadata_review_pending",
            "literal_lookup_only; OR separates terms; exact key/ID takes priority over title substring; no abstracts or semantic search",
            "year_filters_use_each_record_date_semantics; partial dates keep published_at=null; consult per-paper date metadata",
            json.dumps(
                {
                    "snapshot_sha256": self.checksum,
                    "date_metadata_by_paper": {
                        r.paper_id: {
                            "document_key": r.document_key,
                            "source_kind": r.source_kind,
                            "source_record_id": r.source_record_id,
                            "source_capture_sha256": r.source_capture_sha256,
                            "date_raw": r.date_raw,
                            "date_semantics": r.date_semantics,
                            "date_precision": _date_parts(r.date_raw)[2],
                            "date_year": self._years[r.paper_id],
                            "venue_raw": r.venue_raw,
                        }
                        for r in records
                    },
                },
                ensure_ascii=False,
                sort_keys=True,
            ),
        ]

    async def get_paper_details(
        self, request: PaperDetailsRequest
    ) -> PaperDetailsResult:
        record = next(
            (r for r in self.snapshot.records if r.paper_id == request.paper_id), None
        )
        if record is None:
            raise AcademicError(ErrorCode.NOT_FOUND, source=self.source)
        return PaperDetailsResult(
            source=self.source,
            data=self._papers[record.paper_id].model_copy(deep=True),
            warnings=self._warnings((record,)),
        )

    async def search_papers(self, request: PaperSearchRequest) -> PaperSearchResult:
        if len(request.query) > 1000:
            raise AcademicError(ErrorCode.INVALID_REQUEST, source=self.source)
        terms = tuple(
            _normalize(t)
            for t in re.split(r"\s+OR\s+", request.query, flags=re.IGNORECASE)
        )
        if not all(terms) or len(terms) > 20:
            raise AcademicError(ErrorCode.INVALID_REQUEST, source=self.source)
        selected = set()
        for term in terms:
            exact = {
                r.paper_id
                for r in self.snapshot.records
                if term
                in {
                    _normalize(r.document_key),
                    _normalize(r.source_record_id),
                    _normalize(r.paper_id),
                }
            }
            selected.update(
                exact
                or {
                    r.paper_id
                    for r in self.snapshot.records
                    if term in _normalize(r.title)
                }
            )
        matches = []
        for record in self.snapshot.records:
            year = self._years[record.paper_id]
            if record.paper_id not in selected:
                continue
            if request.year_from is not None and (
                year is None or year < request.year_from
            ):
                continue
            if request.year_to is not None and (year is None or year > request.year_to):
                continue
            matches.append(record)
        records = tuple(matches[: request.limit])
        return PaperSearchResult(
            source=self.source,
            data=[self._papers[r.paper_id].model_copy(deep=True) for r in records],
            warnings=self._warnings(records),
        )

    async def aclose(self):
        pass


class CatalogMCP(AcademicMCP):
    async def call_tool(self, name: str, arguments: dict):
        query = arguments.get("query")
        if name == "search_papers" and isinstance(query, str) and len(query) > 1000:
            raise _tool_error(
                AcademicError(ErrorCode.INVALID_REQUEST, source=FrozenCatalog.source)
            )
        return await super().call_tool(name, arguments)


def create_catalog_server(
    *, provider_factory: Callable[[], FrozenCatalog]
) -> CatalogMCP:
    """Reuse raw parameter/error boundaries with catalog-specific tool descriptions."""

    @asynccontextmanager
    async def lifespan(server):
        provider = provider_factory()
        try:
            yield AcademicContext(provider=provider)
        finally:
            await provider.aclose()

    server = CatalogMCP(
        "ResearchFlow Frozen Official Catalog", lifespan=lifespan, log_level="WARNING"
    )
    annotations = ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    )

    @server.tool(structured_output=True, annotations=annotations)
    async def search_papers(
        ctx: Context,
        query: Annotated[
            str,
            Field(
                min_length=1,
                max_length=1000,
                description="Frozen key, namespaced/raw record ID, or title substring; combine terms with OR. Literal lookup, never live search.",
            ),
        ],
        limit: Annotated[int, Field(strict=True, ge=1, le=50)] = 10,
        year_from: Annotated[
            Year | None,
            Field(
                description="Inclusive year using each record's stated date semantics: arXiv submission or publisher publication; see warnings."
            ),
        ] = None,
        year_to: Annotated[
            Year | None,
            Field(
                description="Inclusive year under the same per-record date semantics; unknown dates excluded when filtering."
            ),
        ] = None,
    ) -> PaperSearchResult:
        """Read frozen official metadata only. Month/year-only dates remain published_at=null; warnings preserve precision and provenance."""
        request = PaperSearchRequest(
            query=query, limit=limit, year_from=year_from, year_to=year_to
        )
        return await _provider_result(
            ctx.request_context.lifespan_context.provider.search_papers(request),
            PaperSearchResult,
        )

    @server.tool(structured_output=True, annotations=annotations)
    async def get_paper_details(
        ctx: Context,
        paper_id: Annotated[
            str,
            Field(
                min_length=1,
                description="Exact namespaced ID returned by search, e.g. acl:N19-1423, pmlr:guu20a or arxiv:1706.03762v7; not a live/latest lookup.",
            ),
        ],
    ) -> PaperDetailsResult:
        """Read one frozen record; warnings state original date precision/semantics. Publication dates are not arXiv submission dates."""
        request = PaperDetailsRequest(paper_id=paper_id)
        return await _provider_result(
            ctx.request_context.lifespan_context.provider.get_paper_details(request),
            PaperDetailsResult,
        )

    return server


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    create_catalog_server(
        provider_factory=lambda: FrozenCatalog(args.snapshot, args.sha256)
    ).run(transport="stdio")


if __name__ == "__main__":
    main()
