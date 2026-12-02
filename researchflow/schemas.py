"""Validated contracts shared by academic providers and future MCP tools."""

from datetime import date
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, StringConstraints, model_validator

DEFAULT_SEARCH_LIMIT = 10
MAX_SEARCH_LIMIT = 50

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Year = Annotated[int, Field(strict=True, ge=1, le=9999)]


class ContractModel(BaseModel):
    """Reject unknown fields instead of silently discarding caller mistakes."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Paper(ContractModel):
    """Provider metadata; missing optional facts remain unknown, not invented."""

    paper_id: NonEmptyText
    source: NonEmptyText
    title: NonEmptyText
    authors: list[NonEmptyText] = Field(default_factory=list)
    published_at: date | None = None
    abstract: NonEmptyText | None = None
    doi: NonEmptyText | None = None
    url: HttpUrl | None = None
    pdf_url: HttpUrl | None = None


class PaperSearchRequest(ContractModel):
    """A bounded query with optional inclusive publication-year filters."""

    query: NonEmptyText
    limit: int = Field(default=DEFAULT_SEARCH_LIMIT, strict=True, ge=1, le=MAX_SEARCH_LIMIT)
    year_from: Year | None = None
    year_to: Year | None = None

    @model_validator(mode="after")
    def validate_year_order(self) -> Self:
        """Reject contradictory filters before a provider makes a request."""
        if self.year_from is not None and self.year_to is not None and self.year_from > self.year_to:
            raise ValueError("year_from must be less than or equal to year_to")
        return self


class PaperDetailsRequest(ContractModel):
    """Identify one paper in the selected provider's namespace."""

    paper_id: NonEmptyText


class PaperSearchResult(ContractModel):
    """Successful results from one provider; an empty list means no matches."""

    source: NonEmptyText
    data: list[Paper] = Field(default_factory=list)
    warnings: list[NonEmptyText] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_paper_sources(self) -> Self:
        """Keep the result envelope and every paper's provenance consistent."""
        if any(paper.source != self.source for paper in self.data):
            raise ValueError("every paper source must match the result source")
        return self


class PaperDetailsResult(ContractModel):
    """One successfully retrieved paper; failures are not null successes."""

    source: NonEmptyText
    data: Paper
    warnings: list[NonEmptyText] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_paper_source(self) -> Self:
        """Keep the detail envelope and paper's provenance consistent."""
        if self.data.source != self.source:
            raise ValueError("paper source must match the result source")
        return self
