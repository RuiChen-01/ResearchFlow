"""PDF physical-page contracts, independent of academic metadata."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator


class PdfLimits(BaseModel):
    """Initial engineering limits, not measured capacity guarantees."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    max_bytes: int = Field(
        default=20 * 1024 * 1024, strict=True, ge=1, le=20 * 1024 * 1024
    )
    max_pages: int = Field(default=200, strict=True, ge=1, le=200)
    max_page_chars: int = Field(default=100_000, strict=True, ge=1, le=100_000)
    max_total_chars: int = Field(default=2_000_000, strict=True, ge=1, le=2_000_000)
    timeout_seconds: float = Field(default=30, gt=0, le=30, allow_inf_nan=False)
    extraction_mode: Literal["default", "tight-spacing-v1"] = "default"


class PdfPage(BaseModel):
    """Uncleaned extracted text; physical PDF numbering begins at one."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    page_number: int = Field(strict=True, ge=1)
    text: str


class PdfResult(BaseModel):
    """Failed input never masquerades as successful empty evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    library_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    relative_path: str
    source_url: HttpUrl | None = None
    document_id: str | None = None
    document_revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    parser: str = "pdfplumber"
    parser_version: str | None = None
    status: Literal["parsed", "no_text", "failed"]
    error_code: str | None = None
    pages: tuple[PdfPage, ...] = ()
    warnings: tuple[str, ...] = ()

    @model_validator(mode="after")
    def coherent(self) -> Self:
        """Reject contradictory state and broken page provenance."""
        if self.status == "failed":
            if not self.error_code or self.pages:
                raise ValueError(
                    "failed parsing requires error_code and no evidence pages"
                )
        else:
            if (
                self.error_code
                or not self.pages
                or not self.document_revision
                or not self.document_id
                or not self.parser_version
            ):
                raise ValueError("completed parsing requires provenance and pages")
            if [p.page_number for p in self.pages] != list(
                range(1, len(self.pages) + 1)
            ):
                raise ValueError(
                    "physical pages must be consecutive, including blank pages"
                )
            has_text = any(p.text.strip() for p in self.pages)
            if has_text != (self.status == "parsed"):
                raise ValueError("status must agree with extractable text")
        return self
