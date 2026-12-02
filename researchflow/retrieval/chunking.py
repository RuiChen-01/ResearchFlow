"""Conservative whitespace cleaning and page-local chunks with raw offsets."""

import hashlib
import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

from researchflow.retrieval.contracts import PdfResult


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ChunkConfig(Model):
    """Character baseline; tokenizer-aware sizing belongs to embedding integration."""

    version: Literal["page-char-v1"] = "page-char-v1"
    cleaner_version: Literal["whitespace-v1"] = "whitespace-v1"
    max_chars: int = Field(default=800, strict=True, ge=32, le=4000)
    overlap: int = Field(default=100, strict=True, ge=0)
    max_chunks: int = Field(default=10000, strict=True, ge=1, le=10000)

    @model_validator(mode="after")
    def valid_overlap(self) -> "ChunkConfig":
        if self.overlap > self.max_chars // 2:
            raise ValueError("overlap must be at most half max_chars")
        return self


class SourceSpan(Model):
    """Half-open Unicode code-point offsets into clean page and raw page text."""

    clean_start: int = Field(strict=True, ge=0)
    clean_end: int = Field(strict=True, gt=0)
    raw_start: int = Field(strict=True, ge=0)
    raw_end: int = Field(strict=True, gt=0)
    exact: bool

    @model_validator(mode="after")
    def positive_ranges(self) -> "SourceSpan":
        if self.clean_start >= self.clean_end or self.raw_start >= self.raw_end:
            raise ValueError("span ranges must be nonempty")
        if (
            self.exact
            and self.clean_end - self.clean_start != self.raw_end - self.raw_start
        ):
            raise ValueError("exact spans require equal lengths")
        return self


class CleanPage(Model):
    page_number: int = Field(strict=True, ge=1)
    text: str
    spans: tuple[SourceSpan, ...]


class Chunk(Model):
    chunk_id: str
    library_id: str
    document_id: str
    document_revision: str
    relative_path: str
    source_url: HttpUrl | None
    strategy_version: str
    page_number: int = Field(strict=True, ge=1)
    clean_start: int = Field(strict=True, ge=0)
    clean_end: int = Field(strict=True, gt=0)
    text: str
    raw_text: str
    # One raw fragment per mapping run; exact spans can be sliced linearly.
    source_spans: tuple[SourceSpan, ...]
    section: str | None = None


class DocumentArtifact(Model):
    """Original extracted pages plus reversible provenance, never fabricated sections."""

    pdf: PdfResult
    config: ChunkConfig
    clean_pages: tuple[CleanPage, ...]
    chunks: tuple[Chunk, ...]
    fingerprint: str


def digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def clean_page(page_number: int, raw: str) -> CleanPage:
    """Only normalize whitespace; preserve punctuation, hyphens, headers and wording."""
    pieces = []
    spans = []
    offset = 0
    for match in re.finditer(r"\s+|\S+", raw):
        original = match.group()
        if original.isspace():
            line_breaks = original.replace("\r\n", "\n").replace("\r", "\n").count("\n")
            text = "\n" * min(line_breaks, 2) if line_breaks else " "
        else:
            text = original
        spans.append(
            SourceSpan(
                clean_start=offset,
                clean_end=offset + len(text),
                raw_start=match.start(),
                raw_end=match.end(),
                exact=text == original,
            )
        )
        pieces.append(text)
        offset += len(text)
    return CleanPage(page_number=page_number, text="".join(pieces), spans=tuple(spans))


def clip_spans(page: CleanPage, start: int, end: int) -> tuple[SourceSpan, ...]:
    """Map a clean substring to exact raw slices or complete transformed whitespace."""
    result = []
    for span in page.spans:
        left, right = max(start, span.clean_start), min(end, span.clean_end)
        if left >= right:
            continue
        raw_start = (
            span.raw_start + left - span.clean_start if span.exact else span.raw_start
        )
        raw_end = (
            span.raw_start + right - span.clean_start if span.exact else span.raw_end
        )
        result.append(
            SourceSpan(
                clean_start=left,
                clean_end=right,
                raw_start=raw_start,
                raw_end=raw_end,
                exact=span.exact,
            )
        )
    return tuple(result)


def build_artifact(
    pdf: PdfResult, config: ChunkConfig | None = None
) -> DocumentArtifact:
    """Build deterministic chunks; unsuccessful or no-text inputs cannot replace evidence."""
    if pdf.status != "parsed":
        raise ValueError("only parsed text documents can be chunked")
    if (
        len(pdf.pages) > 200
        or any(len(p.text) > 100000 for p in pdf.pages)
        or sum(len(p.text) for p in pdf.pages) > 2000000
    ):
        raise ValueError("parsed text exceeds supported bounds")
    config = config or ChunkConfig()
    pages = tuple(clean_page(p.page_number, p.text) for p in pdf.pages)
    chunks = []
    for page in pages:
        if not page.text.strip():
            continue
        start = 0
        while start < len(page.text):
            end = min(start + config.max_chars, len(page.text))
            text = page.text[start:end]
            if text.strip():
                if len(chunks) >= config.max_chunks:
                    raise ValueError("chunk limit exceeded")
                identity = [
                    pdf.library_id,
                    pdf.document_id,
                    pdf.document_revision,
                    pdf.parser,
                    pdf.parser_version,
                    config.model_dump(),
                    page.page_number,
                    start,
                    end,
                    text,
                ]
                spans = clip_spans(page, start, end)
                raw = pdf.pages[page.page_number - 1].text
                chunks.append(
                    Chunk(
                        chunk_id=digest(identity),
                        library_id=pdf.library_id,
                        document_id=pdf.document_id,
                        document_revision=pdf.document_revision,
                        relative_path=pdf.relative_path,
                        source_url=pdf.source_url,
                        strategy_version=config.version,
                        page_number=page.page_number,
                        clean_start=start,
                        clean_end=end,
                        text=text,
                        raw_text=raw[spans[0].raw_start : spans[-1].raw_end],
                        source_spans=spans,
                    )
                )
            if end == len(page.text):
                break
            start = end - config.overlap
    return DocumentArtifact(
        pdf=pdf,
        config=config,
        clean_pages=pages,
        chunks=tuple(chunks),
        fingerprint=digest([pdf.model_dump(mode="json"), config.model_dump()]),
    )


def validate_mapping(artifact: DocumentArtifact) -> None:
    """Rebuild to reject altered text, IDs, offsets or strategy before persistence/use."""
    if artifact != build_artifact(artifact.pdf, artifact.config):
        raise ValueError("artifact mapping or identity mismatch")
