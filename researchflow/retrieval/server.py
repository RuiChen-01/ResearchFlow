"""Independent read-only PDF evidence MCP; does not alter Academic MCP or Gateway."""

from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
import json
import logging
import os
from pathlib import Path
import sys
from typing import Annotated, Any, Literal

from mcp.server.fastmcp import Context, FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ContentBlock, ToolAnnotations
from pydantic import Field, ValidationError

from researchflow.retrieval.bge import BgeBackend, BgeConfig
from researchflow.retrieval.embedding import EmbeddingLimits, EmbeddingPipeline
from researchflow.retrieval.evidence import (
    EvidenceRequest,
    FullTextEvidence,
    LibrarySearchResult,
    LibraryTools,
    SearchLibraryRequest,
)
from researchflow.retrieval.index import VectorIndex
from researchflow.retrieval.library import LocalLibrary
from researchflow.retrieval.qdrant import IndexFailure, QdrantRest
from researchflow.retrieval.search_modes import SearchModes


def _error(code: str) -> ToolError:
    return ToolError(json.dumps({"source": "local_pdf_library", "code": code}))


class LibraryMCP(FastMCP[LibraryTools]):
    async def call_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> Sequence[ContentBlock] | dict[str, Any]:
        schema = {
            "search_library": SearchLibraryRequest,
            "get_evidence": EvidenceRequest,
        }.get(name)
        if schema is None:
            raise _error("unknown_library_tool")
        try:
            request = schema.model_validate(arguments)
        except ValidationError:
            raise _error("invalid_library_request") from None
        return await super().call_tool(name, request.model_dump())


@asynccontextmanager
async def default_tools() -> AsyncIterator[LibraryTools]:
    data_root = Path(
        os.environ.get("RESEARCHFLOW_DATA_DIR", "~/.local/share/researchflow")
    ).expanduser()
    library_id = os.environ.get("RESEARCHFLOW_LIBRARY_ID", "researchflow")
    async with (
        BgeBackend(BgeConfig(request_timeout_seconds=60)) as backend,
        QdrantRest() as rest,
    ):
        assert backend.profile is not None
        library = LocalLibrary(
            Path(
                os.environ.get("RESEARCHFLOW_LIBRARY_ROOT", str(data_root / "library"))
            ).expanduser(),
            library_id,
        )
        index = VectorIndex(
            library,
            backend.profile,
            Path(
                os.environ.get(
                    "RESEARCHFLOW_INDEX_ROOT", str(data_root / "index-state")
                )
            ).expanduser(),
            rest,
        )
        pipeline = EmbeddingPipeline(
            backend.profile, backend, EmbeddingLimits(call_timeout_seconds=60)
        )
        yield LibraryTools(
            library.library_id,
            backend.profile,
            pipeline.embed_query,
            index,
            seconds=120,
            advanced_search=SearchModes(index, rest),
        )


def create_server(
    *,
    tools_factory: Callable[
        [], AbstractAsyncContextManager[LibraryTools]
    ] = default_tools,
) -> LibraryMCP:
    @asynccontextmanager
    async def lifespan(server: FastMCP) -> AsyncIterator[LibraryTools]:
        async with tools_factory() as tools:
            yield tools

    server = LibraryMCP(
        "ResearchFlow PDF Library", lifespan=lifespan, log_level="WARNING"
    )
    annotations = ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    )

    @server.tool(structured_output=True, annotations=annotations)
    async def search_library(
        ctx: Context,
        library_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")],
        query: Annotated[str, Field(min_length=1, max_length=1000)],
        limit: Annotated[int, Field(strict=True, ge=1, le=5)] = 5,
        document_id: str | None = None,
        document_revision: str | None = None,
        page_number: int | None = None,
        mode: Literal["dense", "hybrid", "reranked"] = "dense",
    ) -> LibrarySearchResult:
        """Search configured PDF chunks: dense (default), hybrid (Dense+BM25 RRF) or reranked (RRF+BGE cross-encoder). Read-only; sparse snapshot must already exist. Return text, physical page, stable IDs and separately named scores; hits do not prove an answer."""
        try:
            return await ctx.request_context.lifespan_context.search_library(
                SearchLibraryRequest(
                    library_id=library_id,
                    query=query,
                    limit=limit,
                    document_id=document_id,
                    document_revision=document_revision,
                    page_number=page_number,
                    mode=mode,
                )
            )
        except IndexFailure as error:
            raise _error(str(error)) from None

    @server.tool(structured_output=True, annotations=annotations)
    async def get_evidence(
        ctx: Context,
        library_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")],
        evidence_id: str,
        document_id: str,
        document_revision: str,
        chunk_id: str,
    ) -> FullTextEvidence:
        """Recheck an exact local PDF evidence ID against current document, page and index. Deleted, stale or unknown chunks are explicit failures."""
        try:
            return await ctx.request_context.lifespan_context.get_evidence(
                EvidenceRequest(
                    library_id=library_id,
                    evidence_id=evidence_id,
                    document_id=document_id,
                    document_revision=document_revision,
                    chunk_id=chunk_id,
                )
            )
        except IndexFailure as error:
            raise _error(str(error)) from None

    return server


def main() -> None:
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr, force=True)
    create_server().run(transport="stdio")


if __name__ == "__main__":
    main()
