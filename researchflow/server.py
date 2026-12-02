"""Expose the academic provider through two FastMCP tools over stdio."""

import json
import logging
import os
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Any

from mcp.server.fastmcp import Context, FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.session import ServerSession
from mcp.types import ContentBlock, ToolAnnotations
from pydantic import BaseModel, Field, ValidationError

from researchflow.providers.arxiv import ArxivProvider
from researchflow.providers.base import AcademicProvider
from researchflow.providers.cached import CachedAcademicProvider
from researchflow.providers.deduplicated import DeduplicatingAcademicProvider
from researchflow.reliability.cache import MemoryTTLCache
from researchflow.reliability.errors import AcademicError, ErrorCode
from researchflow.schemas import (
    DEFAULT_SEARCH_LIMIT,
    MAX_SEARCH_LIMIT,
    NonEmptyText,
    PaperDetailsRequest,
    PaperDetailsResult,
    PaperSearchRequest,
    PaperSearchResult,
    Year,
)

logger = logging.getLogger(__name__)


@dataclass
class AcademicContext:
    """One shared provider for the server's asynchronous lifetime."""

    provider: AcademicProvider


class AcademicMCP(FastMCP[AcademicContext]):
    """Validate raw flat arguments before SDK conversion can discard extras."""

    async def call_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> Sequence[ContentBlock] | dict[str, Any]:
        """Keep the existing request contracts at the MCP dispatch boundary."""
        request_model = {
            "search_papers": PaperSearchRequest,
            "get_paper_details": PaperDetailsRequest,
        }.get(name)
        if request_model is None:
            raise _tool_error(
                AcademicError(ErrorCode.UNKNOWN_TOOL, source="academic_mcp")
            )
        try:
            request = request_model.model_validate(arguments)
        except ValidationError:
            # Pydantic's default error text may echo the caller's input.
            raise _tool_error(
                AcademicError(ErrorCode.INVALID_REQUEST, source="academic_mcp")
            ) from None
        return await super().call_tool(name, request.model_dump())


def _tool_error(error: AcademicError) -> ToolError:
    """Keep failures explicit; the SDK may add its own tool execution prefix."""
    return ToolError(json.dumps(error.to_dict(), ensure_ascii=False))


async def _provider_result[T: BaseModel](
    operation: Awaitable[T], result_model: type[T]
) -> T:
    """Report explicit tool failures without returning upstream URLs or queries."""
    try:
        result = await operation
        # Existing model instances may have been mutated without validation.
        payload = (
            result.model_dump(mode="python", warnings="error")
            if isinstance(result, BaseModel)
            else result
        )
        return result_model.model_validate(payload)
    except AcademicError as exc:
        raise _tool_error(exc) from None
    except Exception as exc:
        # Preserve failure, but log only its type; cancellation is not caught.
        logger.error("Academic provider failed (%s)", type(exc).__name__)
        raise _tool_error(
            AcademicError(ErrorCode.INTERNAL_ERROR, source="academic_mcp")
        ) from None


def create_default_provider() -> AcademicProvider:
    """Select one explicit source; never silently substitute another source."""
    source = os.environ.get("RESEARCHFLOW_ACADEMIC_PROVIDER", "arxiv")
    if source == "arxiv":
        provider = ArxivProvider()
    elif source == "crossref":
        from researchflow.providers.crossref import CrossrefProvider

        provider = CrossrefProvider()
    else:
        raise ValueError("RESEARCHFLOW_ACADEMIC_PROVIDER must be arxiv or crossref")
    return DeduplicatingAcademicProvider(
        CachedAcademicProvider(provider, cache=MemoryTTLCache())
    )


def create_server(
    *, provider_factory: Callable[[], AcademicProvider] = create_default_provider
) -> AcademicMCP:
    """Register tools now; create and close the provider during server lifespan."""

    @asynccontextmanager
    async def lifespan(
        server: FastMCP[AcademicContext],
    ) -> AsyncIterator[AcademicContext]:
        provider = provider_factory()
        try:
            yield AcademicContext(provider=provider)
        finally:
            await provider.aclose()

    server = AcademicMCP(
        "ResearchFlow Academic", lifespan=lifespan, log_level="WARNING"
    )
    annotations = ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=True,
    )

    @server.tool(structured_output=True, annotations=annotations)
    async def search_papers(
        ctx: Context[ServerSession, AcademicContext],
        query: Annotated[
            NonEmptyText,
            Field(
                description="Configured source query: arXiv accepts field syntax; Crossref requires plain text without arXiv fields/Boolean operators. Check result source/warnings."
            ),
        ],
        limit: Annotated[
            int,
            Field(
                strict=True,
                ge=1,
                le=MAX_SEARCH_LIMIT,
                description="Maximum number of papers to return",
            ),
        ] = DEFAULT_SEARCH_LIMIT,
        year_from: Annotated[
            Year | None,
            Field(
                description="Inclusive year: arXiv first submission; Crossref publication"
            ),
        ] = None,
        year_to: Annotated[
            Year | None,
            Field(
                description="Inclusive year: arXiv first submission; Crossref publication"
            ),
        ] = None,
    ) -> PaperSearchResult:
        """Search the explicitly configured academic source; inspect source and date warnings, never claim PDF verification."""
        request = PaperSearchRequest(
            query=query, limit=limit, year_from=year_from, year_to=year_to
        )
        return await _provider_result(
            ctx.request_context.lifespan_context.provider.search_papers(request),
            PaperSearchResult,
        )

    @server.tool(structured_output=True, annotations=annotations)
    async def get_paper_details(
        ctx: Context[ServerSession, AcademicContext],
        paper_id: Annotated[
            NonEmptyText,
            Field(
                description="arXiv: bare ID with optional vN. Crossref: DOI, doi:DOI, or https://doi.org/DOI. Use IDs from actual results."
            ),
        ],
    ) -> PaperDetailsResult:
        """Get one configured-source paper by its source-specific ID; missing papers produce a tool error."""
        request = PaperDetailsRequest(paper_id=paper_id)
        return await _provider_result(
            ctx.request_context.lifespan_context.provider.get_paper_details(request),
            PaperDetailsResult,
        )

    return server


def main() -> None:
    """Reserve stdout for MCP JSON-RPC; application diagnostics go to stderr."""
    logging.basicConfig(
        level=logging.WARNING,
        stream=sys.stderr,
        format="%(levelname)s %(name)s: %(message)s",
        force=True,
    )
    create_server().run(transport="stdio")


if __name__ == "__main__":
    main()
