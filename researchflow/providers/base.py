"""Async provider interface without dependencies on MCP or the Gateway."""

from typing import Protocol

from researchflow.schemas import PaperDetailsRequest, PaperDetailsResult, PaperSearchRequest, PaperSearchResult


class AcademicProvider(Protocol):
    """Structural contract for a single academic source and its resources.

    Implementations raise AcademicError for expected data-source failures;
    programming defects and cancellation propagate instead of becoming an
    apparently successful empty response. The caller owns the provider's
    lifetime and must await ``aclose()`` when it is no longer needed.
    """

    @property
    def source(self) -> str:
        """Return the source identifier used in paper/result provenance."""
        ...

    async def search_papers(self, request: PaperSearchRequest) -> PaperSearchResult:
        """Search within the validated query bounds; propagate failures."""
        ...

    async def get_paper_details(self, request: PaperDetailsRequest) -> PaperDetailsResult:
        """Return one paper or raise an explicit lookup/provider failure."""
        ...

    async def aclose(self) -> None:
        """Release owned resources such as the shared async HTTP client."""
        ...
