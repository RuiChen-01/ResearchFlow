"""Apply single-source deduplication after cache lookup, retaining result shape."""

from researchflow.providers.base import AcademicProvider
from researchflow.research.dedup import deduplicate_papers
from researchflow.schemas import PaperDetailsRequest, PaperDetailsResult, PaperSearchRequest, PaperSearchResult


class DeduplicatingAcademicProvider:
    """Wrap search results; cache remains responsible for raw complete metadata."""

    def __init__(self, provider: AcademicProvider) -> None:
        self._provider = provider
        self._closing = False

    @property
    def source(self) -> str:
        return self._provider.source

    def _check_open(self) -> None:
        if self._closing:
            raise RuntimeError("Deduplicating academic provider is closed")

    async def search_papers(self, request: PaperSearchRequest) -> PaperSearchResult:
        """Keep first-seen metadata; do not refill a shortened result with HTTP."""
        self._check_open()
        raw = await self._provider.search_papers(request)
        result = PaperSearchResult.model_validate(raw.model_dump(mode="python", warnings="error"))
        if result.source != self.source:
            raise ValueError("Result source does not match provider")
        report = deduplicate_papers(result.data)
        warnings = list(result.warnings)
        if report.removed_count:
            warnings.append(f"Removed {report.removed_count} duplicate paper records; kept first-seen metadata.")
        if report.issues:
            warnings.append(f"Kept {len(report.issues)} identifier/version candidate groups separate.")
        return PaperSearchResult(source=result.source, data=[group.members[0] for group in report.groups], warnings=warnings)

    async def get_paper_details(self, request: PaperDetailsRequest) -> PaperDetailsResult:
        """Preserve detail lookup and version-specific request semantics."""
        self._check_open()
        return await self._provider.get_paper_details(request)

    async def aclose(self) -> None:
        self._closing = True
        await self._provider.aclose()
