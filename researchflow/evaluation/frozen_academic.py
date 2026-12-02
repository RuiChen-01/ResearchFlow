"""Explicit frozen arXiv metadata MCP for repeatable comparisons, never live search."""

import argparse
from pathlib import Path

from researchflow.evaluation.review import read_bound
from researchflow.reliability.errors import AcademicError, ErrorCode
from researchflow.schemas import PaperDetailsResult, PaperSearchResult
from researchflow.server import create_server


class FrozenProvider:
    def __init__(self, path: Path, checksum: str) -> None:
        raw, actual = read_bound(path)
        if actual != checksum:
            raise ValueError("frozen metadata bytes changed")
        self.record = PaperDetailsResult.model_validate(raw)

    @property
    def source(self) -> str:
        return self.record.source

    async def get_paper_details(self, request):
        if request.paper_id != self.record.data.paper_id:
            raise AcademicError(ErrorCode.NOT_FOUND, source=self.source)
        return self.record.model_copy(deep=True)

    async def search_papers(self, request):
        paper = self.record.data
        matched = (
            paper.paper_id.casefold() in request.query.casefold()
            or paper.title.casefold() in request.query.casefold()
        )
        year = paper.published_at.year if paper.published_at else None
        matched = (
            matched
            and (
                request.year_from is None
                or year is not None
                and year >= request.year_from
            )
            and (
                request.year_to is None or year is not None and year <= request.year_to
            )
        )
        return PaperSearchResult(
            source=self.source,
            data=[paper] if matched else [],
            warnings=["frozen_snapshot_literal_id_or_title_lookup_not_live_search"],
        )

    async def aclose(self):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    create_server(
        provider_factory=lambda: FrozenProvider(args.snapshot, args.sha256)
    ).run(transport="stdio")


if __name__ == "__main__":
    main()
