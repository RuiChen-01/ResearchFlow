"""Synthetic identifier fixtures only; no DOI or arXiv existence claims."""

import asyncio
from itertools import permutations

import pytest

from researchflow.providers.cached import CachedAcademicProvider
from researchflow.providers.deduplicated import DeduplicatingAcademicProvider
from researchflow.reliability.cache import MemoryTTLCache
from researchflow.reliability.errors import AcademicError, ErrorCode
from researchflow.research.dedup import MAX_DEDUP_RECORDS, deduplicate_papers
from researchflow.research.identifiers import ArxivIdentity, normalize_arxiv_id, normalize_doi, title_key
from researchflow.schemas import Paper, PaperDetailsRequest, PaperDetailsResult, PaperSearchRequest, PaperSearchResult


def paper(identifier: str, *, source: str = "fixture", doi: str | None = None, title: str = "Synthetic title", url: str | None = None, pdf_url: str | None = None) -> Paper:
    return Paper(paper_id=identifier, source=source, title=title, doi=doi, url=url, pdf_url=pdf_url)


@pytest.mark.parametrize("value", ["10.0000/Synthetic", " doi:10.0000/SYNTHETIC ", "DOI: 10.0000/Synthetic", "https://doi.org/10.0000/Synthetic", "http://dx.doi.org/10.0000/SYNTHETIC", "https://DOI.ORG:443/10.0000/%53ynthetic"])
def test_doi_wrappers_and_ascii_case_share_one_key(value: str) -> None:
    assert normalize_doi(value) == "10.0000/synthetic"


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "10.0000/",
        "not-a-doi",
        "10.0000/two words",
        "10.0000/private\x00",
        "https://example.org/10.0000/x",
        "https://doi.org/10.0000/x?tracking=1",
        "https://doi.org/10.0000/x#anchor",
        "https://user@doi.org/10.0000/x",
        "https://doi.org:8000/10.0000/x",
        "https://doi.org/10.0000/%ZZ",
        "https://doi.org/10.0000/%FF",
        "10.0000/" + "x" * 2048,
    ],
)
def test_unrecognized_or_ambiguous_doi_forms_have_no_comparison_key(value: str | None) -> None:
    assert normalize_doi(value) is None


def test_doi_does_not_casefold_non_ascii_or_normalize_unicode() -> None:
    assert normalize_doi("10.0000/Á") != normalize_doi("10.0000/á")
    assert normalize_doi("10.0000/é") != normalize_doi("10.0000/e\u0301")
    assert normalize_doi("10.0000/ß") != normalize_doi("10.0000/ss")


def test_doi_punctuation_and_percent_decoding_are_not_guessed() -> None:
    assert normalize_doi("10.0000/example.") != normalize_doi("10.0000/example")
    assert normalize_doi("10.0000/(example)") == "10.0000/(example)"
    assert normalize_doi("https://doi.org/10.0000/A%2FB") == "10.0000/a/b"
    assert normalize_doi("https://doi.org/10.0000/A%252FB") == normalize_doi("10.0000/A%2FB") == "10.0000/a%2fb"
    assert normalize_doi("10.0000/A%2FB") != normalize_doi("10.0000/A/B")


@pytest.mark.parametrize(
    "value, work, version",
    [
        ("2611.00001", "2611.00001", None),
        ("arXiv:2611.00001v2", "2611.00001", 2),
        ("https://arxiv.org/abs/2611.00001v2", "2611.00001", 2),
        ("http://export.arxiv.org/pdf/2611.00001v2.pdf", "2611.00001", 2),
        ("https://www.arxiv.org/pdf/2611.00001", "2611.00001", None),
        ("0706.0001v1", "0706.0001", 1),
        ("hep-th/9901001v2", "hep-th/9901001", 2),
        ("arxiv:MATH.gt/0301001v1", "math.GT/0301001", 1),
        ("https://arxiv.org/pdf/math.GT/0301001v1.pdf", "math.GT/0301001", 1),
    ],
)
def test_arxiv_formats_preserve_versions_and_legacy_class_format(value: str, work: str, version: int | None) -> None:
    assert normalize_arxiv_id(value) == ArxivIdentity(work, version)


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "2613.00001",
        "2600.00001",
        "2611.00000",
        "2611.0001",
        "0706.00001",
        "2611.00001v0",
        "2611.00001v01",
        "2611.00001.pdf",
        "hep-th/9900001",
        "hep-th/2601001",
        "https://example.org/abs/2611.00001",
        "https://arxiv.org/abs/2611.00001?context=cs",
        "https://arxiv.org/abs/2611.00001#x",
        "https://arxiv.org/html/2611.00001v1",
        "https://user@arxiv.org/abs/2611.00001",
    ],
)
def test_arxiv_unsupported_forms_do_not_create_identity(value: str | None) -> None:
    assert normalize_arxiv_id(value) is None


def test_cross_source_doi_group_preserves_every_original_member() -> None:
    inputs = [paper("a", source="fixture_a", doi="doi:10.0000/Synthetic", title="First supplied title"), paper("b", source="fixture_b", doi="https://doi.org/10.0000/synthetic", title="Another supplied title")]
    snapshots = [item.model_dump(mode="json") for item in inputs]
    report = deduplicate_papers(inputs)
    assert report.removed_count == 1 and len(report.groups) == 1
    assert report.groups[0].matched_by == ["doi"]
    assert report.groups[0].input_indices == [0, 1]
    assert [member.model_dump(mode="json") for member in report.groups[0].members] == snapshots
    assert [item.model_dump(mode="json") for item in inputs] == snapshots
    report.groups[0].members[0].title = "Caller modified report"
    assert inputs[0].title == "First supplied title"


def test_arxiv_aliases_match_across_sources_without_inventing_a_doi() -> None:
    report = deduplicate_papers([paper("2611.00001v2", source="arxiv"), paper("opaque", source="fixture_catalog", pdf_url="https://arxiv.org/pdf/2611.00001v2.pdf")])
    assert report.removed_count == 1
    assert report.groups[0].matched_by == ["arxiv"]
    assert all(member.doi is None for member in report.groups[0].members)


def test_same_local_id_is_source_scoped_and_arxiv_looking_opaque_ids_are_not_inferred() -> None:
    report = deduplicate_papers([paper("2611.00001v1", source="catalog_a"), paper("2611.00001v1", source="catalog_b"), paper("2611.00001v1", source="arxiv")])
    assert len(report.groups) == 3 and report.removed_count == 0
    duplicate = deduplicate_papers([paper("opaque"), paper("opaque", title="Updated supplied title")])
    assert duplicate.removed_count == 1 and duplicate.groups[0].matched_by == ["source_id"]


def test_invalid_identifiers_do_not_merge_unrelated_arxiv_records() -> None:
    report = deduplicate_papers([paper("invalid", source="arxiv", doi="not-a-doi"), paper("invalid", source="arxiv", doi="not-a-doi")])
    assert len(report.groups) == 2


def test_identical_titles_are_only_candidates_and_similar_titles_stay_distinct() -> None:
    report = deduplicate_papers([paper("a", doi="10.0000/a", title="Ａ Synthetic Study"), paper("b", doi="10.0000/b", title="a  synthetic study"), paper("c", title="A New Synthetic Study")])
    assert title_key("Ａ Synthetic Study") == title_key("a  synthetic study")
    assert report.removed_count == 0 and report.title_candidates == [[0, 1]]
    assert report.issues == []


@pytest.mark.parametrize("second", ["2611.00001v2", "2611.00001"])
def test_different_or_unspecified_versions_are_not_silently_collapsed(second: str) -> None:
    report = deduplicate_papers([paper("2611.00001v1", source="arxiv"), paper(second, source="arxiv")])
    assert report.removed_count == 0 and len(report.groups) == 2
    assert report.issues[0].reasons == ["arxiv_versions"]


@pytest.mark.parametrize("kind", ["doi", "arxiv"])
def test_conflicting_strong_identifiers_keep_all_candidates_separate(kind: str) -> None:
    inputs = [paper("2611.00001v1", source="arxiv", doi="10.0000/a"), paper("2611.00001v1" if kind == "doi" else "2611.00002v1", source="arxiv", doi="10.0000/b" if kind == "doi" else "10.0000/a")]
    report = deduplicate_papers(inputs)
    assert report.removed_count == 0
    assert report.issues[0].reasons == [f"{kind}_conflict"]


def test_transitive_identifier_bridge_retains_all_sources() -> None:
    inputs = [paper("a", source="catalog_a", doi="10.0000/bridge"), paper("2611.00001v1", source="arxiv", doi="10.0000/bridge"), paper("c", source="catalog_c", url="https://arxiv.org/abs/2611.00001v1")]
    report = deduplicate_papers(inputs)
    assert report.removed_count == 2 and report.issues == []
    assert report.groups[0].matched_by == ["arxiv", "doi"]
    assert [member.source for member in report.groups[0].members] == ["catalog_a", "arxiv", "catalog_c"]


def test_conflicting_bridge_does_not_depend_on_input_order() -> None:
    inputs = [paper("a", source="catalog_a", doi="10.0000/a"), paper("2611.00001v1", source="arxiv", doi="10.0000/a"), paper("c", source="catalog_c", doi="10.0000/c", url="https://arxiv.org/abs/2611.00001v1")]
    for ordered in permutations(inputs):
        report = deduplicate_papers(ordered)
        assert report.removed_count == 0 and len(report.groups) == 3
        assert report.issues[0].reasons == ["doi_conflict"]


def test_group_order_and_first_member_metadata_are_not_spliced() -> None:
    first = paper("2611.00001v1", source="arxiv", title="Original first title")
    later = paper("2611.00001v1", source="arxiv", title="Different later title", doi="10.0000/known-later")
    report = deduplicate_papers([first, paper("unrelated"), later])
    assert [group.input_indices for group in report.groups] == [[0, 2], [1]]
    assert report.groups[0].members[0].doi is None
    assert report.groups[0].members[1].doi == "10.0000/known-later"
    assert first.doi is None


def test_empty_input_and_batch_limit() -> None:
    assert deduplicate_papers([]).groups == []
    with pytest.raises(ValueError, match="record limit"):
        deduplicate_papers([paper("a")] * (MAX_DEDUP_RECORDS + 1))


class StaticProvider:
    source = "arxiv"

    def __init__(self, papers: list[Paper], error: BaseException | None = None) -> None:
        self.papers = papers
        self.error = error
        self.calls = 0
        self.closed = False
        self.detail_requests: list[PaperDetailsRequest] = []

    async def search_papers(self, request: PaperSearchRequest) -> PaperSearchResult:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return PaperSearchResult(source=self.source, data=self.papers, warnings=["Synthetic upstream warning"])

    async def get_paper_details(self, request: PaperDetailsRequest) -> PaperDetailsResult:
        self.detail_requests.append(request)
        return PaperDetailsResult(source=self.source, data=self.papers[0])

    async def aclose(self) -> None:
        self.closed = True


def test_provider_keeps_source_warning_and_does_not_refill_removed_records() -> None:
    async def run() -> None:
        raw = StaticProvider([paper("2611.00001v1", source="arxiv")] * 2)
        provider = DeduplicatingAcademicProvider(raw)
        result = await provider.search_papers(PaperSearchRequest(query="all:fixture", limit=2))
        assert len(result.data) == raw.calls == 1
        assert result.warnings == ["Synthetic upstream warning", "Removed 1 duplicate paper records; kept first-seen metadata."]
        await provider.get_paper_details(PaperDetailsRequest(paper_id="2611.00001v1"))
        assert raw.detail_requests[0].paper_id == "2611.00001v1"
        await provider.aclose()
        with pytest.raises(RuntimeError, match="closed"):
            await provider.search_papers(PaperSearchRequest(query="all:fixture"))
        assert raw.closed

    asyncio.run(run())


def test_deduplication_is_after_cache_so_its_warning_does_not_disable_hits() -> None:
    class CacheableProvider(StaticProvider):
        async def search_papers(self, request: PaperSearchRequest) -> PaperSearchResult:
            result = await super().search_papers(request)
            result.warnings.clear()
            return result

    async def run() -> None:
        raw = CacheableProvider([paper("2611.00001v1", source="arxiv")] * 2)
        provider = DeduplicatingAcademicProvider(CachedAcademicProvider(raw, cache=MemoryTTLCache()))
        first = await provider.search_papers(PaperSearchRequest(query="all:fixture", limit=2))
        second = await provider.search_papers(PaperSearchRequest(query="all:fixture", limit=2))
        assert first == second and len(first.data) == 1 and raw.calls == 1
        await provider.aclose()
        assert raw.closed

    asyncio.run(run())


@pytest.mark.parametrize("error", [AcademicError(ErrorCode.TIMEOUT, source="arxiv"), asyncio.CancelledError()])
def test_provider_preserves_source_failure_and_cancellation(error: BaseException) -> None:
    async def run() -> None:
        raw = StaticProvider([], error=error)
        provider = DeduplicatingAcademicProvider(raw)
        with pytest.raises(type(error)) as caught:
            await provider.search_papers(PaperSearchRequest(query="all:fixture"))
        assert caught.value is error
        await provider.aclose()

    asyncio.run(run())
