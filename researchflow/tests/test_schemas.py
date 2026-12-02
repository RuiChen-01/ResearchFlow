"""Offline contract tests; all paper metadata below is synthetic."""

from datetime import date

import pytest
from pydantic import ValidationError

from researchflow.schemas import Paper, PaperDetailsRequest, PaperDetailsResult, PaperSearchRequest, PaperSearchResult


def synthetic_paper(**overrides: object) -> Paper:
    """Build a fixture that does not pretend to identify a real publication."""
    return Paper.model_validate(
        {
            "paper_id": "fixture-paper-001",
            "source": "fixture",
            "title": "Synthetic test paper",
            "authors": ["Fixture Author"],
            "published_at": "2026-01-02",
            "url": "https://example.org/papers/fixture-001",
            **overrides,
        }
    )


def test_paper_json_roundtrip_preserves_dates_provenance_and_unknown_fields() -> None:
    paper = synthetic_paper()

    assert paper.published_at == date(2026, 1, 2)
    assert Paper.model_validate_json(paper.model_dump_json()) == paper
    assert paper.model_dump(mode="json")["published_at"] == "2026-01-02"
    assert paper.doi is None
    assert paper.abstract is None
    assert paper.pdf_url is None


def test_missing_optional_metadata_stays_unknown() -> None:
    paper = Paper(paper_id="fixture-missing", source="fixture", title="Missing metadata fixture")

    assert paper.authors == []
    assert paper.published_at is None
    assert paper.url is None
    assert paper.model_dump(mode="json")["doi"] is None


@pytest.mark.parametrize("field", ["paper_id", "source", "title"])
def test_paper_rejects_blank_identity_and_title(field: str) -> None:
    with pytest.raises(ValidationError):
        synthetic_paper(**{field: " \t "})


def test_metadata_whitespace_is_trimmed_without_guessing_identity() -> None:
    paper = synthetic_paper(paper_id=" fixture-v2 ", authors=[" Fixture Author "])

    assert paper.paper_id == "fixture-v2"
    assert paper.authors == ["Fixture Author"]


def test_paper_rejects_blank_author() -> None:
    with pytest.raises(ValidationError):
        synthetic_paper(authors=[" "])


@pytest.mark.parametrize("value", ["2026-02-30", "not-a-date"])
def test_paper_rejects_invalid_publication_date(value: str) -> None:
    with pytest.raises(ValidationError):
        synthetic_paper(published_at=value)


@pytest.mark.parametrize("value", ["not-a-url", "file:///private/paper.pdf", "javascript:alert(1)", "ftp://example.org/paper"])
def test_paper_rejects_non_http_source_urls(value: str) -> None:
    with pytest.raises(ValidationError):
        synthetic_paper(url=value)


def test_search_defaults_and_inclusive_year_boundary() -> None:
    request = PaperSearchRequest(query=" machine learning ", year_from=2020, year_to=2020)

    assert request.query == "machine learning"
    assert request.limit == 10
    assert request.year_from == request.year_to == 2020


@pytest.mark.parametrize("value", [0, -1, 51, True, 1.5, "10"])
def test_search_rejects_unbounded_or_coerced_limits(value: object) -> None:
    with pytest.raises(ValidationError):
        PaperSearchRequest.model_validate({"query": "fixture", "limit": value})


@pytest.mark.parametrize("value", [0, 10000, True, 2020.5, "2020"])
def test_search_rejects_invalid_years(value: object) -> None:
    with pytest.raises(ValidationError):
        PaperSearchRequest.model_validate({"query": "fixture", "year_from": value})


def test_search_rejects_reversed_year_range() -> None:
    with pytest.raises(ValidationError, match="year_from"):
        PaperSearchRequest(query="fixture", year_from=2026, year_to=2020)


@pytest.mark.parametrize("model, field", [(PaperSearchRequest, "query"), (PaperDetailsRequest, "paper_id")])
def test_requests_reject_blank_required_text(model: type, field: str) -> None:
    with pytest.raises(ValidationError):
        model.model_validate({field: " "})


def test_search_rejects_unknown_parameters_instead_of_discarding_them() -> None:
    with pytest.raises(ValidationError, match="extra_forbidden"):
        PaperSearchRequest.model_validate({"query": "fixture", "limti": 1})


def test_successful_empty_search_is_distinct_from_missing_detail() -> None:
    assert PaperSearchResult(source="fixture").data == []
    with pytest.raises(ValidationError):
        PaperDetailsResult.model_validate({"source": "fixture", "data": None})


@pytest.mark.parametrize("model", [PaperSearchResult, PaperDetailsResult])
def test_result_rejects_mislabelled_paper_provenance(model: type) -> None:
    paper = synthetic_paper()
    data = [paper] if model is PaperSearchResult else paper

    with pytest.raises(ValidationError, match="source"):
        model.model_validate({"source": "different-fixture", "data": data})


@pytest.mark.parametrize("model", [PaperSearchResult, PaperDetailsResult])
def test_result_roundtrip_keeps_warnings_separate_from_paper_data(model: type) -> None:
    paper = synthetic_paper()
    data = [paper] if model is PaperSearchResult else paper
    result = model.model_validate({"source": "fixture", "data": data, "warnings": ["Fixture has no DOI metadata"]})

    assert model.model_validate_json(result.model_dump_json()) == result
    assert result.warnings == ["Fixture has no DOI metadata"]
    assert paper.doi is None


def test_result_default_lists_are_not_shared_between_requests() -> None:
    first = PaperSearchResult(source="fixture")
    second = PaperSearchResult(source="fixture")
    first.warnings.append("Only this fixture has a warning")
    first.data.append(synthetic_paper())

    assert second.warnings == []
    assert second.data == []
