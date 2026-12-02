"""Hand-computable synthetic IR and binding tests; never actual human ratings."""

import math
import hashlib
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from researchflow.evaluation.rag_benchmark import (
    BenchmarkDataset,
    BenchmarkRun,
    Ranking,
    RetrievalJudgment,
    ReviewSubmission,
    AnswerJudgment,
    NoAnswerJudgment,
    evaluate,
    ranking_metrics,
)


def dataset():
    return BenchmarkDataset.model_validate(
        {
            "dataset_id": "synthetic-unit-only",
            "library_id": "fixture",
            "corpus_fingerprint": "f" * 64,
            "metadata_snapshot_path": "fixture.json",
            "metadata_snapshot_sha256": "b" * 64,
            "chunks": [
                {
                    "chunk_id": c * 64,
                    "document_id": "d" * 64,
                    "document_revision": "e" * 64,
                    "page_number": 1,
                    "text_sha256": "c" * 64,
                }
                for c in ("a", "b")
            ],
            "retrieval": [
                {
                    "case_id": f"R{i:02d}",
                    "question": "synthetic",
                    "query": "synthetic",
                    "candidate_type": "answer_candidate"
                    if i <= 12
                    else "no_answer_candidate",
                }
                for i in range(1, 16)
            ],
            "collaboration": [
                {
                    "case_id": f"C{i:02d}",
                    "retrieval_case_id": "R01",
                    "question": "synthetic",
                }
                for i in range(1, 7)
            ],
        }
    )


def judgment(case="R01", **updates):
    return RetrievalJudgment.model_validate(
        {
            "case_id": case,
            "review_status": "human_approved",
            "answerable": True,
            "relevant_chunk_ids": ["a" * 64, "b" * 64],
            "coverage": "assessed_pool",
            "reviewer_role": "human",
            "reviewer_label": "synthetic_unit_fixture_not_actual_review",
            "rationale": "synthetic only",
            "evidence_locator": "synthetic fixture",
            **updates,
        }
    )


def rank(**updates):
    return Ranking.model_validate(
        {
            "dataset_sha256": "1" * 64,
            "corpus_fingerprint": "f" * 64,
            "case_id": "R01",
            "method": "dense",
            "status": "ok",
            "chunk_ids": ["a" * 64],
            **updates,
        }
    )


def run(**updates):
    return BenchmarkRun.model_validate(
        {
            "dataset_sha256": "1" * 64,
            "corpus_fingerprint": "f" * 64,
            "protocol_sha256": "2" * 64,
            "case_id": "C01",
            "variant": "single",
            "attempt_id": "synthetic-1",
            "status": "succeeded",
            "research_status": "completed",
            "answer_sha256": "3" * 64,
            "duration_seconds": 1.0,
            "input_tokens": 4,
            "output_tokens": 2,
            "total_tokens": 6,
            "tool_calls": 2,
            "failed_tool_calls": 0,
            **updates,
        }
    )


def test_binary_metrics_have_independent_denominators():
    score = ranking_metrics(("irrelevant", "a", "b"), {"a", "b"}, 2)
    assert score["recall_at_k"] == 0.5 and score["reciprocal_rank_at_k"] == 0.5
    assert score["ndcg_at_k"] == pytest.approx(
        (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    )
    assert ranking_metrics(("none",), {"a"}, 5)["recall_at_k"] == 0


@pytest.mark.parametrize(
    "ids,relevant,k",
    [
        (("a", "a"), {"a"}, 2),
        (("a",), set(), 2),
        (("a",), {"a"}, True),
        (("a",), {"a"}, 21),
    ],
)
def test_invalid_metric_inputs_rejected(ids, relevant, k):
    with pytest.raises(ValueError):
        ranking_metrics(ids, relevant, k)


def test_candidate_answerability_and_empty_reviews_never_create_quality_scores():
    report = evaluate(dataset(), "1" * 64, (rank(),))
    assert (
        len(report["retrieval_cells"]) == 60
        and report["reviewed_retrieval_queries"] == 0
    )
    assert all(c["recall_at_k"] is None for c in report["retrieval_cells"])
    assert report["retrieval_summary"]["dense"]["observed"] == 1


def test_reviewed_failure_is_zero_missing_is_null_no_answer_is_excluded():
    reviews = ReviewSubmission(
        dataset_sha256="1" * 64,
        retrieval=(
            judgment(),
            judgment(
                "R13",
                answerable=False,
                relevant_chunk_ids=[],
                coverage="corpus_exhaustive",
            ),
        ),
    )
    result = evaluate(
        dataset(),
        "1" * 64,
        (
            rank(status="failed", chunk_ids=[], error_code="synthetic_failure"),
            rank(case_id="R13"),
        ),
        reviews=reviews,
    )
    cells = {(c["case_id"], c["method"]): c for c in result["retrieval_cells"]}
    assert cells[("R01", "dense")]["recall_at_k"] == 0
    assert cells[("R01", "sparse")]["recall_at_k"] is None
    assert cells[("R13", "dense")]["metric_exclusion_reason"] == "no_answer_excluded"


@pytest.mark.parametrize(
    "changes",
    [
        {"answerable": False},
        {"relevant_chunk_ids": []},
        {"answerable": False, "relevant_chunk_ids": [], "coverage": "assessed_pool"},
        {"relevant_chunk_ids": ["a" * 64, "a" * 64]},
        {"reviewer_role": "assistant"},
    ],
)
def test_review_cannot_claim_no_answer_from_topk_or_have_inconsistent_labels(changes):
    with pytest.raises(ValidationError):
        judgment(**changes)


def test_reviews_and_rankings_pin_exact_dataset_and_scope():
    with pytest.raises(ValueError):
        evaluate(
            dataset(), "0" * 64, (), reviews=ReviewSubmission(dataset_sha256="1" * 64)
        )
    with pytest.raises(ValueError):
        evaluate(dataset(), "1" * 64, (rank(corpus_fingerprint="0" * 64),))
    with pytest.raises(ValueError):
        evaluate(dataset(), "1" * 64, (rank(chunk_ids=["c" * 64]),))
    with pytest.raises(ValueError):
        evaluate(dataset(), "1" * 64, (rank(), rank()))
    with pytest.raises(ValueError):
        evaluate(
            dataset(),
            "1" * 64,
            (),
            reviews=ReviewSubmission(
                dataset_sha256="1" * 64,
                retrieval=(judgment(relevant_chunk_ids=["c" * 64]),),
            ),
        )


def test_answer_review_hash_and_protocol_pairing_are_enforced():
    review = AnswerJudgment(
        case_id="C01",
        variant="single",
        attempt_id="synthetic-1",
        answer_sha256="3" * 64,
        reviewer_role="human",
        reviewer_label="synthetic_fixture_only",
        score=1,
        rationale="synthetic",
        evidence_locator="synthetic",
    )
    submission = ReviewSubmission(dataset_sha256="1" * 64, answers=(review,))
    result = evaluate(dataset(), "1" * 64, (), (run(),), submission)
    assert result["answer_scores"][0]["score"] == 1
    with pytest.raises(ValueError):
        evaluate(dataset(), "1" * 64, (), (run(answer_sha256="4" * 64),), submission)
    with pytest.raises(ValueError):
        evaluate(
            dataset(),
            "1" * 64,
            (),
            (run(), run(variant="multi", protocol_sha256="4" * 64)),
        )


def test_usage_missing_and_failed_attempts_are_not_erased_or_imputed():
    failed = run(
        attempt_id="failed-2",
        status="failed",
        research_status=None,
        answer_sha256=None,
        input_tokens=None,
        output_tokens=None,
        total_tokens=None,
        error_code="synthetic",
    )
    report = evaluate(dataset(), "1" * 64, (), (run(), failed))
    summary = report["collaboration_summary"]["single"]
    assert (
        summary["attempts"] == 2
        and summary["failed_attempts"] == 1
        and summary["usage_known_attempts"] == 1
    )
    assert (
        summary["mean_reported_tokens"] == 6
        and report["semantic_quality_acceptance"] is None
    )
    with pytest.raises(ValidationError):
        run(total_tokens=100)
    with pytest.raises(ValidationError):
        run(input_tokens=True)


def test_duplicate_or_unbound_reviews_cannot_overwrite():
    with pytest.raises(ValidationError):
        ReviewSubmission(dataset_sha256="1" * 64, retrieval=(judgment(), judgment()))
    review = AnswerJudgment(
        case_id="C01",
        variant="single",
        attempt_id="missing",
        answer_sha256="3" * 64,
        reviewer_role="human",
        reviewer_label="synthetic",
        score=2,
        rationale="synthetic",
        evidence_locator="synthetic",
    )
    with pytest.raises(ValueError):
        evaluate(
            dataset(),
            "1" * 64,
            (),
            reviews=ReviewSubmission(dataset_sha256="1" * 64, answers=(review,)),
        )


@pytest.mark.asyncio
async def test_frozen_provider_pins_bytes_and_does_not_fake_search_scope(tmp_path):
    from researchflow.evaluation.frozen_academic import FrozenProvider
    from researchflow.schemas import PaperDetailsRequest, PaperSearchRequest
    from researchflow.reliability.errors import AcademicError

    path = tmp_path / "snapshot.json"
    path.write_text(
        json.dumps(
            {
                "source": "synthetic",
                "data": {
                    "source": "synthetic",
                    "paper_id": "fixture-v1",
                    "title": "Synthetic frozen paper",
                    "authors": [],
                    "published_at": "2020-01-01",
                },
            }
        ),
        encoding="utf-8",
    )
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    provider = FrozenProvider(path, checksum)
    assert (
        await provider.get_paper_details(PaperDetailsRequest(paper_id="fixture-v1"))
    ).data.paper_id == "fixture-v1"
    assert (
        len((await provider.search_papers(PaperSearchRequest(query="fixture-v1"))).data)
        == 1
    )
    assert not (
        await provider.search_papers(PaperSearchRequest(query="unrelated"))
    ).data
    assert not (
        await provider.search_papers(
            PaperSearchRequest(query="fixture-v1", year_from=2021)
        )
    ).data
    with pytest.raises(AcademicError):
        await provider.get_paper_details(PaperDetailsRequest(paper_id="missing"))
    with pytest.raises(ValueError):
        FrozenProvider(path, "0" * 64)


@pytest.mark.asyncio
async def test_single_session_adds_host_ids_without_changing_source_payload(tmp_path):
    from mcp.types import CallToolResult, TextContent
    from researchflow.evaluation.benchmark_runtime import ComparisonSession

    session = ComparisonSession("fixture", "fixture", tmp_path, "query", "single")
    payload = {
        "source": "synthetic",
        "data": {
            "source": "synthetic",
            "paper_id": "fixture-v1",
            "title": "Synthetic",
            "authors": [],
        },
    }
    response = CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload))],
        structuredContent=payload,
    )

    async def handler(request):
        return response

    request = SimpleNamespace(
        server_name="academic",
        name="get_paper_details",
        args={"paper_id": "fixture-v1"},
    )
    result = await session.intercept(request, handler)
    assert result.structuredContent == payload
    assert (
        json.loads(result.content[-1].text)["provenance"]
        == "frozen_metadata_snapshot_not_live"
    )
    assert session.mcp_attempts == 1 and session.mcp_failures == 0
    assert all("provider_tool_call_id" not in e for e in session.events)


@pytest.mark.asyncio
async def test_fixed_retrieval_policy_blocks_changed_query_and_second_search(tmp_path):
    from mcp.types import CallToolResult, TextContent
    from researchflow.evaluation.benchmark_runtime import ComparisonSession
    from researchflow.collaboration.control import ControlFailure
    from researchflow.tests.test_rag import item
    from researchflow.retrieval.evidence import LibrarySearchResult

    session = ComparisonSession("fixture", "fixture", tmp_path, "fixed query", "single")
    payload = LibrarySearchResult(
        status="found", library_id="fixture", evidence=(item(),)
    ).model_dump(mode="json")

    async def handler(request):
        return CallToolResult(
            content=[TextContent(type="text", text="synthetic")],
            structuredContent=payload,
        )

    request = SimpleNamespace(
        server_name="pdf_library",
        name="search_library",
        args={"library_id": "fixture", "query": "wrong", "limit": 3},
    )
    with pytest.raises(ControlFailure):
        await session.intercept(request, handler)
    request.args["query"] = "fixed query"
    await session.intercept(request, handler)
    with pytest.raises(ControlFailure):
        await session.intercept(request, handler)
    assert (
        session.mcp_attempts == 3
        and session.mcp_failures == 2
        and session.search_rounds == 1
    )


def no_answer_dataset():
    """Synthetic C01/C02 share R13; other cases retain the positive R01 query."""
    original = dataset()
    return original.model_copy(
        update={
            "collaboration": tuple(
                c.model_copy(update={"retrieval_case_id": "R13"})
                if c.case_id in ("C01", "C02")
                else c
                for c in original.collaboration
            )
        }
    )


def no_answer_review(**updates):
    return NoAnswerJudgment.model_validate(
        {
            "case_id": "C01",
            "variant": "single",
            "attempt_id": "synthetic-1",
            "answer_sha256": "3" * 64,
            "reviewer_role": "human",
            "reviewer_label": "synthetic_fixture_not_actual_review",
            "outcome": "correct_refusal",
            "rationale": "synthetic only",
            "evidence_locator": "synthetic original-answer fixture",
            **updates,
        }
    )


def confirmed_no_answer(case="R13"):
    return judgment(
        case, answerable=False, relevant_chunk_ids=[], coverage="corpus_exhaustive"
    )


def test_no_answer_candidates_and_model_refusal_do_not_create_human_metrics():
    result = evaluate(
        no_answer_dataset(),
        "1" * 64,
        (),
        (run(research_status="insufficient_evidence"),),
    )
    assert result["no_answer_quality"] is None
    result = evaluate(
        no_answer_dataset(),
        "1" * 64,
        (),
        (run(research_status="insufficient_evidence"),),
        ReviewSubmission(dataset_sha256="1" * 64, retrieval=(confirmed_no_answer(),)),
    )
    summary = result["no_answer_quality"]["variants"]["single"]
    assert summary["human_reviewed_outcomes"] == 0
    assert summary["unreviewed_answer_attempts"] == 1
    assert all(rate is None for rate in summary["outcome_rates"].values())


def test_hand_calculated_no_answer_denominator_includes_unclear_not_failed_or_missing():
    runs = tuple(run(attempt_id=f"answer-{i}") for i in range(4)) + (
        run(attempt_id="failure", status="failed", answer_sha256=None),
        run(variant="multi"),
    )
    reviews = ReviewSubmission(
        dataset_sha256="1" * 64,
        retrieval=(confirmed_no_answer(),),
        no_answer=tuple(
            no_answer_review(attempt_id=f"answer-{i}", outcome=outcome)
            for i, outcome in enumerate(
                ("correct_refusal", "unsupported_answer", "unclear")
            )
        ),
    )
    result = evaluate(no_answer_dataset(), "1" * 64, (), runs, reviews)
    quality = result["no_answer_quality"]
    single = quality["variants"]["single"]
    assert single["expected_cases"] == 2
    assert single["observed_cases"] == 1 and single["missing_cases"] == 1
    assert single["attempts"] == 5 and single["failed_attempts"] == 1
    assert single["accepted_answer_attempts"] == 4
    assert single["human_reviewed_outcomes"] == 3
    assert single["unreviewed_answer_attempts"] == 1
    assert single["outcome_counts"] == {
        "correct_refusal": 1,
        "unsupported_answer": 1,
        "unclear": 1,
    }
    assert all(
        rate == pytest.approx(1 / 3) for rate in single["outcome_rates"].values()
    )
    assert quality["variants"]["multi"]["human_reviewed_outcomes"] == 0
    assert all(
        rate is None for rate in quality["variants"]["multi"]["outcome_rates"].values()
    )
    assert result["semantic_quality_acceptance"] is None


@pytest.mark.parametrize(
    "updates",
    [
        {"answer_sha256": "4" * 64},
        {"attempt_id": "not_observed"},
        {"variant": "multi"},
        {"case_id": "C02"},
    ],
)
def test_no_answer_judgment_cannot_attach_to_different_answer(updates):
    reviews = ReviewSubmission(
        dataset_sha256="1" * 64,
        retrieval=(confirmed_no_answer(),),
        no_answer=(no_answer_review(**updates),),
    )
    with pytest.raises(ValueError, match="not bound to an accepted answer"):
        evaluate(no_answer_dataset(), "1" * 64, (), (run(),), reviews)


@pytest.mark.parametrize("retrieval", [(), (judgment("R13"),)])
def test_no_answer_outcomes_require_separate_human_corpus_judgment(retrieval):
    reviews = ReviewSubmission(
        dataset_sha256="1" * 64,
        retrieval=retrieval,
        no_answer=(no_answer_review(),),
    )
    with pytest.raises(ValueError, match="requires human-confirmed no-answer"):
        evaluate(no_answer_dataset(), "1" * 64, (), (run(),), reviews)


def test_failed_attempt_with_a_hash_cannot_be_counted_as_correct_refusal():
    reviews = ReviewSubmission(
        dataset_sha256="1" * 64,
        retrieval=(confirmed_no_answer(),),
        no_answer=(no_answer_review(),),
    )
    with pytest.raises(ValueError, match="not bound to an accepted answer"):
        evaluate(no_answer_dataset(), "1" * 64, (), (run(status="failed"),), reviews)


def test_no_answer_reviews_reject_duplicate_or_nonhuman_decisions():
    with pytest.raises(ValidationError, match="duplicate no-answer review"):
        ReviewSubmission(
            dataset_sha256="1" * 64,
            no_answer=(no_answer_review(), no_answer_review()),
        )
    with pytest.raises(ValidationError):
        no_answer_review(reviewer_role="assistant")
    with pytest.raises(ValidationError):
        no_answer_review(outcome="insufficient_evidence")


def test_no_answer_labels_do_not_change_positive_recall_or_infer_from_score():
    rating = AnswerJudgment(
        case_id="C01",
        variant="single",
        attempt_id="synthetic-1",
        answer_sha256="3" * 64,
        reviewer_role="human",
        reviewer_label="synthetic only",
        score=2,
        rationale="synthetic",
        evidence_locator="synthetic",
    )
    reviews = ReviewSubmission(
        dataset_sha256="1" * 64,
        retrieval=(judgment(), confirmed_no_answer()),
        answers=(rating,),
    )
    result = evaluate(
        no_answer_dataset(), "1" * 64, (rank(), rank(case_id="R13")), (run(),), reviews
    )
    assert result["retrieval_summary"]["dense"]["scored_positive_queries"] == 1
    assert result["retrieval_summary"]["dense"]["recall_at_k"] == 0.5
    assert (
        result["no_answer_quality"]["variants"]["single"]["human_reviewed_outcomes"]
        == 0
    )


def test_unmapped_no_answer_query_and_legacy_review_submission_remain_visible():
    legacy = ReviewSubmission.model_validate({"dataset_sha256": "1" * 64})
    assert legacy.no_answer == ()
    result = evaluate(
        no_answer_dataset(),
        "1" * 64,
        (),
        reviews=ReviewSubmission(
            dataset_sha256="1" * 64, retrieval=(confirmed_no_answer("R15"),)
        ),
    )
    quality = result["no_answer_quality"]
    assert quality["queries_without_collaboration_case"] == ["R15"]
    assert quality["variants"]["single"]["expected_cases"] == 0
    assert quality["variants"]["single"]["outcome_rates"]["correct_refusal"] is None


def test_answer_candidate_can_only_become_no_answer_through_explicit_human_review():
    result = evaluate(
        dataset(),
        "1" * 64,
        (),
        (run(),),
        ReviewSubmission(
            dataset_sha256="1" * 64,
            retrieval=(confirmed_no_answer("R01"),),
            no_answer=(no_answer_review(outcome="unsupported_answer"),),
        ),
    )
    single = result["no_answer_quality"]["variants"]["single"]
    assert single["outcome_rates"]["unsupported_answer"] == 1
    assert single["outcome_rates"]["correct_refusal"] == 0


def test_mixed_coverage_keeps_hand_calculated_strata_without_pooled_quality():
    reviews = ReviewSubmission(
        dataset_sha256="1" * 64,
        retrieval=(
            judgment("R01", coverage="corpus_exhaustive"),
            judgment("R02", coverage="corpus_exhaustive"),
            judgment("R03", coverage="assessed_pool", relevant_chunk_ids=["a" * 64]),
        ),
    )
    result = evaluate(
        dataset(),
        "1" * 64,
        (rank(), rank(case_id="R02", chunk_ids=[]), rank(case_id="R03")),
        reviews=reviews,
    )
    assert result["report_schema_version"] == 2
    summary = result["retrieval_summary"]["dense"]
    assert summary["mixed_label_coverage"] is True and summary["metric_scope"] is None
    assert summary["aggregation_exclusion_reason"] == "mixed_label_coverage"
    assert summary["scored_positive_queries"] == 3
    for name in ("recall_at_k", "reciprocal_rank_at_k", "ndcg_at_k"):
        assert summary[name] is None
    exhaustive = summary["by_coverage"]["corpus_exhaustive"]
    pool = summary["by_coverage"]["assessed_pool"]
    # Exhaustive recalls: 1/2 and 0/2; pool recall: 1/1. No mixed mean.
    assert (
        exhaustive["expected_positive_queries"]
        == exhaustive["scored_positive_queries"]
        == 2
    )
    assert exhaustive["recall_at_k"] == 0.25
    assert exhaustive["reciprocal_rank_at_k"] == 0.5
    assert exhaustive["ndcg_at_k"] == pytest.approx(0.5 / (1 + 1 / math.log2(3)))
    assert pool["scored_positive_queries"] == 1 and pool["recall_at_k"] == 1
    assert pool["reciprocal_rank_at_k"] == pool["ndcg_at_k"] == 1
    cells = {(c["case_id"], c["method"]): c for c in result["retrieval_cells"]}
    assert cells[("R01", "dense")]["recall_at_k"] == 0.5
    assert cells[("R02", "dense")]["recall_at_k"] == 0
    assert cells[("R03", "dense")]["recall_at_k"] == 1


@pytest.mark.parametrize("coverage", ["corpus_exhaustive", "assessed_pool"])
def test_homogeneous_coverage_retains_existing_means_with_explicit_scope(coverage):
    result = evaluate(
        dataset(),
        "1" * 64,
        (rank(), rank(case_id="R02", chunk_ids=[])),
        reviews=ReviewSubmission(
            dataset_sha256="1" * 64,
            retrieval=(judgment(coverage=coverage), judgment("R02", coverage=coverage)),
        ),
    )
    summary = result["retrieval_summary"]["dense"]
    assert summary["recall_at_k"] == 0.25 and summary["reciprocal_rank_at_k"] == 0.5
    assert summary["metric_scope"] == coverage and not summary["mixed_label_coverage"]
    assert summary["aggregation_exclusion_reason"] is None
    assert summary["by_coverage"][coverage]["recall_at_k"] == summary["recall_at_k"]


def test_missing_execution_cannot_make_a_mixed_label_cohort_look_homogeneous():
    result = evaluate(
        dataset(),
        "1" * 64,
        (
            rank(status="failed", chunk_ids=[], error_code="synthetic"),
            rank(case_id="R02", method="sparse"),
        ),
        reviews=ReviewSubmission(
            dataset_sha256="1" * 64,
            retrieval=(judgment(coverage="corpus_exhaustive"), judgment("R02")),
        ),
    )
    dense, sparse = (result["retrieval_summary"][m] for m in ("dense", "sparse"))
    assert dense["mixed_label_coverage"] and sparse["mixed_label_coverage"]
    assert dense["recall_at_k"] is None and sparse["recall_at_k"] is None
    full = dense["by_coverage"]["corpus_exhaustive"]
    pool = dense["by_coverage"]["assessed_pool"]
    assert full["failed_positive_queries"] == full["scored_positive_queries"] == 1
    assert full["recall_at_k"] == 0
    assert (
        pool["missing_positive_queries"] == 1 and pool["scored_positive_queries"] == 0
    )
    assert pool["recall_at_k"] is None
    assert sparse["by_coverage"]["corpus_exhaustive"]["missing_positive_queries"] == 1
    assert sparse["by_coverage"]["assessed_pool"]["recall_at_k"] == 0.5


def test_exhaustive_no_answer_label_does_not_contaminate_pool_positive_scope():
    result = evaluate(
        dataset(),
        "1" * 64,
        (rank(), rank(case_id="R13")),
        reviews=ReviewSubmission(
            dataset_sha256="1" * 64, retrieval=(judgment(), confirmed_no_answer())
        ),
    )
    summary = result["retrieval_summary"]["dense"]
    assert summary["metric_scope"] == "assessed_pool"
    assert not summary["mixed_label_coverage"] and summary["recall_at_k"] == 0.5
    assert summary["by_coverage"]["corpus_exhaustive"]["expected_positive_queries"] == 0
    assert summary["scored_positive_queries"] == 1


def test_unreviewed_candidates_do_not_populate_any_coverage_stratum():
    result = evaluate(dataset(), "1" * 64, (rank(),))
    for summary in result["retrieval_summary"].values():
        assert (
            summary["aggregation_exclusion_reason"] == "human_positive_labels_missing"
        )
        assert summary["metric_scope"] is None and summary["recall_at_k"] is None
        for group in summary["by_coverage"].values():
            assert (
                group["expected_positive_queries"]
                == group["scored_positive_queries"]
                == 0
            )
            assert group["recall_at_k"] is None


def test_reviewed_homogeneous_scope_without_execution_is_not_zero_or_unreviewed():
    result = evaluate(
        dataset(),
        "1" * 64,
        (),
        reviews=ReviewSubmission(
            dataset_sha256="1" * 64, retrieval=(judgment(coverage="corpus_exhaustive"),)
        ),
    )
    summary = result["retrieval_summary"]["dense"]
    assert summary["metric_scope"] == "corpus_exhaustive"
    assert summary["aggregation_exclusion_reason"] == "execution_missing"
    assert summary["recall_at_k"] is None
    assert summary["by_coverage"]["corpus_exhaustive"]["missing_positive_queries"] == 1


# Frozen mixed-source catalog cases belong to this existing evaluation suite.
def catalog_record(key="bert", **changes):
    return {
        "document_key": key,
        "source_kind": "official_publication_HTML_capture",
        "source_capture_path": "never-follow-this-capture-path.html",
        "source_capture_sha256": "a" * 64,
        "source_record_id": "N19-1423" if key == "bert" else "D19-1410",
        "title": "Synthetic BERT" if key == "bert" else "Synthetic Sentence BERT",
        "authors": ["Synthetic Author"],
        "date_raw": ["2019/6"],
        "date_semantics": "publisher_citation_publication_date_not_arxiv_first_submission",
        "doi_raw": None,
        "venue_raw": ["Synthetic Venue"],
        "source_url": "https://aclanthology.org/N19-1423/",
        "pdf_url": "https://aclanthology.org/N19-1423.pdf",
        "pdf_sha256": "b" * 64,
        "license": "synthetic fixture only",
        "human_metadata_review": None,
        **changes,
    }


def frozen_catalog(tmp_path, records):
    from researchflow.evaluation.frozen_catalog import FrozenCatalog

    path = tmp_path / "catalog.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "scope": "ten_official_metadata_records_not_PaperDetailsResult_requires_new_adapter",
                "record_count": len(records),
                "records": records,
                "human_review": None,
                "live_search": False,
            }
        ),
        encoding="utf-8",
    )
    return FrozenCatalog(path, hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw,precision,exact",
    [
        (["2019"], "year", None),
        (["2019/6"], "month", None),
        (["2019-06-03"], "day", "2019-06-03"),
        (None, "unknown", None),
    ],
)
async def test_catalog_keeps_date_precision_without_fabricating_days(
    tmp_path, raw, precision, exact
):
    from researchflow.schemas import PaperDetailsRequest

    provider = frozen_catalog(tmp_path, [catalog_record(date_raw=raw)])
    result = await provider.get_paper_details(
        PaperDetailsRequest(paper_id="acl:N19-1423")
    )
    assert result.data.model_dump(mode="json")["published_at"] == exact
    note = json.loads(result.warnings[-1])["date_metadata_by_paper"][
        result.data.paper_id
    ]
    assert note["date_raw"] == raw and note["date_precision"] == precision
    assert note["date_semantics"].startswith("publisher_")
    assert "source_capture_path" not in note
    # The declared capture path does not exist: the provider only reads its bundle.


@pytest.mark.asyncio
async def test_catalog_literal_lookup_limit_year_filters_and_isolated_results(tmp_path):
    from researchflow.schemas import PaperSearchRequest, PaperDetailsRequest
    from researchflow.reliability.errors import AcademicError, ErrorCode

    records = [catalog_record(), catalog_record("sbert", date_raw=None)]
    provider = frozen_catalog(tmp_path, records)
    results = await provider.search_papers(PaperSearchRequest(query="bert"))
    assert [p.paper_id for p in results.data] == ["acl:N19-1423"]
    all_rows = await provider.search_papers(PaperSearchRequest(query="synthetic"))
    assert len(all_rows.data) == 2
    assert (
        len(
            (
                await provider.search_papers(
                    PaperSearchRequest(query="bert OR sbert", limit=1)
                )
            ).data
        )
        == 1
    )
    assert (
        len(
            (
                await provider.search_papers(
                    PaperSearchRequest(query="synthetic", year_from=2019, year_to=2019)
                )
            ).data
        )
        == 1
    )
    assert not (
        await provider.search_papers(PaperSearchRequest(query="bert", year_from=2020))
    ).data
    assert not (
        await provider.search_papers(
            PaperSearchRequest(query="semantic synonym absent")
        )
    ).data
    results.data[0].authors.append("Caller mutation")
    fresh = await provider.get_paper_details(
        PaperDetailsRequest(paper_id="acl:N19-1423")
    )
    assert fresh.data.authors == ["Synthetic Author"]
    with pytest.raises(AcademicError) as error:
        await provider.get_paper_details(PaperDetailsRequest(paper_id="N19-1423"))
    assert error.value.code == ErrorCode.NOT_FOUND
    with pytest.raises(AcademicError):
        await provider.search_papers(PaperSearchRequest(query="x" * 1001))
    await provider.aclose()


@pytest.mark.asyncio
async def test_catalog_arxiv_and_pmlr_dates_remain_separate(tmp_path):
    from researchflow.schemas import PaperSearchRequest

    arxiv = catalog_record(
        "transformer",
        source_kind="frozen_arxiv_API_capture",
        source_record_id="1706.03762v7",
        title="Synthetic Attention",
        date_raw="2017-06-12",
        date_semantics="arxiv_first_submission",
        source_url="https://arxiv.org/abs/1706.03762v7",
        pdf_url="https://arxiv.org/pdf/1706.03762v7",
    )
    pmlr = catalog_record(
        "realm",
        source_record_id="guu20a",
        title="Synthetic REALM",
        date_raw=["2020/11/21"],
        source_url="https://proceedings.mlr.press/v119/guu20a.html",
        pdf_url="https://proceedings.mlr.press/v119/guu20a/guu20a.pdf",
    )
    provider = frozen_catalog(tmp_path, [arxiv, pmlr])
    result = await provider.search_papers(
        PaperSearchRequest(query="transformer OR realm")
    )
    assert [p.paper_id for p in result.data] == ["arxiv:1706.03762v7", "pmlr:guu20a"]
    notes = json.loads(result.warnings[-1])["date_metadata_by_paper"]
    assert notes[result.data[0].paper_id]["date_semantics"] == "arxiv_first_submission"
    assert notes[result.data[1].paper_id]["date_semantics"].startswith("publisher_")


@pytest.mark.parametrize(
    "updates",
    [
        {"date_raw": ["2019/2/29"]},
        {"date_raw": ["2019/13"]},
        {"date_raw": ["June 2019"]},
        {"date_raw": ["2019/6", "2019/7"]},
        {"doi_raw": ["first", "second"]},
        {"date_semantics": "arxiv_first_submission"},
        {"source_url": "https://example.com/paper"},
        {"pdf_url": "https://example.com/paper.pdf"},
        {"unexpected": "field"},
    ],
)
def test_catalog_rejects_ambiguous_invalid_or_conflicting_metadata(tmp_path, updates):
    with pytest.raises(ValueError):
        frozen_catalog(tmp_path, [catalog_record(**updates)])


def test_catalog_rejects_duplicate_identity_count_and_hash_tamper(tmp_path):
    from researchflow.evaluation.frozen_catalog import FrozenCatalog

    with pytest.raises(ValueError):
        frozen_catalog(tmp_path, [catalog_record(), catalog_record()])
    provider = frozen_catalog(tmp_path, [catalog_record()])
    path = tmp_path / "catalog.json"
    with pytest.raises(ValueError, match="bytes changed"):
        FrozenCatalog(path, "0" * 64)
    raw = json.loads(path.read_bytes())
    raw["record_count"] = 2
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        FrozenCatalog(path, hashlib.sha256(path.read_bytes()).hexdigest())
    assert provider.snapshot.record_count == 1


@pytest.mark.asyncio
async def test_catalog_mcp_schemas_are_frozen_source_specific_and_reuse_validation(
    tmp_path, monkeypatch
):
    from researchflow.evaluation.frozen_catalog import create_catalog_server
    from researchflow.tests.test_server import running_server
    from mcp.server.fastmcp.exceptions import ToolError

    provider = frozen_catalog(tmp_path, [catalog_record()])
    server = create_catalog_server(provider_factory=lambda: provider)
    tools = {t.name: t for t in await server.list_tools()}
    assert set(tools) == {"search_papers", "get_paper_details"}
    assert (
        "not a live/latest lookup"
        in tools["get_paper_details"].inputSchema["properties"]["paper_id"][
            "description"
        ]
    )
    assert (
        "publisher publication"
        in tools["search_papers"].inputSchema["properties"]["year_from"]["description"]
    )
    assert all(
        t.annotations.openWorldHint is False and t.annotations.readOnlyHint
        for t in tools.values()
    )
    assert (
        tools["search_papers"].inputSchema["properties"]["query"]["maxLength"] == 1000
    )
    # The shared raw-dispatch boundary rejects extras and bool limits before execution.
    async with running_server(provider, monkeypatch) as shared:
        with pytest.raises(ToolError, match="invalid_request"):
            await shared.call_tool("search_papers", {"query": "bert", "extra": 1})
        with pytest.raises(ToolError, match="invalid_request"):
            await shared.call_tool("search_papers", {"query": "bert", "limit": True})


@pytest.mark.parametrize("flag", [True, 0])
def test_catalog_never_accepts_live_or_coerced_live_search_flag(tmp_path, flag):
    from researchflow.evaluation.frozen_catalog import FrozenCatalog

    frozen_catalog(tmp_path, [catalog_record()])
    path = tmp_path / "catalog.json"
    raw = json.loads(path.read_bytes())
    raw["live_search"] = flag
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        FrozenCatalog(path, hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.mark.asyncio
async def test_catalog_rejects_long_query_before_sdk_validation_or_provider_creation():
    from mcp.server.fastmcp.exceptions import ToolError
    from researchflow.evaluation.frozen_catalog import create_catalog_server

    def never_create():
        pytest.fail("invalid arguments must not create a provider")

    server = create_catalog_server(provider_factory=never_create)
    with pytest.raises(ToolError, match="invalid_request"):
        await server.call_tool("search_papers", {"query": "x" * 1001})
