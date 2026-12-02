"""Hash-bound RAG evaluation; candidate hints never become human ground truth."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Annotated, Literal

from pydantic import Field, StringConstraints, model_validator

from researchflow.evaluation.review import read_bound
from researchflow.retrieval.chunking import Model

Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Name = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")]
Text = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1500)
]
METHODS = ("dense", "sparse", "hybrid", "reranked")
METRICS = ("recall_at_k", "reciprocal_rank_at_k", "ndcg_at_k")
COVERAGES = ("corpus_exhaustive", "assessed_pool")


def byte_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ChunkIdentity(Model):
    chunk_id: Digest
    document_id: Digest
    document_revision: Digest
    page_number: int = Field(strict=True, ge=1)
    text_sha256: Digest


class RetrievalCase(Model):
    case_id: Name
    question: Text
    query: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)
    ]
    candidate_type: Literal["answer_candidate", "no_answer_candidate"]
    review_status: Literal["assistant_draft_pending_human"] = (
        "assistant_draft_pending_human"
    )


class CollaborationCase(Model):
    case_id: Name
    retrieval_case_id: Name
    question: Text


class BenchmarkDataset(Model):
    schema_version: int = Field(default=1, strict=True, ge=1, le=1)
    dataset_id: Name
    library_id: Name
    corpus_fingerprint: Digest
    metadata_snapshot_path: str
    metadata_snapshot_sha256: Digest
    chunks: tuple[ChunkIdentity, ...] = Field(min_length=1, max_length=10000)
    retrieval: tuple[RetrievalCase, ...] = Field(min_length=15, max_length=100)
    collaboration: tuple[CollaborationCase, ...] = Field(min_length=6, max_length=30)

    @model_validator(mode="after")
    def unique(self) -> "BenchmarkDataset":
        for rows, field in (
            (self.chunks, "chunk_id"),
            (self.retrieval, "case_id"),
            (self.collaboration, "case_id"),
        ):
            if len({getattr(r, field) for r in rows}) != len(rows):
                raise ValueError("duplicate dataset identity")
        ids = {q.case_id for q in self.retrieval}
        if any(c.retrieval_case_id not in ids for c in self.collaboration):
            raise ValueError("unknown collaboration retrieval case")
        if sum(q.candidate_type == "no_answer_candidate" for q in self.retrieval) < 3:
            raise ValueError("at least three unreviewed no-answer candidates required")
        return self


class RetrievalJudgment(Model):
    case_id: Name
    review_status: Literal["human_approved"]
    answerable: bool = Field(strict=True)
    relevant_chunk_ids: tuple[Digest, ...] = Field(max_length=10000)
    coverage: Literal["corpus_exhaustive", "assessed_pool"]
    reviewer_role: Literal["human"]
    reviewer_label: Text
    rationale: Text
    evidence_locator: Text

    @model_validator(mode="after")
    def coherent(self) -> "RetrievalJudgment":
        if len(set(self.relevant_chunk_ids)) != len(self.relevant_chunk_ids):
            raise ValueError("duplicate relevant chunk")
        if self.answerable != bool(self.relevant_chunk_ids):
            raise ValueError("positive needs relevant chunks; no-answer must have none")
        if not self.answerable and self.coverage != "corpus_exhaustive":
            raise ValueError("no-answer cannot be inferred from a retrieval pool")
        return self


class AnswerJudgment(Model):
    case_id: Name
    variant: Literal["single", "multi"]
    attempt_id: Name
    answer_sha256: Digest
    reviewer_role: Literal["human"]
    reviewer_label: Text
    score: int = Field(strict=True, ge=0, le=2)
    rationale: Text
    evidence_locator: Text


class NoAnswerJudgment(Model):
    """Explicit human semantic outcome, distinct from a model's answer status."""

    case_id: Name
    variant: Literal["single", "multi"]
    attempt_id: Name
    answer_sha256: Digest
    reviewer_role: Literal["human"]
    reviewer_label: Text
    outcome: Literal["correct_refusal", "unsupported_answer", "unclear"]
    rationale: Text
    evidence_locator: Text


class ReviewSubmission(Model):
    dataset_sha256: Digest
    retrieval: tuple[RetrievalJudgment, ...] = Field(default=(), max_length=100)
    answers: tuple[AnswerJudgment, ...] = Field(default=(), max_length=300)
    no_answer: tuple[NoAnswerJudgment, ...] = Field(default=(), max_length=300)

    @model_validator(mode="after")
    def no_conflicting_overwrite(self) -> "ReviewSubmission":
        if len({r.case_id for r in self.retrieval}) != len(self.retrieval):
            raise ValueError("duplicate retrieval review")
        if len({(r.case_id, r.variant, r.attempt_id) for r in self.answers}) != len(
            self.answers
        ):
            raise ValueError("duplicate answer review")
        if len({(r.case_id, r.variant, r.attempt_id) for r in self.no_answer}) != len(
            self.no_answer
        ):
            raise ValueError("duplicate no-answer review")
        return self


class Ranking(Model):
    dataset_sha256: Digest
    corpus_fingerprint: Digest
    case_id: Name
    method: Literal["dense", "sparse", "hybrid", "reranked"]
    status: Literal["ok", "failed"]
    chunk_ids: tuple[Digest, ...] = Field(default=(), max_length=20)
    elapsed_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    error_code: str | None = None

    @model_validator(mode="after")
    def coherent(self) -> "Ranking":
        if len(set(self.chunk_ids)) != len(self.chunk_ids):
            raise ValueError("duplicate ranked chunk")
        if self.status == "failed" and (self.chunk_ids or not self.error_code):
            raise ValueError("failed ranking needs error and no fabricated hits")
        if self.status == "ok" and self.error_code is not None:
            raise ValueError("successful ranking cannot carry an error")
        return self


class BenchmarkRun(Model):
    dataset_sha256: Digest
    corpus_fingerprint: Digest
    protocol_sha256: Digest
    case_id: Name
    variant: Literal["single", "multi"]
    attempt_id: Name
    status: Literal["succeeded", "failed"]
    research_status: Literal["completed", "partial", "insufficient_evidence"] | None = (
        None
    )
    answer_sha256: Digest | None = None
    duration_seconds: float = Field(ge=0, allow_inf_nan=False)
    input_tokens: int | None = Field(default=None, strict=True, ge=0)
    output_tokens: int | None = Field(default=None, strict=True, ge=0)
    total_tokens: int | None = Field(default=None, strict=True, ge=0)
    tool_calls: int = Field(strict=True, ge=0)
    failed_tool_calls: int = Field(strict=True, ge=0)
    citation_structure_checked: bool | None = None
    error_code: str | None = None

    @model_validator(mode="after")
    def coherent(self) -> "BenchmarkRun":
        values = (self.input_tokens, self.output_tokens, self.total_tokens)
        if any(v is None for v in values) and any(v is not None for v in values):
            raise ValueError("usage is either complete or unknown")
        if (
            self.total_tokens is not None
            and self.input_tokens + self.output_tokens != self.total_tokens
        ):
            raise ValueError("inconsistent usage")
        if self.status == "succeeded" and (
            self.answer_sha256 is None or self.research_status is None
        ):
            raise ValueError("successful run needs original answer binding")
        if self.failed_tool_calls > self.tool_calls:
            raise ValueError("invalid tool counts")
        return self


def ranking_metrics(ids: tuple[str, ...], relevant: set[str], k: int) -> dict:
    """Binary Recall@K, reciprocal first rank and binary nDCG@K, no self scaling."""
    if not relevant or type(k) is not int or not 1 <= k <= 20:
        raise ValueError("positive judgments and bounded K required")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate ranked identities")
    hits = [int(identity in relevant) for identity in ids[:k]]
    dcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(hits))
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(k, len(relevant))))
    return {
        "recall_at_k": sum(hits) / len(relevant),
        "reciprocal_rank_at_k": next(
            (1 / (i + 1) for i, value in enumerate(hits) if value), 0.0
        ),
        "ndcg_at_k": dcg / ideal,
    }


def _no_answer_summary(
    dataset: BenchmarkDataset,
    runs: tuple[BenchmarkRun, ...],
    judgments: dict[str, RetrievalJudgment],
    outcomes: dict[tuple[str, str, str], NoAnswerJudgment],
) -> dict | None:
    """Use only human-confirmed no-answer queries and explicitly judged responses."""
    query_ids = {key for key, judgment in judgments.items() if not judgment.answerable}
    if not query_ids:
        return None
    cases = {
        c.case_id for c in dataset.collaboration if c.retrieval_case_id in query_ids
    }
    mapped = {c.retrieval_case_id for c in dataset.collaboration}
    summaries = {}
    for variant in ("single", "multi"):
        rows = [r for r in runs if r.variant == variant and r.case_id in cases]
        observed = {r.case_id for r in rows}
        accepted = [r for r in rows if r.status == "succeeded"]
        reviewed = [
            outcomes[(r.case_id, r.variant, r.attempt_id)]
            for r in accepted
            if (r.case_id, r.variant, r.attempt_id) in outcomes
        ]
        counts = {
            value: sum(review.outcome == value for review in reviewed)
            for value in ("correct_refusal", "unsupported_answer", "unclear")
        }
        denominator = len(reviewed)
        summaries[variant] = {
            "expected_cases": len(cases),
            "observed_cases": len(observed),
            "missing_cases": len(cases - observed),
            "attempts": len(rows),
            "failed_attempts": sum(r.status == "failed" for r in rows),
            "accepted_answer_attempts": len(accepted),
            "unreviewed_answer_attempts": len(accepted) - denominator,
            "human_reviewed_outcomes": denominator,
            "outcome_counts": counts,
            "outcome_rates": {
                value: count / denominator if denominator else None
                for value, count in counts.items()
            },
        }
    return {
        "scope": "human_reviewed_no_answer_responses_not_overall_task_quality",
        "answerability_coverage": "corpus_exhaustive",
        "reviewed_no_answer_query_ids": sorted(query_ids),
        "queries_without_collaboration_case": sorted(query_ids - mapped),
        "rate_denominator": "all_explicit_human_outcomes_including_unclear",
        "excluded_from_rates": "failed_missing_unreviewed",
        "variants": summaries,
    }


def _metric_means(rows: list[dict]) -> dict:
    """Average observed scores; missing execution or labels never become zero."""
    return {
        name: statistics.mean([row[name] for row in rows if row[name] is not None])
        if any(row[name] is not None for row in rows)
        else None
        for name in METRICS
    }


def _retrieval_summary(cells: list[dict]) -> dict:
    """Keep positive-label coverage strata separate and suppress mixed aggregates."""
    summaries = {}
    for method in METHODS:
        rows = [row for row in cells if row["method"] == method]
        positive = [row for row in rows if row["human_judgment"] is True]
        scopes = {row["metric_scope"] for row in positive}
        scored = sum(row["recall_at_k"] is not None for row in positive)
        strata = {}
        for coverage in COVERAGES:
            group = [row for row in positive if row["metric_scope"] == coverage]
            strata[coverage] = {
                "expected_positive_queries": len(group),
                "observed_positive_queries": sum(
                    row["status"] != "missing" for row in group
                ),
                "failed_positive_queries": sum(
                    row["status"] == "failed" for row in group
                ),
                "missing_positive_queries": sum(
                    row["status"] == "missing" for row in group
                ),
                "scored_positive_queries": sum(
                    row["recall_at_k"] is not None for row in group
                ),
                **_metric_means(group),
            }
        summaries[method] = {
            "expected": len(rows),
            "observed": sum(row["status"] != "missing" for row in rows),
            "failed": sum(row["status"] == "failed" for row in rows),
            "scored_positive_queries": scored,
            "metric_scope": next(iter(scopes)) if len(scopes) == 1 else None,
            "mixed_label_coverage": len(scopes) > 1,
            "aggregation_exclusion_reason": "mixed_label_coverage"
            if len(scopes) > 1
            else "human_positive_labels_missing"
            if not scopes
            else "execution_missing"
            if not scored
            else None,
            **(dict.fromkeys(METRICS) if len(scopes) > 1 else _metric_means(positive)),
            "by_coverage": strata,
        }
    return summaries


def evaluate(
    dataset: BenchmarkDataset,
    dataset_sha: str,
    rankings: tuple[Ranking, ...],
    runs: tuple[BenchmarkRun, ...] = (),
    reviews: ReviewSubmission | None = None,
    *,
    k: int = 5,
) -> dict:
    """Report all expected cells; unreviewed/missing cells are null, explicit failure is zero."""
    if type(k) is not int or not 1 <= k <= 20:
        raise ValueError("bounded K required")
    if reviews is not None and reviews.dataset_sha256 != dataset_sha:
        raise ValueError("review dataset bytes changed")
    queries = {q.case_id for q in dataset.retrieval}
    chunks = {c.chunk_id for c in dataset.chunks}
    indexed = {}
    for row in rankings:
        if (
            row.dataset_sha256 != dataset_sha
            or row.corpus_fingerprint != dataset.corpus_fingerprint
            or row.case_id not in queries
            or not set(row.chunk_ids).issubset(chunks)
        ):
            raise ValueError("ranking scope mismatch")
        key = (row.case_id, row.method)
        if key in indexed:
            raise ValueError("duplicate ranking cell")
        indexed[key] = row
    judgments = {j.case_id: j for j in reviews.retrieval} if reviews else {}
    if any(
        j.case_id not in queries or not set(j.relevant_chunk_ids).issubset(chunks)
        for j in judgments.values()
    ):
        raise ValueError("review references unknown query/chunk")
    cells = []
    for case in dataset.retrieval:
        for method in METHODS:
            row, judgment = (
                indexed.get((case.case_id, method)),
                judgments.get(case.case_id),
            )
            values = dict.fromkeys(("recall_at_k", "reciprocal_rank_at_k", "ndcg_at_k"))
            reason = (
                "human_labels_missing"
                if judgment is None
                else "no_answer_excluded"
                if not judgment.answerable
                else "execution_missing"
                if row is None
                else None
            )
            if reason is None:
                values = ranking_metrics(
                    row.chunk_ids, set(judgment.relevant_chunk_ids), k
                )
            cells.append(
                {
                    "case_id": case.case_id,
                    "method": method,
                    "status": row.status if row else "missing",
                    "human_judgment": judgment.answerable if judgment else None,
                    "metric_scope": judgment.coverage if judgment else None,
                    "metric_exclusion_reason": reason,
                    "elapsed_seconds": row.elapsed_seconds if row else None,
                    **values,
                }
            )
    run_ids = set()
    for row in runs:
        if (
            row.dataset_sha256 != dataset_sha
            or row.corpus_fingerprint != dataset.corpus_fingerprint
            or row.case_id not in {c.case_id for c in dataset.collaboration}
        ):
            raise ValueError("run scope mismatch")
        identity = (row.case_id, row.variant, row.attempt_id)
        if identity in run_ids:
            raise ValueError("duplicate run identity")
        run_ids.add(identity)
    if len({r.protocol_sha256 for r in runs}) > 1:
        raise ValueError("cannot pair different protocols")
    answer_reviews = {}
    for review in reviews.answers if reviews else ():
        match = next(
            (
                r
                for r in runs
                if (r.case_id, r.variant, r.attempt_id)
                == (review.case_id, review.variant, review.attempt_id)
            ),
            None,
        )
        if match is None or match.answer_sha256 != review.answer_sha256:
            raise ValueError("answer review is not bound to original answer bytes")
        answer_reviews[(review.case_id, review.variant, review.attempt_id)] = (
            review.score
        )
    no_answer_reviews = {}
    case_queries = {c.case_id: c.retrieval_case_id for c in dataset.collaboration}
    for review in reviews.no_answer if reviews else ():
        match = next(
            (
                r
                for r in runs
                if (r.case_id, r.variant, r.attempt_id)
                == (review.case_id, review.variant, review.attempt_id)
            ),
            None,
        )
        if (
            match is None
            or match.status != "succeeded"
            or match.answer_sha256 != review.answer_sha256
        ):
            raise ValueError("no-answer review is not bound to an accepted answer")
        judgment = judgments.get(case_queries[review.case_id])
        if judgment is None or judgment.answerable:
            raise ValueError(
                "no-answer outcome requires human-confirmed no-answer query"
            )
        no_answer_reviews[(review.case_id, review.variant, review.attempt_id)] = review
    summaries = _retrieval_summary(cells)
    variants = {}
    for variant in ("single", "multi"):
        rows = [r for r in runs if r.variant == variant]
        variants[variant] = {
            "expected_cases": len(dataset.collaboration),
            "attempts": len(rows),
            "observed_cases": len({r.case_id for r in rows}),
            "failed_attempts": sum(r.status == "failed" for r in rows),
            "usage_known_attempts": sum(r.total_tokens is not None for r in rows),
            "mean_reported_tokens": statistics.mean(
                [r.total_tokens for r in rows if r.total_tokens is not None]
            )
            if any(r.total_tokens is not None for r in rows)
            else None,
            "mean_observed_seconds": statistics.mean([r.duration_seconds for r in rows])
            if rows
            else None,
            "human_reviewed_answers": sum(
                (r.case_id, r.variant, r.attempt_id) in answer_reviews for r in rows
            ),
        }
    return {
        "report_schema_version": 2,
        "dataset_sha256": dataset_sha,
        "corpus_fingerprint": dataset.corpus_fingerprint,
        "k": k,
        "retrieval_summary": summaries,
        "retrieval_cells": cells,
        "collaboration_summary": variants,
        "answer_scores": [
            {
                "case_id": r.case_id,
                "variant": r.variant,
                "attempt_id": r.attempt_id,
                "score": answer_reviews.get((r.case_id, r.variant, r.attempt_id)),
            }
            for r in runs
        ],
        "reviewer_identity_authenticated": False,
        "semantic_quality_acceptance": None,
        "reviewed_retrieval_queries": len(judgments),
        "no_answer_quality": _no_answer_summary(
            dataset, runs, judgments, no_answer_reviews
        ),
        "scope": "frozen_pilot; labels_pending_unless_explicit_hash_bound_human_submission",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw, checksum = read_bound(args.dataset)
    dataset = BenchmarkDataset.model_validate(raw)
    ranks = tuple(
        Ranking.model_validate(r) for r in read_bound(args.rankings)[0]["rankings"]
    )
    runs = (
        tuple(BenchmarkRun.model_validate(r) for r in read_bound(args.runs)[0]["runs"])
        if args.runs
        else ()
    )
    reviews = (
        ReviewSubmission.model_validate(read_bound(args.reviews)[0])
        if args.reviews
        else None
    )
    result = evaluate(dataset, checksum, ranks, runs, reviews)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
