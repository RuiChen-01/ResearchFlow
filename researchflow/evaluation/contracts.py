"""Six-case readiness and rubric contracts; no automated semantic scores."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from researchflow.observability.records import Digest, Identifier, Label
from researchflow.schemas import ContractModel, NonEmptyText

CaseID = Literal["A01", "A02", "A03", "A04", "A05", "A06"]
KINDS = ("title", "years", "comparison", "access", "bad_citation", "faults")


class SourceSpec(ContractModel):
    path: NonEmptyText
    sha256: Digest
    provenance: Literal["archived_live_metadata", "derived_injection", "synthetic_fault_plan"]


class SmokeCase(ContractModel):
    case_id: CaseID
    kind: Literal["title", "years", "comparison", "access", "bad_citation", "faults"]
    prompt: NonEmptyText
    source_ids: list[Label] = Field(min_length=1, max_length=4)
    expected: dict
    score_anchors: dict[Literal["0", "1", "2"], NonEmptyText]
    reference_review_status: Literal["assistant_draft_pending_human"] = "assistant_draft_pending_human"

    @model_validator(mode="after")
    def all_anchors(self) -> Self:
        if set(self.score_anchors) != {"0", "1", "2"}:
            raise ValueError("Every case requires explicit 0/1/2 anchors")
        if len(set(self.source_ids)) != len(self.source_ids):
            raise ValueError("Duplicate case source")
        return self


class SmokeDataset(ContractModel):
    schema_version: Literal[1] = 1
    dataset_id: Label
    evaluation_scope: Literal["offline_case_readiness"] = "offline_case_readiness"
    sources: dict[Label, SourceSpec] = Field(min_length=4, max_length=8)
    cases: list[SmokeCase] = Field(min_length=6, max_length=6)

    @model_validator(mode="after")
    def six_distinct_cases(self) -> Self:
        if not {"attention", "dmop", "bad_draft", "faults"} <= set(self.sources):
            raise ValueError("Canonical source roles are required")
        if [(case.case_id, case.kind) for case in self.cases] != list(zip(("A01", "A02", "A03", "A04", "A05", "A06"), KINDS, strict=True)):
            raise ValueError("Six canonical cases must occur once in order")
        if any(source not in self.sources for case in self.cases for source in case.source_ids):
            raise ValueError("Case references an unknown source")
        roles = ({"attention"}, {"dmop"}, {"dmop"}, {"dmop"}, {"dmop", "bad_draft"}, {"faults"})
        if any(set(case.source_ids) != required for case, required in zip(self.cases, roles, strict=True)):
            raise ValueError("Case source roles do not match its check")
        return self


class HumanReview(ContractModel):
    """A claimed human assessment, not proof of reviewer identity or agreement."""

    case_id: CaseID
    variant: Label
    run_id: Identifier
    reviewer_label: Label
    reviewer_role: Literal["human"]
    score: Annotated[int, Field(strict=True, ge=0, le=2)]
    rationale: NonEmptyText
    evidence_locator: NonEmptyText
    answer_sha256: Digest


class ReferenceReview(ContractModel):
    """Human acceptance of a specific pinned reference/rubric dataset revision."""

    dataset_sha256: Digest
    case_id: CaseID
    reviewer_label: Label
    reviewer_role: Literal["human"]
    verdict: Literal["approved", "changes_requested"]
    rationale: NonEmptyText
    evidence_locator: NonEmptyText
