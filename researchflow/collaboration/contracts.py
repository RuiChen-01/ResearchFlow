"""Bounded role messages checked against supplied tool snapshots, not model claims."""

import json
from typing import Annotated, Literal

from pydantic import Field, StringConstraints, TypeAdapter, model_validator

from researchflow.research.citations import EvidenceRecord
from researchflow.retrieval.chunking import Model, digest
from researchflow.retrieval.evidence import FullTextEvidence
from researchflow.retrieval.rag import AnswerDraft
from researchflow.schemas import Paper

CorrelationID = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
]
Text = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1500)
]
Reason = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)
]
HexID = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
ChunkEvidenceID = Annotated[str, StringConstraints(pattern=r"^ev_[0-9a-f]{64}$")]


class RoleTask(Model):
    """Application correlation IDs are distinct from native runtime task/run IDs."""

    request_id: CorrelationID
    subtask_id: CorrelationID
    question: Text


class LiteratureTask(RoleTask):
    role: Literal["literature"] = "literature"
    max_papers: int = Field(default=5, strict=True, ge=1, le=5)


class FullTextTask(RoleTask):
    role: Literal["fulltext"] = "fulltext"
    library_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    document_id: HexID | None = None
    document_revision: HexID | None = None
    page_number: int | None = Field(default=None, strict=True, ge=1)


Task = Annotated[LiteratureTask | FullTextTask, Field(discriminator="role")]


class DelegationPlan(Model):
    """Data for the native Lead's two specialist tasks, never an execution engine."""

    schema_version: Literal[1] = 1
    request_id: CorrelationID
    question: Text
    tasks: tuple[Task, ...] = Field(min_length=2, max_length=2)

    @model_validator(mode="after")
    def coherent(self) -> "DelegationPlan":
        if {t.role for t in self.tasks} != {"literature", "fulltext"}:
            raise ValueError("one task per specialist required")
        if len({t.subtask_id for t in self.tasks}) != 2 or any(
            t.request_id != self.request_id for t in self.tasks
        ):
            raise ValueError("task correlation mismatch")
        return self


class RoleReport(Model):
    request_id: CorrelationID
    subtask_id: CorrelationID
    status: Literal["completed", "partial", "insufficient_evidence"]
    reason: Reason | None = None
    claim_support_verified: Literal[False] = False

    @model_validator(mode="after")
    def honest_status(self) -> "RoleReport":
        if (self.status == "completed") != (self.reason is None):
            raise ValueError(
                "unfinished reports need a reason; completed reports do not"
            )
        return self


def metadata_evidence_id(paper: Paper) -> str:
    """Namespaced snapshot hash, sized for the existing metadata citation contract."""
    return (
        "meta_"
        + digest(["researchflow-paper-snapshot-v1", paper.model_dump(mode="json")])[:59]
    )


class LiteratureReport(RoleReport):
    role: Literal["literature"] = Field(
        description="Required report discriminator. Always include role=literature explicitly; the host must read it before selecting the report type."
    )
    scope: Literal["online_metadata_only"] = "online_metadata_only"
    papers: tuple[Paper, ...] = Field(default=(), max_length=5)

    @model_validator(mode="after")
    def content_matches_status(self) -> "LiteratureReport":
        if bool(self.papers) != (self.status != "insufficient_evidence"):
            raise ValueError("metadata content/status mismatch")
        keys = [(p.source, p.paper_id) for p in self.papers]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate metadata identity")
        return self

    def evidence_records(self) -> tuple[EvidenceRecord, ...]:
        """Assign IDs in code; the model need not calculate a content hash."""
        return tuple(
            EvidenceRecord(
                evidence_id=metadata_evidence_id(p), paper=p.model_copy(deep=True)
            )
            for p in self.papers
        )


class FullTextReport(RoleReport):
    role: Literal["fulltext"] = Field(
        description="Required report discriminator. Always include role=fulltext explicitly; the host must read it before selecting the report type."
    )
    scope: Literal["local_pdf_chunks_only"] = "local_pdf_chunks_only"
    library_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    evidence_ids: tuple[ChunkEvidenceID, ...] = Field(default=(), max_length=10)
    answer: AnswerDraft

    @model_validator(mode="after")
    def content_matches_status(self) -> "FullTextReport":
        if len(set(self.evidence_ids)) != len(self.evidence_ids):
            raise ValueError("duplicate fulltext identity")
        if (self.status == "insufficient_evidence") != (
            self.answer.status == "insufficient_evidence"
        ):
            raise ValueError("fulltext answer/status mismatch")
        cited = {r.evidence_id for c in self.answer.claims for r in c.citations}
        if not cited.issubset(self.evidence_ids):
            raise ValueError("citation missing from reported evidence IDs")
        return self


Report = Annotated[LiteratureReport | FullTextReport, Field(discriminator="role")]
REPORT = TypeAdapter(Report)


class ReportRejected(ValueError):
    """A domain report does not match its delegated task or tool snapshots."""


def validate_report(
    task: LiteratureTask | FullTextTask,
    payload: dict,
    *,
    metadata: tuple[Paper, ...] = (),
    fulltext: tuple[FullTextEvidence, ...] = (),
) -> LiteratureReport | FullTextReport:
    """Validate supplied observations only; live execution/currentness are separate."""
    if len(json.dumps(payload, ensure_ascii=False).encode()) > 128000:
        raise ReportRejected("report_size_limit")
    report = REPORT.validate_python(payload)
    if (report.role, report.request_id, report.subtask_id) != (
        task.role,
        task.request_id,
        task.subtask_id,
    ):
        raise ReportRejected("report_task_mismatch")
    if isinstance(task, LiteratureTask):
        if fulltext or not isinstance(report, LiteratureReport):
            raise ReportRejected("report_role_scope")
        if len(report.papers) > task.max_papers:
            raise ReportRejected("report_paper_limit")
        observed_metadata = {p.model_dump_json() for p in metadata}
        if any(p.model_dump_json() not in observed_metadata for p in report.papers):
            raise ReportRejected("metadata_not_observed")
        return report
    if (
        metadata
        or not isinstance(report, FullTextReport)
        or report.library_id != task.library_id
    ):
        raise ReportRejected("report_library_scope")
    if len({e.evidence_id for e in fulltext}) != len(fulltext):
        raise ReportRejected("ambiguous_fulltext_observations")
    observed = {e.evidence_id: e for e in fulltext}
    for identity in report.evidence_ids:
        item = observed.get(identity)
        if item is None:
            raise ReportRejected("fulltext_not_observed")
        if item.chunk.library_id != task.library_id or any(
            value is not None and getattr(item.chunk, key) != value
            for key, value in task.model_dump(
                include={"document_id", "document_revision", "page_number"}
            ).items()
        ):
            raise ReportRejected("report_evidence_scope")
    for claim in report.answer.claims:
        for ref in claim.citations:
            item = observed[ref.evidence_id]
            if ref.page_number != item.chunk.page_number:
                raise ReportRejected("report_citation_page")
            if ref.quote_index is not None:
                if ref.quote_index >= len(item.quote_candidates):
                    raise ReportRejected("report_quote_index")
                quote = item.quote_candidates[ref.quote_index]
            else:
                quote = ref.quote
            if quote not in item.chunk.text:
                raise ReportRejected("report_citation_quote")
    return report
