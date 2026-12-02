"""Domain boundaries around native delegation; scheduling stays in DeerFlow."""

import json
import re
import threading
from typing import Annotated, Any, Literal

from pydantic import Field, StringConstraints, TypeAdapter, model_validator

from researchflow.collaboration.contracts import FullTextTask, LiteratureTask, Task
from researchflow.collaboration.native import FULLTEXT, LITERATURE
from researchflow.retrieval.chunking import Model
from researchflow.retrieval.evidence import EvidenceRequest, SearchLibraryRequest
from researchflow.retrieval.rag import AnswerDraft
from researchflow.schemas import PaperDetailsRequest, PaperSearchRequest


class ControlFailure(RuntimeError):
    """Safe fixed code; never include provider credentials or source text."""


def answer_policy_schema(model, claim_limit: int) -> dict:
    """Expose the active host limit in a fresh prompt schema, not the shared model."""
    if type(claim_limit) is not int or not 1 <= claim_limit <= 3:
        raise ValueError("invalid_answer_claim_limit")
    schema = model.model_json_schema()
    schema["$defs"]["AnswerDraft"]["properties"]["claims"]["maxItems"] = claim_limit
    return schema


def parse_document(raw: str) -> tuple[dict[str, Any], bool]:
    """Accept one JSON document, optionally one enclosing JSON fence; never extract prose."""
    if not isinstance(raw, str) or len(raw.encode()) > 128000:
        raise ControlFailure("report_document_budget")
    text = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*\n([\s\S]*)\n```", text)
    payload = json.loads(fenced.group(1) if fenced else text)
    if not isinstance(payload, dict):
        raise ControlFailure("report_document_object_required")
    return payload, fenced is not None


class Synthesis(Model):
    status: Literal["completed", "partial", "insufficient_evidence"] = Field(
        description="completed requires answer.status=answered with cited claims and gaps=[]. If answer.status=insufficient_evidence, use partial when metadata is available, or insufficient_evidence when no requested deliverable is available; both require at least one explicit gap. Successful tool execution alone does not mean the research task is completed."
    )
    summary: str = Field(min_length=1, max_length=1500)
    metadata_evidence_ids: tuple[
        Annotated[str, StringConstraints(pattern=r"^meta_[0-9a-f]{59}$")], ...
    ] = Field(default=(), max_length=5)
    answer: AnswerDraft = Field(
        description="Only the validated fulltext child's PDF answer: citations must use ev_ IDs and actual physical pages. Put bibliographic facts in summary and metadata IDs in metadata_evidence_ids; never give metadata a PDF page. An insufficient_evidence answer requires top-level partial or insufficient_evidence and nonempty gaps; never completed."
    )
    gaps: tuple[
        Annotated[
            str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)
        ],
        ...,
    ] = Field(
        default=(),
        max_length=4,
        description="Missing task deliverables or failed subtasks. completed requires []; partial and insufficient_evidence each require at least one gap. When no PDF answer is supported, name that missing deliverable here even if both tools succeeded. Optional DOI/license omissions and pending semantic review alone are not failures of this task.",
    )
    claim_support_verified: Literal[False] = False

    @model_validator(mode="after")
    def coherent(self) -> "Synthesis":
        if (self.status == "completed") != (not self.gaps):
            raise ValueError("incomplete synthesis needs explicit gaps")
        if self.status == "completed" and self.answer.status != "answered":
            raise ValueError("completed synthesis needs a cited fulltext answer")
        if len(set(self.metadata_evidence_ids)) != len(self.metadata_evidence_ids):
            raise ValueError("duplicate metadata evidence")
        return self


class TaskBoundary:
    """One run, two native delegations, bounded read-only MCP operations."""

    def __init__(self, request_id: str, library_id: str) -> None:
        self.request_id, self.library_id = request_id, library_id
        self.tasks: dict[str, LiteratureTask | FullTextTask] = {}
        self._signatures: dict[str, set[str]] = {}
        self.calls: dict[str, dict[str, int]] = {}
        self._lock = threading.RLock()

    def admit(
        self, call_id: str, role: str, prompt: str
    ) -> LiteratureTask | FullTextTask:
        with self._lock:
            if (
                role not in (LITERATURE, FULLTEXT)
                or not call_id
                or call_id in self.tasks
            ):
                raise ControlFailure("delegation_identity_rejected")
            if len(self.tasks) >= 2 or any(
                t.role == ("literature" if role == LITERATURE else "fulltext")
                for t in self.tasks.values()
            ):
                raise ControlFailure("delegation_budget")
            if len(prompt.encode()) > 10000:
                raise ControlFailure("delegation_prompt_budget")
            task = TypeAdapter(Task).validate_json(prompt)
            if task.request_id != self.request_id or task.role != (
                "literature" if role == LITERATURE else "fulltext"
            ):
                raise ControlFailure("delegation_scope")
            if isinstance(task, FullTextTask) and task.library_id != self.library_id:
                raise ControlFailure("delegation_library")
            if any(t.subtask_id == task.subtask_id for t in self.tasks.values()):
                raise ControlFailure("delegation_subtask_duplicate")
            self.tasks[call_id] = task
            self.calls[call_id] = {"total": 0, "search": 0}
            self._signatures[call_id] = set()
            return task

    def admit_tool(
        self,
        call_id: str,
        server: str,
        name: str,
        arguments: dict[str, Any],
        known_ids: set[str],
    ) -> None:
        with self._lock:
            task = self.tasks.get(call_id)
            if task is None:
                raise ControlFailure("tool_without_native_delegation")
            counts = self.calls[call_id]
            if counts["total"] >= 4:
                raise ControlFailure("child_tool_budget")
            if isinstance(task, LiteratureTask):
                if server != "academic" or name not in (
                    "search_papers",
                    "get_paper_details",
                ):
                    raise ControlFailure("child_tool_scope")
                if name == "search_papers":
                    request = PaperSearchRequest.model_validate(arguments)
                    if request.limit > task.max_papers:
                        raise ControlFailure("metadata_topk_budget")
                else:
                    PaperDetailsRequest.model_validate(arguments)
            else:
                if server != "pdf_library" or name not in (
                    "search_library",
                    "get_evidence",
                ):
                    raise ControlFailure("child_tool_scope")
                if name == "search_library":
                    request = SearchLibraryRequest.model_validate(arguments)
                    if request.library_id != task.library_id or any(
                        value is not None and getattr(request, key) != value
                        for key, value in task.model_dump(
                            include={"document_id", "document_revision", "page_number"}
                        ).items()
                    ):
                        raise ControlFailure("child_library_filter_scope")
                    if counts["search"] >= 2:
                        raise ControlFailure("child_search_budget")
                    signature = json.dumps(
                        {
                            **request.model_dump(exclude={"query", "limit"}),
                            "query": " ".join(request.query.casefold().split()),
                        },
                        sort_keys=True,
                    )
                    if signature in self._signatures[call_id]:
                        raise ControlFailure("child_repeated_search")
                    self._signatures[call_id].add(signature)
                    counts["search"] += 1
                else:
                    request = EvidenceRequest.model_validate(arguments)
                    if (
                        request.library_id != task.library_id
                        or request.evidence_id not in known_ids
                    ):
                        raise ControlFailure("child_evidence_scope")
            counts["total"] += 1


def sum_usage(parts: list[dict[str, Any] | None]) -> dict[str, int | None]:
    """Unknown is null; callers supply disjoint completed-model usage records."""
    keys = ("input_tokens", "output_tokens", "total_tokens")
    if not parts or any(
        not isinstance(p, dict)
        or any(type(p.get(k)) is not int or p[k] < 0 for k in keys)
        or p["input_tokens"] + p["output_tokens"] != p["total_tokens"]
        for p in parts
    ):
        return dict.fromkeys(keys)
    return {k: sum(p[k] for p in parts) for k in keys}


def overlap_seconds(rows: list[dict[str, Any]]) -> float | None:
    """Use actual native timestamps, not task-tool wall time or inferred latency."""
    from datetime import datetime

    if len(rows) != 2 or any(
        not r.get("started_at") or not r.get("completed_at") for r in rows
    ):
        return None
    starts = [datetime.fromisoformat(r["started_at"]) for r in rows]
    ends = [datetime.fromisoformat(r["completed_at"]) for r in rows]
    if any(e < s for s, e in zip(starts, ends, strict=True)):
        raise ValueError("invalid native timing")
    return max(0.0, (min(ends) - max(starts)).total_seconds())
