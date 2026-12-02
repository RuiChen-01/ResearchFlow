"""Synthetic role reports and real native policy functions; no LLM or live state."""

import copy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from langchain_core.tools import StructuredTool
import pytest
from pydantic import ValidationError

from researchflow.collaboration.contracts import (
    DelegationPlan,
    FullTextReport,
    FullTextTask,
    LiteratureReport,
    LiteratureTask,
    ReportRejected,
    REPORT,
    metadata_evidence_id,
    validate_report,
)
from researchflow.collaboration.native import (
    FULLTEXT,
    LITERATURE,
    ROLE_TOOLS,
    build_profiles,
    validate_catalog,
)
from researchflow.collaboration.control import (
    ControlFailure,
    Synthesis,
    TaskBoundary,
    overlap_seconds,
    parse_document,
    sum_usage,
)
from researchflow.retrieval.evidence import FullTextEvidence, quote_candidates
from researchflow.schemas import Paper
from researchflow.tests.test_rag import draft, item


def tasks():
    return (
        LiteratureTask(
            request_id="fixture-request",
            subtask_id="fixture-meta",
            question="合成题录查询",
        ),
        FullTextTask(
            request_id="fixture-request",
            subtask_id="fixture-text",
            question="合成正文问题",
            library_id="fixture",
        ),
    )


def paper():
    return Paper(
        source="synthetic",
        paper_id="fixture-v1",
        title="Synthetic paper",
        authors=["Fixture Author"],
    )


def evidence():
    value = item()
    return FullTextEvidence.model_validate(
        {**value.model_dump(), "quote_candidates": quote_candidates(value.chunk.text)}
    )


def meta_report():
    task = tasks()[0]
    return {
        "role": "literature",
        "request_id": task.request_id,
        "subtask_id": task.subtask_id,
        "status": "completed",
        "papers": [paper().model_dump(mode="json")],
    }


def text_report():
    task = tasks()[1]
    return {
        "role": "fulltext",
        "request_id": task.request_id,
        "subtask_id": task.subtask_id,
        "status": "completed",
        "library_id": "fixture",
        "evidence_ids": [evidence().evidence_id],
        "answer": draft(),
    }


def tool(name):
    async def synthetic(**kwargs):
        return "synthetic result"

    return StructuredTool.from_function(
        coroutine=synthetic,
        name=name,
        description="Synthetic policy fixture",
        args_schema={"type": "object", "properties": {}},
    )


def catalog():
    return [tool(name) for names in ROLE_TOOLS.values() for name in names] + [
        tool(name)
        for name in (
            "task",
            "batch_task",
            "bash",
            "web_search",
            "read_file",
            "update_agent",
        )
    ]


def test_two_specialist_plan_roundtrip_and_distinct_application_ids():
    plan = DelegationPlan(
        request_id="fixture-request", question="合成研究问题", tasks=tasks()
    )
    assert DelegationPlan.model_validate_json(plan.model_dump_json()) == plan
    assert {t.role for t in plan.tasks} == {"literature", "fulltext"}


def boundary():
    result = TaskBoundary("fixture-request", "fixture")
    result.admit(
        "metadata-call",
        LITERATURE,
        tasks()[0].model_copy(update={"max_papers": 1}).model_dump_json(),
    )
    result.admit("fulltext-call", FULLTEXT, tasks()[1].model_dump_json())
    return result


@pytest.mark.parametrize(
    "case",
    [
        "unknown_role",
        "wrong_request",
        "wrong_library",
        "duplicate_role",
        "duplicate_call",
    ],
)
def test_native_delegation_boundary_rejects_wrong_scope(case):
    task = tasks()[0]
    result = TaskBoundary("fixture-request", "fixture")
    role, identity = LITERATURE, "call"
    if case == "unknown_role":
        role = "general-purpose"
    if case == "wrong_request":
        task = task.model_copy(update={"request_id": "other"})
    if case == "wrong_library":
        task = tasks()[1].model_copy(update={"library_id": "other"})
        role = FULLTEXT
    if case in ("duplicate_role", "duplicate_call"):
        result.admit("call", role, task.model_dump_json())
        if case == "duplicate_role":
            identity = "another"
    with pytest.raises(ControlFailure):
        result.admit(identity, role, task.model_dump_json())


def test_native_mcp_boundary_has_per_role_scope_topk_and_call_budget():
    result = boundary()
    with pytest.raises(ControlFailure, match="scope"):
        result.admit_tool("metadata-call", "pdf_library", "get_evidence", {}, set())
    with pytest.raises(ControlFailure, match="topk"):
        result.admit_tool(
            "metadata-call",
            "academic",
            "search_papers",
            {"query": "fixture", "limit": 2},
            set(),
        )
    with pytest.raises(ControlFailure, match="without_native"):
        result.admit_tool(
            "not-native",
            "academic",
            "get_paper_details",
            {"paper_id": "fixture"},
            set(),
        )
    for _ in range(4):
        result.admit_tool(
            "metadata-call",
            "academic",
            "get_paper_details",
            {"paper_id": "fixture"},
            set(),
        )
    with pytest.raises(ControlFailure, match="tool_budget"):
        result.admit_tool(
            "metadata-call",
            "academic",
            "get_paper_details",
            {"paper_id": "fixture"},
            set(),
        )


def test_native_fulltext_search_limits_and_known_evidence_lookup():
    result = boundary()
    query = {"library_id": "fixture", "query": " attention "}
    result.admit_tool("fulltext-call", "pdf_library", "search_library", query, set())
    with pytest.raises(ControlFailure, match="repeated"):
        result.admit_tool(
            "fulltext-call",
            "pdf_library",
            "search_library",
            {**query, "query": "ATTENTION"},
            set(),
        )
    result.admit_tool(
        "fulltext-call",
        "pdf_library",
        "search_library",
        {**query, "query": "softmax"},
        set(),
    )
    with pytest.raises(ControlFailure, match="search_budget"):
        result.admit_tool(
            "fulltext-call",
            "pdf_library",
            "search_library",
            {**query, "query": "third"},
            set(),
        )
    value = evidence()
    arguments = {
        "library_id": "fixture",
        "evidence_id": value.evidence_id,
        "document_id": value.chunk.document_id,
        "document_revision": value.chunk.document_revision,
        "chunk_id": value.chunk.chunk_id,
    }
    with pytest.raises(ControlFailure, match="evidence_scope"):
        result.admit_tool(
            "fulltext-call", "pdf_library", "get_evidence", arguments, set()
        )
    result.admit_tool(
        "fulltext-call", "pdf_library", "get_evidence", arguments, {value.evidence_id}
    )


def test_native_fulltext_cannot_remove_required_task_filters():
    result = TaskBoundary("fixture-request", "fixture")
    task = tasks()[1].model_copy(update={"page_number": 4})
    result.admit("fulltext-call", FULLTEXT, task.model_dump_json())
    with pytest.raises(ControlFailure, match="filter_scope"):
        result.admit_tool(
            "fulltext-call",
            "pdf_library",
            "search_library",
            {"library_id": "fixture", "query": "x"},
            set(),
        )


def test_usage_and_overlap_use_disjoint_known_records_and_native_intervals():
    one = {"input_tokens": 2, "output_tokens": 3, "total_tokens": 5}
    assert sum_usage([one, one])["total_tokens"] == 10
    assert sum_usage([one, None])["total_tokens"] is None
    assert sum_usage([])["total_tokens"] is None
    assert sum_usage([{**one, "input_tokens": True}])["total_tokens"] is None
    rows = [
        {
            "started_at": "2026-11-27T00:00:00+00:00",
            "completed_at": "2026-11-27T00:00:05+00:00",
        },
        {
            "started_at": "2026-11-27T00:00:02+00:00",
            "completed_at": "2026-11-27T00:00:07+00:00",
        },
    ]
    assert overlap_seconds(rows) == 3
    assert overlap_seconds(rows[:1]) is None
    with pytest.raises(ValueError):
        overlap_seconds(
            [{**rows[0], "completed_at": "2026-11-26T00:00:00+00:00"}, rows[1]]
        )


def test_json_wrapper_normalization_keeps_document_strict():
    assert parse_document('{"status":"fixture"}') == ({"status": "fixture"}, False)
    assert parse_document('```json\n{"status":"fixture"}\n```') == (
        {"status": "fixture"},
        True,
    )
    with pytest.raises(ValueError):
        parse_document('Here is the result: {"status":"fixture"}')
    with pytest.raises(ControlFailure):
        parse_document("[1,2]")


def test_incomplete_synthesis_needs_gap_and_cannot_claim_support_verified():
    valid = {
        "status": "partial",
        "summary": "一个子任务失败，仅汇总已有证据。",
        "answer": draft(),
        "gaps": ["缺少在线题录。"],
    }
    assert Synthesis.model_validate(valid).status == "partial"
    with pytest.raises(ValidationError):
        Synthesis.model_validate({**valid, "gaps": []})
    with pytest.raises(ValidationError):
        Synthesis.model_validate({**valid, "claim_support_verified": True})


@pytest.mark.parametrize(
    "status,gaps,accepted",
    [
        ("completed", [], False),
        ("completed", ["缺少全文答案"], False),
        ("partial", [], False),
        ("partial", ["缺少全文答案"], True),
        ("insufficient_evidence", [], False),
        ("insufficient_evidence", ["未获得请求的证据"], True),
    ],
)
def test_no_answer_synthesis_state_matrix_remains_strict(status, gaps, accepted):
    payload = {
        "status": status,
        "summary": "合成场景：题录已取得，但片段不含所需答案。",
        "answer": {"status": "insufficient_evidence", "reason": "本轮片段不足。"},
        "gaps": gaps,
    }
    original = copy.deepcopy(payload)
    if accepted:
        result = Synthesis.model_validate(payload)
        assert result.answer.claims == ()
        assert result.status != "completed"
        assert result.claim_support_verified is False
    else:
        with pytest.raises(ValidationError):
            Synthesis.model_validate(payload)
    assert (
        payload == original
    )  # No status rewriting to turn invalid output into success.


def test_model_visible_schema_includes_cross_field_no_answer_rules():
    # Python model_validator rules do not otherwise appear in model_json_schema().
    properties = Synthesis.model_json_schema()["properties"]
    status_rule = properties["status"]["description"]
    assert "answer.status=answered" in status_rule and "gaps=[]" in status_rule
    assert "answer.status=insufficient_evidence" in status_rule
    assert "at least one explicit gap" in status_rule
    assert "never completed" in properties["answer"]["description"]


@pytest.mark.parametrize(
    "native_status", ["completed", "failed", "timed_out", "cancelled"]
)
@pytest.mark.asyncio
async def test_native_terminal_return_preserves_status_and_validates_success(
    tmp_path, native_status
):
    from langchain_core.messages import ToolMessage
    from langgraph.types import Command
    from researchflow.collaboration.runtime import ResearchSession

    session = ResearchSession("fixture-request", "fixture", tmp_path)
    session.boundary.admit("call", LITERATURE, tasks()[0].model_dump_json())
    session.boundary.calls["call"]["total"] = 1
    session.observations["call"] = {
        "metadata": [paper()],
        "fulltext": {},
        "tool_failed": False,
    }
    session.observe_native = lambda: None
    session.native["call"] = SimpleNamespace(
        task_id="native-fixture-only",
        external_task_id="call",
        status=SimpleNamespace(value=native_status),
        result=json.dumps(meta_report()),
        error=None,
        ai_messages=[],
        token_usage_records=[],
    )
    message = ToolMessage(
        content="native fixture",
        tool_call_id="call",
        name="task",
        additional_kwargs={"subagent_status": native_status},
    )
    result = await session.accept_native_return(
        "call", Command(update={"messages": [message]})
    )
    returned = result.update["messages"][0]
    payload = json.loads(returned.content)
    assert returned.additional_kwargs["subagent_status"] == native_status
    assert payload["native_status"] == native_status
    assert payload["status"] == (
        "completed" if native_status == "completed" else "failed"
    )
    assert message.content == "native fixture"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["failed", "timed_out", "cancelled", "completed"])
async def test_cleaned_native_result_uses_host_failure_receipt_only(tmp_path, status):
    from deerflow.tools.builtins.task_tool import _task_result_command
    from researchflow.collaboration.runtime import ResearchSession

    session = ResearchSession("fixture-request", "fixture", tmp_path)
    session.observations["call"] = {
        "metadata": [],
        "fulltext": {},
        "tool_failed": False,
    }
    session.observe_native = lambda: None
    command = _task_result_command(
        tool_call_id="call",
        status=status,
        result=json.dumps(meta_report()) if status == "completed" else None,
        error="Synthetic terminal failure" if status != "completed" else None,
    )
    original_content = command.update["messages"][0].content
    result = await session.accept_native_return("call", command)
    payload = json.loads(result.update["messages"][0].content)
    assert payload["status"] == "failed"
    if status == "completed":
        assert payload["code"] == "missing_native_result"
        assert payload["native_status"] == "unknown"
    else:
        assert payload["code"] == f"native_{status}"
        assert payload["native_status_source"] == "host_tool_message"
        assert payload["native_result_available"] is False
        assert "native_task_id" not in payload
    assert command.update["messages"][0].content == original_content
    assert session.native == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["wrong_call", "display_only", "duplicate"])
async def test_terminal_receipt_requires_matching_unique_structured_status(
    tmp_path, kind
):
    from langchain_core.messages import ToolMessage
    from langgraph.types import Command
    from researchflow.collaboration.runtime import ResearchSession

    session = ResearchSession("fixture-request", "fixture", tmp_path)
    session.observations["call"] = {
        "metadata": [],
        "fulltext": {},
        "tool_failed": False,
    }
    session.observe_native = lambda: None
    message = ToolMessage(
        content="timed_out",
        name="task",
        tool_call_id="another" if kind == "wrong_call" else "call",
        additional_kwargs={}
        if kind == "display_only"
        else {"subagent_status": "timed_out"},
    )
    command = Command(
        update={"messages": [message, message] if kind == "duplicate" else [message]}
    )
    result = await session.accept_native_return("call", command)
    assert session.outcomes["call"]["code"] == "missing_native_result"
    assert session.outcomes["call"]["native_status"] == "unknown"
    if kind == "wrong_call":
        assert result.update["messages"][0].content == "timed_out"


@pytest.mark.asyncio
async def test_native_completed_with_unobserved_report_cannot_pass(tmp_path):
    from langchain_core.messages import ToolMessage
    from langgraph.types import Command
    from researchflow.collaboration.runtime import ResearchSession

    session = ResearchSession("fixture-request", "fixture", tmp_path)
    session.boundary.admit("call", LITERATURE, tasks()[0].model_dump_json())
    session.observations["call"] = {
        "metadata": [],
        "fulltext": {},
        "tool_failed": False,
    }
    session.observe_native = lambda: None
    session.native["call"] = SimpleNamespace(
        task_id="fixture",
        external_task_id="call",
        status=SimpleNamespace(value="completed"),
        result=json.dumps(meta_report()),
        error=None,
        ai_messages=[],
        token_usage_records=[],
    )
    command = Command(
        update={
            "messages": [
                ToolMessage(content="fixture", tool_call_id="call", name="task")
            ]
        }
    )
    await session.accept_native_return("call", command)
    assert (
        session.outcomes["call"]["status"] == "failed"
        and session.outcomes["call"]["code"] == "child_report_rejected"
    )


@pytest.mark.parametrize("case", ["same_role", "same_id", "other_request"])
def test_invalid_plan_correlation_and_role_pair(case):
    raw = DelegationPlan(
        request_id="fixture-request", question="合成研究问题", tasks=tasks()
    ).model_dump(mode="json")
    if case == "same_role":
        raw["tasks"][1] = {**raw["tasks"][0], "subtask_id": "another"}
    if case == "same_id":
        raw["tasks"][1]["subtask_id"] = raw["tasks"][0]["subtask_id"]
    if case == "other_request":
        raw["tasks"][1]["request_id"] = "other"
    with pytest.raises(ValidationError):
        DelegationPlan.model_validate(raw)


@pytest.mark.parametrize(
    "changes",
    [
        {"max_papers": True},
        {"max_papers": 6},
        {"question": " "},
        {"question": "x" * 1501},
        {"subtask_id": "../escape"},
        {"library_id": "fixture"},
    ],
)
def test_literature_task_bounds_and_no_library_fields(changes):
    with pytest.raises(ValidationError):
        LiteratureTask.model_validate({**tasks()[0].model_dump(), **changes})


@pytest.mark.parametrize(
    "changes",
    [
        {"library_id": "../escape"},
        {"page_number": True},
        {"page_number": 0},
        {"document_revision": "not-a-hash"},
    ],
)
def test_fulltext_task_scope_bounds(changes):
    with pytest.raises(ValidationError):
        FullTextTask.model_validate({**tasks()[1].model_dump(), **changes})


def test_metadata_report_matches_snapshots_and_assigns_compatible_stable_ids():
    report = validate_report(tasks()[0], meta_report(), metadata=(paper(),))
    assert isinstance(report, LiteratureReport)
    records = report.evidence_records()
    assert records[0].evidence_id == metadata_evidence_id(paper())
    assert len(records[0].evidence_id) == 64
    changed = paper().model_copy(update={"title": "Changed synthetic title"})
    assert metadata_evidence_id(changed) != records[0].evidence_id
    records[0].paper.authors.append("another")
    assert len(report.papers[0].authors) == 1
    assert not report.claim_support_verified


@pytest.mark.parametrize(
    "model,payload,role",
    [
        (LiteratureReport, meta_report, "literature"),
        (FullTextReport, text_report, "fulltext"),
    ],
)
def test_report_schema_and_union_both_require_explicit_role(model, payload, role):
    schema = model.model_json_schema()
    assert "role" in schema["required"]
    assert schema["properties"]["role"]["const"] == role
    assert "default" not in schema["properties"]["role"]
    complete = payload()
    concrete = model.model_validate(complete)
    assert REPORT.validate_python(complete).model_dump() == concrete.model_dump()
    missing = {k: v for k, v in complete.items() if k != "role"}
    with pytest.raises(ValidationError):
        model.model_validate(missing)
    with pytest.raises(ValidationError) as error:
        REPORT.validate_python(missing)
    assert error.value.errors()[0]["type"] == "union_tag_not_found"
    assert "role" not in missing  # No inferred or injected role.


@pytest.mark.parametrize("factory", [meta_report, text_report])
def test_report_discriminator_roundtrip_and_unknown_role_are_strict(factory):
    payload = factory()
    accepted = REPORT.validate_json(json.dumps(payload))
    assert accepted.role == payload["role"]
    with pytest.raises(ValidationError):
        REPORT.validate_python({**payload, "role": "lead"})


@pytest.mark.parametrize("position", [0, 1])
def test_valid_report_for_wrong_delegated_task_is_still_rejected(position):
    payload = text_report() if position == 0 else meta_report()
    # Matching the supplied IDs cannot grant permission to switch the role.
    task = tasks()[position]
    payload.update(request_id=task.request_id, subtask_id=task.subtask_id)
    with pytest.raises(ReportRejected, match="report_task_mismatch"):
        validate_report(task, payload)


@pytest.mark.parametrize(
    "field,value",
    [
        ("title", "Invented title"),
        ("authors", ["Invented author"]),
        ("doi", "10.1234/invented"),
        ("paper_id", "invented-id"),
    ],
)
def test_metadata_cannot_rewrite_observed_paper(field, value):
    raw = meta_report()
    raw["papers"][0][field] = value
    with pytest.raises(ReportRejected, match="not_observed"):
        validate_report(tasks()[0], raw, metadata=(paper(),))


def test_metadata_missing_snapshots_role_scope_and_limit():
    with pytest.raises(ReportRejected, match="not_observed"):
        validate_report(tasks()[0], meta_report())
    with pytest.raises(ReportRejected, match="role_scope"):
        validate_report(
            tasks()[0], meta_report(), metadata=(paper(),), fulltext=(evidence(),)
        )
    raw = meta_report()
    other = paper().model_copy(update={"paper_id": "another"})
    raw["papers"].append(other.model_dump(mode="json"))
    with pytest.raises(ReportRejected, match="paper_limit"):
        validate_report(
            tasks()[0].model_copy(update={"max_papers": 1}),
            raw,
            metadata=(paper(), other),
        )


def test_fulltext_report_keeps_exact_snapshot_page_and_quote():
    raw = text_report()
    report = validate_report(tasks()[1], raw, fulltext=(evidence(),))
    assert (
        isinstance(report, FullTextReport) and report.scope == "local_pdf_chunks_only"
    )
    ref = raw["answer"]["claims"][0]["citations"][0]
    ref.pop("quote")
    ref["quote_index"] = 0
    assert (
        validate_report(tasks()[1], raw, fulltext=(evidence(),)).answer.status
        == "answered"
    )


@pytest.mark.parametrize(
    "case", ["duplicate_id", "missing_citation_id", "no_completed_papers"]
)
def test_report_internal_identity_consistency(case):
    raw = text_report()
    if case == "duplicate_id":
        raw["evidence_ids"] *= 2
    if case == "missing_citation_id":
        raw["evidence_ids"] = []
    if case == "no_completed_papers":
        raw = {**meta_report(), "papers": []}
    with pytest.raises(ValidationError):
        validate_report(
            tasks()[0] if case == "no_completed_papers" else tasks()[1], raw
        )


def test_guarded_subprocess_preview_does_not_read_config_or_execute_agents(tmp_path):
    root = Path(__file__).resolve().parents[2]
    output = tmp_path / "native-preview.json"
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "researchflow.tests.collaboration_preview_probe",
            "--output",
            str(output),
        ],
        cwd=root,
        capture_output=True,
        encoding="utf-8",
        timeout=45,
    )
    assert result.returncode == 0, result.stderr
    preview = json.loads(output.read_bytes())
    assert preview["guard_attempts"] == {
        "protected_file_attempts": 0,
        "network_attempts": 0,
    }
    assert (
        preview["native_delegations"]
        == preview["model_requests"]
        == preview["mcp_tool_calls"]
        == 0
    )
    assert not preview["production_installed"]
    assert set(preview["native_policy_preview"]) == {LITERATURE, FULLTEXT}


@pytest.mark.parametrize(
    "changes,code",
    [
        ({"library_id": "other"}, "library_scope"),
        ({"request_id": "other"}, "task_mismatch"),
        ({"subtask_id": "other"}, "task_mismatch"),
    ],
)
def test_fulltext_report_task_binding(changes, code):
    with pytest.raises(ReportRejected, match=code):
        validate_report(
            tasks()[1], {**text_report(), **changes}, fulltext=(evidence(),)
        )


@pytest.mark.parametrize(
    "filters",
    [
        {"document_id": "f" * 64},
        {"document_revision": "f" * 64},
        {"page_number": 999},
    ],
)
def test_fulltext_cannot_return_outside_task_filter(filters):
    with pytest.raises(ReportRejected, match="evidence_scope"):
        validate_report(
            tasks()[1].model_copy(update=filters), text_report(), fulltext=(evidence(),)
        )


@pytest.mark.parametrize(
    "case,code",
    [
        ("unseen", "not_observed"),
        ("page", "citation_page"),
        ("quote", "citation_quote"),
        ("index", "quote_index"),
        ("ambiguous", "ambiguous"),
        ("metadata", "library_scope"),
    ],
)
def test_fulltext_observation_and_citation_failures(case, code):
    raw = text_report()
    snapshot = (evidence(),)
    if case == "unseen":
        snapshot = ()
    if case == "ambiguous":
        snapshot *= 2
    ref = raw["answer"]["claims"][0]["citations"][0]
    if case == "page":
        ref["page_number"] = 999
    if case == "quote":
        ref["quote"] = "this quotation is invented"
    if case == "index":
        ref.pop("quote")
        ref["quote_index"] = 7
    with pytest.raises(ReportRejected, match=code):
        validate_report(
            tasks()[1],
            raw,
            fulltext=snapshot,
            metadata=(paper(),) if case == "metadata" else (),
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"run_id": "invented-run"},
        {"claim_support_verified": True},
        {"status": "failed"},
        {"scope": "online_metadata_only"},
        {"reason": "completed cannot carry a gap"},
    ],
)
def test_model_cannot_self_certify_execution_or_change_scope(changes):
    with pytest.raises(ValidationError):
        validate_report(
            tasks()[1], {**text_report(), **changes}, fulltext=(evidence(),)
        )


def test_insufficient_and_partial_are_explicit_without_fake_success():
    meta = {
        **meta_report(),
        "status": "insufficient_evidence",
        "reason": "本轮无所需题录。",
        "papers": [],
    }
    assert validate_report(tasks()[0], meta).status == "insufficient_evidence"
    partial = {**meta_report(), "status": "partial", "reason": "只找到一条。"}
    assert validate_report(tasks()[0], partial, metadata=(paper(),)).status == "partial"
    text = {
        **text_report(),
        "status": "insufficient_evidence",
        "reason": "本轮未找到价格。",
        "evidence_ids": [],
        "answer": {
            "status": "insufficient_evidence",
            "reason": "本轮证据不足。",
            "claims": [],
        },
    }
    assert validate_report(tasks()[1], text).status == "insufficient_evidence"
    with pytest.raises(ReportRejected, match="size_limit"):
        validate_report(tasks()[0], {"oversized": "x" * 128001})


def test_native_profiles_registry_resolution_and_fresh_copies():
    from deerflow.subagents.registry import get_subagent_config

    profiles = build_profiles()
    assert profiles.lead.allowed_subagents == [LITERATURE, FULLTEXT]
    assert profiles.lead.mcp_plugins is None and profiles.lead.skills == []
    assert profiles.subagents.max_total_per_run == 2
    for name in (LITERATURE, FULLTEXT):
        config = get_subagent_config(name, app_config=profiles.subagents)
        assert config.tools == list(ROLE_TOOLS[name]) and config.skills == []
        assert config.model == "deepseek-flash" and config.max_turns == 4
        assert config.timeout_seconds == (120 if name == LITERATURE else 300)
    profiles.subagents.custom_agents[FULLTEXT].tools.append("bash")
    assert "bash" not in build_profiles().subagents.custom_agents[FULLTEXT].tools


def test_catalog_missing_and_duplicate_names_fail_before_assembly():
    tools = catalog()
    validate_catalog(tools)
    with pytest.raises(ValueError, match="missing_specialist"):
        validate_catalog(tools[1:])
    with pytest.raises(ValueError, match="ambiguous"):
        validate_catalog([*tools, tools[0]])


@pytest.mark.parametrize("name", [LITERATURE, FULLTEXT])
def test_real_native_executor_and_middleware_policy_isolate_specialists(name):
    from deerflow.agents.middlewares.tool_declarations import (
        DeclaredToolViewError,
        apply_declared_tool_policy,
        verify_subagent_tool_policy,
    )
    from deerflow.subagents.executor import SubagentExecutor
    from deerflow.subagents.registry import get_subagent_config

    profile = build_profiles()
    config = get_subagent_config(name, app_config=profile.subagents)
    inherited = catalog()
    executor = SubagentExecutor(config, inherited)
    assert {t.name for t in executor.tools} == set(ROLE_TOOLS[name])
    shared = SimpleNamespace(tools=inherited)
    before = copy.copy(shared.tools)
    view = apply_declared_tool_policy(
        [shared], allowed=config.tools, disallowed=config.disallowed_tools
    )
    assert shared.tools == before and view[0] is not shared
    assert {t.name for t in view[0].tools} == set(ROLE_TOOLS[name])
    verify_subagent_tool_policy(
        executor.tools, view, allowed=config.tools, disallowed=config.disallowed_tools
    )
    with pytest.raises(DeclaredToolViewError, match="bash"):
        verify_subagent_tool_policy(
            [*executor.tools, tool("bash")],
            view,
            allowed=config.tools,
            disallowed=config.disallowed_tools,
        )
    with pytest.raises(DeclaredToolViewError):
        verify_subagent_tool_policy(
            executor.tools,
            [shared],
            allowed=config.tools,
            disallowed=config.disallowed_tools,
        )


@pytest.mark.asyncio
async def test_sdk_session_discovery_isolated_across_concurrent_contexts():
    import asyncio
    from researchflow.collaboration.runtime import installed_session, build_interceptor

    ready = [asyncio.Event(), asyncio.Event()]

    async def run(index):
        session = SimpleNamespace(intercept=object())
        with installed_session(session):
            ready[index].set()
            await ready[1 - index].wait()
            assert build_interceptor() is session.intercept
            with pytest.raises(RuntimeError, match="already installed"):
                with installed_session(session):
                    pass
        with pytest.raises(RuntimeError, match="before discovery"):
            build_interceptor()

    await asyncio.gather(run(0), run(1))


def test_sdk_session_restored_after_exception():
    from researchflow.collaboration.runtime import installed_session, build_interceptor

    with pytest.raises(ValueError):
        with installed_session(SimpleNamespace(intercept=object())):
            raise ValueError("synthetic failure")
    with pytest.raises(RuntimeError, match="before discovery"):
        build_interceptor()


@pytest.mark.asyncio
async def test_cached_run_router_resolves_child_thread_scope_and_revokes_on_exit():
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    from researchflow.collaboration.sessions import RunScope, RunSessionRouter
    from researchflow.collaboration.control import ControlFailure

    router = RunSessionRouter()
    cached = router.intercept
    calls = []

    class Session:
        def __init__(self, label):
            self.label = label

        async def intercept(self, request, handler):
            calls.append(self.label)
            return self.label

    scopes = [
        RunScope("user-a", "thread", "run-a", "generation"),
        RunScope("user-b", "thread", "run-b", "generation"),
    ]
    requests = [
        SimpleNamespace(runtime=SimpleNamespace(context=vars(scope)))
        for scope in scopes
    ]
    with router.bind(scopes[0], Session("a")), router.bind(scopes[1], Session("b")):
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(asyncio.run, cached(req, None)) for req in requests]
            assert await asyncio.gather(*(asyncio.wrap_future(f) for f in futures)) == [
                "a",
                "b",
            ]
    assert sorted(calls) == ["a", "b"]
    for req in requests:
        with pytest.raises(ControlFailure, match="research_run_not_bound"):
            await cached(req, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field", ["user_id", "thread_id", "run_id", "thread_incarnation"]
)
async def test_run_router_rejects_wrong_or_missing_identity(field):
    from researchflow.collaboration.sessions import RunScope, RunSessionRouter
    from researchflow.collaboration.control import ControlFailure

    router = RunSessionRouter()
    scope = RunScope("user", "thread", "run", "generation")

    class Forbidden:
        async def intercept(self, *args):
            pytest.fail("wrong identity must never reach another session")

    with router.bind(scope, Forbidden()):
        for value in ["other", None]:
            context = {**vars(scope), field: value}
            with pytest.raises(ControlFailure):
                await router.intercept(
                    SimpleNamespace(runtime=SimpleNamespace(context=context)), None
                )


def test_run_router_duplicate_binding_and_exception_cleanup():
    from researchflow.collaboration.sessions import RunScope, RunSessionRouter
    from researchflow.collaboration.control import ControlFailure

    router = RunSessionRouter()
    scope = RunScope("user", "thread", "run", "generation")
    session = object()
    with pytest.raises(ValueError):
        with router.bind(scope, session):
            with pytest.raises(ControlFailure, match="already_bound"):
                with router.bind(scope, object()):
                    pass
            with pytest.raises(ControlFailure, match="already_bound"):
                with router.bind(
                    RunScope("user", "thread", "other", "generation"), session
                ):
                    pass
            raise ValueError("synthetic host failure")
    with router.bind(scope, session):
        pass


@pytest.mark.asyncio
async def test_run_binding_revoked_when_owner_task_is_cancelled():
    import asyncio
    from researchflow.collaboration.sessions import RunScope, RunSessionRouter
    from researchflow.collaboration.control import ControlFailure

    router = RunSessionRouter()
    scope = RunScope("user", "thread", "run", "generation")
    entered = asyncio.Event()

    async def owner():
        with router.bind(scope, object()):
            entered.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(owner())
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(ControlFailure, match="research_run_not_bound"):
        await router.intercept(
            SimpleNamespace(runtime=SimpleNamespace(context=vars(scope))), None
        )
