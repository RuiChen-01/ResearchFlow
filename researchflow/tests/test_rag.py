"""Synthetic RAG tools, native LangChain loop and deterministic citation failures."""

import asyncio
from datetime import timedelta
import json
from pathlib import Path
import sys
import tempfile

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import pytest
from pydantic import ValidationError

from researchflow.retrieval.evidence import (
    EvidenceRequest,
    FullTextEvidence,
    LibrarySearchResult,
    LibraryTools,
    SearchLibraryRequest,
    evidence_id,
)
from researchflow.retrieval.qdrant import IndexFailure
from researchflow.retrieval.rag import (
    AnswerDraft,
    MCPGateway,
    RagBudget,
    RagFailure,
    run_dense_rag,
    run_agentic_rag,
    usage_summary,
    verify_draft,
)
from researchflow.tests.rag_stdio_fixture import FixtureIndex, embed
from researchflow.tests.test_embedding import chunk, profile


TEXT = "Synthetic evidence states that attention uses queries and keys."


def item():
    value = chunk(TEXT)
    return FullTextEvidence(
        evidence_id=evidence_id(value, profile()),
        profile_fingerprint=profile().fingerprint,
        chunk=value,
        score=0.5,
        method="dense_cosine",
    )


def draft(**ref_changes):
    citation = {
        "evidence_id": item().evidence_id,
        "page_number": 1,
        "quote": "attention uses queries and keys",
    }
    return {
        "status": "answered",
        "claims": [
            {
                "text": "合成片段讨论查询与键。",
                "citations": [{**citation, **ref_changes}],
            }
        ],
    }


class Gateway:
    def __init__(self):
        self.calls = []
        self.current = item()
        self.empty = False

    async def definitions(self):
        return [
            {
                "name": "search_library",
                "description": "Synthetic search",
                "inputSchema": SearchLibraryRequest.model_json_schema(),
            },
            {
                "name": "get_evidence",
                "description": "Synthetic evidence",
                "inputSchema": EvidenceRequest.model_json_schema(),
            },
        ]

    async def call(self, name, arguments):
        self.calls.append((name, arguments))
        if name == "search_library":
            return LibrarySearchResult(
                status="no_evidence" if self.empty else "found",
                library_id="fixture",
                evidence=() if self.empty else (self.current,),
            ).model_dump(mode="json")
        return self.current.model_dump(mode="json")


class ToolModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


def search_call(query="Synthetic attention"):
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_library",
                "args": {"library_id": "fixture", "query": query},
                "id": "call-1",
                "type": "tool_call",
            }
        ],
        usage_metadata={"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
    )


def followup(query="Synthetic queries and keys", **changes):
    message = search_call(query)
    message.tool_calls[0]["args"].update(
        retrieval_reason="首轮缺少查询与键关系的证据。", **changes
    )
    return message


def evidence_call():
    value = item()
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "get_evidence",
                "id": "get-1",
                "type": "tool_call",
                "args": {
                    "library_id": "fixture",
                    "evidence_id": value.evidence_id,
                    "document_id": value.chunk.document_id,
                    "document_revision": value.chunk.document_revision,
                    "chunk_id": value.chunk.chunk_id,
                },
            }
        ],
    )


@pytest.mark.asyncio
async def test_agentic_model_limit_is_executable():
    with pytest.raises(RagFailure, match="model_budget") as error:
        await run_agentic_rag(
            ToolModel(
                responses=[
                    search_call(),
                    evidence_call(),
                    followup(),
                    evidence_call(),
                    AIMessage(content=json.dumps(draft())),
                ]
            ),
            Gateway(),
            "x",
            library_id="fixture",
        )
    assert error.value.audit["model_calls"] == 4


@pytest.mark.asyncio
async def test_agentic_tool_limit_and_no_unknown_evidence_lookup():
    second = evidence_call()
    second.tool_calls = [{**second.tool_calls[0], "id": f"get-{i}"} for i in range(5)]
    with pytest.raises(RagFailure, match="tool_budget"):
        await run_agentic_rag(
            ToolModel(responses=[search_call(), second]),
            Gateway(),
            "x",
            library_id="fixture",
        )
    with pytest.raises(RagFailure, match="not_in_current_retrieval"):
        await run_agentic_rag(
            ToolModel(responses=[evidence_call()]), Gateway(), "x", library_id="fixture"
        )


@pytest.mark.asyncio
async def test_agentic_deadline_cancels_active_tool():
    cleaned = []

    class SlowGateway(Gateway):
        async def call(self, name, arguments):
            try:
                await asyncio.sleep(5)
            finally:
                cleaned.append(True)

    with pytest.raises(RagFailure, match="rag_timeout"):
        await run_agentic_rag(
            ToolModel(responses=[search_call()]),
            SlowGateway(),
            "x",
            library_id="fixture",
            seconds=0.1,
        )
    assert cleaned


@pytest.mark.asyncio
async def test_agentic_native_followup_records_gap_and_checks_current_citation():
    gateway = Gateway()
    result = await run_agentic_rag(
        ToolModel(
            responses=[
                search_call(),
                followup(),
                AIMessage(content=json.dumps(draft())),
            ]
        ),
        gateway,
        "synthetic",
        library_id="fixture",
    )
    assert result["search_calls"] == 2 and result["model_calls"] == 3
    assert result["adaptive_retrieval"] and result["validation_calls"] == 1
    assert result["events"][1]["retrieval_reason"]
    assert result["events"][1]["model_call"] == 2
    assert result["events"][1]["new_evidence_count"] == 0
    assert all("retrieval_reason" not in args for _, args in gateway.calls)


@pytest.mark.parametrize(
    "case,code",
    [
        ("third", "search_budget"),
        ("same", "must_change_search"),
        ("reason", "reason_required"),
        ("parallel", "requires_model_turn"),
        ("scope", "library_scope"),
        ("mode", "retrieval_mode_mismatch"),
    ],
)
@pytest.mark.asyncio
async def test_agentic_executable_followup_limits(case, code):
    second = followup()
    if case == "same":
        second = followup("  SYNTHETIC   attention  ")
    if case == "reason":
        second.tool_calls[0]["args"].pop("retrieval_reason")
    if case == "scope":
        second.tool_calls[0]["args"]["library_id"] = "other"
    if case == "mode":
        second.tool_calls[0]["args"]["mode"] = "hybrid"
    responses = [search_call(), second]
    if case == "third":
        responses.append(followup("third forbidden search"))
    if case == "parallel":
        first = search_call()
        first.tool_calls.append({**second.tool_calls[0], "id": "call-2"})
        responses = [first]
    gateway = Gateway()
    with pytest.raises(RagFailure, match=code):
        await run_agentic_rag(
            ToolModel(responses=responses), gateway, "synthetic", library_id="fixture"
        )
    assert len(gateway.calls) <= 2


@pytest.mark.asyncio
async def test_agentic_can_stop_after_one_search_with_insufficient_evidence():
    result = await run_agentic_rag(
        ToolModel(
            responses=[
                search_call(),
                AIMessage(
                    content=json.dumps(
                        {
                            "status": "insufficient_evidence",
                            "reason": "本轮片段没有所需事实。",
                            "claims": [],
                        }
                    )
                ),
            ]
        ),
        Gateway(),
        "unknown",
        library_id="fixture",
    )
    assert result["search_calls"] == 1 and result["status"] == "insufficient_evidence"


@pytest.mark.asyncio
async def test_agentic_context_budget_rejects_oversized_gateway_response():
    class HugeGateway(Gateway):
        async def call(self, name, arguments):
            return {"padding": "x" * 128001}

    with pytest.raises(RagFailure, match="response_budget"):
        await run_agentic_rag(
            ToolModel(responses=[search_call()]),
            HugeGateway(),
            "x",
            library_id="fixture",
        )


@pytest.mark.asyncio
async def test_dense_rejects_advanced_mode_and_unconfigured_tool_is_explicit():
    message = search_call()
    message.tool_calls[0]["args"]["mode"] = "reranked"
    with pytest.raises(RagFailure, match="dense_mode_required"):
        await run_dense_rag(
            ToolModel(responses=[message]), Gateway(), "x", library_id="fixture"
        )
    with pytest.raises(IndexFailure, match="mode_unavailable"):
        await LibraryTools("fixture", profile(), embed, FixtureIndex()).search_library(
            SearchLibraryRequest(library_id="fixture", query="x", mode="hybrid")
        )


@pytest.mark.parametrize(
    "raw",
    [
        {"query": " "},
        {"query": "x" * 1001},
        {"limit": True},
        {"limit": 6},
        {"page_number": 0},
        {"document_id": "../a"},
        {"extra": "value"},
        {"mode": "unknown"},
    ],
)
def test_search_input_bounds(raw):
    with pytest.raises(ValidationError):
        SearchLibraryRequest.model_validate(
            {"library_id": "fixture", "query": "x", **raw}
        )


@pytest.mark.asyncio
async def test_full_text_and_current_evidence_identity():
    tools = LibraryTools("fixture", profile(), embed, FixtureIndex())
    found = await tools.search_library(
        SearchLibraryRequest(library_id="fixture", query="attention")
    )
    evidence = found.evidence[0]
    assert evidence.chunk.text == TEXT and evidence.chunk.raw_text == TEXT
    assert evidence.chunk.page_number == 1 and not found.relevance_verified
    request = EvidenceRequest(
        library_id="fixture",
        evidence_id=evidence.evidence_id,
        document_id=evidence.chunk.document_id,
        document_revision=evidence.chunk.document_revision,
        chunk_id=evidence.chunk.chunk_id,
    )
    checked = await tools.get_evidence(request)
    assert checked.chunk == evidence.chunk and checked.score is None
    assert checked.method == "direct_lookup"
    with pytest.raises(IndexFailure, match="id_mismatch"):
        await tools.get_evidence(
            request.model_copy(update={"evidence_id": "ev_" + "f" * 64})
        )
    with pytest.raises(IndexFailure, match="not_current"):
        await tools.get_evidence(request.model_copy(update={"chunk_id": "f" * 64}))
    with pytest.raises(IndexFailure, match="not_allowed"):
        await tools.search_library(
            SearchLibraryRequest(library_id="other", query="attention")
        )
    assert (
        await tools.search_library(
            SearchLibraryRequest(
                library_id="fixture", query="attention", document_id="f" * 64
            )
        )
    ).status == "no_evidence"


@pytest.mark.asyncio
async def test_embedding_failure_timeout_and_whole_chunk_context_budget():
    async def failure(text):
        raise TimeoutError

    with pytest.raises(IndexFailure, match="tool_timeout"):
        await LibraryTools(
            "fixture", profile(), failure, FixtureIndex()
        ).search_library(SearchLibraryRequest(library_id="fixture", query="x"))
    with pytest.raises(IndexFailure, match="context_budget"):
        await LibraryTools(
            "fixture", profile(), embed, FixtureIndex(), max_context_chars=3
        ).search_library(SearchLibraryRequest(library_id="fixture", query="x"))

    async def cancel(text):
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await LibraryTools("fixture", profile(), cancel, FixtureIndex()).search_library(
            SearchLibraryRequest(library_id="fixture", query="x")
        )


@pytest.mark.parametrize(
    "changes,code",
    [
        ({"page_number": 2}, "wrong_page"),
        ({"quote": "this quote is fabricated"}, "quote_mismatch"),
        ({"evidence_id": "ev_" + "f" * 64}, "not_retrieved"),
    ],
)
@pytest.mark.asyncio
async def test_invalid_citations_fail(changes, code):
    with pytest.raises(RagFailure, match=code):
        await verify_draft(
            AnswerDraft.model_validate(draft(**changes)),
            {item().evidence_id: item()},
            Gateway(),
            RagBudget(),
        )


@pytest.mark.asyncio
async def test_citation_current_chunk_cannot_change():
    gateway = Gateway()
    changed = chunk("changed evidence")
    gateway.current = FullTextEvidence.model_validate(
        {
            **item().model_dump(),
            "chunk": changed.model_dump(),
            "evidence_id": evidence_id(changed, profile()),
        }
    )
    with pytest.raises(RagFailure, match="evidence_changed"):
        await verify_draft(
            AnswerDraft.model_validate(draft()),
            {item().evidence_id: item()},
            gateway,
            RagBudget(),
        )


@pytest.mark.asyncio
async def test_native_agent_calls_tool_and_structural_checker():
    gateway = Gateway()
    model = ToolModel(
        responses=[
            search_call(),
            AIMessage(
                content=json.dumps(draft()),
                usage_metadata={
                    "input_tokens": 3,
                    "output_tokens": 4,
                    "total_tokens": 7,
                },
            ),
        ]
    )
    result = await run_dense_rag(model, gateway, "合成查询", library_id="fixture")
    assert result["status"] == "answered" and result["citation_structure_checked"]
    assert not result["claim_support_verified"]
    assert (
        result["model_calls"] == 2
        and result["search_calls"] == 1
        and result["tool_calls"] == 1
        and result["validation_calls"] == 1
    )
    assert result["usage"]["total_tokens"] == 10
    assert [name for name, _ in gateway.calls] == ["search_library", "get_evidence"]


@pytest.mark.asyncio
async def test_empty_evidence_produces_explicit_insufficient_result():
    gateway = Gateway()
    gateway.empty = True
    model = ToolModel(
        responses=[
            search_call(),
            AIMessage(
                content=json.dumps(
                    {
                        "status": "insufficient_evidence",
                        "claims": [],
                        "reason": "本轮检索没有证据。",
                    }
                )
            ),
        ]
    )
    result = await run_dense_rag(model, gateway, "未知问题", library_id="fixture")
    assert (
        result["status"] == "insufficient_evidence" and result["validation_calls"] == 0
    )
    assert result["usage"]["total_tokens"] is None


@pytest.mark.parametrize(
    "content,code", [(json.dumps(draft()), "retrieval_not_observed")]
)
@pytest.mark.asyncio
async def test_no_tool_call_cannot_pass_as_rag(content, code):
    with pytest.raises(RagFailure, match=code):
        await run_dense_rag(
            ToolModel(responses=[AIMessage(content=content)]),
            Gateway(),
            "query",
            library_id="fixture",
        )


@pytest.mark.asyncio
async def test_repeated_search_and_bad_json_fail_explicitly():
    with pytest.raises(RagFailure, match="search_budget"):
        await run_dense_rag(
            ToolModel(responses=[search_call(), search_call()]),
            Gateway(),
            "query",
            library_id="fixture",
        )
    with pytest.raises(RagFailure, match="answer_schema"):
        await run_dense_rag(
            ToolModel(
                responses=[search_call(), AIMessage(content="plain unsupported prose")]
            ),
            Gateway(),
            "query",
            library_id="fixture",
        )


def test_unknown_usage_remains_unknown():
    assert usage_summary([AIMessage(content="no usage")])["input_tokens"] is None


@pytest.mark.asyncio
async def test_real_stdio_protocol_with_synthetic_retrieval():
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-B", "-m", "researchflow.tests.rag_stdio_fixture"],
        cwd=Path(__file__).resolve().parents[2],
    )
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as stderr:
        async with asyncio.timeout(45):
            async with stdio_client(parameters, errlog=stderr) as (read, write):
                async with ClientSession(
                    read, write, read_timeout_seconds=timedelta(seconds=15)
                ) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                    assert {t.name for t in tools.tools} == {
                        "search_library",
                        "get_evidence",
                    }
                    assert all(
                        t.annotations.readOnlyHint and not t.annotations.openWorldHint
                        for t in tools.tools
                    )
                    gateway = MCPGateway(session)
                    assert len(await gateway.definitions()) == 2
                    found = await gateway.call(
                        "search_library",
                        {"library_id": "fixture", "query": "attention"},
                    )
                    evidence = found["evidence"][0]
                    checked = await gateway.call(
                        "get_evidence",
                        {
                            "library_id": "fixture",
                            "evidence_id": evidence["evidence_id"],
                            "document_id": evidence["chunk"]["document_id"],
                            "document_revision": evidence["chunk"]["document_revision"],
                            "chunk_id": evidence["chunk"]["chunk_id"],
                        },
                    )
                    assert checked["chunk"]["text"] == TEXT
                    for name, args in [
                        (
                            "search_library",
                            {"library_id": "fixture", "query": "x", "limit": True},
                        ),
                        (
                            "search_library",
                            {"library_id": "fixture", "query": "x", "extra": 1},
                        ),
                        ("search_library", {"library_id": "other", "query": "x"}),
                        (
                            "search_library",
                            {"library_id": "fixture", "query": "x", "mode": "hybrid"},
                        ),
                        ("not_registered", {}),
                    ]:
                        assert (await session.call_tool(name, args)).isError


@pytest.mark.asyncio
async def test_quote_index_uses_exact_current_source_span():
    from researchflow.retrieval.evidence import quote_candidates

    gateway = Gateway()
    gateway.current = FullTextEvidence.model_validate(
        {**item().model_dump(), "quote_candidates": quote_candidates(TEXT)}
    )
    value = draft()
    ref = value["claims"][0]["citations"][0]
    ref.pop("quote")
    ref["quote_index"] = 0
    await verify_draft(
        AnswerDraft.model_validate(value),
        {item().evidence_id: gateway.current},
        gateway,
        RagBudget(),
    )
    ref["quote_index"] = 7
    with pytest.raises(RagFailure, match="quote_index_mismatch"):
        await verify_draft(
            AnswerDraft.model_validate(value),
            {item().evidence_id: gateway.current},
            gateway,
            RagBudget(),
        )


def test_fabricated_candidates_or_identity_are_rejected():
    with pytest.raises(ValidationError):
        FullTextEvidence.model_validate(
            {**item().model_dump(), "quote_candidates": ["fabricated quotation"]}
        )
    with pytest.raises(ValidationError):
        FullTextEvidence.model_validate(
            {**item().model_dump(), "evidence_id": "ev_" + "f" * 64}
        )
