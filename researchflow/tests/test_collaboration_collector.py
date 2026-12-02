"""Synthetic collector policies/failures, no API keys, model or database calls."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from mcp.types import CallToolResult, TextContent

from researchflow.evaluation import collaboration_collector as collector
from researchflow.collaboration.control import ControlFailure
from researchflow.tests.test_embedding import profile
from researchflow.tests.test_rag_benchmark import dataset


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def inputs(tmp_path, **changes):
    metadata = tmp_path / "metadata.json"
    write(metadata, {"synthetic": True})
    data = dataset().model_dump(mode="json")
    data.update(
        metadata_snapshot_path=str(metadata),
        metadata_snapshot_sha256=collector._sha(metadata),
    )
    path = tmp_path / "dataset.json"
    write(path, data)
    hashes = {
        p.relative_to(collector.ROOT).as_posix(): collector._sha(p)
        for p in (collector.ROOT / "researchflow").rglob("*.py")
        if "tests" not in p.relative_to(collector.ROOT).parts
    }
    hashes["researchflow/retrieval/reranker_assets.json"] = collector._sha(
        collector.ROOT / "researchflow/retrieval/reranker_assets.json"
    )
    protocol = dict(
        schema_version=1,
        scope="connector_preflight_only",
        dataset_sha256=collector._sha(path),
        corpus_fingerprint=data["corpus_fingerprint"],
        metadata_snapshot_sha256=data["metadata_snapshot_sha256"],
        library_id=data["library_id"],
        library_root=str(tmp_path / "library"),
        index_root=str(tmp_path / "index"),
        embedding_profile=profile().model_dump(mode="json"),
        metadata_queries={f"C{i:02d}": "dpr OR fid" for i in range(1, 7)},
        model_profile="deepseek-flash",
        temperature=0,
        sdk_retries=0,
        max_output_tokens=3072,
        graph_seconds=480,
        attempt_seconds=600.0,
        cleanup_seconds=30.0,
        source_hashes=hashes,
    )
    protocol.update(changes)
    protocol_path = tmp_path / "protocol.json"
    write(protocol_path, protocol)
    return path, protocol_path


def test_comparison_binding_includes_asset_manifest_and_exact_case_policies(tmp_path):
    paths = inputs(tmp_path)
    data, p, _, _ = collector.load_comparison(*paths)
    assert p.library_id == data.library_id and p.metadata_queries["C05"] == "dpr OR fid"
    raw = json.loads(paths[1].read_bytes())
    del raw["source_hashes"]["researchflow/retrieval/reranker_assets.json"]
    write(paths[1], raw)
    with pytest.raises(ValueError, match="manifest binding"):
        collector.load_comparison(*paths)


@pytest.mark.parametrize(
    "changes",
    [
        {"dataset_sha256": "0" * 64},
        {"metadata_queries": {"C01": "dpr"}},
        {"attempt_seconds": 500.0, "cleanup_seconds": 30.0},
        {"model_profile": "another-model"},
    ],
)
def test_invalid_protocol_rejected_before_runtime(tmp_path, changes):
    with pytest.raises(ValueError):
        collector.load_comparison(*inputs(tmp_path, **changes))


def test_extensions_point_to_explicit_catalog_and_pdf_protocol(tmp_path):
    paths = inputs(tmp_path)
    data, _, _, _ = collector.load_comparison(*paths)
    ext = collector.extensions(data, paths[1], paths[0])
    args = ext["mcpServers"]["pdf_library"]["args"]
    assert args[2] == "researchflow.evaluation.collaboration_collector"
    assert args[args.index("--dataset") + 1] == str(paths[0])
    assert args[args.index("--protocol") + 1] == str(paths[1])
    assert (
        "researchflow.evaluation.frozen_catalog"
        in ext["mcpServers"]["academic"]["args"]
    )
    assert "api_key" not in json.dumps(ext)


def test_comparison_child_prompts_state_exact_report_and_status_contract():
    prompts = collector._comparison_role_prompts(
        {"metadata": "fixed metadata query", "fulltext": "fixed PDF query"}
    )
    literature = prompts["literature"]
    assert "恰好是一个JSON对象" in literature
    assert "禁止Markdown代码围栏、前后说明、尾随文本" in literature
    assert "claim_support_verified=false" in literature
    assert "partial要求papers非空且reason为非空字符串" in literature

    fulltext = prompts["fulltext"]
    assert "answer.status只能是answered/insufficient_evidence" in fulltext
    assert "partial要求answer.status=answered且reason为非空字符串" in fulltext
    assert (
        "insufficient_evidence要求answer.status=insufficient_evidence、claims=[]"
        in fulltext
    )
    assert "claim_support_verified=false" in fulltext
    assert "禁止Markdown代码围栏、前后说明、尾随文本" in fulltext


def test_stdio_extensions_forward_model_paths_without_credentials(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("RESEARCHFLOW_BGE_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("SYNTHETIC_API_KEY", "fixture-not-a-secret")
    paths = inputs(tmp_path)
    data, _, _, _ = collector.load_comparison(*paths)
    ext = collector.extensions(data, paths[1], paths[0])
    env = ext["mcpServers"]["pdf_library"]["env"]
    assert env["RESEARCHFLOW_BGE_MODEL_DIR"] == str(tmp_path / "models")
    assert env["HF_HOME"] == str(tmp_path / "cache")
    assert "SYNTHETIC_API_KEY" not in env


@pytest.mark.asyncio
async def test_catalog_session_accepts_two_papers_then_blocks_repeat(tmp_path):
    session = collector.CatalogComparisonSession(
        "fixture", "fixture", tmp_path, "fixed query", "single", "dpr OR fid"
    )
    assert session.boundary.tasks["single-metadata-lane"].max_papers == 2
    payload = {
        "source": "synthetic",
        "data": [
            {"source": "synthetic", "paper_id": f"fixture-{i}", "title": "Synthetic"}
            for i in range(2)
        ],
    }

    async def handler(request):
        return CallToolResult(
            content=[TextContent(type="text", text=json.dumps(payload))],
            structuredContent=payload,
        )

    request = SimpleNamespace(
        server_name="academic",
        name="search_papers",
        args={"query": "dpr OR fid", "limit": 2},
    )
    await session.intercept(request, handler)
    assert len(session.observations["single-metadata-lane"]["metadata"]) == 2
    with pytest.raises(ControlFailure, match="metadata_round_budget"):
        await session.intercept(request, handler)
    assert session.mcp_attempts == 2 and session.mcp_failures == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name,args",
    [
        ("get_paper_details", {"paper_id": "acl:N19-1423"}),
        ("search_papers", {"query": "changed", "limit": 2}),
        ("search_papers", {"query": "dpr OR fid", "limit": 1}),
        ("search_papers", {"query": "dpr OR fid", "limit": 2, "year_from": 2020}),
    ],
)
async def test_metadata_policy_blocks_changed_query_scope_and_unplanned_details(
    tmp_path, name, args
):
    session = collector.CatalogComparisonSession(
        "fixture", "fixture", tmp_path, "fixed", "single", "dpr OR fid"
    )

    async def forbidden(request):
        pytest.fail("policy must reject before handler")

    with pytest.raises(ControlFailure, match="fixed_metadata_policy"):
        await session.intercept(
            SimpleNamespace(server_name="academic", name=name, args=args), forbidden
        )


@pytest.mark.parametrize("name", ["search_library", "get_evidence"])
def test_evidence_view_preserves_citable_text_and_private_structured_source(name):
    from researchflow.tests.test_collaboration import evidence

    item = evidence().model_dump(mode="json")
    item["chunk"]["raw_text"] = "synthetic source mapping payload " * 1500
    payload = (
        {"status": "found", "library_id": "fixture", "evidence": [item]}
        if name == "search_library"
        else item
    )
    response = CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload))],
        structuredContent=payload,
    )
    original = response.model_dump_json()
    projected = collector._model_evidence_view(response, name)
    view = json.loads(projected.content[0].text)
    entry = view["evidence"][0]
    assert entry["text"] == item["chunk"]["text"]
    assert entry["page_number"] == item["chunk"]["page_number"]
    assert entry["evidence_id"] == item["evidence_id"]
    assert entry["quote_candidates"] == [
        {"quote_index": i, "quote": q} for i, q in enumerate(item["quote_candidates"])
    ]
    assert "raw_text" not in projected.content[0].text
    assert len(projected.content[0].text) < 28000
    assert projected.structuredContent == payload
    assert response.model_dump_json() == original


def test_empty_evidence_view_preserves_scope_and_warnings():
    payload = {
        "status": "no_evidence",
        "library_id": "fixture",
        "evidence": [],
        "warnings": ["synthetic scoped absence"],
        "relevance_verified": False,
    }
    response = CallToolResult(content=[], structuredContent=payload)
    view = json.loads(
        collector._model_evidence_view(response, "search_library").content[0].text
    )
    assert view["evidence"] == [] and view["status"] == "no_evidence"
    assert view["warnings"] == payload["warnings"]


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [1, 2, 3])
async def test_comparison_rejects_over_limit_child_without_rewriting_raw_report(
    tmp_path, count
):
    from langchain_core.messages import ToolMessage
    from langgraph.types import Command
    from researchflow.collaboration.native import FULLTEXT
    from researchflow.tests.test_collaboration import evidence, tasks, text_report

    session = collector.CatalogComparisonSession(
        "fixture-request", "fixture", tmp_path, "fixed", "multi", "bert"
    )
    session.boundary.admit("call", FULLTEXT, tasks()[1].model_dump_json())
    session.boundary.calls["call"]["total"] = 1
    item = evidence()
    session.observations["call"] = {
        "metadata": [],
        "fulltext": {item.evidence_id: item},
        "tool_failed": False,
    }
    raw = text_report()
    raw["answer"]["claims"] *= count
    original = json.dumps(raw)
    session.observe_native = lambda: None
    session.native["call"] = SimpleNamespace(
        task_id="synthetic",
        external_task_id="call",
        status=SimpleNamespace(value="completed"),
        result=original,
        error=None,
        ai_messages=[],
        token_usage_records=[],
    )
    await session.accept_native_return(
        "call",
        Command(
            update={
                "messages": [
                    ToolMessage(content="fixture", tool_call_id="call", name="task")
                ]
            }
        ),
    )
    outcome = session.outcomes["call"]
    assert outcome["status"] == ("completed" if count == 1 else "failed")
    assert outcome["code"] == (None if count == 1 else "answer_claim_limit")
    assert (
        json.loads((tmp_path / "child-synthetic.json").read_text(encoding="utf-8"))[
            "result"
        ]
        == original
    )


@pytest.mark.parametrize("variant", ["single", "multi"])
def test_comparison_answer_policy_applies_to_both_variants(tmp_path, variant):
    from researchflow.retrieval.rag import AnswerDraft
    from researchflow.tests.test_collaboration import text_report

    session = collector.CatalogComparisonSession(
        "fixture-request", "fixture", tmp_path, "fixed", variant, "bert"
    )
    raw = text_report()["answer"]
    raw["claims"] *= 2
    with pytest.raises(ControlFailure, match="answer_claim_limit"):
        session.validate_answer_policy(AnswerDraft.model_validate(raw))
    session.validate_answer_policy(
        AnswerDraft(status="insufficient_evidence", reason="Synthetic absence")
    )


def test_active_prompt_schema_narrows_claims_without_changing_shared_contract():
    from researchflow.collaboration.control import Synthesis, answer_policy_schema
    from researchflow.collaboration.contracts import FullTextReport

    for model in (Synthesis, FullTextReport):

        def limit(schema):
            return schema["$defs"]["AnswerDraft"]["properties"]["claims"]["maxItems"]

        assert limit(answer_policy_schema(model, 1)) == 1
        assert limit(model.model_json_schema()) == 3
        assert limit(answer_policy_schema(model, 3)) == 3
    prompts = collector._comparison_role_prompts(
        {"metadata": "bert", "fulltext": "BERT"}
    )
    embedded_schema = json.loads(prompts["fulltext"].split("schema：")[-1])
    assert limit(embedded_schema) == 1


class Pool:
    def __init__(self, fail=False):
        self.closed = False
        self.fail = fail

    async def close_all(self):
        self.closed = True
        if self.fail:
            raise RuntimeError("synthetic cleanup failure")


@pytest.mark.asyncio
async def test_model_free_preflight_cannot_be_misreported_as_agent_attempt(
    tmp_path, monkeypatch
):
    paths = inputs(tmp_path)
    pool = Pool()

    async def execute(
        data, protocol, dp, pp, case, variant, output, preflight, result, resources
    ):
        assert preflight
        resources["pool"] = pool
        result["final_bindings_verified"] = True

    monkeypatch.setattr(collector, "_execute", execute)
    result = await collector.collect_case(
        *paths, tmp_path / "preflight", "C05", "single", preflight=True
    )
    assert result["scope"] == "MCP_preflight_no_Agent" and result["record"] is None
    assert (
        result["status"] == "succeeded" and result["cleanup_completed"] and pool.closed
    )
    with pytest.raises(ValueError, match="scope"):
        await collector.collect_case(
            *paths, tmp_path / "forbidden", "C05", "single", preflight=False
        )


@pytest.mark.asyncio
async def test_failed_attempt_retains_unknown_usage_and_model_snapshots(
    tmp_path, monkeypatch
):
    paths = inputs(tmp_path, scope="six_case_single_multi")
    pool = Pool()

    async def execute(
        data, protocol, dp, pp, case, variant, output, preflight, result, resources
    ):
        resources["pool"] = pool
        write(output / "single-model-01.json", {"synthetic_completed_message": True})
        raise RuntimeError("synthetic runtime failure")

    monkeypatch.setattr(collector, "_execute", execute)
    out = tmp_path / "failed"
    result = await collector.collect_case(*paths, out, "C01", "single")
    assert (
        result["record"]["status"] == "failed"
        and result["record"]["total_tokens"] is None
    )
    assert (out / "single-model-01.json").exists() and result["cleanup_completed"]
    with pytest.raises(FileExistsError):
        await collector.collect_case(*paths, out, "C01", "single")


@pytest.mark.asyncio
async def test_cancel_propagates_after_saving_record_and_closing_pool(
    tmp_path, monkeypatch
):
    paths = inputs(tmp_path, scope="six_case_single_multi")
    pool = Pool()
    entered = asyncio.Event()

    async def execute(
        data, protocol, dp, pp, case, variant, output, preflight, result, resources
    ):
        resources["pool"] = pool
        entered.set()
        await asyncio.sleep(10)

    monkeypatch.setattr(collector, "_execute", execute)
    out = tmp_path / "cancelled"
    task = asyncio.create_task(collector.collect_case(*paths, out, "C01", "multi"))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    result = json.loads((out / "run.json").read_bytes())
    assert (
        pool.closed
        and result["status"] == "cancelled"
        and result["record"]["status"] == "failed"
    )


@pytest.mark.asyncio
async def test_cleanup_failure_is_distinct_from_success(tmp_path, monkeypatch):
    paths = inputs(tmp_path)
    pool = Pool(fail=True)

    async def execute(
        data, protocol, dp, pp, case, variant, output, preflight, result, resources
    ):
        resources["pool"] = pool
        result["final_bindings_verified"] = True

    monkeypatch.setattr(collector, "_execute", execute)
    result = await collector.collect_case(
        *paths, tmp_path / "bad-cleanup", "C05", "single", preflight=True
    )
    assert result["status"] == "failed_cleanup" and not result["cleanup_completed"]


@pytest.mark.asyncio
async def test_single_prompt_selects_catalog_without_legacy_arxiv_instruction(
    tmp_path, monkeypatch
):
    import deerflow.agents
    from researchflow.evaluation.benchmark_runtime import run_single

    captured = {}

    class Graph:
        async def ainvoke(self, *args, **kwargs):
            raise RuntimeError("synthetic stop before model call")

    def factory(*args, **kwargs):
        captured.update(kwargs)
        return Graph()

    monkeypatch.setattr(deerflow.agents, "create_deerflow_agent", factory)
    session = collector.CatalogComparisonSession(
        "fixture", "fixture", tmp_path, "fixed", "single", "bert"
    )
    with pytest.raises(RuntimeError):
        await run_single(
            None,
            None,
            [],
            session,
            "synthetic",
            run_id="run",
            thread_id="thread",
            incarnation="generation",
            metadata_query="bert",
        )
    assert (
        "academic_search_papers" in captured["system_prompt"]
        and "1706.03762v7" not in captured["system_prompt"]
    )
    assert "published_at" in captured["system_prompt"]
