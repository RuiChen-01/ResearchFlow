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
