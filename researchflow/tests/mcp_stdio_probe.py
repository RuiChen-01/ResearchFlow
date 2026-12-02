"""Runnable offline MCP Client probe; save actual, synthetic protocol evidence."""

import argparse
import asyncio
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from datetime import timedelta
from importlib.metadata import version
from pathlib import Path
from typing import Any, TextIO

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.version import SUPPORTED_PROTOCOL_VERSIONS
from mcp.types import CallToolResult, TextContent

from researchflow.reliability.errors import ErrorCode
from researchflow.research.dedup import deduplicate_papers
from researchflow.schemas import Paper, PaperDetailsResult, PaperSearchResult

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_ID = "2611.00001v1"
PRIVATE_MARKER = "FIXTURE_PRIVATE_INPUT"


async def _discover(session: ClientSession) -> dict[str, Any]:
    """Observe the negotiated protocol and schemas over actual MCP messages."""
    initialized = await session.initialize()
    assert initialized.protocolVersion in SUPPORTED_PROTOCOL_VERSIONS
    assert initialized.serverInfo.name == "ResearchFlow Academic"
    assert initialized.capabilities.tools is not None
    discovered = await session.list_tools()
    assert discovered.nextCursor is None
    tools = {tool.name: tool for tool in discovered.tools}
    assert set(tools) == {"search_papers", "get_paper_details"}
    assert set(tools["search_papers"].inputSchema["properties"]) == {"query", "limit", "year_from", "year_to"}
    assert tools["search_papers"].inputSchema["required"] == ["query"]
    assert tools["search_papers"].inputSchema["properties"]["limit"]["maximum"] == 50
    assert tools["get_paper_details"].inputSchema["required"] == ["paper_id"]
    assert all(tool.outputSchema is not None for tool in tools.values())
    return {"initialize": initialized.model_dump(mode="json", exclude_none=True), "tools": discovered.model_dump(mode="json", exclude_none=True)}


async def discover_production_entrypoint(errlog: TextIO) -> dict[str, Any]:
    """Discover the unchanged production entrypoint without calling arXiv."""
    parameters = StdioServerParameters(command=sys.executable, args=["-m", "researchflow.server"], cwd=ROOT)
    async with asyncio.timeout(30):
        async with stdio_client(parameters, errlog=errlog) as (read, write):
            async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=10)) as session:
                return await _discover(session)


def _record_tool_result(case_id: str, tool: str, result: CallToolResult, expected_error: ErrorCode | None) -> dict[str, Any]:
    """Validate the actual wire result without saving raw erroneous input."""
    assert all(isinstance(block, TextContent) for block in result.content)
    text = "\n".join(block.text for block in result.content)
    assert PRIVATE_MARKER not in result.model_dump_json(), case_id
    if expected_error is not None:
        assert result.isError is True, case_id
        assert result.structuredContent is None, case_id
        # FastMCP may prepend its own execution text to ToolError.
        payload = json.loads(text[text.index("{") :])
        assert payload["code"] == expected_error.value, case_id
        assert payload["source"] in {"arxiv", "academic_mcp"}, case_id
        assert payload["message"], case_id
        assert "data" not in payload, case_id
    else:
        assert result.isError is False, case_id
        assert json.loads(text) == result.structuredContent, case_id
        model = PaperDetailsResult if tool == "get_paper_details" else PaperSearchResult
        parsed = model.model_validate(result.structuredContent)
        assert parsed.source == "arxiv"
        papers = [parsed.data] if tool == "get_paper_details" else parsed.data
        if case_id in {"empty_success", "cache_empty_hit"}:
            assert papers == []
        else:
            expected_ids = {"dedup_title_collision": [FIXTURE_ID, "2611.00002v1"], "dedup_version_variants": [FIXTURE_ID, "2611.00001v2"]}.get(case_id, [FIXTURE_ID])
            assert [paper.paper_id for paper in papers] == expected_ids
            for paper in papers:
                assert paper.title == "Synthetic stdio fixture paper"
                assert paper.authors == ["Fixture Author"]
                assert paper.published_at.isoformat() == "2026-01-02"
                assert paper.doi is None
        if case_id in {"dedup_search", "dedup_cached_search"}:
            assert parsed.warnings == ["Removed 2 duplicate paper records; kept first-seen metadata."]
        if case_id == "dedup_title_collision":
            assert parsed.warnings == []
        if case_id == "dedup_version_variants":
            assert parsed.warnings == ["Kept 1 identifier/version candidate groups separate."]
    return {"case_id": case_id, "tool": tool, "result": result.model_dump(mode="json", exclude_none=True)}


async def verify_offline_stdio(errlog: TextIO) -> dict[str, Any]:
    """Exercise success/errors through the real stdio transport and SDK session."""
    parameters = StdioServerParameters(command=sys.executable, args=["-m", "researchflow.tests.stdio_fixture_server"], cwd=ROOT)
    cases: list[tuple[str, str, dict[str, Any], ErrorCode | None]] = [
        ("search_success", "search_papers", {"query": "all:fixture", "limit": 1}, None),
        ("details_success", "get_paper_details", {"paper_id": FIXTURE_ID}, None),
        ("empty_success", "search_papers", {"query": "all:fixture-empty"}, None),
        ("missing_query", "search_papers", {}, ErrorCode.INVALID_REQUEST),
        ("unknown_parameter", "search_papers", {"query": "all:fixture", "limti": PRIVATE_MARKER}, ErrorCode.INVALID_REQUEST),
        ("boolean_limit", "search_papers", {"query": "all:fixture", "limit": True}, ErrorCode.INVALID_REQUEST),
        ("string_limit", "search_papers", {"query": "all:fixture", "limit": "1"}, ErrorCode.INVALID_REQUEST),
        ("reversed_years", "search_papers", {"query": "all:fixture", "year_from": 2026, "year_to": 2020}, ErrorCode.INVALID_REQUEST),
        ("excessive_limit", "search_papers", {"query": "all:fixture", "limit": 51}, ErrorCode.INVALID_REQUEST),
        ("invalid_id", "get_paper_details", {"paper_id": "not-an-arxiv-id"}, ErrorCode.INVALID_REQUEST),
        ("missing_paper", "get_paper_details", {"paper_id": "2611.99999"}, ErrorCode.NOT_FOUND),
        ("http_401", "search_papers", {"query": "all:fixture-401"}, ErrorCode.AUTHENTICATION),
        ("http_403", "search_papers", {"query": "all:fixture-403"}, ErrorCode.PERMISSION_DENIED),
        ("http_404", "search_papers", {"query": "all:fixture-404"}, ErrorCode.HTTP_ERROR),
        ("http_408", "search_papers", {"query": "all:fixture-408"}, ErrorCode.TIMEOUT),
        ("http_429", "search_papers", {"query": "all:fixture-429"}, ErrorCode.RATE_LIMITED),
        ("http_500", "search_papers", {"query": "all:fixture-500"}, ErrorCode.SERVER_ERROR),
        ("http_timeout", "search_papers", {"query": "all:fixture-timeout"}, ErrorCode.TIMEOUT),
        ("connection_failure", "search_papers", {"query": "all:fixture-connection"}, ErrorCode.NETWORK_ERROR),
        ("malformed_atom", "search_papers", {"query": "all:fixture-malformed"}, ErrorCode.PARSE_ERROR),
        ("atom_error_entry", "search_papers", {"query": "all:fixture-api-error"}, ErrorCode.API_ERROR),
        ("second_page_failure", "search_papers", {"query": "all:fixture-page-failure", "limit": 2}, ErrorCode.SERVER_ERROR),
        ("unexpected_failure", "search_papers", {"query": "all:fixture-crash"}, ErrorCode.INTERNAL_ERROR),
        ("recover_429", "search_papers", {"query": "all:fixture-recover-429", "limit": 1}, None),
        ("recover_503", "search_papers", {"query": "all:fixture-recover-503", "limit": 1}, None),
        ("recover_connect_timeout", "search_papers", {"query": "all:fixture-recover-connect-timeout", "limit": 1}, None),
        ("unknown_tool", "unknown_fixture_tool", {}, ErrorCode.UNKNOWN_TOOL),
        ("success_after_errors", "search_papers", {"query": "all:fixture", "limit": 1}, None),
    ]
    observed: list[dict[str, Any]] = []
    async with asyncio.timeout(45):
        async with stdio_client(parameters, errlog=errlog) as (read, write):
            async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=10)) as session:
                discovery = await _discover(session)
                for case_id, tool, arguments, expected_error in cases:
                    result = await session.call_tool(tool, arguments)
                    observed.append(_record_tool_result(case_id, tool, result, expected_error))
                parallel = [("concurrent_search", "search_papers", {"query": "all:fixture-concurrent", "limit": 1}), ("concurrent_details", "get_paper_details", {"paper_id": "2611.00001"})]
                results = await asyncio.gather(*(session.call_tool(tool, arguments) for _, tool, arguments in parallel))
                for (case_id, tool, _), result in zip(parallel, results, strict=True):
                    observed.append(_record_tool_result(case_id, tool, result, None))
                cache_cases: list[tuple[str, str, dict[str, Any], ErrorCode | None]] = [
                    ("cache_search_hit", "search_papers", {"query": "all:fixture", "limit": 1}, None),
                    ("cache_details_hit", "get_paper_details", {"paper_id": FIXTURE_ID}, None),
                    ("cache_empty_hit", "search_papers", {"query": "all:fixture-empty"}, None),
                    ("missing_paper_again", "get_paper_details", {"paper_id": "2611.99999"}, ErrorCode.NOT_FOUND),
                    ("cache_failure_fallback", "search_papers", {"query": "all:fixture-cache-failure", "limit": 1}, None),
                    ("cache_failure_fallback_again", "search_papers", {"query": "all:fixture-cache-failure", "limit": 1}, None),
                    ("dedup_search", "search_papers", {"query": "all:fixture-dedup", "limit": 3}, None),
                    ("dedup_cached_search", "search_papers", {"query": "all:fixture-dedup", "limit": 3}, None),
                    ("dedup_title_collision", "search_papers", {"query": "all:fixture-dedup-titles", "limit": 2}, None),
                    ("dedup_version_variants", "search_papers", {"query": "all:fixture-dedup-versions", "limit": 2}, None),
                    ("cache_expiry_before", "search_papers", {"query": "all:fixture-cache-expiry", "limit": 1}, None),
                    ("cache_advance_clock", "search_papers", {"query": "all:fixture-cache-clock-advance", "limit": 1}, None),
                    ("cache_expiry_after", "search_papers", {"query": "all:fixture-cache-expiry", "limit": 1}, None),
                    ("cache_warm_before_cooldown", "search_papers", {"query": "all:fixture", "limit": 1}, None),
                ]
                for case_id, tool, arguments, expected_error in cache_cases:
                    result = await session.call_tool(tool, arguments)
                    observed.append(_record_tool_result(case_id, tool, result, expected_error))
                # Shared cooldown is persistent: finish the ordinary matrix first.
                result = await session.call_tool("search_papers", {"query": "all:fixture-long-retry-after"})
                observed.append(_record_tool_result("retry_after_over_budget", "search_papers", result, ErrorCode.RATE_LIMITED))
                result = await session.call_tool("search_papers", {"query": "all:fixture-uncached", "limit": 1})
                observed.append(_record_tool_result("cooldown_blocks_new_call", "search_papers", result, ErrorCode.TIMEOUT))
                result = await session.call_tool("search_papers", {"query": "all:fixture", "limit": 1})
                observed.append(_record_tool_result("cache_hit_during_cooldown", "search_papers", result, None))
    return {**discovery, "cases": observed}


def _collect_dedup_example() -> dict[str, Any]:
    """Exercise cross-source grouping with explicitly synthetic local records."""
    records = [
        Paper(source="fixture_catalog_a", paper_id="synthetic-a", title="Synthetic identity fixture", doi="doi:10.0000/Synthetic-Work"),
        Paper(source="arxiv", paper_id="2611.00003v1", title="Synthetic identity fixture", doi="https://doi.org/10.0000/synthetic-work"),
        Paper(source="fixture_catalog_b", paper_id="synthetic-b", title="Synthetic identity fixture", url="https://arxiv.org/abs/2611.00003v1"),
        Paper(source="fixture_catalog_c", paper_id="synthetic-c", title="Synthetic identity fixture", doi="10.0000/different-work"),
    ]
    report = deduplicate_papers(records)
    assert report.removed_count == 2 and len(report.groups) == 2
    assert report.groups[0].input_indices == [0, 1, 2]
    assert report.groups[0].matched_by == ["arxiv", "doi"]
    assert report.title_candidates == [[0, 1]] and report.issues == []
    assert [member.model_dump(mode="json") for group in report.groups for member in group.members] == [paper.model_dump(mode="json") for paper in records]
    return {"synthetic_metadata": True, "input": [paper.model_dump(mode="json") for paper in records], "removed_count": report.removed_count, "report": report.model_dump(mode="json")}


async def collect_evidence() -> dict[str, Any]:
    """Verify both entrypoints and bind the evidence to this code snapshot."""
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as errlog:
        production = await discover_production_entrypoint(errlog)
        offline = await verify_offline_stdio(errlog)
        errlog.flush()
        errlog.seek(0)
        diagnostics = errlog.read()
    assert PRIVATE_MARKER not in diagnostics
    provider_creations = diagnostics.count("FIXTURE_PROVIDER_CREATED")
    transport_request_counts = re.findall(r"FIXTURE_TRANSPORT_CLOSED requests=([0-9]+)$", diagnostics, re.MULTILINE)
    assert provider_creations == 1
    assert transport_request_counts == ["46"]
    concurrency_logs = re.findall(r"FIXTURE_CONCURRENCY max_active=([0-9]+) active_at_close=([0-9]+)$", diagnostics, re.MULTILINE)
    assert concurrency_logs == [("1", "0")]
    operation_logs = re.findall(r"FIXTURE_PROVIDER_OPERATIONS max_active=([0-9]+) active_at_close=([0-9]+)$", diagnostics, re.MULTILINE)
    assert operation_logs == [("2", "0")]
    starts_logs = re.findall(r"FIXTURE_RETRY_STARTS (.+)$", diagnostics, re.MULTILINE)
    assert len(starts_logs) == 1
    starts = json.loads(starts_logs[0])
    expected_attempts = {
        "http_401": 1,
        "http_429": 3,
        "http_500": 3,
        "timeout": 3,
        "connection": 3,
        "second_page_failure": 4,
        "recover_429": 2,
        "recover_503": 2,
        "recover_connect_timeout": 2,
        "retry_after_over_budget": 1,
        "cache_expiry": 2,
        "cache_clock_advance": 1,
        "cache_failure": 2,
        "dedup_duplicates": 1,
        "dedup_titles": 1,
        "dedup_versions": 1,
    }
    assert {case: len(times) for case, times in starts.items()} == expected_attempts
    for case in ("recover_429", "recover_503"):
        assert starts[case][1] - starts[case][0] >= 5.0
    assert starts["recover_connect_timeout"][1] - starts["recover_connect_timeout"][0] >= 3.0
    assert starts["cache_expiry"][1] - starts["cache_expiry"][0] >= 300.0
    cache_logs = re.findall(r"FIXTURE_CACHE_COUNTS (.+)$", diagnostics, re.MULTILINE)
    assert len(cache_logs) == 1
    cache_counts = json.loads(cache_logs[0])
    assert cache_counts == {"hits": 6, "misses": 32, "read_failures": 2, "writes": 15, "write_failures": 2}
    paths = [
        "researchflow/server.py",
        "researchflow/providers/arxiv.py",
        "researchflow/providers/cached.py",
        "researchflow/providers/deduplicated.py",
        "researchflow/research/identifiers.py",
        "researchflow/research/dedup.py",
        "researchflow/schemas.py",
        "researchflow/reliability/errors.py",
        "researchflow/reliability/retry.py",
        "researchflow/reliability/concurrency.py",
        "researchflow/reliability/cache.py",
        "researchflow/tests/stdio_fixture_server.py",
        "researchflow/tests/mcp_stdio_probe.py",
    ]
    return {
        "verification": "stage-2.5-offline-mcp-dedup",
        "transport": "stdio subprocess",
        "mcp_sdk_version": version("mcp"),
        "python_version": sys.version.split()[0],
        "upstream_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "code_sha256": {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in paths},
        "scope": {
            "real_mcp_client_and_server": True,
            "real_arxiv_http_requests": 0,
            "model_requests": 0,
            "synthetic_paper_metadata": True,
            "fixture_http_pacing_disabled": True,
            "retry_waits_use_virtual_time": True,
            "retry_jitter_deterministic_fixture": True,
            "concurrent_tool_batch_size": 2,
            "fixture_provider_entry_barrier": True,
            "cache_ttl_uses_virtual_time": True,
            "cache_backend_faults_injected": True,
            "synthetic_multi_source_dedup": True,
        },
        "production_discovery": production,
        "offline_fixture": offline,
        "fixture_lifecycle": {
            "provider_creations": provider_creations,
            "mock_http_requests": int(transport_request_counts[0]),
            "transport_closed": len(transport_request_counts) == 1,
            "max_active_http_handlers": int(concurrency_logs[0][0]),
            "active_http_handlers_at_close": int(concurrency_logs[0][1]),
            "max_active_provider_operations": int(operation_logs[0][0]),
            "active_provider_operations_at_close": int(operation_logs[0][1]),
        },
        "fixture_retry_starts_virtual_seconds": starts,
        "fixture_cache_counts": cache_counts,
        "offline_dedup_example": _collect_dedup_example(),
        "stderr": diagnostics.splitlines(),
    }


def main() -> None:
    """Save this run's observed results; refuse to overwrite existing evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.output.exists():
        parser.error("output already exists; choose a new evidence filename")
    evidence = asyncio.run(collect_evidence())
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("x", encoding="utf-8") as destination:
        json.dump(evidence, destination, ensure_ascii=False, indent=2)
        destination.write("\n")
    print(f"PASS: production discovery and {len(evidence['offline_fixture']['cases'])} offline MCP calls; evidence: {arguments.output}")


if __name__ == "__main__":
    main()
