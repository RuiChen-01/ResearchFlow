"""Explicit opt-in arXiv MCP smoke check; never collected as an offline test."""

import argparse
import asyncio
import hashlib
import json
import sys
import tempfile
from datetime import timedelta
from importlib.metadata import version
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters

from researchflow.schemas import PaperDetailsResult, PaperSearchResult

ROOT = Path(__file__).resolve().parents[2]
QUERY = 'ti:"Attention Is All You Need"'


async def verify_live_mcp() -> dict[str, Any]:
    """Call the production server and preserve observed results, including errors."""
    from mcp.client.stdio import stdio_client

    parameters = StdioServerParameters(command=sys.executable, args=["-m", "researchflow.server"], cwd=ROOT)
    evidence: dict[str, Any] = {"verification": "stage-1.6-live-mcp", "query": QUERY, "limit": 3, "mock_transport": False, "model_requests": 0, "mcp_sdk_version": version("mcp"), "calls": [], "outcome": "not_started"}
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as errlog:
        try:
            async with asyncio.timeout(120):
                async with stdio_client(parameters, errlog=errlog) as (read, write):
                    async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=65)) as session:
                        async with asyncio.timeout(30):
                            initialized = await session.initialize()
                            tools = await session.list_tools()
                        evidence["initialize"] = initialized.model_dump(mode="json", exclude_none=True)
                        evidence["tool_names"] = sorted(tool.name for tool in tools.tools)
                        search = await session.call_tool("search_papers", {"query": QUERY, "limit": 3})
                        evidence["calls"].append({"tool": "search_papers", "result": search.model_dump(mode="json", exclude_none=True)})
                        if search.isError:
                            evidence["outcome"] = "search_tool_error"
                        else:
                            papers = PaperSearchResult.model_validate(search.structuredContent).data
                            if not papers:
                                evidence["outcome"] = "successful_empty_search"
                            else:
                                assert len(papers) <= 3
                                details = await session.call_tool("get_paper_details", {"paper_id": papers[0].paper_id})
                                evidence["calls"].append({"tool": "get_paper_details", "paper_id": papers[0].paper_id, "result": details.model_dump(mode="json", exclude_none=True)})
                                if details.isError:
                                    evidence["outcome"] = "details_tool_error"
                                else:
                                    paper = PaperDetailsResult.model_validate(details.structuredContent).data
                                    assert paper.paper_id == papers[0].paper_id
                                    assert paper.title == papers[0].title
                                    evidence["outcome"] = "success"
        except Exception as exc:
            evidence["outcome"] = "transport_or_validation_error"
            evidence["error_type"] = type(exc).__name__
    paths = ["researchflow/server.py", "researchflow/providers/arxiv.py", "researchflow/schemas.py", "researchflow/tests/live_mcp_probe.py"]
    evidence["code_sha256"] = {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in paths}
    return evidence


def main() -> None:
    """Require an explicit live flag and a new evidence filename before HTTP I/O."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if options.output.exists():
        parser.error("output already exists; choose a new evidence filename")
    evidence = asyncio.run(verify_live_mcp())
    options.output.parent.mkdir(parents=True, exist_ok=True)
    with options.output.open("x", encoding="utf-8") as destination:
        json.dump(evidence, destination, ensure_ascii=False, indent=2)
        destination.write("\n")
    print(f"Live MCP outcome: {evidence['outcome']}; tool calls: {len(evidence['calls'])}; evidence: {options.output}")
    raise SystemExit(0 if evidence["outcome"] == "success" else 1)


if __name__ == "__main__":
    main()
