"""Scripted offline stdio protocol probe; no model decisions or live academic HTTP."""

import argparse
import asyncio
import json
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from researchflow.tests.stdio_fixture_server import FIXTURE_ID

ROOT = Path(__file__).resolve().parents[2]


async def _session(calls: list[tuple[str, dict]]) -> dict:
    params = StdioServerParameters(command=sys.executable, args=["-m", "researchflow.tests.recovery_fixture_server"], cwd=ROOT)
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as log:
        results = []
        async with asyncio.timeout(30):
            async with stdio_client(params, errlog=log) as (read, write):
                async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=10)) as session:
                    initialized = await session.initialize()
                    discovered = await session.list_tools()
                    assert {tool.name for tool in discovered.tools} == {"search_papers", "get_paper_details"}
                    for name, args in calls:
                        result = await session.call_tool(name, args)
                        text = "\n".join(block.text for block in result.content if block.type == "text")
                        code = json.loads(text[text.index("{") :])["code"] if result.isError else None
                        results.append({"tool": name, "arguments": args, "error_code": code, "result": result.model_dump(mode="json")})
        log.seek(0)
        stderr = log.read()
        closed = [json.loads(line.split("RECOVERY_CLOSED ", 1)[1]) for line in stderr.splitlines() if "RECOVERY_CLOSED " in line]
        assert len(closed) == 1
    return {"initialize": initialized.model_dump(mode="json"), "tools": discovered.model_dump(mode="json"), "calls": results, "closed_snapshot": closed[0], "stderr": stderr}


async def collect_probe() -> dict:
    """Observe real protocol results from four new isolated fixture processes."""
    recover = ("search_papers", {"query": "all:recovery-429", "limit": 1})
    timeout = ("search_papers", {"query": "all:recovery-timeout", "limit": 1})
    details = ("get_paper_details", {"paper_id": FIXTURE_ID})
    cases = {}
    for name, calls in {"R0_component_recovery": [recover], "R1_scripted_independent_task": [timeout, details], "provider_budget": [details] * 5, "http_budget": [timeout] * 3}.items():
        cases[name] = await _session(calls)
    assert [call["result"]["isError"] for call in cases["R0_component_recovery"]["calls"]] == [False]
    assert cases["R0_component_recovery"]["closed_snapshot"]["mock_http_attempts"] == 2
    assert [call["error_code"] for call in cases["R1_scripted_independent_task"]["calls"]] == ["timeout", None]
    assert cases["R1_scripted_independent_task"]["closed_snapshot"]["mock_http_attempts"] == 4
    assert cases["provider_budget"]["closed_snapshot"]["provider_calls"] == 4
    assert cases["provider_budget"]["closed_snapshot"]["provider_rejections"] == 1
    assert cases["provider_budget"]["calls"][-1]["error_code"] == "invalid_request"
    assert cases["http_budget"]["closed_snapshot"]["mock_http_attempts"] == 8
    assert cases["http_budget"]["closed_snapshot"]["http_rejections"] == 1
    assert cases["http_budget"]["calls"][-1]["error_code"] == "invalid_request"
    return {
        "kind": "scripted_offline_protocol_probe",
        "model_calls": 0,
        "real_academic_http_requests": 0,
        "agent_recovery_verified": False,
        "mcp_calls": sum(len(case["calls"]) for case in cases.values()),
        "mock_http_attempts": sum(case["closed_snapshot"]["mock_http_attempts"] for case in cases.values()),
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = asyncio.run(collect_probe())
    args.output.mkdir(exist_ok=False)
    (args.output / "protocol-evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: evidence[key] for key in ("kind", "mcp_calls", "mock_http_attempts", "model_calls", "agent_recovery_verified")}))


if __name__ == "__main__":
    main()
