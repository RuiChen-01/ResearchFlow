"""Protocol integration over real stdio; HTTP alone uses synthetic fixtures."""

import asyncio

from researchflow.tests.mcp_stdio_probe import collect_evidence


def test_mcp_client_discovers_and_calls_stdio_server_with_offline_http() -> None:
    evidence = asyncio.run(collect_evidence())
    assert evidence["scope"]["synthetic_paper_metadata"] is True
    assert len(evidence["offline_fixture"]["cases"]) == 47
    assert sum(case["result"]["isError"] for case in evidence["offline_fixture"]["cases"]) == 24
