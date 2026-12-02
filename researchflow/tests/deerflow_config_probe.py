"""Validate the disabled Windows example through DeerFlow models and its adapter."""

import argparse
import asyncio
import hashlib
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "researchflow/config/academic.windows.example.json"


def _deny_runtime_config_access(event: str, arguments: tuple[object, ...]) -> None:
    """Keep this isolated diagnostic away from credentials and live configuration."""
    if event != "open" or not arguments or not isinstance(arguments[0], str):
        return
    name = Path(arguments[0]).name.lower()
    if name in {".env", "config.yaml", "extensions_config.json"} or name.startswith(".env."):
        raise RuntimeError("Config preview attempted to access a protected runtime file")


async def check_example() -> dict[str, Any]:
    """Enable only an in-memory copy and discover names, without tool execution."""
    from langchain_mcp_adapters.client import MultiServerMCPClient

    from deerflow.config.extensions_config import ExtensionsConfig
    from deerflow.mcp.client import build_servers_config

    raw = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    assert set(raw) == {"mcpServers"}
    assert set(raw["mcpServers"]) == {"academic"}
    candidate = ExtensionsConfig.model_validate(raw)
    server = candidate.mcp_servers["academic"]
    assert server.enabled is False
    assert build_servers_config(candidate) == {}
    assert server.type == "stdio"
    assert server.tool_name_prefix is True
    assert server.tool_call_timeout == 60
    assert server.session_init_timeout == 60
    assert Path(server.command).is_file()
    assert Path(server.cwd).resolve() == ROOT
    assert server.args == ["-m", "researchflow.server"]
    assert server.env == server.headers == {}
    candidate.mcp_servers["academic"] = server.model_copy(update={"enabled": True})
    connections = build_servers_config(candidate)
    client = MultiServerMCPClient(connections, tool_name_prefix=server.tool_name_prefix)
    # The local Gateway launcher starts in backend/. Check from that directory.
    original_directory = Path.cwd()
    try:
        os.chdir(ROOT / "backend")
        async with asyncio.timeout(server.session_init_timeout):
            tools = await client.get_tools(server_name="academic")
    finally:
        os.chdir(original_directory)
    names = sorted(tool.name for tool in tools)
    assert names == ["academic_get_paper_details", "academic_search_papers"]
    assert json.loads(EXAMPLE.read_text(encoding="utf-8"))["mcpServers"]["academic"]["enabled"] is False
    paths = [EXAMPLE, ROOT / "backend/packages/harness/deerflow/config/extensions_config.py", ROOT / "backend/packages/harness/deerflow/mcp/client.py", Path(__file__)]
    return {
        "verification": "stage-1.5-isolated-config-preview",
        "example": str(EXAMPLE.relative_to(ROOT)),
        "template_enabled": False,
        "in_memory_enabled_for_discovery": True,
        "effective_connection": connections["academic"],
        "gateway_working_directory_simulated": str(ROOT / "backend"),
        "effective_timeouts": {"session_init_timeout": server.session_init_timeout, "tool_call_timeout": server.tool_call_timeout},
        "tool_name_prefix": server.tool_name_prefix,
        "observed_bound_tool_names": names,
        "adapter_version": version("langchain-mcp-adapters"),
        "mcp_sdk_version": version("mcp"),
        "code_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        "scope": {"live_gateway_updated": False, "runtime_config_access_blocked": True, "tool_calls": 0, "arxiv_requests": 0, "model_requests": 0},
    }


def main() -> None:
    """Print the isolated result or save a new, non-overwriting evidence file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    if options.output is not None and options.output.exists():
        parser.error("output already exists; choose a new filename")
    # deerflow.config.__init__ imports app_config, which otherwise loads dotenv.
    # This switch affects this short-lived diagnostic only, not the Gateway.
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    sys.addaudithook(_deny_runtime_config_access)
    result = asyncio.run(check_example())
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if options.output is None:
        print(rendered, end="")
    else:
        options.output.parent.mkdir(parents=True, exist_ok=True)
        with options.output.open("x", encoding="utf-8") as destination:
            destination.write(rendered)
        print(f"PASS: disabled example validated; isolated discovery found {result['observed_bound_tool_names']}; evidence: {options.output}")


if __name__ == "__main__":
    main()
