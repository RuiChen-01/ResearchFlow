"""Isolated offline native-config preview with credential/live-state/network guards."""

import argparse
import hashlib
import json
from pathlib import Path

from researchflow.tests.skill_discovery_probe import install_preview_guards


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    attempts = install_preview_guards()

    from langchain_core.tools import StructuredTool
    from deerflow.agents.middlewares.tool_declarations import (
        apply_declared_tool_policy,
        verify_subagent_tool_policy,
    )
    from deerflow.subagents.executor import SubagentExecutor
    from deerflow.subagents.registry import get_subagent_config
    from researchflow.collaboration.contracts import (
        DelegationPlan,
        LiteratureReport,
        FullTextReport,
    )
    from researchflow.collaboration.native import (
        ROLE_TOOLS,
        build_profiles,
        validate_catalog,
    )

    def placeholder() -> str:
        """Synthetic catalog only; never execute this tool."""
        raise AssertionError("preview cannot execute a tool")

    catalog = [
        StructuredTool.from_function(placeholder, name=name)
        for name in (
            *(n for group in ROLE_TOOLS.values() for n in group),
            "task",
            "bash",
            "web_search",
        )
    ]
    validate_catalog(catalog)
    profiles = build_profiles()
    results = {}
    for name in ROLE_TOOLS:
        config = get_subagent_config(name, app_config=profiles.subagents)
        executor = SubagentExecutor(config, catalog)
        middlewares = apply_declared_tool_policy(
            [], allowed=config.tools, disallowed=config.disallowed_tools
        )
        verify_subagent_tool_policy(
            executor.tools,
            middlewares,
            allowed=config.tools,
            disallowed=config.disallowed_tools,
        )
        results[name] = {
            "native_registry_resolved": True,
            "assembled_explicit_tool_names": [t.name for t in executor.tools],
            "timeout_seconds": config.timeout_seconds,
            "max_turns": config.max_turns,
            "model": config.model,
            "skills": config.skills,
        }
    root = Path(__file__).resolve().parents[2]
    native_paths = [
        "backend/packages/harness/deerflow/subagents/config.py",
        "backend/packages/harness/deerflow/subagents/registry.py",
        "backend/packages/harness/deerflow/subagents/executor.py",
        "backend/packages/harness/deerflow/tools/builtins/task_tool.py",
        "backend/packages/harness/deerflow/agents/middlewares/tool_declarations.py",
        "backend/packages/harness/deerflow/config/agents_config.py",
        "backend/packages/harness/deerflow/config/subagents_config.py",
    ]
    result = {
        "date": "2026-11-27",
        "scope": "real_native_registry_and_name_policy_with_synthetic_catalog_only",
        "live_configuration_read": False,
        "production_installed": False,
        "model_requests": 0,
        "mcp_tool_calls": 0,
        "native_delegations": 0,
        "tool_catalog": "synthetic named placeholders; never executed",
        "library_server_key": "pdf_library; proposed, not registered",
        "lead_agent_config": profiles.lead.model_dump(mode="json"),
        "lead_prompt": profiles.lead_prompt,
        "subagents_config_fragment": {
            "max_total_per_run": profiles.subagents.max_total_per_run,
            "custom_agents": {
                n: c.model_dump(mode="json")
                for n, c in profiles.subagents.custom_agents.items()
            },
        },
        "native_policy_preview": results,
        "guard_attempts": attempts,
        "input_schema": DelegationPlan.model_json_schema(),
        "report_schemas": {
            "literature": LiteratureReport.model_json_schema(),
            "fulltext": FullTextReport.model_json_schema(),
        },
        "native_source_hashes": {
            n: hashlib.sha256((root / n).read_bytes()).hexdigest() for n in native_paths
        },
    }
    assert attempts == {"protected_file_attempts": 0, "network_attempts": 0}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"roles": list(results), "guards": attempts, "native_delegations": 0}
        )
    )


if __name__ == "__main__":
    main()
