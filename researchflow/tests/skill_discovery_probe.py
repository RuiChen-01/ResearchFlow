"""Preview one project Skill using real DeerFlow discovery and fixture state."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SKILL_NAME = "researchflow-literature-research"
PACKAGE = ROOT / "skills/public" / SKILL_NAME


def install_preview_guards() -> dict[str, int]:
    """Block credentials/live state and network in this isolated child only."""
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    attempts = {"protected_file_attempts": 0, "network_attempts": 0}

    def audit(event: str, arguments: tuple[object, ...]) -> None:
        if event in {"socket.connect", "socket.getaddrinfo"}:
            attempts["network_attempts"] += 1
            raise RuntimeError("Skill preview forbids network access")
        if event != "open" or not arguments or not isinstance(arguments[0], (str, bytes)):
            return
        name = Path(os.fsdecode(arguments[0])).name.lower()
        if name in {".env", "config.yaml", "config.yml", "extensions_config.json", "_skill_states.json"} or name.startswith(".env."):
            attempts["protected_file_attempts"] += 1
            raise RuntimeError("Skill preview forbids protected runtime files")

    sys.addaudithook(audit)
    return attempts


def collect_evidence() -> dict[str, Any]:
    """Run native parsing, storage state filtering, catalog and metadata tool."""
    from deerflow.config.extensions_config import ExtensionsConfig
    from deerflow.config.skills_config import SkillsConfig
    from deerflow.constants import DEFAULT_SKILLS_CONTAINER_PATH
    from deerflow.skills.catalog import SkillCatalog
    from deerflow.skills.describe import build_skill_search_setup, get_skill_index_prompt_section
    from deerflow.skills.storage.local_skill_storage import LocalSkillStorage
    from deerflow.skills.types import SkillCategory
    from deerflow.skills.validation import _validate_skill_frontmatter

    skill_file = PACKAGE / "SKILL.md"
    valid, message, name = _validate_skill_frontmatter(PACKAGE)
    assert valid, message
    assert name == SKILL_NAME
    resources = [skill_file, PACKAGE / "references/research-workflow.md", PACKAGE / "references/citation-rules.md", PACKAGE / "templates/report.md"]
    for resource in resources:
        content = resource.read_text(encoding="utf-8-sig")
        assert not resource.is_symlink()
        assert sum(line.startswith("```") for line in content.splitlines()) % 2 == 0
        for target in re.findall(r"\]\(([^)]+)\)", content):
            if target.startswith(("http://", "https://", "#")):
                continue
            resolved = (resource.parent / target).resolve()
            assert resolved.is_relative_to(PACKAGE.resolve()) and resolved.is_file(), target

    class SelectedStorage(LocalSkillStorage):
        def _iter_skill_files(self):
            # Use the native walker; parse only our package, not personal skills.
            for category, category_root, candidate in super()._iter_skill_files():
                if candidate.resolve() == skill_file.resolve():
                    yield category, category_root, candidate

    skill_root = ROOT / "skills"
    assert SkillsConfig(path=str(skill_root)).get_skills_path() == skill_root
    storage = SelectedStorage(host_path=str(skill_root))
    states: dict[str, list[str]] = {}
    for label, configuration in {
        "default": ExtensionsConfig.model_validate({}),
        "enabled": ExtensionsConfig.model_validate({"skills": {SKILL_NAME: {"enabled": True}}}),
        "disabled": ExtensionsConfig.model_validate({"skills": {SKILL_NAME: {"enabled": False}}}),
    }.items():
        with patch.object(ExtensionsConfig, "from_file", return_value=configuration):
            listed = storage.load_skills(enabled_only=False)
            assert len(listed) == 1 and listed[0].category == SkillCategory.PUBLIC
            enabled = storage.load_skills(enabled_only=True)
            states[label] = [skill.name for skill in enabled]
    assert states == {"default": [SKILL_NAME], "enabled": [SKILL_NAME], "disabled": []}
    with patch.object(ExtensionsConfig, "from_file", side_effect=RuntimeError("Synthetic unavailable configuration")):
        assert storage.load_skills(enabled_only=True) == []
    states["config_failure"] = []
    with patch.object(ExtensionsConfig, "from_file", return_value=ExtensionsConfig.model_validate({"skills": {SKILL_NAME: {"enabled": True}}})):
        skill = storage.load_skills(enabled_only=True)[0]
    assert skill.allowed_tools is None and skill.required_secrets == ()
    catalog = SkillCatalog((skill,))
    assert [item.name for item in catalog.search(f"select:{SKILL_NAME}")] == [SKILL_NAME]
    assert [item.name for item in catalog.search("ResearchFlow")] == [SKILL_NAME]
    setup = build_skill_search_setup([skill], enabled=True)
    assert setup.skill_names == frozenset({SKILL_NAME}) and setup.describe_skill_tool is not None
    assert SKILL_NAME in get_skill_index_prompt_section(skill_names=setup.skill_names)
    command = setup.describe_skill_tool.invoke({"type": "tool_call", "name": "describe_skill", "id": "fixture-skill-discovery", "args": {"name": f"select:{SKILL_NAME}"}})
    metadata_message = command.update["messages"][0]
    container_path = skill.get_container_file_path(DEFAULT_SKILLS_CONTAINER_PATH)
    assert container_path in metadata_message.content
    assert metadata_message.tool_call_id == "fixture-skill-discovery"
    paths = (
        resources
        + [Path(__file__)]
        + [
            ROOT / "backend/packages/harness/deerflow/skills" / path
            for path in ("parser.py", "validation.py", "frontmatter.py", "catalog.py", "describe.py", "types.py", "storage/local_skill_storage.py", "storage/skill_storage.py", "storage/user_scoped_skill_storage.py")
        ]
    )
    return {
        "verification": "stage-3.1-isolated-skill-discovery",
        "upstream_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "skill": {
            "name": skill.name,
            "category": skill.category.value,
            "host_file": str(skill_file.relative_to(ROOT)),
            "default_container_file": container_path,
            "description": skill.description,
            "allowed_tools": skill.allowed_tools,
            "required_secrets_count": len(skill.required_secrets),
        },
        "fixture_enabled_states": states,
        "metadata_tool_message": {"name": metadata_message.name, "tool_call_id": metadata_message.tool_call_id, "content": metadata_message.content},
        "resources": [str(resource.relative_to(ROOT)) for resource in resources],
        "code_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        "scope": {
            "registry_selection": "target package only",
            "enabled_config": "in-memory fixtures",
            "deferred_discovery_setup": "enabled in isolated preview only",
            "live_gateway_updated": False,
            "runtime_enabled_state_checked": False,
            "metadata_tool_invocations": 1,
            "academic_tool_calls": 0,
            "arxiv_requests": 0,
            "model_requests": 0,
            "citation_verifier_executed": False,
            "real_agent_activation_verified": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.output.exists():
        parser.error("output already exists; choose a new filename")
    attempts = install_preview_guards()
    evidence = collect_evidence()
    assert attempts == {"protected_file_attempts": 0, "network_attempts": 0}, attempts
    evidence["guard_attempts"] = attempts
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("x", encoding="utf-8") as destination:
        json.dump(evidence, destination, ensure_ascii=False, indent=2)
        destination.write("\n")
    print(f"PASS: native discovery/state/catalog/metadata for {SKILL_NAME}; evidence: {arguments.output}")


if __name__ == "__main__":
    main()
