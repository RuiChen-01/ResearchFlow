"""Run the real Skill discovery preview in a guarded, isolated process."""

import json
import subprocess
import sys
from pathlib import Path


def test_project_skill_is_discovered_with_fixture_states_and_metadata(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    output = tmp_path / "skill-preview.json"
    result = subprocess.run([sys.executable, "-m", "researchflow.tests.skill_discovery_probe", "--output", str(output)], capture_output=True, text=True, encoding="utf-8", cwd=root, timeout=30)
    assert result.returncode == 0, result.stderr
    evidence = json.loads(output.read_text(encoding="utf-8"))
    name = "researchflow-literature-research"
    assert evidence["fixture_enabled_states"] == {"default": [name], "enabled": [name], "disabled": [], "config_failure": []}
    assert evidence["guard_attempts"] == {"protected_file_attempts": 0, "network_attempts": 0}
    assert evidence["skill"]["category"] == "public"
    assert evidence["scope"]["academic_tool_calls"] == evidence["scope"]["model_requests"] == 0
    assert evidence["metadata_tool_message"]["tool_call_id"] == "fixture-skill-discovery"
