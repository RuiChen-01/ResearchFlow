"""The live runner must reject accidental or malformed invocations before I/O."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("arguments", [["--trial", "valid"], ["--live", "--trial", "../invalid"]])
def test_live_probe_requires_explicit_valid_invocation(tmp_path, arguments):
    output = tmp_path / "must-not-be-created"
    result = subprocess.run(
        [sys.executable, "-m", "researchflow.tests.skill_live_probe", "--output", str(output), *arguments],
        input="",
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 2
    assert not output.exists()
