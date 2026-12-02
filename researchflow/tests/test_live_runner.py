"""The live entry rejects accidental runs, and deadline failures are nonzero."""

import io
import subprocess
import sys
from pathlib import Path

import pytest

from researchflow.evaluation import live_runner

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("extra", [[], ["--live", "--case", "A01", "--case", "A01"]])
def test_cli_requires_explicit_live_and_distinct_cases(tmp_path, extra):
    output = tmp_path / "must-not-exist"
    result = subprocess.run([sys.executable, "-m", "researchflow.evaluation.live_runner", "--trial", "synthetic", "--output", str(output), *extra], cwd=ROOT, capture_output=True, text=True, timeout=15)
    assert result.returncode == 2
    assert not output.exists()


def test_native_success_after_deadline_is_not_cli_success(tmp_path, monkeypatch):
    async def fake_batch(output, trial, login, cases):
        return {"execution_successes": 1, "on_time_successes": 0, "attempted_jobs": 1}

    monkeypatch.setattr(live_runner, "run_batch", fake_batch)
    monkeypatch.setattr(sys, "stdin", io.StringIO("{}\n"))
    monkeypatch.setattr(sys, "argv", ["live_runner", "--live", "--trial", "synthetic", "--output", str(tmp_path / "result")])
    with pytest.raises(SystemExit) as result:
        live_runner.main()
    assert result.value.code == 1


@pytest.mark.parametrize("cases", [[], ["A01", "A01"], ["A99"]])
def test_programmatic_empty_or_unsupported_batch_is_refused_before_io(tmp_path, cases):
    import asyncio

    with pytest.raises(ValueError):
        asyncio.run(live_runner.run_batch(tmp_path / "must-not-exist", "synthetic", {}, cases))
    assert not (tmp_path / "must-not-exist").exists()
