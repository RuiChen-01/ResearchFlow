"""Report/evidence/result binding and non-overwriting artifact evaluation."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from researchflow.research.publication import evaluate_report

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def inputs(tmp_path):
    fixture = json.loads((ROOT / "researchflow/tests/fixtures/citation-check.synthetic.json").read_text(encoding="utf-8"))
    evidence = tmp_path / "snapshot.json"
    draft = tmp_path / "draft.json"
    evidence.write_text(json.dumps({"evidence": fixture["evidence"]}), encoding="utf-8")
    draft.write_text(json.dumps({key: fixture[key] for key in ("body", "references")}), encoding="utf-8")
    return evidence, draft, tmp_path / "bundle"


def test_bundle_is_bound_to_checked_inputs(inputs):
    evidence, draft, output = inputs
    manifest = evaluate_report(evidence, draft, output)
    assert manifest["passed"]
    assert manifest["agent_execution_verified"] is False
    for name, digest in manifest["sha256"].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == digest
    checked = json.loads((output / "report-input.json").read_text(encoding="utf-8"))
    assert (output / "report.md").read_text(encoding="utf-8").startswith(checked["body"] + "\n\n## References")
    (output / "report.md").write_text("tampered", encoding="utf-8")
    assert hashlib.sha256((output / "report.md").read_bytes()).hexdigest() != manifest["sha256"]["report.md"]


def test_draft_cannot_replace_evidence(inputs):
    evidence, draft, output = inputs
    data = json.loads(draft.read_text())
    data["evidence"] = []
    draft.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        evaluate_report(evidence, draft, output)
    assert not output.exists()


def test_unknown_reference_preserved_as_failed_bundle(inputs):
    evidence, draft, output = inputs
    data = json.loads(draft.read_text())
    data["body"] += " Unknown [999]"
    draft.write_text(json.dumps(data))
    assert not evaluate_report(evidence, draft, output)["passed"]
    result = json.loads((output / "citation-check.json").read_text())
    assert "unknown_reference_number" in {item["code"] for item in result["findings"]}


def test_existing_output_is_not_overwritten(inputs):
    evidence, draft, output = inputs
    evaluate_report(evidence, draft, output)
    before = (output / "report.md").read_bytes()
    with pytest.raises(FileExistsError):
        evaluate_report(evidence, draft, output)
    assert before == (output / "report.md").read_bytes()


@pytest.mark.parametrize("broken", ["evidence", "draft"])
def test_invalid_json_leaves_no_output(inputs, broken):
    evidence, draft, output = inputs
    (evidence if broken == "evidence" else draft).write_text('{"private-sentinel":NaN}')
    with pytest.raises(ValueError):
        evaluate_report(evidence, draft, output)
    assert not output.exists()


def test_cli_exit_codes(inputs):
    evidence, draft, output = inputs
    command = [sys.executable, "-m", "researchflow.research.publication", "--evidence", str(evidence), "--draft", str(draft), "--output", str(output)]
    good = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=15)
    assert good.returncode == 0
    data = json.loads(draft.read_text())
    data["body"] += " [999]"
    draft.write_text(json.dumps(data))
    command[-1] = str(output.parent / "failed")
    bad = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=15)
    assert bad.returncode == 1
    command[-1] = str(output.parent / "invalid")
    draft.write_text('{"private-sentinel":1}')
    invalid = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=15)
    assert invalid.returncode == 2
    assert "private-sentinel" not in invalid.stdout + invalid.stderr
