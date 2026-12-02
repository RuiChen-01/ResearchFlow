"""Evaluation contracts: unknown/default-zero semantics and sanitized snapshots."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from researchflow.observability.records import project_run

ROOT = Path(__file__).resolve().parents[2]
COMMIT = "c9ecf577c4040f98b177f4248b7e1bfb92e2d6a7"


@pytest.fixture
def raw():
    return {"run_id": "run-1", "thread_id": "thread-1", "status": "success", "total_input_tokens": 0, "kwargs": {"private-sentinel": "never copy"}}


def project(raw):
    return project_run(raw, case_id="A03", variant="B0", repeat_index=0, commit=COMMIT)


def test_default_zero_does_not_become_verified_zero(raw):
    record = project(raw)
    assert record.reported_usage.total_input_tokens == 0
    assert record.input_tokens is record.cached_tokens is record.duration_ms is None
    assert record.config_hash is record.estimated_cost is record.task_completion is None
    assert record.reported_usage.total_output_tokens is None
    assert "private-sentinel" not in record.model_dump_json()
    assert len(record.source_payload_sha256) == 64


@pytest.mark.parametrize("status", ["pending", "running", "waiting_for_input", "success", "error", "timeout", "interrupted"])
def test_all_native_statuses_preserved(raw, status):
    raw["status"] = status
    record = project(raw)
    assert record.status == status
    assert record.task_completion is None


def test_host_assembly_and_trace_are_not_full_config_or_supplier_proof(raw):
    raw["metadata"] = {"deerflow_trace_id": "trace-1", "private-sentinel": True, "deerflow_assembly_evidence": {"run_id": "run-1", "thread_id": "thread-1", "model": "deepseek-flash", "version": "a" * 64}}
    record = project(raw)
    assert record.model_name == "deepseek-flash"
    assert record.model_name_source == "host_assembly"
    assert record.trace_id == "trace-1"
    assert record.assembly_version == "a" * 64
    assert record.config_hash is None
    assert "private-sentinel" not in record.model_dump_json()
    raw["metadata"]["deerflow_assembly_evidence"]["run_id"] = "different-run"
    with pytest.raises(ValueError):
        project(raw)


@pytest.mark.parametrize("value", [True, "123", -1, 1.5])
def test_native_counters_do_not_silently_coerce(raw, value):
    raw["total_input_tokens"] = value
    with pytest.raises(ValidationError):
        project(raw)


@pytest.mark.parametrize(
    "updates",
    [
        {"cached_tokens": 1},
        {"input_tokens": 1, "cached_tokens": 2},
        {"failed_tool_calls": 1},
        {"tool_calls": 0, "failed_tool_calls": 1},
        {"duration_ms": 1},
        {"estimated_cost": 0.2},
        {"currency": "USD"},
        {"estimated_cost": True, "currency": "USD", "pricing_source": "fixture"},
        {"citation_validity": 1.0},
        {"task_completion": 1.0},
        {"citation_validity": 1.2, "citation_method": "fixture"},
        {"task_completion": 1.0, "completion_method": " "},
        {"private-sentinel": "never accept unknown fields"},
    ],
)
def test_metric_relationships_require_valid_provenance(raw, updates):
    data = project(raw).model_dump()
    data.update(updates)
    with pytest.raises(ValidationError):
        type(project(raw)).model_validate(data)


def test_unknown_and_observed_zero_are_distinct_in_contract(raw):
    record = project(raw)
    data = record.model_dump()
    data.update(
        input_tokens=0,
        output_tokens=0,
        cached_tokens=0,
        tool_calls=0,
        failed_tool_calls=0,
        duration_ms=0,
        duration_boundary="client_submit_to_terminal_monotonic",
        estimated_cost=0.0,
        currency="USD",
        pricing_source="synthetic fixture, not live pricing",
    )
    parsed = type(record).model_validate(data)
    assert parsed.input_tokens == parsed.estimated_cost == 0
    assert parsed.retry_count is None


def test_hash_is_canonical_and_changes_with_native_evidence(raw):
    first = project(raw)
    assert project(dict(reversed(list(raw.items())))).source_payload_sha256 == first.source_payload_sha256
    raw["total_input_tokens"] = 1
    assert project(raw).source_payload_sha256 != first.source_payload_sha256


def test_cli_safe_failure_and_no_sensitive_export(raw, tmp_path):
    path = tmp_path / "run.json"
    command = [sys.executable, "-m", "researchflow.observability.records", "--run", str(path), "--case-id", "A03", "--variant", "B0", "--commit", COMMIT]
    for payload, expected in [(raw, 0), ([], 2), ({"private-sentinel": 1}, 2)]:
        path.write_text(json.dumps(payload), encoding="utf-8")
        process = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=15)
        assert process.returncode == expected
        assert "private-sentinel" not in process.stdout + process.stderr
        assert "Traceback" not in process.stderr


def test_real_archived_run_projection_preserves_identity_and_uncertainty():
    base = ROOT / "docs/researchflow/evidence/stage-3.4-live-2026-11-26-r2"
    if any(not (base / variant / "run.json").is_file() for variant in ("b0", "b1")):
        pytest.skip("Requires unpublished historical run archives.")
    for variant in ["b0", "b1"]:
        raw = json.loads((base / variant / "run.json").read_text(encoding="utf-8"))
        record = project_run(raw, case_id="A03", variant=variant, repeat_index=0, commit=COMMIT)
        assert record.run_id == raw["run_id"]
        assert record.reported_usage.total_input_tokens == raw["total_input_tokens"]
        assert record.input_tokens is record.duration_ms is record.retry_count is None
