"""Frozen case readiness is separate from actual Agent performance/human scoring."""

import asyncio
import io
import json
import socket
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from pydantic import ValidationError

from researchflow.evaluation.contracts import HumanReview, ReferenceReview, SmokeDataset
from researchflow.evaluation.runner import DEFAULT_DATASET, fault_probe, load_sources, run_readiness
from researchflow.providers import arxiv
from researchflow.research.publication import read_json

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def payload():
    return read_json(DEFAULT_DATASET)


@pytest.mark.parametrize("bad", ["missing_case", "duplicate_case", "wrong_order", "missing_anchor", "unknown_source", "wrong_source_role", "unknown_field", "fake_approval"])
def test_dataset_requires_six_distinct_explicitly_unapproved_cases(payload, bad):
    if bad == "missing_case":
        payload["cases"].pop()
    elif bad == "duplicate_case":
        payload["cases"][1] = payload["cases"][0]
    elif bad == "wrong_order":
        payload["cases"].reverse()
    elif bad == "missing_anchor":
        payload["cases"][0]["score_anchors"].pop("2")
    elif bad == "unknown_source":
        payload["cases"][0]["source_ids"] = ["missing"]
    elif bad == "wrong_source_role":
        payload["cases"][0]["source_ids"] = ["dmop"]
    elif bad == "unknown_field":
        payload["cases"][0]["agent_task_score"] = 2
    else:
        payload["cases"][0]["reference_review_status"] = "human_approved"
    with pytest.raises(ValidationError):
        SmokeDataset.model_validate(payload)


def test_source_hashes_are_pinned(payload, archived_sources):
    dataset = SmokeDataset.model_validate(payload)
    assert set(load_sources(dataset)) == {"attention", "dmop", "bad_draft", "faults"}
    dataset.sources["attention"].sha256 = "0" * 64
    with pytest.raises(ValueError):
        load_sources(dataset)


def test_source_path_escape_refused_before_open(payload):
    dataset = SmokeDataset.model_validate(payload)
    dataset.sources["attention"].path = "../../.env.json"
    with patch.object(Path, "open", side_effect=AssertionError("must reject before reading")):
        with pytest.raises(ValueError):
            load_sources(dataset)


def test_bounded_source_reads(payload):
    dataset = SmokeDataset.model_validate(payload)
    with patch.object(Path, "open", return_value=io.BytesIO(b"x" * (4 * 1024 * 1024 + 1))):
        with pytest.raises(ValueError):
            load_sources(dataset)


def test_readiness_has_no_network_or_agent_quality_scores(payload, archived_sources):
    dataset = SmokeDataset.model_validate(payload)
    clock = arxiv.monotonic
    # Windows asyncio creates a loopback socketpair for its own wakeup pipe.
    # Block actual HTTP transport and DNS without breaking that event-loop setup.
    with patch.object(httpx.AsyncHTTPTransport, "handle_async_request", side_effect=AssertionError("real HTTP forbidden")), patch.object(socket, "getaddrinfo", side_effect=AssertionError("DNS forbidden")):
        report = run_readiness(dataset)
    assert arxiv.monotonic is clock
    assert report["evaluation_kind"] == "offline_case_readiness"
    assert report["model_calls"] == report["real_http_requests"] == 0
    assert len(report["cases"]) == 6
    assert all(case["readiness"] == "ready" and case["agent_task_score"] is None and case["agent_run_id"] is None and not case["human_reference_approved"] for case in report["cases"])
    assert [item["http_attempts"] for item in report["cases"][-1]["observed"]["scenarios"]] == [2, 2, 3]
    assert report["cases"][-1]["observed"]["scenarios"][-1]["error_code"] == "timeout"
    assert report["cases"][3]["observed"]["reachability_checked"] is False


def test_mutated_case_model_is_revalidated(payload):
    dataset = SmokeDataset.model_validate(payload)
    dataset.cases.pop()
    with pytest.raises(ValidationError):
        run_readiness(dataset)


def test_bad_fault_plan_restores_virtual_clock():
    before = arxiv.monotonic
    plan = {"scenarios": [{"responses": ["unknown"], "expected_attempts": 1}] * 3}
    with pytest.raises(ValueError):
        asyncio.run(fault_probe(plan))
    assert arxiv.monotonic is before


@pytest.mark.parametrize("score", [True, "2", -1, 3, 1.5, None])
def test_human_answer_score_is_strict_and_cannot_be_missing(score):
    with pytest.raises(ValidationError):
        HumanReview(
            case_id="A01", variant="B0", run_id="synthetic-run", reviewer_label="synthetic-reviewer", reviewer_role="human", score=score, rationale="Synthetic test only", evidence_locator="synthetic-file#line1", answer_sha256="a" * 64
        )


def test_human_review_requires_evidence_and_rejects_automatic_reviewer():
    valid = {
        "case_id": "A01",
        "variant": "B0",
        "run_id": "synthetic-run",
        "reviewer_label": "synthetic-reviewer",
        "reviewer_role": "human",
        "score": 2,
        "rationale": "Synthetic test only",
        "evidence_locator": "synthetic-file#line1",
        "answer_sha256": "a" * 64,
    }
    assert HumanReview.model_validate(valid).score == 2
    for field, value in [("reviewer_role", "assistant"), ("rationale", ""), ("evidence_locator", ""), ("answer_sha256", "not-a-hash")]:
        invalid = {**valid, field: value}
        with pytest.raises(ValidationError):
            HumanReview.model_validate(invalid)


def test_reference_acceptance_is_separate_from_answer_grade():
    reference = ReferenceReview(dataset_sha256="a" * 64, case_id="A01", reviewer_label="synthetic-reviewer", reviewer_role="human", verdict="approved", rationale="Synthetic test only", evidence_locator="synthetic-source#title")
    assert "score" not in reference.model_dump()
    with pytest.raises(ValidationError):
        ReferenceReview.model_validate({**reference.model_dump(), "score": 2})


def test_cli_creates_readiness_only_and_refuses_overwrite(tmp_path, archived_sources):
    output = tmp_path / "ready.json"
    command = [sys.executable, "-m", "researchflow.evaluation.runner", "--output", str(output)]
    first = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=20)
    assert first.returncode == 0, first.stderr
    before = output.read_bytes()
    assert json.loads(before)["evaluation_kind"] == "offline_case_readiness"
    second = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=20)
    assert second.returncode == 2
    assert output.read_bytes() == before


def test_cli_does_not_echo_invalid_dataset(tmp_path):
    invalid = tmp_path / "invalid.json"
    invalid.write_text('{"private-sentinel":1}')
    output = tmp_path / "must-not-exist.json"
    result = subprocess.run([sys.executable, "-m", "researchflow.evaluation.runner", "--dataset", str(invalid), "--output", str(output)], cwd=ROOT, capture_output=True, text=True, timeout=15)
    assert result.returncode == 2 and not output.exists()
    assert "private-sentinel" not in result.stdout + result.stderr
