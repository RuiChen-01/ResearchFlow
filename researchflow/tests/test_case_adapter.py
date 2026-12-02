"""Remaining tasks preserve provenance and do not smuggle answer keys as traces."""

import asyncio
import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from researchflow.evaluation.case_adapter import prepare_components
from researchflow.evaluation.contracts import SmokeDataset
from researchflow.evaluation.live_runner import task_prompt
from researchflow.evaluation.runner import DEFAULT_DATASET, load_sources
from researchflow.research.publication import read_json

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def inputs(archived_sources):
    dataset = SmokeDataset.model_validate(read_json(DEFAULT_DATASET))
    return {case.case_id: case for case in dataset.cases}, load_sources(dataset)


@pytest.mark.parametrize("case_id", ["A01", "A03"])
def test_original_case_prompt_matches_archived44_trial(inputs, case_id):
    cases, sources = inputs
    archive = ROOT / f"docs/researchflow/evidence/stage-4.4-live-2026-11-26/{case_id}-B0/input.json"
    if not archive.is_file():
        pytest.skip("Requires unpublished original task archive.")
    original = read_json(archive)["prompt"]
    assert task_prompt(cases[case_id], sources) == original


@pytest.mark.parametrize("case_id", ["A02", "A04"])
def test_filter_and_access_tasks_receive_unfiltered_actual_evidence(inputs, case_id):
    cases, sources = inputs
    prompt = task_prompt(cases[case_id], sources)
    payload = json.loads(prompt.split("\n附件：\n")[1])
    assert payload["kind"] == "archived_live_metadata"
    assert payload["evidence"] == sources["dmop"]["evidence"]
    assert len(payload["evidence"]) == 3  # A02 must still select; no gold filtering.
    assert "score_anchors" not in prompt
    assert "reachability_checked" not in payload


def test_bad_reference_component_executes_but_does_not_feed_its_diagnosis_to_agent(inputs):
    cases, sources = inputs
    checks = asyncio.run(prepare_components(sources, ["A05"]))
    report = checks["A05"]["report"]
    assert report["status"] == "failed"
    assert any(item["code"] == "unknown_reference_number" and item["reference_number"] == 999 for item in report["findings"])
    prompt = task_prompt(cases["A05"], sources, checks)
    payload = json.loads(prompt.split("\n附件：\n")[1])
    assert payload["draft"] == sources["bad_draft"]
    assert "report" not in payload and "agent_initiated" not in payload
    assert "独立程序核验由评测宿主机执行" in prompt


def test_fault_agent_receives_real_observations_not_plan_expected_fields(inputs):
    cases, sources = inputs
    with patch.object(httpx.AsyncHTTPTransport, "handle_async_request", side_effect=AssertionError("real HTTP forbidden")):
        checks = asyncio.run(prepare_components(sources, ["A06"]))
    component = checks["A06"]
    assert [item["http_attempts"] for item in component["observations"]] == [2, 2, 3]
    assert not component["agent_tool_errors_injected"] and not component["agent_recovery_verified"]
    prompt = task_prompt(cases["A06"], sources, checks)
    payload = json.loads(prompt.split("\n附件：\n")[1])
    assert payload["component"] == component
    assert "expected_attempts" not in prompt and "expected_records" not in prompt
    assert "不是你遇到或修复了工具故障" in prompt


def test_fault_prompt_requires_an_actual_component_trace(inputs):
    cases, sources = inputs
    with pytest.raises(KeyError):
        task_prompt(cases["A06"], sources)


def test_no_component_execution_for_unselected_cases(inputs):
    _, sources = inputs
    assert asyncio.run(prepare_components(sources, ["A02", "A04"])) == {}
