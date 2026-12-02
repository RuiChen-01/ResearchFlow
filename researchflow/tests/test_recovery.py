"""Synthetic trajectory counterexamples plus bounded real stdio fixture checks."""

import asyncio
import copy
import json

import pytest
from pydantic import ValidationError

from researchflow.evaluation.recovery import RecoveryTrace, check_trace, main
from researchflow.providers import arxiv
from researchflow.reliability.errors import AcademicError
from researchflow.schemas import PaperDetailsRequest, PaperSearchRequest
from researchflow.tests.recovery_fixture_server import RecoveryProvider, virtual_clock
from researchflow.tests.recovery_probe import collect_probe
from researchflow.tests.stdio_fixture_server import FIXTURE_ID


@pytest.fixture
def payload():
    return {
        "run_id": "synthetic-run",
        "origin": "synthetic_sequence",
        "terminal_status": "success",
        "mock_http_attempts": 4,
        "events": [
            {"seq": 0, "run_id": "synthetic-run", "kind": "model", "calls": [{"call_id": "c1", "tool": "search_papers"}]},
            {"seq": 1, "run_id": "synthetic-run", "kind": "tool", "call_id": "c1", "tool": "search_papers", "status": "error", "error_code": "timeout"},
            {"seq": 2, "run_id": "synthetic-run", "kind": "model", "calls": [{"call_id": "c2", "tool": "get_paper_details"}]},
            {"seq": 3, "run_id": "synthetic-run", "kind": "tool", "call_id": "c2", "tool": "get_paper_details", "status": "success"},
            {"seq": 4, "run_id": "synthetic-run", "kind": "final"},
        ],
    }


def test_structural_sequence_does_not_authenticate_model_or_semantic_success(payload):
    result = check_trace(RecoveryTrace.model_validate(payload))
    assert result["outcome"] == "structural_sequence_observed"
    assert len(result["candidate_sequences"]) == 1
    assert result["tool_requests"] == result["tool_results"] == 2
    assert not result["agent_recovery_verified"] and not result["answer_semantics_verified"] and not result["trace_authenticity_verified"]
    assert result["human_quality"] is None


def test_parallel_pre_error_emission_is_not_post_error_decision(payload):
    payload["events"][0]["calls"].append(payload["events"][2]["calls"][0])
    payload["events"].pop(2)
    result = check_trace(RecoveryTrace.model_validate(payload))
    assert result["outcome"] == "no_post_error_continuation" and not result["candidate_sequences"]


@pytest.mark.parametrize("change", ["missing_result", "missing_final", "missing_http"])
def test_incomplete_telemetry_is_not_success(payload, change):
    if change == "missing_result":
        payload["events"].pop(3)
    elif change == "missing_final":
        payload["events"].pop()
    else:
        payload["mock_http_attempts"] = None
    assert check_trace(RecoveryTrace.model_validate(payload))["outcome"] == "telemetry_incomplete"


@pytest.mark.parametrize("change", ["wrong_run", "duplicate_seq", "duplicate_request", "unknown_result", "wrong_tool", "duplicate_result", "post_final"])
def test_bad_bindings_and_order_rejected(payload, change):
    events = payload["events"]
    if change == "wrong_run":
        events[1]["run_id"] = "another-run"
    elif change == "duplicate_seq":
        events[1]["seq"] = 0
    elif change == "duplicate_request":
        events[2]["calls"][0]["call_id"] = "c1"
    elif change == "unknown_result":
        events[1]["call_id"] = "unknown"
    elif change == "wrong_tool":
        events[1]["tool"] = "get_paper_details"
    elif change == "duplicate_result":
        events[3] = {**events[1], "seq": 3}
    else:
        events.append({**events[0], "seq": 5})
    with pytest.raises(ValueError):
        check_trace(RecoveryTrace.model_validate(payload))


def test_no_timeout_and_unfinished_run_not_promoted(payload):
    payload["events"][1].update(status="success", error_code=None)
    assert check_trace(RecoveryTrace.model_validate(payload))["outcome"] == "fault_not_triggered"
    payload["events"][1].update(status="error", error_code="timeout")
    payload["terminal_status"] = "interrupted"
    assert check_trace(RecoveryTrace.model_validate(payload))["outcome"] == "run_not_success"


@pytest.mark.parametrize("change", ["http", "tools"])
def test_budget_exceeded_kept_as_outcome(payload, change):
    if change == "http":
        payload["mock_http_attempts"] = 9
    else:
        payload["events"][0]["calls"] += [{"call_id": f"extra{i}", "tool": "search_papers"} for i in range(3)]
    assert check_trace(RecoveryTrace.model_validate(payload))["outcome"] == "budget_exceeded"


@pytest.mark.parametrize("change", ["boolean_count", "unknown_field", "tool_with_calls", "model_with_status", "final_with_calls"])
def test_contract_rejects_ambiguous_shapes(payload, change):
    if change == "boolean_count":
        payload["mock_http_attempts"] = True
    elif change == "unknown_field":
        payload["verified"] = True
    elif change == "tool_with_calls":
        payload["events"][1]["calls"] = copy.deepcopy(payload["events"][0]["calls"])
    elif change == "model_with_status":
        payload["events"][0]["status"] = "success"
    else:
        payload["events"][-1]["calls"] = copy.deepcopy(payload["events"][0]["calls"])
    with pytest.raises(ValidationError):
        RecoveryTrace.model_validate(payload)


def test_trace_cli_exits_hash_binding_and_existing_output(payload, tmp_path):
    path, output = tmp_path / "trace.json", tmp_path / "result.json"
    path.write_text(json.dumps(payload))
    assert main(["--trace", str(path), "--output", str(output)]) == 0
    result = json.loads(output.read_text())
    assert len(result["input_file_sha256"]) == 64
    assert main(["--trace", str(path), "--output", str(output)]) == 2
    payload["events"].pop()
    path.write_text(json.dumps(payload))
    assert main(["--trace", str(path), "--output", str(tmp_path / "incomplete.json")]) == 1
    path.write_text('{"private_marker":"never-print"}')
    assert main(["--trace", str(path), "--output", str(tmp_path / "invalid.json")]) == 2
    assert not (tmp_path / "invalid.json").exists()


def test_fixture_clock_restored_after_error():
    original_clock, original_interval = arxiv.monotonic, arxiv.REQUEST_INTERVAL
    with pytest.raises(RuntimeError):
        with virtual_clock():
            assert arxiv.REQUEST_INTERVAL == 0
            raise RuntimeError("synthetic")
    assert arxiv.monotonic is original_clock and arxiv.REQUEST_INTERVAL == original_interval


def test_concurrent_provider_admission_and_cancel_are_bounded():
    async def run():
        with virtual_clock():
            provider = RecoveryProvider()
            try:
                results = await asyncio.gather(*(provider.get_paper_details(PaperDetailsRequest(paper_id=FIXTURE_ID)) for _ in range(6)), return_exceptions=True)
                assert sum(isinstance(result, AcademicError) for result in results) == 2
                assert provider.provider_calls == len(provider.http_events) == 4
                assert provider.provider_rejections == 2
            finally:
                await provider.aclose()
        with virtual_clock():
            provider = RecoveryProvider()
            try:
                task = asyncio.create_task(provider.search_papers(PaperSearchRequest(query="all:recovery-timeout", limit=1)))
                await asyncio.sleep(0)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            finally:
                await provider.aclose()

    asyncio.run(run())


def test_scripted_stdio_probe_preserves_wire_error_and_hard_fixture_caps():
    result = asyncio.run(collect_probe())
    assert result["mcp_calls"] == 11 and result["mock_http_attempts"] == 18
    assert result["model_calls"] == result["real_academic_http_requests"] == 0
    assert not result["agent_recovery_verified"]
