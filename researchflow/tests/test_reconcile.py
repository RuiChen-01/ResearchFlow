"""Final-event deduplication, caller attribution, missing evidence and native checks."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from researchflow.observability.reconcile import reconcile_run

ROOT = Path(__file__).resolve().parents[2]
COMMIT = "c9ecf577c4040f98b177f4248b7e1bfb92e2d6a7"


def ai(seq=1, callback="call-1", caller="lead_agent", inputs=10, outputs=2, cache=3):
    return {
        "run_id": "r1",
        "thread_id": "t1",
        "seq": seq,
        "event_type": "llm.ai.response",
        "metadata": {"langchain_run_id": callback, "caller": caller, "status": "ok", "usage": {"input_tokens": inputs, "output_tokens": outputs, "total_tokens": inputs + outputs, "input_token_details": {"cache_read": cache}}},
        "content": {"id": f"message-{seq}", "usage_metadata": {"input_tokens": 99999}, "tool_calls": []},
    }


def native(rows, inputs=10, outputs=2, calls=1, lead=12, child=0, middleware=0, status="success"):
    return {
        "run_id": "r1",
        "thread_id": "t1",
        "status": status,
        "message_count": len(rows),
        "llm_call_count": calls,
        "total_input_tokens": inputs,
        "total_output_tokens": outputs,
        "total_tokens": inputs + outputs,
        "lead_agent_tokens": lead,
        "subagent_tokens": child,
        "middleware_tokens": middleware,
    }


def check(run, pages):
    return reconcile_run(run, pages, case_id="A03", variant="B0", repeat_index=0, commit=COMMIT)


def page(rows, more=False):
    return {"data": rows, "has_more": more}


def test_uses_final_metadata_not_mutated_parent_usage_or_response_metadata():
    row = ai()
    row["content"]["response_metadata"] = {"token_usage": {"prompt_tokens": 88888}}
    record = check(native([row]), [page([row])])
    assert record.input_tokens == 10 and record.output_tokens == 2 and record.cached_tokens == 3
    assert record.usage_reconciled and record.tool_counts_reconciled
    assert record.tool_calls == record.failed_tool_calls == 0
    assert record.retry_count is record.duration_ms is record.estimated_cost is record.task_completion is None
    assert record.schema_version == 2


def test_deduplicates_callback_and_overlapping_pages():
    first, duplicate = ai(), ai(seq=2)
    run = native([first, duplicate])
    record = check(run, [page([first], True), page([first, duplicate])])
    assert record.usage_reconciled and record.input_tokens == 10
    assert record.duplicate_calls == 1 and record.observed_calls == 1


def test_three_callers_count_once_despite_parent_aggregate():
    rows = [ai(), ai(2, "child-1", "subagent:literature", 5, 1, 0), ai(3, "middle-1", "middleware:summary", 7, 2, 1)]
    rows[0]["content"]["additional_kwargs"] = {"subagent_token_usage": {"input_tokens": 5, "output_tokens": 1}, "subagent_token_usage_attributed": True}
    record = check(native(rows, 22, 5, 3, 12, 6, 9), [page(rows)])
    assert record.usage_reconciled and record.input_tokens == 22 and record.output_tokens == 5
    assert record.cached_tokens == 4
    assert record.buckets["subagent"].input_tokens == 5
    assert record.buckets["middleware"].output_tokens == 2


@pytest.mark.parametrize("field", ["total_input_tokens", "total_output_tokens", "total_tokens", "llm_call_count", "lead_agent_tokens", "subagent_tokens", "middleware_tokens", "message_count"])
def test_native_mismatch_never_promotes_usage(field):
    rows = [ai()]
    run = native(rows)
    run[field] += 1
    record = check(run, [page(rows)])
    assert not record.usage_reconciled
    assert record.input_tokens is record.output_tokens is record.cached_tokens is None


@pytest.mark.parametrize("status", ["error", "timeout", "interrupted"])
def test_failed_runs_still_have_valid_usage_when_evidence_matches(status):
    row = ai()
    record = check(native([row], status=status), [page([row])])
    assert record.status == status and record.usage_reconciled
    assert record.task_completion is None


@pytest.mark.parametrize("status", ["pending", "running", "waiting_for_input"])
def test_nonterminal_run_only_keeps_observations(status):
    row = ai()
    record = check(native([row], status=status), [page([row])])
    assert not record.usage_reconciled and record.input_tokens is None


def test_incomplete_pages_retain_observation_but_not_run_totals():
    row = ai()
    result = check(native([row]), [page([row], True)])
    assert result.buckets["lead_agent"].input_tokens == 10
    assert not result.usage_reconciled and result.tool_calls is None
    assert "pagination_incomplete" in result.findings


@pytest.mark.parametrize("bad", [None, {}, {"input_tokens": True, "output_tokens": 2, "total_tokens": 3}, {"input_tokens": -1, "output_tokens": 2, "total_tokens": 1}, {"input_tokens": 10, "output_tokens": 2, "total_tokens": 100}])
def test_missing_or_invalid_usage_is_unknown_not_zero(bad):
    row = ai()
    row["metadata"]["usage"] = bad
    result = check(native([row]), [page([row])])
    assert not result.usage_reconciled and result.input_tokens is None
    assert result.buckets["lead_agent"].input_tokens is None


@pytest.mark.parametrize("cache", [None, True, -1, 11, "3"])
def test_missing_cache_is_unknown_without_losing_known_input(cache):
    row = ai(cache=cache)
    result = check(native([row]), [page([row])])
    assert result.usage_reconciled and result.input_tokens == 10
    assert result.cached_tokens is None
    assert "cache_usage_unknown" in result.findings


def test_observed_provider_zero_is_known_zero():
    row = ai(inputs=0, outputs=0, cache=0)
    record = check(native([row], 0, 0, lead=0), [page([row])])
    assert record.usage_reconciled and record.input_tokens == record.cached_tokens == 0


@pytest.mark.parametrize("alter", ["missing_identity", "unknown_caller", "fallback"])
def test_missing_identity_and_unknown_attribution_do_not_promote(alter):
    row = ai()
    if alter == "missing_identity":
        row["metadata"].pop("langchain_run_id")
    elif alter == "unknown_caller":
        row["metadata"]["caller"] = "unknown"
    else:
        row["metadata"]["status"] = "fallback"
    assert not check(native([row]), [page([row])]).usage_reconciled


@pytest.mark.parametrize("alter", ["cross_run", "cross_thread", "conflict_seq", "conflict_callback", "stream_event", "bad_order", "terminal_then_page"])
def test_ambiguous_or_wrong_scope_pages_are_rejected(alter):
    first, second = ai(), ai(2)
    rows = [first, second]
    pages = [page(rows)]
    if alter == "cross_run":
        second["run_id"] = "other"
    elif alter == "cross_thread":
        second["thread_id"] = "other"
    elif alter == "conflict_seq":
        pages = [page([first], True), page([{**second, "seq": 1}])]
    elif alter == "conflict_callback":
        second["metadata"]["usage"]["input_tokens"] = 11
    elif alter == "stream_event":
        first["event_type"] = "messages-tuple"
    elif alter == "bad_order":
        rows.reverse()
    else:
        pages = [page([first]), page([second])]
    with pytest.raises(ValueError):
        check(native(rows), pages)


@pytest.mark.parametrize("tool_status", ["success", "error", None])
def test_tools_are_counted_from_matching_results_and_explicit_status(tool_status):
    first = ai()
    first["content"]["tool_calls"] = [{"id": "tool-1", "name": "academic_search_papers"}]
    tool = {"run_id": "r1", "thread_id": "t1", "seq": 2, "event_type": "llm.tool.result", "content": {"tool_call_id": "tool-1", "status": tool_status, "content": "private-sentinel"}}
    record = check(native([first, tool]), [page([first, tool])])
    assert record.tool_counts_reconciled == (tool_status is not None)
    assert record.tool_calls == (1 if tool_status else None)
    assert record.failed_tool_calls == (int(tool_status == "error") if tool_status else None)
    assert "private-sentinel" not in record.model_dump_json()


def test_requested_but_unfinished_tool_is_not_claimed_as_executed():
    row = ai()
    row["content"]["tool_calls"] = [{"id": "tool-1"}]
    record = check(native([row], status="error"), [page([row])])
    assert record.usage_reconciled and record.input_tokens == 10
    assert record.unmatched_tool_requests == 1 and record.tool_calls is None


def test_empty_run_and_absent_provider_usage_are_not_vacuous_success():
    record = check(native([], 0, 0, calls=0, lead=0, status="error"), [page([])])
    assert not record.usage_reconciled and record.input_tokens is None


def test_real_archives_reconcile_tokens_and_preserve_unfinished_tools():
    archive_root = ROOT / "docs/researchflow/evidence"
    if any(not (archive_root / folder / variant / name).is_file()
           for folder in ("stage-3.4-live-2026-11-26", "stage-3.4-live-2026-11-26-r2")
           for variant in ("b0", "b1") for name in ("run.json", "messages.json")):
        pytest.skip("Requires unpublished historical run/message archives.")
    for trial, name in [("r1", "stage-3.4-live-2026-11-26"), ("r2", "stage-3.4-live-2026-11-26-r2")]:
        for variant in ["b0", "b1"]:
            base = ROOT / "docs/researchflow/evidence" / name / variant
            run = json.loads((base / "run.json").read_text(encoding="utf-8"))
            messages = json.loads((base / "messages.json").read_text(encoding="utf-8"))
            record = check(run, [messages])
            assert record.usage_reconciled and record.input_tokens == run["total_input_tokens"]
            assert record.tool_counts_reconciled == (trial == "r2")
            assert record.tool_calls == (6 if variant == "b0" else 4) if trial == "r2" else record.tool_calls is None


def test_cli_safe_failure(tmp_path):
    run, messages = tmp_path / "run.json", tmp_path / "page.json"
    run.write_text(json.dumps({"private-sentinel": True}))
    messages.write_text(json.dumps(page([])))
    command = [sys.executable, "-m", "researchflow.observability.reconcile", "--run", str(run), "--page", str(messages), "--case-id", "A03", "--variant", "B0", "--commit", COMMIT]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=15)
    assert result.returncode == 2
    assert "private-sentinel" not in result.stdout + result.stderr


@pytest.mark.parametrize("bad", ["tool_changed", "model_changed"])
def test_duplicate_callback_with_changed_payload_is_not_arbitrarily_selected(bad):
    first, second = ai(), ai(2)
    if bad == "tool_changed":
        second["content"]["tool_calls"] = [{"id": "new-tool"}]
    else:
        second["metadata"]["model"] = "another-model"
    with pytest.raises(ValueError):
        check(native([first, second]), [page([first, second])])


@pytest.mark.parametrize("bad", ["orphan", "duplicate_request", "reused_request", "conflicting_result"])
def test_tool_identifier_ambiguities_fail_closed(bad):
    first, second = ai(), ai(2, "second-call")
    first["content"]["tool_calls"] = [{"id": "tool-1"}]
    result = {"run_id": "r1", "thread_id": "t1", "seq": 3, "event_type": "llm.tool.result", "content": {"tool_call_id": "tool-1", "status": "success"}}
    rows = [first, second, result]
    if bad == "orphan":
        result["content"]["tool_call_id"] = "unknown"
        assert not check(native(rows), [page(rows)]).tool_counts_reconciled
        return
    if bad == "duplicate_request":
        first["content"]["tool_calls"] *= 2
    elif bad == "reused_request":
        second["content"]["tool_calls"] = [{"id": "tool-1"}]
    else:
        rows.append({**result, "seq": 4, "content": {**result["content"], "status": "error"}})
    with pytest.raises(ValueError):
        check(native(rows), [page(rows)])


def test_bounded_pages_and_strict_pagination_marker():
    row = ai()
    with pytest.raises(ValueError):
        check(native([row]), [{"data": [row], "has_more": "false"}])
    with pytest.raises(ValueError):
        check(native([row]), [page([ai(i + 1) for i in range(201)])])
    with pytest.raises(ValueError):
        check(native([row]), [page([row], True)] * 21)


def test_cli_success_and_incomplete_status(tmp_path):
    run, messages = tmp_path / "run.json", tmp_path / "page.json"
    row = ai()
    run.write_text(json.dumps(native([row])))
    command = [sys.executable, "-m", "researchflow.observability.reconcile", "--run", str(run), "--page", str(messages), "--case-id", "A03", "--variant", "B0", "--commit", COMMIT]
    for more, expected in [(False, 0), (True, 1)]:
        messages.write_text(json.dumps(page([row], more)))
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=15)
        assert result.returncode == expected
        record = json.loads(result.stdout)
        assert record["usage_reconciled"] == (not more)
