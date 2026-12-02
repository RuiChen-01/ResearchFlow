"""Offline model doubles exercise the real graph, MCP converter and error middleware."""

import asyncio
import json

import pytest
from langchain_core.messages import AIMessage

from researchflow.evaluation.local_recovery import CallBudget, ProbeBudgetExceeded, execute_probe, main, usage_summary


def message(calls=None):
    return AIMessage(content="Synthetic model fixture" if not calls else "", tool_calls=calls or [], usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12, "input_token_details": {"cache_read": 4}})


SEARCH = {"id": "c1", "name": "search_papers", "args": {"query": "all:recovery-timeout", "limit": 1}}
DETAILS = {"id": "c2", "name": "get_paper_details", "args": {"paper_id": "2611.00001v1"}}


class FakeModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.inputs = []

    def bind_tools(self, tools):
        assert {tool.name for tool in tools} == {"search_papers", "get_paper_details"}
        return self

    async def ainvoke(self, messages, config):
        self.inputs.append(messages)
        return next(self.responses)


def test_real_mcp_error_reaches_next_synthetic_model_turn_and_raw_bindings(tmp_path):
    model = FakeModel([message([SEARCH]), message([DETAILS]), message()])
    output = tmp_path / "probe"
    result = asyncio.run(execute_probe(model, output, live=False))
    assert result["status"] == "success" and result["cleanup_confirmed"]
    assert result["model_attempts"] == 3 and result["tool_requests"] == 2
    assert result["fixture_closed_snapshot"]["mock_http_attempts"] == 4
    assert not result["local_guided_sequence_observed"]  # A model double never verifies a live model.
    assert json.loads((output / "trace-check.json").read_text())["outcome"] == "structural_sequence_observed"
    raw = [json.loads(line) for line in (output / "raw-events.jsonl").read_text().splitlines()]
    failed = next(row for row in raw if row["kind"] == "tool_message" and row["message"]["data"]["status"] == "error")
    assert failed["message"]["data"]["tool_call_id"] == "c1"
    next_input = next(row for row in raw if row["kind"] == "model_input" and row["index"] > failed["index"])
    assert any(m["type"] == "tool" and m["data"]["tool_call_id"] == "c1" and m["data"]["status"] == "error" for m in next_input["messages"])
    usage = json.loads((output / "usage.json").read_text())
    assert usage["total_tokens"] == 36 and usage["cached_tokens"] == 12
    assert usage["native_usage_reconciled"] is None


def test_parallel_emission_is_not_new_post_error_model_action(tmp_path):
    output = tmp_path / "probe"
    result = asyncio.run(execute_probe(FakeModel([message([SEARCH, DETAILS]), message()]), output, live=False))
    assert result["status"] == "success"
    assert json.loads((output / "trace-check.json").read_text())["outcome"] == "no_post_error_continuation"


def test_untriggered_case_saved_without_success_promotion(tmp_path):
    output = tmp_path / "probe"
    result = asyncio.run(execute_probe(FakeModel([message()]), output, live=False))
    assert result["tool_requests"] == 0
    assert json.loads((output / "trace-check.json").read_text())["outcome"] == "fault_not_triggered"


def test_all_tool_requests_rejected_before_dispatch_when_over_budget(tmp_path):
    output = tmp_path / "probe"
    calls = [{**SEARCH, "id": f"c{i}"} for i in range(5)]
    result = asyncio.run(execute_probe(FakeModel([message(calls)]), output, live=False))
    assert result["status"] == "error" and result["tool_requests"] == 5
    assert "ProbeBudgetExceeded" in result["error_types"]
    assert json.loads((output / "trace-check.json").read_text())["outcome"] == "budget_exceeded"
    assert result["fixture_closed_snapshot"]["provider_calls"] == 0
    assert result["cleanup_confirmed"]
    assert (output / "raw-events.jsonl").exists()


def test_timeout_keeps_partial_records_and_cleans_stdio(tmp_path):
    class SlowModel(FakeModel):
        async def ainvoke(self, messages, config):
            await asyncio.sleep(60)

    output = tmp_path / "probe"
    result = asyncio.run(execute_probe(SlowModel([]), output, live=False, graph_seconds=0.02))
    assert result["status"] == "timeout" and result["cleanup_confirmed"]
    assert result["model_attempts"] == 1
    assert (output / "observation.json").exists()


def test_existing_output_and_live_opt_in_are_required(tmp_path):
    with pytest.raises(FileExistsError):
        asyncio.run(execute_probe(FakeModel([]), tmp_path, live=False))
    with pytest.raises(SystemExit) as exc:
        main(["--output", str(tmp_path / "unused")])
    assert exc.value.code == 2
    assert not (tmp_path / "unused").exists()


def test_external_cancellation_propagates_after_partial_artifacts_and_cleanup(tmp_path):
    async def run():
        started = asyncio.Event()

        class WaitingModel(FakeModel):
            async def ainvoke(self, messages, config):
                started.set()
                await asyncio.Event().wait()

        output = tmp_path / "probe"
        task = asyncio.create_task(execute_probe(WaitingModel([]), output, live=False))
        await asyncio.wait_for(started.wait(), timeout=10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        result = json.loads((output / "observation.json").read_text())
        assert result["status"] == "interrupted" and result["cleanup_confirmed"]

    asyncio.run(run())


def test_model_attempt_guard_and_usage_missing_not_zero():
    budget = CallBudget()
    for _ in range(5):
        budget.model()
    with pytest.raises(ProbeBudgetExceeded):
        budget.model()
    assert budget.model_attempts == 5
    assert usage_summary([])["input_tokens"] is None
    assert usage_summary([AIMessage(content="fixture")])["input_tokens"] is None
    no_cache = message()
    no_cache.usage_metadata.pop("input_token_details")
    assert usage_summary([no_cache])["cached_tokens"] is None
