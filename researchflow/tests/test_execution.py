"""Gateway lifecycle tests use MockTransport, including timeouts and cancellation."""

import asyncio
import json

import httpx
import pytest

from researchflow.evaluation.execution import download_messages, execute_one


def test_clock_includes_submit_latency_and_poll_to_terminal():
    async def run():
        now = [0.0]
        calls = []

        async def sleep(delay):
            now[0] += delay

        def handler(request):
            calls.append((request.method, request.url.path))
            now[0] += 0.25
            status = "pending" if request.method == "POST" else "success"
            return httpx.Response(200, json={"run_id": "r1", "thread_id": "t1", "status": status})

        observation = {}
        async with httpx.AsyncClient(base_url="http://fixture", transport=httpx.MockTransport(handler)) as client:
            record = await execute_one(client, "t1", {}, observation, clock=lambda: now[0], sleep=sleep)
        assert record["status"] == "success"
        assert observation["duration_ms"] == 1500
        assert not observation["cancel_requested"]
        assert len(calls) == 2

    asyncio.run(run())


@pytest.mark.parametrize("cancel_works", [True, False])
def test_timeout_requires_confirmed_terminal_and_never_fakes_native_timeout(cancel_works):
    async def run():
        now = [0.0]
        cancelled = [False]
        create_count = [0]

        async def sleep(delay):
            now[0] += delay

        def handler(request):
            if request.url.path.endswith("/cancel"):
                cancelled[0] = True
                return httpx.Response(200 if cancel_works else 403, json={})
            if request.method == "POST":
                create_count[0] += 1
            return httpx.Response(200, json={"run_id": "r1", "thread_id": "t1", "status": "interrupted" if cancelled[0] and cancel_works else "running"})

        observation = {}
        async with httpx.AsyncClient(base_url="http://fixture", transport=httpx.MockTransport(handler)) as client:
            if cancel_works:
                record = await execute_one(client, "t1", {}, observation, budget_seconds=1, clock=lambda: now[0], sleep=sleep)
                assert record["status"] == "interrupted"
                assert observation["duration_ms"] >= 1000
            else:
                with pytest.raises(TimeoutError):
                    await execute_one(client, "t1", {}, observation, budget_seconds=1, clock=lambda: now[0], sleep=sleep)
                assert observation["duration_ms"] is None
        assert observation["client_timed_out"] and observation["cancel_requested"]
        assert observation["cancellation_confirmed"] is cancel_works
        assert create_count[0] == 1

    asyncio.run(run())


def test_cancellation_signal_is_propagated_after_cleanup():
    async def run():
        now = [0.0]
        cleanup = [False]

        async def sleep(delay):
            now[0] += delay

        def handler(request):
            if request.url.path.endswith("/cancel"):
                cleanup[0] = True
                return httpx.Response(200, json={})
            if request.method == "GET" and not cleanup[0]:
                raise asyncio.CancelledError()
            return httpx.Response(200, json={"run_id": "r1", "thread_id": "t1", "status": "interrupted" if cleanup[0] else "running"})

        observation = {}
        async with httpx.AsyncClient(base_url="http://fixture", transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(asyncio.CancelledError):
                await execute_one(client, "t1", {}, observation, clock=lambda: now[0], sleep=sleep)
        assert cleanup[0] and observation["cancellation_confirmed"]
        assert not observation["client_timed_out"]

    asyncio.run(run())


def test_ambiguous_submission_is_not_automatically_resubmitted():
    async def run():
        creates = [0]

        def handler(request):
            creates[0] += 1
            raise httpx.ReadTimeout("private-sentinel", request=request)

        observation = {}
        async with httpx.AsyncClient(base_url="http://fixture", transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(httpx.ReadTimeout):
                await execute_one(client, "t1", {}, observation)
        assert creates[0] == 1
        assert observation["outcome"] == "submission_unconfirmed"
        assert "private-sentinel" not in json.dumps(observation)

    asyncio.run(run())


def test_cancel_grace_is_bounded_when_backend_stays_running():
    async def run():
        now = [0.0]
        cancels = [0]

        async def sleep(delay):
            now[0] += delay

        def handler(request):
            if request.url.path.endswith("/cancel"):
                cancels[0] += 1
                return httpx.Response(200, json={})
            return httpx.Response(200, json={"run_id": "r1", "thread_id": "t1", "status": "running"})

        observation = {}
        async with httpx.AsyncClient(base_url="http://fixture", transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(TimeoutError):
                await execute_one(client, "t1", {}, observation, budget_seconds=1, cancel_grace_seconds=1, clock=lambda: now[0], sleep=sleep)
        assert cancels[0] == 1 and not observation["cancellation_confirmed"]
        assert now[0] < 3

    asyncio.run(run())


def test_backward_pagination_keeps_raw_flags_and_derives_forward_pages():
    async def run():
        queries = []

        def row(seq):
            return {"seq": seq, "run_id": "r1", "thread_id": "t1", "event_type": "llm.human.input", "content": {}}

        def handler(request):
            cursor = request.url.params.get("before_seq")
            queries.append(cursor)
            return httpx.Response(200, json={"data": [row(5), row(8)] if cursor is None else [row(2), row(3)], "has_more": cursor is None})

        async with httpx.AsyncClient(base_url="http://fixture", transport=httpx.MockTransport(handler)) as client:
            raw, normalized = await download_messages(client, "t1", "r1")
        assert queries == [None, "5"]
        assert [p["response"]["has_more"] for p in raw] == [True, False]
        assert [p["has_more"] for p in normalized] == [True, False]
        assert [r["seq"] for p in normalized for r in p["data"]] == [2, 3, 5, 8]

    asyncio.run(run())


def test_stuck_pagination_is_rejected():
    async def run():
        async with httpx.AsyncClient(base_url="http://fixture", transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"data": [{"seq": 2}], "has_more": True}))) as client:
            with pytest.raises(ValueError):
                await download_messages(client, "t1", "r1")

    asyncio.run(run())


def test_fresh_thread_can_recover_lost_submission_ack_without_resubmitting():
    async def run():
        posts = []
        cancelled = [False]

        def handler(request):
            if request.method == "POST":
                posts.append(request.url.path)
                if request.url.path.endswith("/cancel"):
                    cancelled[0] = True
                    return httpx.Response(202, json={})
                raise httpx.ReadTimeout("acknowledgement lost", request=request)
            if request.url.path.endswith("/runs"):
                return httpx.Response(200, json=[{"thread_id": "t1", "run_id": "r1"}])
            return httpx.Response(200, json={"thread_id": "t1", "run_id": "r1", "status": "interrupted"})

        observation = {}
        async with httpx.AsyncClient(base_url="http://fixture", transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(httpx.ReadTimeout):
                await execute_one(client, "t1", {}, observation, fresh_thread=True)
        assert posts == ["/api/threads/t1/runs", "/api/threads/t1/runs/r1/cancel"]
        assert cancelled[0] and observation["submission_identity_recovered"]
        assert observation["cancellation_confirmed"]

    asyncio.run(run())


def test_multiple_runs_in_recovery_scope_are_not_arbitrarily_cancelled():
    async def run():
        def handler(request):
            if request.method == "POST":
                raise httpx.ReadTimeout("acknowledgement lost", request=request)
            return httpx.Response(200, json=[{"thread_id": "t1", "run_id": "r1"}, {"thread_id": "t1", "run_id": "r2"}])

        observation = {}
        async with httpx.AsyncClient(base_url="http://fixture", transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(httpx.ReadTimeout):
                await execute_one(client, "t1", {}, observation, fresh_thread=True)
        assert not observation["cancel_requested"]
        assert observation["outcome"] == "submission_unconfirmed"

    asyncio.run(run())


@pytest.mark.parametrize("budget", [0, -1, float("inf"), float("nan"), True])
def test_time_budget_must_be_finite_and_positive(budget):
    async def run():
        async with httpx.AsyncClient(base_url="http://fixture", transport=httpx.MockTransport(lambda request: pytest.fail("must reject before HTTP"))) as client:
            with pytest.raises(ValueError):
                await execute_one(client, "t1", {}, {}, budget_seconds=budget)

    asyncio.run(run())


def test_late_terminal_response_retains_native_success_but_marks_client_deadline():
    async def run():
        now = [0.0]

        def handler(request):
            now[0] = 2.0
            return httpx.Response(200, json={"thread_id": "t1", "run_id": "r1", "status": "success"})

        observation = {}
        async with httpx.AsyncClient(base_url="http://fixture", transport=httpx.MockTransport(handler)) as client:
            result = await execute_one(client, "t1", {}, observation, budget_seconds=1, clock=lambda: now[0])
        assert result["status"] == "success"
        assert observation["client_timed_out"] and not observation["cancel_requested"]

    asyncio.run(run())
