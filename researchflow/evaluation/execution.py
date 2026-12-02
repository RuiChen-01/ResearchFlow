"""Bounded Gateway execution: monotonic observation and confirmed cancellation."""

import asyncio
from collections.abc import Awaitable, Callable
from math import isfinite
from time import monotonic

import httpx

TERMINAL = {"success", "error", "timeout", "interrupted"}
ACTIVE = {"pending", "running"}


async def _get_run(client: httpx.AsyncClient, thread_id: str, run_id: str) -> dict:
    response = await client.get(f"/api/threads/{thread_id}/runs/{run_id}")
    response.raise_for_status()
    record = response.json()
    if not isinstance(record, dict) or record.get("run_id") != run_id or record.get("thread_id") != thread_id:
        raise ValueError("Run identity mismatch")
    return record


async def cancel_and_confirm(client: httpx.AsyncClient, thread_id: str, run_id: str, *, clock: Callable[[], float], sleep: Callable[[float], Awaitable[None]], grace: float) -> dict | None:
    """Request cancel once, then verify terminal status within a separate grace."""
    try:
        async with asyncio.timeout(grace):
            response = await client.post(f"/api/threads/{thread_id}/runs/{run_id}/cancel", json={})
            # A concurrent terminal transition can reject cancel; still check status.
            if response.status_code not in {200, 202, 409}:
                return None
            deadline = clock() + grace
            while clock() < deadline:
                record = await _get_run(client, thread_id, run_id)
                if record["status"] in TERMINAL:
                    return record
                await sleep(0.25)
    except (httpx.HTTPError, TimeoutError, ValueError, KeyError, TypeError):
        return None
    return None


async def execute_one(
    client: httpx.AsyncClient,
    thread_id: str,
    body: dict,
    observation: dict,
    *,
    budget_seconds: float = 180,
    cancel_grace_seconds: float = 15,
    fresh_thread: bool = False,
    clock: Callable[[], float] = monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> dict:
    """Time submit-to-observed-terminal; never retry an ambiguous run creation."""
    if not all(type(value) in {int, float} and isfinite(value) and value > 0 for value in (budget_seconds, cancel_grace_seconds)):
        raise ValueError("Positive time bounds required")
    started = clock()
    run_id = None
    observation.update(cancel_requested=False, cancellation_confirmed=False, client_timed_out=False, duration_ms=None, duration_boundary=None)
    try:
        async with asyncio.timeout(budget_seconds):
            response = await client.post(f"/api/threads/{thread_id}/runs", json=body)
            response.raise_for_status()
            record = response.json()
            run_id = record["run_id"]
            observation["run_id"] = run_id
            if record.get("thread_id") != thread_id:
                raise ValueError("Submitted run belongs to another thread")
            while record["status"] in ACTIVE:
                if clock() - started >= budget_seconds:
                    raise TimeoutError()
                await sleep(1)
                record = await _get_run(client, thread_id, run_id)
            observation["final_run"] = record
            if record["status"] not in TERMINAL:
                observation["outcome"] = "requires_input"
                raise ValueError("Run did not reach a final terminal state")
            if clock() - started > budget_seconds:
                observation["client_timed_out"] = True
    except BaseException as error:
        observation["error_type"] = type(error).__name__
        observation["client_timed_out"] = isinstance(error, TimeoutError)
        observation["outcome"] = "submission_unconfirmed" if run_id is None else "client_error_or_timeout"
        if run_id is None and fresh_thread:
            # Only the caller's newly-created, single-submission thread is eligible.
            # Read once to recover a lost acknowledgement; never POST the run again.
            try:
                async with asyncio.timeout(cancel_grace_seconds):
                    response = await client.get(f"/api/threads/{thread_id}/runs")
                    response.raise_for_status()
                    records = response.json()
                    if isinstance(records, list) and len(records) == 1 and records[0].get("thread_id") == thread_id and isinstance(records[0].get("run_id"), str):
                        run_id = records[0]["run_id"]
                        observation.update(run_id=run_id, submission_identity_recovered=True)
            except (httpx.HTTPError, TimeoutError, ValueError, TypeError, AttributeError):
                pass
        if run_id is not None:
            observation["cancel_requested"] = True
            record = await asyncio.shield(cancel_and_confirm(client, thread_id, run_id, clock=clock, sleep=sleep, grace=cancel_grace_seconds))
            observation["cancellation_confirmed"] = record is not None
            if record is not None:
                observation["final_run"] = record
                elapsed = clock() - started
                if elapsed < 0:
                    raise ValueError("Monotonic clock regressed") from None
                observation["duration_ms"] = int(elapsed * 1000)
                observation["duration_boundary"] = "client_submit_to_terminal_monotonic"
        if not observation["client_timed_out"] or not observation["cancellation_confirmed"]:
            # Unknown submission/cancellation cannot be reported as a completed job.
            raise
        observation["outcome"] = "client_timeout_terminal_confirmed"
        return observation["final_run"]
    elapsed = clock() - started
    if elapsed < 0:
        raise ValueError("Monotonic clock regressed")
    observation.update(outcome="terminal_observed_after_deadline" if observation["client_timed_out"] else "terminal_observed", duration_ms=int(elapsed * 1000), duration_boundary="client_submit_to_terminal_monotonic")
    return observation["final_run"]


async def download_messages(client: httpx.AsyncClient, thread_id: str, run_id: str) -> tuple[list[dict], list[dict]]:
    """Save native backward pages and derive chronological pages for the reducer."""
    raw_pages = []
    before = None
    for _ in range(20):
        params = {"limit": 200}
        if before is not None:
            params["before_seq"] = before
        response = await client.get(f"/api/threads/{thread_id}/runs/{run_id}/messages", params=params)
        response.raise_for_status()
        page = response.json()
        if not isinstance(page, dict) or type(page.get("has_more")) is not bool or not isinstance(page.get("data"), list) or len(page["data"]) > 200:
            raise ValueError("Invalid persisted message page")
        raw_pages.append({"request_before_seq": before, "response": page})
        if not page["has_more"]:
            ordered = list(reversed(raw_pages))
            normalized = [{"data": item["response"]["data"], "has_more": index < len(ordered) - 1} for index, item in enumerate(ordered)]
            return raw_pages, normalized
        seqs = [row["seq"] for row in page["data"]]
        if not seqs or any(type(seq) is not int or seq <= 0 for seq in seqs):
            raise ValueError("Invalid pagination cursor")
        next_before = min(seqs)
        if before is not None and next_before >= before:
            raise ValueError("Pagination did not advance")
        before = next_before
    raise ValueError("Message page bound exceeded; not a complete download")
