"""Descriptive small-batch summaries; no inferred quality or pricing."""

import csv
import json
from collections import Counter
from pathlib import Path


def recover_partial_jobs(output: Path) -> list[dict]:
    """Recover saved attempts after collection/client failures, without API calls."""
    jobs = []
    for folder in sorted(output.glob("A*-B*")):
        if not folder.is_dir():
            continue
        complete = folder / "job.json"
        if complete.is_file():
            jobs.append(json.loads(complete.read_text(encoding="utf-8")))
            continue
        observed = folder / "observation.json"
        if not observed.is_file():
            continue  # No observed run-submission attempt to count.
        observation = json.loads(observed.read_text(encoding="utf-8"))
        native = observation.get("final_run") or {}
        metric_path = folder / "metrics.json"
        metrics = json.loads(metric_path.read_text(encoding="utf-8")) if metric_path.is_file() else {}
        jobs.append(
            {
                "case_id": observation.get("case_id"),
                "variant": observation.get("variant"),
                "thread_id": observation.get("thread_id"),
                "run_id": observation.get("run_id"),
                "native_status": native.get("status"),
                "client_timed_out": observation.get("client_timed_out"),
                "duration_ms": observation.get("duration_ms"),
                "input_tokens": metrics.get("input_tokens"),
                "output_tokens": metrics.get("output_tokens"),
                "cached_tokens": metrics.get("cached_tokens"),
                "tool_calls": metrics.get("tool_calls"),
                "failed_tool_calls": metrics.get("failed_tool_calls"),
                "usage_reconciled": metrics.get("usage_reconciled", False),
                "answer_json_parsed": None,
                "task_completion": None,
                "estimated_cost": None,
                "collection_incomplete": True,
            }
        )
    return jobs


def summarize_jobs(jobs: list[dict]) -> dict:
    """Retain all attempted jobs, including timeout/error/unknown outcomes."""
    return {
        "attempted_jobs": len(jobs),
        "native_status_counts": dict(Counter(job.get("native_status") or "unknown" for job in jobs)),
        "native_successes": sum(job.get("native_status") == "success" for job in jobs),
        "on_time_successes": sum(job.get("native_status") == "success" and job.get("client_timed_out") is False and type(job.get("duration_ms")) is int and job["duration_ms"] >= 0 for job in jobs),
        "client_timeouts": sum(job.get("client_timed_out") is True for job in jobs),
        "missing_duration_jobs": sum(job.get("duration_ms") is None for job in jobs),
        "unreconciled_usage_jobs": sum(job.get("usage_reconciled") is not True for job in jobs),
        "human_quality_score": None,
        "estimated_cost": None,
    }


def write_tables(output: Path, jobs: list[dict]) -> None:
    """Write exclusive raw CSV and annotated Markdown; unknown never becomes zero."""
    columns = [
        "case_id",
        "variant",
        "native_status",
        "client_timed_out",
        "duration_ms",
        "input_tokens",
        "output_tokens",
        "cached_tokens",
        "tool_calls",
        "failed_tool_calls",
        "usage_reconciled",
        "answer_json_parsed",
        "task_completion",
        "estimated_cost",
        "run_id",
        "thread_id",
    ]
    with (output / "results.csv").open("x", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=columns)
        writer.writeheader()
        for job in jobs:
            writer.writerow({key: job.get(key) for key in columns})
    lines = [
        "# Small live batch: execution observations",
        "",
        "One run per case/variant; descriptive smoke results, not quality/cost improvement evidence.",
        "Duration is client submit-to-observed-terminal monotonic time, including polling and cancellation confirmation.",
        "Cache reads are part of input tokens. CSV empty cells and Markdown null mean unknown, never zero.",
        "Native success is separate from client deadline and human task completion. No human score or price estimate is inferred.",
        "",
        "| Case | Variant | Native status | Client timeout | Duration ms | Input | Output | Cached input | Tool results |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for job in jobs:
        values = [job.get(key) for key in ["case_id", "variant", "native_status", "client_timed_out", "duration_ms", "input_tokens", "output_tokens", "cached_tokens", "tool_calls"]]
        lines.append("| " + " | ".join("null" if value is None else str(value) for value in values) + " |")
    with (output / "results.md").open("x", encoding="utf-8") as target:
        target.write("\n".join(lines) + "\n")
