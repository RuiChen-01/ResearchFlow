"""All outcomes and unknowns remain visible in the batch denominator/tables."""

import csv
import json

import pytest

from researchflow.evaluation.reporting import recover_partial_jobs, summarize_jobs, write_tables


def test_failure_timeout_and_unknown_are_not_filtered_out():
    jobs = [
        {"native_status": "success", "client_timed_out": False, "duration_ms": 100, "usage_reconciled": True},
        {"native_status": "error", "client_timed_out": False},
        {"native_status": "interrupted", "client_timed_out": True},
        {"native_status": None},
        {"native_status": "success", "client_timed_out": True},
    ]
    summary = summarize_jobs(jobs)
    assert summary["attempted_jobs"] == 5
    assert summary["native_successes"] == 2
    assert summary["on_time_successes"] == 1
    assert summary["client_timeouts"] == 2
    assert summary["native_status_counts"] == {"success": 2, "error": 1, "interrupted": 1, "unknown": 1}
    assert summary["human_quality_score"] is summary["estimated_cost"] is None


def test_tables_keep_zero_distinct_from_unknown_and_refuse_overwrite(tmp_path):
    jobs = [{"case_id": "A01", "variant": "B0", "native_status": "error", "input_tokens": 0, "output_tokens": None}]
    write_tables(tmp_path, jobs)
    with (tmp_path / "results.csv").open(encoding="utf-8") as source:
        row = next(csv.DictReader(source))
    assert row["input_tokens"] == "0" and row["output_tokens"] == ""
    assert "| null |" in (tmp_path / "results.md").read_text(encoding="utf-8")
    before = (tmp_path / "results.csv").read_bytes()
    with pytest.raises(FileExistsError):
        write_tables(tmp_path, jobs)
    assert (tmp_path / "results.csv").read_bytes() == before


def test_partial_collection_keeps_failed_attempt_and_unknown_usage(tmp_path):
    folder = tmp_path / "A03-B0"
    folder.mkdir()
    (folder / "observation.json").write_text(json.dumps({"case_id": "A03", "variant": "B0", "thread_id": "t1", "run_id": "r1", "client_timed_out": True, "final_run": {"status": "interrupted", "total_input_tokens": 0}}))
    rows = recover_partial_jobs(tmp_path)
    assert len(rows) == 1 and rows[0]["native_status"] == "interrupted"
    assert rows[0]["input_tokens"] is None  # Do not promote native default zero.
    assert summarize_jobs(rows)["attempted_jobs"] == 1
    assert summarize_jobs(rows)["on_time_successes"] == 0


def test_unknown_duration_cannot_prove_an_on_time_success():
    summary = summarize_jobs([{"native_status": "success", "client_timed_out": False, "duration_ms": None}])
    assert summary["native_successes"] == 1
    assert summary["on_time_successes"] == 0
