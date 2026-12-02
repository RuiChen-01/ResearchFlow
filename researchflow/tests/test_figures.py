"""Descriptive plot data preserve denominators, missing values and control scope."""

import copy
import csv
import json

import pytest

from researchflow.evaluation import figures, review


@pytest.fixture
def data():
    return {
        "schema_version": 1,
        "kind": "descriptive_frozen_smoke",
        "jobs": [
            {"case_id": "A01", "variant": "B0", "run_id": "r1", "batch_index": 1, "native_status": "success", "client_timed_out": False, "input_tokens": 100, "output_tokens": 20, "cached_tokens": 80, "duration_ms": 2000, "tool_calls": 0},
            {"case_id": "A01", "variant": "B1", "run_id": "r2", "batch_index": 1, "native_status": "error", "input_tokens": 0, "output_tokens": None, "cached_tokens": 0, "duration_ms": None, "tool_calls": None},
            {"case_id": "A02", "variant": "B0", "run_id": "r3", "batch_index": 2, "native_status": "interrupted", "input_tokens": None, "output_tokens": None, "cached_tokens": None, "duration_ms": 100, "tool_calls": None},
        ],
        "controls": [{"run_id": "control", "native_status": "interrupted", "input_tokens": None}],
        "batches": {"batch-one": 1, "batch-two": 2},
        "summary": {"native_status_counts": {"success": 1, "error": 1, "interrupted": 1}},
        "all_submissions_status_counts": {"success": 1, "error": 1, "interrupted": 2},
    }


def test_coordinates_do_not_double_count_cache_or_replace_unknown_with_zero(data):
    values = figures.series(data)
    assert values["total_tokens"] == [120, None, None]
    assert values["cached_tokens"] == [80, 0, None]
    assert values["duration_seconds"] == [2.0, None, 0.1]
    assert values["tool_calls"] == [0, None, None]


def test_stats_keep_batch_variant_denominators_and_missing_failure(data):
    stats = figures.descriptive_stats(data)
    baseline = next(row for row in stats if (row["batch_index"], row["variant"], row["metric"]) == (1, "B0", "total_tokens"))
    assert baseline == {"batch_index": 1, "variant": "B0", "metric": "total_tokens", "attempts": 1, "known": 1, "missing": 0, "mean": 120, "median": 120}
    failed = next(row for row in stats if (row["batch_index"], row["variant"], row["metric"]) == (1, "B1", "total_tokens"))
    assert failed["attempts"] == failed["missing"] == 1
    assert failed["known"] == 0 and failed["mean"] is failed["median"] is None
    assert all("p95" not in row and "savings" not in row for row in stats)


@pytest.mark.parametrize("field,value", [("duration_ms", True), ("input_tokens", -1), ("tool_calls", 0.5), ("input_tokens", float("nan")), ("cached_tokens", 101), ("duration_ms", 10**13), ("variant", "../../secret"), ("batch_index", True)])
def test_bad_coordinates_refused_before_render(data, field, value, tmp_path):
    data["jobs"][0][field] = value
    with pytest.raises(ValueError):
        figures.render(data, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_duplicates_empty_and_excessive_rows_refused(data):
    for jobs in [[], [data["jobs"][0]] * 2, [data["jobs"][0]] * 25]:
        with pytest.raises(ValueError):
            figures.series({**data, "jobs": jobs})


def test_csv_missing_and_zero_exclusive_bundle_and_controls(data, tmp_path):
    output = tmp_path / "out"
    figures.write_data(data, output)
    with (output / "runs.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert rows[1]["input_tokens"] == "0" and rows[1]["output_tokens"] == ""
    exported = json.loads((output / "chart-data.json").read_text())
    assert len(exported["controls"]) == 1 and len(exported["jobs"]) == 3
    original = (output / "chart-data.json").read_bytes()
    with pytest.raises(FileExistsError):
        figures.write_data(data, output)
    assert (output / "chart-data.json").read_bytes() == original


@pytest.fixture
def batch(tmp_path, monkeypatch):
    monkeypatch.setattr(review, "ROOT", tmp_path)
    folder = tmp_path / "docs/researchflow/evidence/batch/A01-B0"
    folder.mkdir(parents=True)
    job = {
        "case_id": "A01",
        "variant": "B0",
        "run_id": "r1",
        "thread_id": "t1",
        "native_status": "success",
        "client_timed_out": False,
        "duration_ms": 100,
        "input_tokens": 100,
        "output_tokens": 20,
        "cached_tokens": 30,
        "tool_calls": 0,
        "usage_reconciled": True,
    }
    metrics = {**job, "status": "success", "model_name": "fixture-model", "commit": "fixture"}
    for name, value in [("job.json", job), ("metrics.json", metrics), ("input.json", {"prompt": "Synthetic"}), ("answer.json", {"parsed": None})]:
        (folder / name).write_text(json.dumps(value), encoding="utf-8")
    (folder.parent / "summary.json").write_text(json.dumps({"jobs": [job]}), encoding="utf-8")
    control = folder.parent.parent / "control.json"
    control.write_text(
        json.dumps({"purpose": "synthetic control", "run_id": "control", "duration_ms": 50, "client_timed_out": True, "cancellation_confirmed": True, "final_run": {"status": "interrupted", "total_input_tokens": 0}}), encoding="utf-8"
    )
    return folder.parent, control


def test_collect_and_cli_bind_sources_and_separate_control(batch, tmp_path):
    path, control = batch
    data = figures.collect_data([path], [control])
    assert len(data["jobs"]) == len(data["controls"]) == 1
    assert data["summary"]["attempted_jobs"] == 1
    assert data["all_submissions_status_counts"] == {"success": 1, "interrupted": 1}
    assert data["controls"][0]["input_tokens"] is None
    assert data["human_quality"] is data["estimated_cost"] is None
    assert len(data["source_file_sha256"]) == 4
    assert figures.main(["collect", "--batch", str(path), "--control", str(control), "--output", str(tmp_path / "out")]) == 0


@pytest.mark.parametrize("change", [{"run_id": "other"}, {"status": "error"}, {"input_tokens": 999}, {"usage_reconciled": False}])
def test_inconsistent_archived_metric_refused(batch, change):
    path, control = batch
    metric_path = path / "A01-B0/metrics.json"
    metrics = json.loads(metric_path.read_text())
    metrics.update(change)
    metric_path.write_text(json.dumps(metrics))
    with pytest.raises(ValueError):
        figures.collect_data([path], [control])


def test_duplicate_controls_are_not_double_counted(batch):
    path, control = batch
    with pytest.raises(ValueError):
        figures.collect_data([path], [control, control])


def test_mean_and_median_use_known_values_only(data):
    row = copy.deepcopy(data["jobs"][0])
    row.update(run_id="r4", input_tokens=200)
    data["jobs"].append(row)
    metric = next(row for row in figures.descriptive_stats(data) if (row["batch_index"], row["variant"], row["metric"]) == (1, "B0", "total_tokens"))
    assert metric["attempts"] == metric["known"] == 2
    assert metric["mean"] == metric["median"] == 170
