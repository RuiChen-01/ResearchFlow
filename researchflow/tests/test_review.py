"""Review ingestion must bind human claims without manufacturing quality scores."""

import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from researchflow.evaluation import review


def dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def batches(tmp_path, monkeypatch):
    monkeypatch.setattr(review, "ROOT", tmp_path)
    batch = tmp_path / "docs/researchflow/evidence/batch"
    batch.mkdir(parents=True)
    jobs = []
    for case, variant, status in [("A01", "B0", "success"), ("A02", "B1", "error")]:
        folder = batch / f"{case}-{variant}"
        folder.mkdir()
        job = {"case_id": case, "variant": variant, "run_id": f"run-{case}", "thread_id": f"thread-{case}", "native_status": status}
        dump(folder / "job.json", job)
        dump(folder / "input.json", {"prompt": "Frozen fixture input"})
        if status == "success":
            dump(folder / "answer.json", {"raw_model_text": "fixture", "parsed": None, "human_score": None})
        jobs.append(job)
    dump(batch / "summary.json", {"jobs": jobs})
    return [batch]


@pytest.fixture
def packet(batches):
    return review.build_packet(batches)


def submission(packet, score=0, reviewer="fixture-human"):
    job = packet["jobs"][0]
    return {
        "dataset_sha256": packet["dataset_sha256"],
        "answers": [
            {
                **{key: job[key] for key in ("case_id", "variant", "run_id", "answer_sha256")},
                "reviewer_label": reviewer,
                "reviewer_role": "human",
                "score": score,
                "rationale": "Synthetic test rationale",
                "evidence_locator": "Synthetic fixture input",
            }
        ],
        "references": [],
    }


def test_packet_keeps_failed_attempt_and_never_promotes_native_success(packet):
    result = review.assess_reviews(packet)
    assert result["attempted_jobs"] == 2
    assert result["missing_answer_jobs"] == 1
    assert result["reviewed_jobs"] == 0
    assert [job["native_status"] for job in result["jobs"]] == ["success", "error"]
    assert all(job["scores"] is None for job in result["jobs"])
    assert not result["all_reference_cases_approved"]
    assert set(result["reference_states"].values()) == {"pending"}
    assert result["quality_acceptance"] is None


def test_zero_score_retained_without_reference_approval_or_identity_authentication(packet):
    result = review.assess_reviews(packet, review.ReviewSubmission.model_validate(submission(packet)))
    assert result["jobs"][0]["scores"] == [0]
    assert result["reviewed_jobs"] == 1
    assert not result["reviewer_identity_authenticated"]
    assert not result["all_reference_cases_approved"]


@pytest.mark.parametrize("field,value", [("run_id", "other-run"), ("case_id", "A03"), ("variant", "B1"), ("answer_sha256", "0" * 64)])
def test_stale_or_misattributed_review_rejected(packet, field, value):
    data = submission(packet)
    data["answers"][0][field] = value
    with pytest.raises(ValueError):
        review.assess_reviews(packet, review.ReviewSubmission.model_validate(data))


def test_dataset_revision_binding_checked_at_both_levels(packet):
    data = submission(packet)
    data["dataset_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        review.assess_reviews(packet, review.ReviewSubmission.model_validate(data))
    data = submission(packet)
    data["references"] = [{"dataset_sha256": "0" * 64, "case_id": "A01", "reviewer_label": "fixture", "reviewer_role": "human", "verdict": "approved", "rationale": "Synthetic", "evidence_locator": "fixture"}]
    with pytest.raises(ValueError):
        review.assess_reviews(packet, review.ReviewSubmission.model_validate(data))


def test_duplicate_reviewer_rejected_and_distinct_disagreement_preserved(packet):
    data = submission(packet)
    data["answers"].append(copy.deepcopy(data["answers"][0]))
    with pytest.raises(ValueError):
        review.assess_reviews(packet, review.ReviewSubmission.model_validate(data))
    data["answers"][1].update(reviewer_label="fixture-second", score=2)
    result = review.assess_reviews(packet, review.ReviewSubmission.model_validate(data))
    assert result["jobs"][0]["scores"] == [0, 2]
    assert result["jobs"][0]["score_disagreement"]
    assert "mean_score" not in result


def test_missing_answer_cannot_receive_review(packet):
    data = submission(packet)
    job = packet["jobs"][1]
    data["answers"][0].update({key: job[key] for key in ("case_id", "variant", "run_id")})
    with pytest.raises(ValueError):
        review.assess_reviews(packet, review.ReviewSubmission.model_validate(data))


def test_reference_conflict_and_duplicate_are_not_silent_approval(packet):
    data = submission(packet)
    ref = {"dataset_sha256": packet["dataset_sha256"], "case_id": "A01", "reviewer_label": "fixture", "reviewer_role": "human", "verdict": "approved", "rationale": "Synthetic", "evidence_locator": "fixture"}
    data["references"] = [ref, dict(ref)]
    with pytest.raises(ValueError):
        review.assess_reviews(packet, review.ReviewSubmission.model_validate(data))
    data["references"][1].update(reviewer_label="fixture-second", verdict="changes_requested")
    result = review.assess_reviews(packet, review.ReviewSubmission.model_validate(data))
    assert result["reference_states"]["A01"] == "conflicting"
    assert not result["all_reference_cases_approved"]


@pytest.mark.parametrize("score", [True, "2", -1, 3, None])
def test_invalid_scores_rejected(packet, score):
    with pytest.raises(ValidationError):
        review.ReviewSubmission.model_validate(submission(packet, score))


def test_templates_unfilled_exclusive_output_and_actual_cli(batches, tmp_path):
    output = tmp_path / "review-output"
    args = ["--batch", str(batches[0]), "--output", str(output)]
    assert review.main(args) == 0
    template = review.read_bound(output / "review-template.json")[0]
    assert template["answers"][0]["score"] is None
    assert template["answers"][0]["reviewer_role"] is None
    with pytest.raises(ValidationError):
        review.ReviewSubmission.model_validate(template)
    original = (output / "packet.json").read_bytes()
    assert review.main(args) == 2
    assert (output / "packet.json").read_bytes() == original
    assert review.main(["--batch", str(batches[0]), "--reviews", str(output / "review-template.json"), "--output", str(tmp_path / "invalid")]) == 2
    assert not (tmp_path / "invalid").exists()


def test_complete_reference_coverage_does_not_infer_quality_acceptance(packet):
    data = submission(packet)
    data["references"] = [
        {"dataset_sha256": packet["dataset_sha256"], "case_id": case["case_id"], "reviewer_label": "fixture", "reviewer_role": "human", "verdict": "approved", "rationale": "Synthetic only", "evidence_locator": "fixture"}
        for case in packet["dataset"]["cases"]
    ]
    result = review.assess_reviews(packet, review.ReviewSubmission.model_validate(data))
    assert result["all_reference_cases_approved"]
    assert result["quality_acceptance"] is None
    assert not result["agent_recovery_verified"]


def test_summary_job_mismatch_duplicate_and_escaping_batch_refused(batches, tmp_path):
    batch = batches[0]
    with pytest.raises(ValueError):
        review.build_packet([tmp_path])
    with pytest.raises(ValueError):
        review.build_packet([batch, batch])
    path = batch / "A01-B0/job.json"
    job = review.read_bound(path)[0]
    job["native_status"] = "error"
    dump(path, job)
    with pytest.raises(ValueError):
        review.build_packet([batch])


def test_answer_hash_tracks_exact_bytes_and_input_reader_is_bounded(batches, tmp_path):
    first = review.build_packet(batches)
    path = batches[0] / "A01-B0/answer.json"
    path.write_bytes(path.read_bytes() + b"\n")
    second = review.build_packet(batches)
    assert first["jobs"][0]["answer"] == second["jobs"][0]["answer"]
    with pytest.raises(ValueError):
        review.assess_reviews(second, review.ReviewSubmission.model_validate(submission(first)))
    for content in ['{"x":1,"x":2}', '{"x":NaN}', "[]", " " * (review.MAX_INPUT_BYTES + 1)]:
        path = tmp_path / "bad.json"
        path.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            review.read_bound(path)


def test_invalid_import_does_not_echo_payload(batches, tmp_path, capsys):
    path = tmp_path / "invalid.json"
    dump(path, {"private_marker": "must-not-print"})
    assert review.main(["--batch", str(batches[0]), "--reviews", str(path), "--output", str(tmp_path / "out")]) == 2
    assert "must-not-print" not in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_cli_imports_synthetic_zero_score_without_modifying_originals(batches, packet, tmp_path):
    path = tmp_path / "synthetic-review.json"
    dump(path, submission(packet))
    original = (batches[0] / "A01-B0/answer.json").read_bytes()
    output = tmp_path / "imported"
    assert review.main(["--batch", str(batches[0]), "--reviews", str(path), "--output", str(output)]) == 0
    result = review.read_bound(output / "review-status.json")[0]
    assert result["jobs"][0]["scores"] == [0]
    assert result["jobs"][1]["scores"] is None
    assert result["quality_acceptance"] is None
    assert (batches[0] / "A01-B0/answer.json").read_bytes() == original


@pytest.mark.parametrize("change", [{"reviewer_role": "assistant"}, {"rationale": " "}, {"unrecognized": "value"}])
def test_role_reason_and_unknown_fields_are_validated(packet, change):
    data = submission(packet)
    data["answers"][0].update(change)
    with pytest.raises(ValidationError):
        review.ReviewSubmission.model_validate(data)
