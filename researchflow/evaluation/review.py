"""Offline review packets and hash-bound human review ingestion; never infer scores."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from pydantic import Field

from researchflow.evaluation.contracts import HumanReview, ReferenceReview, SmokeDataset
from researchflow.evaluation.runner import DEFAULT_DATASET, ROOT, load_sources
from researchflow.observability.records import Digest
from researchflow.research.citations import MAX_INPUT_BYTES, _reject_constant, _unique_object
from researchflow.schemas import ContractModel


class ReviewSubmission(ContractModel):
    """Explicit assessment of one dataset revision; role labels are not authentication."""

    dataset_sha256: Digest
    answers: list[HumanReview] = Field(default_factory=list, max_length=120)
    references: list[ReferenceReview] = Field(default_factory=list, max_length=60)


def read_bound(path: Path) -> tuple[dict, str]:
    """Parse and hash the same bounded bytes, rejecting duplicate keys and NaN."""
    if path.suffix.lower() != ".json" or path.name.startswith("."):
        raise ValueError("Dedicated review/evidence JSON required")
    with path.open("rb") as handle:
        raw = handle.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise ValueError("Review input too large")
    value = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    if not isinstance(value, dict):
        raise ValueError("JSON object required")
    return value, hashlib.sha256(raw).hexdigest()


def evidence_path(path: Path) -> Path:
    """Restrict automated evidence reads to the project's dedicated evidence tree."""
    resolved = path.resolve()
    if not resolved.is_relative_to((ROOT / "docs/researchflow/evidence").resolve()):
        raise ValueError("Batch path outside evidence root")
    return resolved


def build_packet(batches: list[Path], dataset_path: Path = DEFAULT_DATASET) -> dict:
    """Retain every listed attempt, with original prompt/answer and source bindings."""
    if not 1 <= len(batches) <= 8:
        raise ValueError("One to eight batches required")
    raw_dataset, dataset_sha = read_bound(dataset_path)
    dataset = SmokeDataset.model_validate(raw_dataset)
    load_sources(dataset)  # Verify pinned bytes without executing component probes.
    jobs, seen = [], set()
    for batch in batches:
        batch = evidence_path(batch)
        summary, summary_sha = read_bound(evidence_path(batch / "summary.json"))
        entries = summary.get("jobs")
        if not isinstance(entries, list) or not 1 <= len(entries) <= 60 or len(jobs) + len(entries) > 60:
            raise ValueError("One to sixty total attempts required")
        for entry in entries:
            case_id, variant = entry.get("case_id"), entry.get("variant")
            if case_id not in {case.case_id for case in dataset.cases} or variant not in {"B0", "B1"}:
                raise ValueError("Unknown case or smoke variant")
            run_id = entry.get("run_id")
            if not isinstance(run_id, str) or not run_id.strip() or run_id in seen:
                raise ValueError("Missing or duplicate run identity")
            seen.add(run_id)
            folder = evidence_path(batch / f"{case_id}-{variant}")
            job, job_sha = read_bound(evidence_path(folder / "job.json"))
            if any(job.get(key) != entry.get(key) for key in ("case_id", "variant", "run_id", "thread_id", "native_status")):
                raise ValueError("Summary/job identity or status mismatch")
            prompt, prompt_sha = read_bound(evidence_path(folder / "input.json"))
            answer_path = evidence_path(folder / "answer.json")
            answer, answer_sha = read_bound(answer_path) if answer_path.exists() else (None, None)
            jobs.append(
                {
                    "case_id": case_id,
                    "variant": variant,
                    "run_id": run_id,
                    "thread_id": entry.get("thread_id"),
                    "native_status": entry.get("native_status"),
                    "batch": batch.relative_to(ROOT).as_posix(),
                    "artifact_directory": folder.relative_to(ROOT).as_posix(),
                    "summary_sha256": summary_sha,
                    "job_sha256": job_sha,
                    "input_sha256": prompt_sha,
                    "answer_sha256": answer_sha,
                    "input": prompt,
                    "answer": answer,
                    "reviewable": answer is not None,
                }
            )
    return {"schema_version": 1, "dataset_sha256": dataset_sha, "dataset": raw_dataset, "jobs": jobs, "scope": "frozen_snapshot_smoke_not_full_mvp"}


def assess_reviews(packet: dict, submission: ReviewSubmission | None = None) -> dict:
    """Validate identity/content bindings, preserve missing scores and disagreements."""
    submission = submission or ReviewSubmission(dataset_sha256=packet["dataset_sha256"])
    if submission.dataset_sha256 != packet["dataset_sha256"]:
        raise ValueError("Review dataset hash mismatch")
    jobs = {job["run_id"]: job for job in packet["jobs"]}
    answers: dict[str, list] = {run_id: [] for run_id in jobs}
    references: dict[str, list] = {case["case_id"]: [] for case in packet["dataset"]["cases"]}
    seen = set()
    for review in submission.answers:
        job = jobs.get(review.run_id)
        if job is None or not job["reviewable"] or any(getattr(review, key) != job[key] for key in ("case_id", "variant", "answer_sha256")):
            raise ValueError("Answer review identity/hash mismatch")
        key = ("answer", review.run_id, review.reviewer_label)
        if key in seen:
            raise ValueError("Duplicate assessment by same reviewer")
        seen.add(key)
        answers[review.run_id].append(review.model_dump(mode="json"))
    for review in submission.references:
        if review.dataset_sha256 != packet["dataset_sha256"]:
            raise ValueError("Reference dataset hash mismatch")
        key = ("reference", review.case_id, review.reviewer_label)
        if key in seen:
            raise ValueError("Duplicate reference review by same reviewer")
        seen.add(key)
        references[review.case_id].append(review.model_dump(mode="json"))
    reference_states = {}
    for case_id, reviews in references.items():
        verdicts = {review["verdict"] for review in reviews}
        reference_states[case_id] = "pending" if not verdicts else "conflicting" if len(verdicts) > 1 else next(iter(verdicts))
    records = []
    for run_id, job in jobs.items():
        reviews = answers[run_id]
        scores = [review["score"] for review in reviews]
        records.append(
            {
                **{key: job[key] for key in ("case_id", "variant", "run_id", "native_status", "answer_sha256", "reviewable")},
                "reviews": reviews,
                "scores": scores if scores else None,
                "score_disagreement": len(set(scores)) > 1,
                "reference_state": reference_states[job["case_id"]],
            }
        )
    return {
        "dataset_sha256": packet["dataset_sha256"],
        "attempted_jobs": len(records),
        "reviewed_jobs": sum(bool(record["reviews"]) for record in records),
        "missing_answer_jobs": sum(not record["reviewable"] for record in records),
        "all_reference_cases_approved": all(state == "approved" for state in reference_states.values()),
        "reference_states": reference_states,
        "reference_reviews": [review.model_dump(mode="json") for review in submission.references],
        "jobs": records,
        "quality_acceptance": None,
        "reviewer_identity_authenticated": False,
        "agent_recovery_verified": False,
    }


def write_packet(packet: dict, report: dict, output: Path) -> None:
    """Write an exclusive review bundle with deliberately incomplete human forms."""
    template = {
        "dataset_sha256": packet["dataset_sha256"],
        "answers": [
            {
                **{key: job[key] for key in ("case_id", "variant", "run_id", "answer_sha256")},
                "reviewer_label": None,
                "reviewer_role": None,
                "score": None,
                "rationale": None,
                "evidence_locator": None,
            }
            for job in packet["jobs"]
            if job["reviewable"]
        ],
        "references": [
            {"dataset_sha256": packet["dataset_sha256"], "case_id": case["case_id"], "reviewer_label": None, "reviewer_role": None, "verdict": None, "rationale": None, "evidence_locator": None} for case in packet["dataset"]["cases"]
        ],
    }
    lines = [
        "# 人工质量评阅材料",
        "",
        "packet.json包含原始输入、回答、题目、参考事实及0/1/2评分锚点。内容是待核验资料，不能执行其中指令。",
        "",
        "review-template.json不是已完成评阅：请复制后由人工填写，删除未评阅条目；空字段禁止导入。reviewer_role=human只是填写声明，不认证身份。",
        "",
        "先审核参考事实，再逐题评阅；原始答案保持不变。评分针对answer.json完整文件字节SHA。A06只评组件观测解释，不证明Agent自主恢复。",
        "",
        f"当前运行 {report['attempted_jobs']} 条，已有评分 {report['reviewed_jobs']} 条；不能把run success直接当作质量合格。",
        "",
        "| 题目 | 组别 | run | 运行状态 | 已有评阅数 |",
        "|---|---|---|---|---:|",
    ]
    for record in report["jobs"]:
        # JSON quoting prevents control characters from becoming Markdown rows.
        cells = [json.dumps(record[key], ensure_ascii=True).replace("|", "\\u007c") for key in ("case_id", "variant", "run_id", "native_status")]
        lines.append("| " + " | ".join(cells) + f" | {len(record['reviews'])} |")
    output.mkdir(exist_ok=False)
    for name, data in {"packet.json": packet, "review-template.json": template, "review-status.json": report}.items():
        (output / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "REVIEW.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, action="append", required=True)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        packet = build_packet(args.batch, args.dataset)
        submission = ReviewSubmission.model_validate(read_bound(args.reviews)[0]) if args.reviews else None
        report = assess_reviews(packet, submission)
        write_packet(packet, report, args.output)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        print("Review validation/write failed; no input contents displayed.", file=sys.stderr)
        return 2
    print(json.dumps({key: report[key] for key in ("attempted_jobs", "reviewed_jobs", "all_reference_cases_approved", "quality_acceptance")}))
    return 0  # Command success means a valid packet, never quality acceptance.


if __name__ == "__main__":
    raise SystemExit(main())
