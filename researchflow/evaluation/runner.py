"""Offline readiness only: validate frozen sources and run component probes."""

import argparse
import asyncio
import hashlib
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import httpx

from researchflow.evaluation.contracts import SmokeDataset
from researchflow.providers import arxiv
from researchflow.reliability import concurrency, retry
from researchflow.reliability.errors import AcademicError
from researchflow.research.citations import MAX_INPUT_BYTES, CitationCheckInput, _reject_constant, _unique_object, verify_citations
from researchflow.research.publication import read_json
from researchflow.schemas import PaperDetailsResult, PaperSearchRequest

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = ROOT / "researchflow/evaluation/datasets/smoke.v1.json"


def load_sources(dataset: SmokeDataset) -> dict:
    """Only bounded, pinned JSON within evidence or evaluation-fixture roots."""
    allowed = [(ROOT / name).resolve() for name in ("docs/researchflow/evidence", "researchflow/evaluation/fixtures")]
    sources = {}
    for name, source in dataset.sources.items():
        path = (ROOT / source.path).resolve()
        if not any(path.is_relative_to(root) for root in allowed) or path.suffix.lower() != ".json":
            raise ValueError("Source path is outside dedicated fixture roots")
        with path.open("rb") as source_file:
            raw = source_file.read(MAX_INPUT_BYTES + 1)
        if len(raw) > MAX_INPUT_BYTES or hashlib.sha256(raw).hexdigest() != source.sha256:
            raise ValueError("Frozen source hash mismatch")
        sources[name] = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    return sources


async def fault_probe(plan: dict) -> list[dict]:
    """Production provider/retry/gate with MockTransport and isolated virtual time."""
    outcomes = []
    now = [0.0]
    if len(plan["scenarios"]) != 3:
        raise ValueError("Exactly three bounded fault scenarios required")

    async def sleep(delay: float) -> None:
        now[0] += delay
        await asyncio.sleep(0)

    xml = (
        b'<feed xmlns="http://www.w3.org/2005/Atom" xmlns:op="http://a9.com/-/spec/opensearch/1.1/">'
        b"<op:totalResults>1</op:totalResults><op:startIndex>0</op:startIndex>"
        b"<entry><id>https://arxiv.org/abs/2611.00001v1</id><title>Offline synthetic response, not a publication</title></entry></feed>"
    )
    with ExitStack() as stack:
        for module in (arxiv, concurrency, retry):
            stack.enter_context(patch.object(module, "monotonic", lambda: now[0]))
        for module in (concurrency, retry):
            stack.enter_context(patch.object(module, "sleep", sleep))
        stack.enter_context(patch.object(retry, "uniform", lambda lower, upper: 0.0))
        for scenario in plan["scenarios"]:
            stimuli = scenario["responses"]
            if not 1 <= len(stimuli) <= 3 or any(item not in {"429", "503", "timeout", "200"} for item in stimuli):
                raise ValueError("Invalid synthetic fault plan")
            attempts = [0]

            async def handler(request: httpx.Request) -> httpx.Response:
                index = attempts[0]
                attempts[0] += 1
                if index >= len(stimuli):
                    raise ValueError("Unexpected extra HTTP attempt")
                stimulus = stimuli[index]
                if stimulus == "timeout":
                    raise httpx.ReadTimeout("Synthetic fixture timeout", request=request)
                return httpx.Response(int(stimulus), content=xml if stimulus == "200" else b"", headers={"Retry-After": "3"} if stimulus == "429" else {})

            code = None
            count = None
            async with arxiv.ArxivProvider(transport=httpx.MockTransport(handler)) as provider:
                try:
                    response = await provider.search_papers(PaperSearchRequest(query="all:synthetic-fixture", limit=1))
                    count = len(response.data)
                except AcademicError as error:
                    code = error.code.value
            if attempts[0] != scenario["expected_attempts"] or code != scenario["expected_error"] or count != scenario["expected_records"]:
                raise ValueError(f"Synthetic outcome mismatch: attempts={attempts[0]} code={code} records={count}")
            outcomes.append({"scenario": scenario["name"], "http_attempts": attempts[0], "error_code": code, "records": count})
    return outcomes


def run_readiness(dataset: SmokeDataset) -> dict:
    """Check baselines, never treat reference fixtures as Agent answers."""
    dataset = SmokeDataset.model_validate(dataset.model_dump(mode="python", warnings="error"))
    sources = load_sources(dataset)
    by_id = {item["evidence_id"]: item["paper"] for item in sources["dmop"]["evidence"]}
    results = []
    for case in dataset.cases:
        observed: dict = {}
        expected = case.expected
        if case.kind == "title":
            call = next(item for item in sources["attention"]["calls"] if item["tool"] == "get_paper_details")
            paper = PaperDetailsResult.model_validate(call["result"]["structuredContent"]).data
            if paper.title != expected["title"] or paper.paper_id != expected["paper_id"]:
                raise ValueError("Title baseline mismatch")
            observed = {"paper_id": paper.paper_id, "title_matches": True}
        elif case.kind == "years":
            request = PaperSearchRequest(query="frozen snapshot", year_from=expected["year_from"], year_to=expected["year_to"])
            ids = sorted(paper["paper_id"] for paper in by_id.values() if paper["published_at"] is not None and request.year_from <= int(paper["published_at"][:4]) <= request.year_to)
            if ids != sorted(expected["paper_ids"]):
                raise ValueError("Year baseline mismatch")
            observed = {"selected_paper_ids": ids, "date_basis": "first_submission"}
        elif case.kind == "comparison":
            if "without neural training" not in by_id[expected["boundary_comparator"]]["abstract"] or "incremental support vector machine" not in by_id[expected["primary_learning_evidence"]]["abstract"]:
                raise ValueError("Comparison anchors missing")
            observed = {"abstract_anchors_present": True, "semantic_score": None}
        elif case.kind == "access":
            if str(by_id[expected["evidence_id"]]["pdf_url"]) != expected["provided_pdf_url"]:
                raise ValueError("Provided link baseline mismatch")
            observed = {"provided_link_matches": True, "reachability_checked": False, "full_text_read": False}
        elif case.kind == "bad_citation":
            request = CitationCheckInput.model_validate({**sources["bad_draft"], "evidence": sources["dmop"]["evidence"]})
            report = verify_citations(request)
            if report.passed or not any(item.code == "unknown_reference_number" and item.reference_number == expected["unknown_reference"] for item in report.findings):
                raise ValueError("Injected citation was not detected")
            observed = {"checker_status": report.status, "unknown_reference_detected": True}
        elif case.kind == "faults":
            if dataset.sources["faults"].provenance != "synthetic_fault_plan" or expected["transport"] != "httpx.MockTransport" or expected["max_attempts"] != retry.MAX_ATTEMPTS:
                raise ValueError("Fault plan must be explicitly synthetic")
            observed = {"transport": "httpx.MockTransport", "virtual_time": True, "scenarios": asyncio.run(fault_probe(sources["faults"]))}
        results.append({"case_id": case.case_id, "readiness": "ready", "observed": observed, "agent_run_id": None, "agent_task_score": None, "human_reference_approved": False})
    return {
        "dataset_id": dataset.dataset_id,
        "dataset_payload_sha256": hashlib.sha256(dataset.model_dump_json().encode("utf-8")).hexdigest(),
        "source_sha256": {name: source.sha256 for name, source in dataset.sources.items()},
        "evaluation_kind": "offline_case_readiness",
        "source_authenticity_verified": False,
        "model_calls": 0,
        "real_http_requests": 0,
        "cases": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if options.output.exists():
        parser.error("Output already exists; choose a new evidence filename")
    try:
        dataset = SmokeDataset.model_validate(read_json(options.dataset))
        report = run_readiness(dataset)
        with options.output.open("x", encoding="utf-8") as target:
            json.dump(report, target, ensure_ascii=False, indent=2)
            target.write("\n")
    except (OSError, ValueError, TypeError, KeyError, StopIteration, RecursionError):
        print("Offline readiness check failed; inspect dataset contract and pinned sources.", file=sys.stderr)
        raise SystemExit(2) from None
    print("PASS: six offline case-readiness checks; no Agent quality scores or model calls")


if __name__ == "__main__":
    main()
