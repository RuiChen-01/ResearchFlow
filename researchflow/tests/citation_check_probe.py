"""Reproducible offline checker examples; all paper metadata is synthetic."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "researchflow/tests/fixtures/citation-check.synthetic.json"


def collect_evidence() -> dict:
    """Exercise production checking and CLI, without Agent or sandbox integration."""
    import pydantic

    from researchflow.research.citations import CitationCheckInput, verify_citations
    from researchflow.tests.skill_discovery_probe import install_preview_guards

    guards = install_preview_guards()
    base = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    cases: list[tuple[str, dict, str, set[str]]] = [("valid_synthetic", base, "passed", set())]

    def changed(name: str, expected: str, required: set[str]) -> dict:
        payload = deepcopy(base)
        cases.append((name, payload, expected, required))
        return payload

    changed("unknown_evidence", "failed", {"unknown_evidence_id"})["references"][0]["evidence_id"] = "Missing"
    changed("unknown_number", "failed", {"unknown_reference_number"})["body"] = "Synthetic [999]"
    item = changed("duplicate_number", "failed", {"duplicate_reference_number", "ambiguous_reference_number"})
    item["references"].append(deepcopy(item["references"][0]))
    item = changed("duplicate_evidence", "failed", {"duplicate_evidence_id", "ambiguous_evidence_id"})
    item["evidence"].append(deepcopy(item["evidence"][0]))
    changed("missing_reference_url", "failed", {"missing_reference_url"})["references"][0]["url"] = None
    changed("missing_evidence_url", "failed", {"missing_evidence_url"})["evidence"][0]["paper"]["url"] = None
    changed("title_mismatch", "failed", {"metadata_mismatch"})["references"][0]["title"] = "Wrong synthetic title"
    changed("id_version_mismatch", "failed", {"metadata_mismatch"})["references"][0]["paper_id"] += "v2"
    changed("invented_url", "failed", {"metadata_mismatch"})["references"][0]["url"] = "https://example.org/invented"
    changed("omitted_author", "passed_with_warnings", {"omitted_metadata"})["references"][0]["authors"] = None
    changed("unsupported_range", "failed", {"unsupported_citation_marker"})["body"] += " [1-2]"
    changed("fenced_example_ignored", "passed", set())["body"] += "\n```\n[999]\n```\n"
    outcomes = []
    for name, payload, expected, required in cases:
        result = verify_citations(CitationCheckInput.model_validate(payload))
        observed = {item.code for item in result.findings}
        if result.status != expected or not required <= observed:
            raise AssertionError(f"Unexpected checker outcome: {name}")
        outcomes.append({"case": name, **result.model_dump(mode="json")})

    cli = []
    with tempfile.TemporaryDirectory(prefix="researchflow-citations-") as directory:
        path = Path(directory) / "synthetic-input.json"
        for payload, expected_exit, expected_status in [(base, 0, "passed"), (cases[1][1], 1, "failed"), ({"private-sentinel": True}, 2, "invalid_input")]:
            path.write_text(json.dumps(payload), encoding="utf-8")
            process = subprocess.run([sys.executable, "-m", "researchflow.research.citations", "--input", str(path)], cwd=ROOT, capture_output=True, text=True, timeout=15)
            output = json.loads(process.stdout)
            if process.returncode != expected_exit or output["status"] != expected_status or "private-sentinel" in process.stdout + process.stderr:
                raise AssertionError("Unexpected checker CLI outcome")
            cli.append({"exit_code": process.returncode, "status": output["status"], "stderr_present": bool(process.stderr)})
    sources = [
        "researchflow/research/citations.py",
        "researchflow/schemas.py",
        "researchflow/research/identifiers.py",
        "researchflow/tests/test_citations.py",
        "researchflow/tests/citation_check_probe.py",
        "researchflow/tests/skill_discovery_probe.py",
        "researchflow/tests/fixtures/citation-check.synthetic.json",
    ]
    if guards != {"protected_file_attempts": 0, "network_attempts": 0}:
        raise AssertionError("Unexpected protected file or network access")
    return {
        "verification": "stage-3.2-offline-citation-check",
        "upstream_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "environment": {"python": platform.python_version(), "pydantic": pydantic.__version__},
        "scope": {
            "synthetic_metadata_only": True,
            "arxiv_requests": 0,
            "model_requests": 0,
            "agent_integrated": False,
            "skill_script_integrated": False,
            "sandbox_executed": False,
            "claim_support_verified": False,
            "source_authenticity_verified": False,
            "cli_children_scope": "local checker only; parent audit guard does not propagate to children",
        },
        "parent_access_guards": guards,
        "cases": outcomes,
        "cli": cli,
        "code_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    evidence = collect_evidence()
    with options.output.open("x", encoding="utf-8", newline="\n") as target:
        json.dump(evidence, target, ensure_ascii=False, indent=2)
        target.write("\n")
    print("PASS: synthetic citation checks and CLI exits 0/1/2; no Agent integration")


if __name__ == "__main__":
    main()
