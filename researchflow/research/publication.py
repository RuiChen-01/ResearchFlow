"""Independent report artifact evaluator; supplied snapshots are not authenticated."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from researchflow.research.citations import MAX_INPUT_BYTES, CitationCheckInput, EvidenceRecord, _reject_constant, _unique_object, verify_citations
from researchflow.schemas import ContractModel


class EvidenceSnapshot(ContractModel):
    evidence: list[EvidenceRecord]


def read_json(path: Path) -> dict:
    """Read dedicated bounded JSON without displaying raw input errors."""
    if path.suffix.lower() != ".json" or path.name.lower() in {"extensions_config.json", "config.json", "_skill_states.json"}:
        raise ValueError("Dedicated JSON required")
    with path.open("rb") as source:
        raw = source.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise ValueError("Input too large")
    return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_object, parse_constant=_reject_constant)


def evaluate_report(snapshot_path: Path, draft_path: Path, output: Path) -> dict:
    """Render from checked fields and save an exclusive bundle, including failures."""
    snapshot = EvidenceSnapshot.model_validate(read_json(snapshot_path))
    draft = read_json(draft_path)
    if not isinstance(draft, dict) or set(draft) != {"body", "references"}:
        raise ValueError("Draft must contain only body and references")
    request = CitationCheckInput.model_validate({**draft, "evidence": [item.model_dump(mode="json") for item in snapshot.evidence]})
    result = verify_citations(request)
    # JSON encoding keeps newlines/control characters in metadata on one visible line.
    # This bibliography is a literal text block, not executable Markdown from metadata.
    bibliography = [json.dumps(item.model_dump(mode="json"), ensure_ascii=False) for item in request.references]
    report = request.body + "\n\n## References (structured metadata)\n\n~~~text\n" + "\n".join(bibliography).replace("~", "\\u007e") + "\n~~~\n"
    files = {
        "evidence.json": snapshot.model_dump_json(indent=2) + "\n",
        "report-input.json": json.dumps(draft, ensure_ascii=False, indent=2) + "\n",
        "report.md": report,
        "citation-check.json": result.model_dump_json(indent=2) + "\n",
    }
    manifest = {
        "schema_version": 1,
        "status": result.status,
        "passed": result.passed,
        "evidence_origin": "caller_supplied_snapshot_not_authenticated",
        "execution": "independent_host_evaluator",
        "agent_execution_verified": False,
        "body_binding": "report.md starts with exact checked body; bibliography rendered from checked references",
        "sha256": {name: hashlib.sha256(content.encode("utf-8")).hexdigest() for name, content in files.items()},
    }
    # All validation precedes output creation. Existing directories are never reused.
    output.mkdir(exist_ok=False)
    for name, content in files.items():
        with (output / name).open("x", encoding="utf-8", newline="\n") as target:
            target.write(content)
    with (output / "manifest.json").open("x", encoding="utf-8", newline="\n") as target:
        json.dump(manifest, target, ensure_ascii=False, indent=2)
        target.write("\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--draft", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        manifest = evaluate_report(args.evidence, args.draft, args.output)
    except (OSError, ValueError, UnicodeError, RecursionError):
        print('{"status":"invalid_input_or_output","passed":false}')
        print("Unable to create report bundle; check inputs and use a new output directory.", file=sys.stderr)
        raise SystemExit(2) from None
    print(json.dumps(manifest))
    if not manifest["passed"]:
        print("Report bundle contains citation errors; inspect citation-check.json.", file=sys.stderr)
    raise SystemExit(0 if manifest["passed"] else 1)


if __name__ == "__main__":
    main()
