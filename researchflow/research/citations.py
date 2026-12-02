"""Check numbered references against supplied evidence; never infer claim support."""

import argparse
import json
import re
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, HttpUrl, StringConstraints

from researchflow.research.identifiers import normalize_doi
from researchflow.schemas import ContractModel, NonEmptyText, Paper

MAX_INPUT_BYTES = 4 * 1024 * 1024
MAX_CITATION_MARKERS = 10000
EvidenceID = Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")]
ReferenceNumber = Annotated[int, Field(strict=True, ge=1, le=10000)]
BodyText = Annotated[str, StringConstraints(strip_whitespace=False, min_length=1, max_length=1024 * 1024)]


class EvidenceRecord(ContractModel):
    """A supplied snapshot, not proof of who retrieved it or its authenticity."""

    evidence_id: EvidenceID
    paper: Paper


class CitationReference(ContractModel):
    """Bibliographic metadata; omitted optional fields are reported as omissions."""

    number: ReferenceNumber
    evidence_id: EvidenceID
    source: NonEmptyText
    paper_id: NonEmptyText
    title: NonEmptyText
    authors: list[NonEmptyText] | None = None
    published_at: date | None = None
    doi: NonEmptyText | None = None
    url: HttpUrl | None = None


class CitationCheckInput(ContractModel):
    schema_version: int = Field(default=1, strict=True, ge=1, le=1)
    body: BodyText
    evidence: list[EvidenceRecord] = Field(max_length=500)
    references: list[CitationReference] = Field(max_length=500)


class CitationFinding(ContractModel):
    code: str
    severity: Literal["error", "warning"]
    reference_number: int | None = None
    evidence_id: str | None = None
    field: str | None = None
    line: int | None = None


class CitationCheckResult(ContractModel):
    status: Literal["passed", "passed_with_warnings", "failed"]
    passed: bool
    evidence_count: int
    reference_count: int
    inline_citation_count: int
    metadata_checked_count: int
    error_count: int
    warning_count: int
    findings: list[CitationFinding]
    scope: Literal["supplied_evidence_metadata_only"] = "supplied_evidence_metadata_only"
    claim_support_verified: Literal[False] = False
    source_authenticity_verified: Literal[False] = False
    link_reachability_checked: Literal[False] = False
    full_text_reviewed: Literal[False] = False


def _escaped(text: str, position: int) -> bool:
    count = 0
    while position > 0 and text[position - 1] == "\\":
        count += 1
        position -= 1
    return count % 2 == 1


def _body_citations(body: str) -> tuple[list[int], list[CitationFinding]]:
    """Recognize a documented Markdown subset; reject uncertain numeric markers."""
    masked = list(body)
    findings: list[CitationFinding] = []
    newlines = [match.start() for match in re.finditer("\n", body)]

    def line_at(position: int) -> int:
        return bisect_right(newlines, position) + 1

    fence: tuple[str, int, int] | None = None
    offset = 0
    for line_number, line in enumerate(body.splitlines(keepends=True), start=1):
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line.rstrip("\r\n"))
        inside = fence is not None
        if fence is None and marker:
            fence = (marker[1][0], len(marker[1]), line_number)
            inside = True
        elif fence and marker and marker[1][0] == fence[0] and len(marker[1]) >= fence[1] and not marker[2].strip():
            fence = None
        if inside:
            masked[offset : offset + len(line)] = ["\n" if character == "\n" else " " for character in line]
        offset += len(line)
    if fence:
        findings.append(CitationFinding(code="unclosed_code_fence", severity="error", line=fence[2]))
    text = "".join(masked)
    ticks = list(re.finditer(r"`+", text))
    next_tick: dict[int, int] = {}
    widths: dict[int, int] = {}
    for tick_index in range(len(ticks) - 1, -1, -1):
        width = len(ticks[tick_index].group())
        if width in widths:
            next_tick[tick_index] = widths[width]
        widths[width] = tick_index
    index = 0
    while index < len(ticks):
        opening = ticks[index]
        if _escaped(text, opening.start()):
            index += 1
            continue
        closing = next_tick.get(index)
        if closing is None:
            findings.append(CitationFinding(code="unclosed_inline_code", severity="error", line=line_at(opening.start())))
            index += 1
            continue
        for position in range(opening.start(), ticks[closing].end()):
            if masked[position] != "\n":
                masked[position] = " "
        index = closing + 1
    text = "".join(masked)
    numbers: list[int] = []
    seen_starts: set[int] = set()
    marker_count = 0
    for marker in re.finditer(r"\[([^\[\]\r\n]*)\]", text):
        if _escaped(text, marker.start()):
            continue
        content = marker[1]
        candidate = content.lstrip().lstrip("^")
        if not candidate or not candidate[0].isdigit():
            continue
        seen_starts.add(marker.start())
        marker_count += 1
        if marker_count > MAX_CITATION_MARKERS:
            findings.append(CitationFinding(code="citation_marker_limit_exceeded", severity="error"))
            return numbers, findings
        line_number = line_at(marker.start())
        following = re.compile(r"\s*(.)", re.DOTALL).match(text, marker.end())
        linked = bool(following and following[1] in "(:") or (marker.start() > 0 and text[marker.start() - 1] == "!")
        if following and following[1] == "[":
            # Adjacent numeric markers are citations; a named label is an unsupported link.
            label = re.compile(r"\s*\[([^\[\]\r\n]*)\]").match(text, marker.end())
            linked = linked or label is None or re.fullmatch(r"[1-9][0-9]{0,4}", label[1]) is None
        if re.fullmatch(r"[1-9][0-9]{0,4}", content) and int(content) <= 10000 and not linked:
            numbers.append(int(content))
        else:
            findings.append(CitationFinding(code="unsupported_citation_marker", severity="error", line=line_number))
    for opening in re.finditer(r"\[\s*\^?\s*\d", text):
        if opening.start() not in seen_starts and not _escaped(text, opening.start()):
            if marker_count >= MAX_CITATION_MARKERS:
                findings.append(CitationFinding(code="citation_marker_limit_exceeded", severity="error"))
                break
            marker_count += 1
            findings.append(CitationFinding(code="unsupported_citation_marker", severity="error", line=line_at(opening.start())))
    return numbers, findings


def _metadata_findings(reference: CitationReference, paper: Paper) -> list[CitationFinding]:
    findings: list[CitationFinding] = []

    def add(code: str, field: str, severity: Literal["error", "warning"] = "error") -> None:
        findings.append(CitationFinding(code=code, severity=severity, reference_number=reference.number, evidence_id=reference.evidence_id, field=field))

    for field in ("source", "paper_id", "title"):
        expected, supplied = getattr(paper, field), getattr(reference, field)
        if field == "title":
            expected, supplied = " ".join(expected.split()), " ".join(supplied.split())
        if expected != supplied:
            add("metadata_mismatch", field)
    if reference.authors is None:
        if paper.authors:
            add("omitted_metadata", "authors", "warning")
    elif [" ".join(author.split()) for author in reference.authors] != [" ".join(author.split()) for author in paper.authors]:
        add("metadata_mismatch", "authors")
    for field in ("published_at", "doi"):
        expected, supplied = getattr(paper, field), getattr(reference, field)
        if supplied is None:
            if expected is not None:
                add("omitted_metadata", field, "warning")
            continue
        if field == "doi" and expected is not None:
            expected_key, supplied_key = normalize_doi(expected), normalize_doi(supplied)
            if expected_key is None or supplied_key is None:
                add("unrecognized_doi", field, "warning")
            elif expected_key == supplied_key:
                continue
        if expected != supplied:
            add("metadata_mismatch", field)
    urls = {str(url) for url in (paper.url, paper.pdf_url) if url is not None}
    if not urls:
        add("missing_evidence_url", "url")
    if reference.url is None:
        add("missing_reference_url", "url")
    elif str(reference.url) not in urls:
        add("metadata_mismatch", "url")
    return findings


def verify_citations(request: CitationCheckInput) -> CitationCheckResult:
    """Check mappings and supplied fields, not scientific truth or provenance."""
    request = CitationCheckInput.model_validate(request.model_dump(mode="python", warnings="error"))
    numbers, findings = _body_citations(request.body)
    evidence: dict[str, list[EvidenceRecord]] = defaultdict(list)
    references: dict[int, list[CitationReference]] = defaultdict(list)
    for item in request.evidence:
        evidence[item.evidence_id].append(item)
    for item in request.references:
        references[item.number].append(item)
    if not evidence:
        findings.append(CitationFinding(code="no_evidence", severity="error"))
    if not references:
        findings.append(CitationFinding(code="no_references", severity="error"))
    if not numbers:
        findings.append(CitationFinding(code="no_inline_citations", severity="error"))
    for evidence_id, records in evidence.items():
        if len(records) > 1:
            findings.append(CitationFinding(code="duplicate_evidence_id", severity="error", evidence_id=evidence_id))
    for number, records in references.items():
        if len(records) > 1:
            findings.append(CitationFinding(code="duplicate_reference_number", severity="error", reference_number=number))
    for number in sorted(set(numbers)):
        if number not in references:
            findings.append(CitationFinding(code="unknown_reference_number", severity="error", reference_number=number))
        elif len(references[number]) != 1:
            findings.append(CitationFinding(code="ambiguous_reference_number", severity="error", reference_number=number))
    targets: dict[tuple[str, str], set[int]] = defaultdict(set)
    checked = 0
    cited_numbers = set(numbers)
    for reference in request.references:
        targets[(reference.source, reference.paper_id)].add(reference.number)
        if reference.number not in cited_numbers:
            findings.append(CitationFinding(code="unused_reference", severity="warning", reference_number=reference.number))
        if reference.evidence_id not in evidence:
            findings.append(CitationFinding(code="unknown_evidence_id", severity="error", reference_number=reference.number, evidence_id=reference.evidence_id))
        elif len(evidence[reference.evidence_id]) != 1:
            findings.append(CitationFinding(code="ambiguous_evidence_id", severity="error", reference_number=reference.number, evidence_id=reference.evidence_id))
        elif len(references[reference.number]) == 1:
            checked += 1
            findings.extend(_metadata_findings(reference, evidence[reference.evidence_id][0].paper))
    for numbers_for_target in targets.values():
        if len(numbers_for_target) > 1:
            findings.append(CitationFinding(code="duplicate_reference_target", severity="error"))
    counts = Counter(finding.severity for finding in findings)
    status = "failed" if counts["error"] else "passed_with_warnings" if counts["warning"] else "passed"
    return CitationCheckResult(
        status=status,
        passed=counts["error"] == 0,
        evidence_count=len(request.evidence),
        reference_count=len(request.references),
        inline_citation_count=len(numbers),
        metadata_checked_count=checked,
        error_count=counts["error"],
        warning_count=counts["warning"],
        findings=findings,
    )


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON property")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError("Non-finite JSON constant")


def load_citation_input(path: Path) -> CitationCheckInput:
    """Read bounded JSON only; refuse known runtime configuration filenames."""
    if path.suffix.lower() != ".json" or path.name.lower() in {"extensions_config.json", "config.json", "_skill_states.json"}:
        raise ValueError("Citation input must be a dedicated JSON file")
    with path.open("rb") as source:
        raw = source.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise ValueError("Citation input exceeds size limit")
    payload = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    return CitationCheckInput.model_validate(payload)


def main() -> None:
    """Emit JSON on stdout; 0=consistent, 1=findings, 2=invalid input or I/O."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    options = parser.parse_args()
    try:
        result = verify_citations(load_citation_input(options.input))
    except (OSError, UnicodeError, ValueError, RecursionError):
        print(json.dumps({"status": "invalid_input", "passed": False, "message": "Citation input does not match the bounded JSON contract"}))
        print("Unable to check citation input; verify file and contract.", file=sys.stderr)
        raise SystemExit(2) from None
    print(result.model_dump_json(indent=2))
    if not result.passed:
        print("Citation check found errors; inspect JSON findings.", file=sys.stderr)
    raise SystemExit(0 if result.passed else 1)


if __name__ == "__main__":
    main()
