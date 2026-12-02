"""Synthetic metadata checks, Markdown subset boundaries, and local CLI failures."""

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from researchflow.research.citations import MAX_INPUT_BYTES, CitationCheckInput, load_citation_input, verify_citations

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "researchflow/tests/fixtures/citation-check.synthetic.json"


@pytest.fixture
def payload():
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def check(payload):
    return verify_citations(CitationCheckInput.model_validate(payload))


def codes(result):
    return {finding.code for finding in result.findings}


def add_second(payload):
    evidence = deepcopy(payload["evidence"][0])
    evidence["evidence_id"] = "E02"
    evidence["paper"]["paper_id"] = "synthetic-paper-002"
    reference = deepcopy(payload["references"][0])
    reference.update(number=2, evidence_id="E02", paper_id="synthetic-paper-002")
    payload["evidence"].append(evidence)
    payload["references"].append(reference)


def test_consistent_fixture_does_not_verify_truth(payload):
    result = check(payload)
    assert result.status == "passed"
    assert result.inline_citation_count == result.metadata_checked_count == 1
    assert result.error_count == result.warning_count == 0
    assert result.scope == "supplied_evidence_metadata_only"
    assert not any((result.claim_support_verified, result.source_authenticity_verified, result.link_reachability_checked, result.full_text_reviewed))
    # Matching invented metadata cannot establish source authenticity or claim support.
    payload["evidence"][0]["paper"]["title"] = payload["references"][0]["title"] = "An invented claim"
    assert check(payload).passed
    assert check(payload).claim_support_verified is False


@pytest.mark.parametrize(
    "body",
    [
        "[1] and [1]",
        "[1][1]",
        "```python\nexample = '[999]'\n```\n[1]",
        "~~~~\n[999]\n~~~~\n[1]",
        "````\n```\n[999]\n```\n````\n[1]",
        "Example `[999]` and `` `[999]` `` then [1]",
        r"Escaped \[999] and [1]",
        r"Escaped tick \` and [1]",
        "[ordinary link](https://example.org) then [1]",
    ],
)
def test_supported_body_and_ignored_code(payload, body):
    payload["body"] = body
    assert check(payload).passed


def test_adjacent_distinct_citations(payload):
    add_second(payload)
    payload["body"] = "[1][2]"
    result = check(payload)
    assert result.passed
    assert result.inline_citation_count == result.metadata_checked_count == 2


@pytest.mark.parametrize(
    "marker",
    [
        "[0]",
        "[01]",
        "[10001]",
        "[999999999999999999999]",
        "[1,2]",
        "[1-2]",
        "[1–2]",
        "[ 1 ]",
        "[^1]",
        "[1](https://example.org)",
        "[1][label]",
        "[1][]",
        "[1]: https://example.org",
        "![1](x)",
        "![1][2]",
        "[1",
        "[１２]",
    ],
)
def test_unsupported_numeric_syntax_fails_closed(payload, marker):
    payload["body"] = "[1]\n" + marker
    result = check(payload)
    assert not result.passed
    findings = [item for item in result.findings if item.code == "unsupported_citation_marker"]
    assert findings
    assert any(item.line == 2 for item in findings)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("[1]\n```\n[999]", "unclosed_code_fence"),
        ("[1]\n`unclosed", "unclosed_inline_code"),
        ("[1]" * 10001, "citation_marker_limit_exceeded"),
    ],
)
def test_unclosed_code_and_marker_limit(payload, body, expected):
    payload["body"] = body
    assert expected in codes(check(payload))
    assert not check(payload).passed


def test_unknown_mapping_and_ambiguity(payload):
    payload["body"] = "[1] [9]"
    payload["references"][0]["evidence_id"] = "Missing"
    result = check(payload)
    assert {"unknown_reference_number", "unknown_evidence_id"} <= codes(result)
    assert result.metadata_checked_count == 0
    payload["references"][0]["evidence_id"] = "E01"
    payload["evidence"].append(deepcopy(payload["evidence"][0]))
    result = check(payload)
    assert {"duplicate_evidence_id", "ambiguous_evidence_id"} <= codes(result)
    assert result.metadata_checked_count == 0
    payload["evidence"].pop()
    payload["references"].append(deepcopy(payload["references"][0]))
    result = check(payload)
    assert {"duplicate_reference_number", "ambiguous_reference_number"} <= codes(result)
    assert result.metadata_checked_count == 0


def test_duplicate_target_and_unused_number(payload):
    duplicate = deepcopy(payload["references"][0])
    duplicate["number"] = 2
    payload["references"].append(duplicate)
    result = check(payload)
    assert "duplicate_reference_target" in codes(result)
    assert "unused_reference" in codes(result)
    assert not result.passed


def test_unused_reference_is_warning(payload):
    add_second(payload)
    result = check(payload)
    assert result.passed and result.status == "passed_with_warnings"
    assert codes(result) == {"unused_reference"}


def test_empty_input_is_not_vacuous_success(payload):
    payload.update(body="No citations", evidence=[], references=[])
    result = check(payload)
    assert codes(result) == {"no_evidence", "no_references", "no_inline_citations"}
    assert not result.passed


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("source", "other-fixture"),
        ("paper_id", "synthetic-paper-001v2"),
        ("title", "Synthetic Citation Fixture"),
        ("authors", ["Other Author"]),
        ("published_at", "2026-11-24"),
        ("doi", "10.9999/synthetic-not-registered"),
        ("url", "https://example.org/invented"),
    ],
)
def test_metadata_mismatch_is_local_to_evidence(payload, field, value):
    payload["references"][0][field] = value
    result = check(payload)
    assert not result.passed
    assert any(item.code == "metadata_mismatch" and item.field == field for item in result.findings)
    if isinstance(value, str):
        assert value not in result.model_dump_json()


def test_layout_whitespace_only_and_author_order(payload):
    payload["references"][0].update(title="Synthetic \n citation\tfixture", authors=["Fixture   Author"])
    assert check(payload).passed
    payload["evidence"][0]["paper"]["authors"] = ["Fixture Author", "Second Author"]
    payload["references"][0]["authors"] = ["Second Author", "Fixture Author"]
    assert not check(payload).passed


def test_doi_keys_not_registration_proof(payload):
    payload["evidence"][0]["paper"]["doi"] = "10.9999/Synthetic"
    payload["references"][0]["doi"] = "https://doi.org/10.9999/synthetic"
    assert check(payload).status == "passed"
    payload["references"][0]["doi"] = "10.9999/different"
    assert not check(payload).passed
    payload["evidence"][0]["paper"]["doi"] = payload["references"][0]["doi"] = "unrecognized-synthetic"
    result = check(payload)
    assert result.status == "passed_with_warnings"
    assert codes(result) == {"unrecognized_doi"}


def test_optional_omission_warns_and_supplied_unknown_value_errors(payload):
    payload["evidence"][0]["paper"]["doi"] = "10.9999/synthetic"
    payload["references"][0].update(authors=None, published_at=None, doi=None)
    result = check(payload)
    assert result.status == "passed_with_warnings"
    assert {(item.field, item.code) for item in result.findings} == {(field, "omitted_metadata") for field in ("authors", "published_at", "doi")}
    payload["evidence"][0]["paper"]["published_at"] = None
    payload["references"][0]["published_at"] = "2026-11-25"
    assert not check(payload).passed


def test_url_must_have_been_supplied_not_inferred(payload):
    payload["references"][0]["url"] = None
    assert "missing_reference_url" in codes(check(payload))
    payload["evidence"][0]["paper"].update(url=None, doi="10.9999/synthetic")
    payload["references"][0]["url"] = "https://doi.org/10.9999/synthetic"
    assert {"missing_evidence_url", "metadata_mismatch"} <= codes(check(payload))
    payload["evidence"][0]["paper"]["pdf_url"] = payload["references"][0]["url"]
    assert check(payload).passed


@pytest.mark.parametrize("number", [True, "1", 0, -1, 10001])
def test_reference_number_is_strict(payload, number):
    payload["references"][0]["number"] = number
    with pytest.raises(ValidationError):
        CitationCheckInput.model_validate(payload)


def test_mutated_model_is_revalidated(payload):
    request = CitationCheckInput.model_validate(payload)
    request.references[0].number = 0
    with pytest.raises(ValidationError):
        verify_citations(request)


@pytest.mark.parametrize("bad", ["empty_body", "large_body", "large_evidence", "large_references", "unknown_field", "bad_evidence_id"])
def test_bounded_contract(payload, bad):
    if bad == "empty_body":
        payload["body"] = ""
    elif bad == "large_body":
        payload["body"] = "x" * (1024 * 1024 + 1)
    elif bad == "large_evidence":
        payload["evidence"] *= 501
    elif bad == "large_references":
        payload["references"] *= 501
    elif bad == "unknown_field":
        payload["unknown"] = "private-sentinel"
    else:
        payload["evidence"][0]["evidence_id"] = "../private"
    with pytest.raises(ValidationError):
        CitationCheckInput.model_validate(payload)


@pytest.mark.parametrize("raw", ['{"body":"a","body":"b"}', '{"body":NaN}', '{"body":Infinity}', "{bad", '{"private-sentinel":1}', "[" * 2000 + "]" * 2000])
def test_bad_json_is_rejected(tmp_path, raw):
    path = tmp_path / "bad.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises((ValueError, RecursionError)):
        load_citation_input(path)


def test_bounded_read_and_protected_names(tmp_path):
    path = tmp_path / "oversized.json"
    path.write_bytes(b" " * (MAX_INPUT_BYTES + 1))
    with pytest.raises(ValueError):
        load_citation_input(path)
    with patch.object(Path, "open", side_effect=AssertionError("must refuse before read")):
        for name in ("extensions_config.json", "config.json", "_skill_states.json", ".env", "config.yaml"):
            with pytest.raises(ValueError):
                load_citation_input(tmp_path / name)


def test_cli_exit_status_and_safe_output(payload, tmp_path):
    path = tmp_path / "input.json"
    cases = [(payload, 0, "passed"), ({**payload, "body": "[999] private-sentinel"}, 1, "failed"), ({"private-sentinel": 1}, 2, "invalid_input")]
    for data, exit_code, status in cases:
        path.write_text(json.dumps(data), encoding="utf-8")
        process = subprocess.run([sys.executable, "-m", "researchflow.research.citations", "--input", str(path)], cwd=ROOT, capture_output=True, text=True, timeout=15)
        assert process.returncode == exit_code
        assert json.loads(process.stdout)["status"] == status
        assert "private-sentinel" not in process.stdout + process.stderr
        assert "Traceback" not in process.stderr
    missing = subprocess.run([sys.executable, "-m", "researchflow.research.citations", "--input", str(tmp_path / "missing.json")], cwd=ROOT, capture_output=True, text=True, timeout=15)
    assert missing.returncode == 2
    assert json.loads(missing.stdout)["status"] == "invalid_input"


@pytest.mark.parametrize("marker", ["[ 2", "[^ 2", "[１２", "[outer [2]]", "[" * 100000 + "[2]"], ids=["dangling_space", "dangling_footnote", "dangling_unicode", "nested", "many_open_brackets"])
def test_malformed_and_nested_markers_are_not_silently_accepted(payload, marker):
    payload["body"] = "[1]\n" + marker
    assert "unsupported_citation_marker" in codes(check(payload)) or "unknown_reference_number" in codes(check(payload))
    assert not check(payload).passed


def test_standalone_probe_and_non_overwriting_evidence(tmp_path):
    output = tmp_path / "evidence.json"
    command = [sys.executable, "-m", "researchflow.tests.citation_check_probe", "--output", str(output)]
    process = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=25)
    assert process.returncode == 0, process.stderr
    evidence = json.loads(output.read_text(encoding="utf-8"))
    assert len(evidence["cases"]) == 13
    assert [item["exit_code"] for item in evidence["cli"]] == [0, 1, 2]
    assert evidence["parent_access_guards"] == {"protected_file_attempts": 0, "network_attempts": 0}
    assert evidence["scope"]["skill_script_integrated"] is False
    before = output.read_bytes()
    repeated = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=25)
    assert repeated.returncode != 0
    assert output.read_bytes() == before
