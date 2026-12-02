"""Raw-offset invariants and real filesystem manifest lifecycle, no model or index."""

import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from researchflow.retrieval.chunking import (
    ChunkConfig,
    DocumentArtifact,
    build_artifact,
    clean_page,
    validate_mapping,
)
from researchflow.retrieval.contracts import PdfResult
from researchflow.retrieval.library import LibraryConflict, LocalLibrary


def parsed(*texts: str, library: str = "test") -> PdfResult:
    return PdfResult(
        library_id=library,
        relative_path="paper.pdf",
        source_url="https://example.org/paper.pdf",
        document_id=hashlib.sha256(f"{library}/paper.pdf".encode()).hexdigest(),
        document_revision=hashlib.sha256(json.dumps(texts).encode()).hexdigest(),
        parser_version="synthetic-1",
        status="parsed",
        pages=tuple(
            {"page_number": n, "text": text} for n, text in enumerate(texts, 1)
        ),
    )


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("A  B\r\nC\tD", "A B\nC D"),
        ("中文　文本\n\n\n保留", "中文 文本\n\n保留"),
        ("hy-\nphen Header  12", "hy-\nphen Header 12"),
        ("", ""),
        ("\t \r\n", "\n"),
    ],
)
def test_conservative_cleaning_with_raw_mapping(raw: str, clean: str) -> None:
    page = clean_page(1, raw)
    assert page.text == clean
    cursor = 0
    for span in page.spans:
        assert span.clean_start == cursor
        cursor = span.clean_end
        original = raw[span.raw_start : span.raw_end]
        replacement = clean[span.clean_start : span.clean_end]
        assert original == replacement if span.exact else original.isspace()
    assert cursor == len(clean)


def test_chunks_are_page_local_complete_and_mapped() -> None:
    pdf = parsed("Leading  text\r\n" + "科研证据ABC " * 30, "", "Page three " * 15)
    artifact = build_artifact(pdf, ChunkConfig(max_chars=64, overlap=16))
    assert artifact == build_artifact(pdf, artifact.config)
    assert len(artifact.clean_pages) == 3
    assert {c.page_number for c in artifact.chunks} == {1, 3}
    assert len({c.chunk_id for c in artifact.chunks}) == len(artifact.chunks)
    for page in artifact.clean_pages:
        covered = set()
        for chunk in (c for c in artifact.chunks if c.page_number == page.page_number):
            assert chunk.text == page.text[chunk.clean_start : chunk.clean_end]
            assert (
                chunk.relative_path == pdf.relative_path
                and chunk.source_url == pdf.source_url
            )
            assert (
                chunk.raw_text
                == pdf.pages[page.page_number - 1].text[
                    chunk.source_spans[0].raw_start : chunk.source_spans[-1].raw_end
                ]
            )
            assert len(chunk.text) <= 64 and chunk.section is None
            assert chunk.source_spans[0].clean_start == chunk.clean_start
            assert chunk.source_spans[-1].clean_end == chunk.clean_end
            for span in chunk.source_spans:
                raw = pdf.pages[page.page_number - 1].text[
                    span.raw_start : span.raw_end
                ]
                assert raw
                if span.exact:
                    assert raw == page.text[span.clean_start : span.clean_end]
            covered.update(range(chunk.clean_start, chunk.clean_end))
        assert all(
            i in covered for i, char in enumerate(page.text) if not char.isspace()
        )


@pytest.mark.parametrize(
    "config",
    [
        {"max_chars": 10},
        {"max_chars": 64, "overlap": 33},
        {"max_chunks": 0},
        {"cleaner_version": "invented"},
    ],
)
def test_invalid_config(config: dict) -> None:
    with pytest.raises(ValidationError):
        ChunkConfig(**config)


def test_failed_and_no_text_input_rejected() -> None:
    failed = PdfResult(
        library_id="test", relative_path="x", status="failed", error_code="invalid_pdf"
    )
    with pytest.raises(ValueError, match="only parsed"):
        build_artifact(failed)
    empty = parsed("content").model_dump()
    empty.update(status="no_text", pages=({"page_number": 1, "text": " "},))
    with pytest.raises(ValueError, match="only parsed"):
        build_artifact(PdfResult.model_validate(empty))


def test_chunk_overflow_explicit() -> None:
    with pytest.raises(ValueError, match="chunk limit"):
        build_artifact(
            parsed("text " * 100), ChunkConfig(max_chars=32, overlap=0, max_chunks=1)
        )


def test_altered_chunk_rejected() -> None:
    artifact = build_artifact(parsed("source evidence"))
    raw = artifact.model_dump()
    raw["chunks"][0]["text"] = "invented evidence"
    with pytest.raises(ValueError, match="mapping"):
        validate_mapping(DocumentArtifact.model_validate(raw))


def test_library_idempotence_restart_update_delete_restore(tmp_path: Path) -> None:
    library = LocalLibrary(tmp_path, "test")
    original = parsed("original evidence")
    assert library.replace(original).action == "created"
    manifest = library.read(original.document_id)
    old = manifest.artifact.chunks[0]
    before = library._path(original.document_id).read_bytes()
    assert library.replace(original).action == "unchanged"
    assert library._path(original.document_id).read_bytes() == before
    library = LocalLibrary(tmp_path, "test")
    assert (
        library.get_chunk(old.document_id, old.chunk_id, old.document_revision) == old
    )
    changed = parsed("new evidence")
    update = library.replace(changed, expected_generation=1)
    assert update.action == "updated" and update.generation == 2
    assert old.chunk_id in update.invalidated_chunk_ids
    assert (
        library.get_chunk(old.document_id, old.chunk_id, old.document_revision) is None
    )
    new = library.read(changed.document_id).artifact.chunks[0]
    deleted = library.delete(changed.document_id, expected_generation=2)
    assert deleted.action == "deleted" and deleted.generation == 3
    assert new.chunk_id in deleted.invalidated_chunk_ids
    assert (
        LocalLibrary(tmp_path, "test").get_chunk(
            new.document_id, new.chunk_id, new.document_revision
        )
        is None
    )
    assert library.delete(changed.document_id).action == "unchanged"
    assert library.replace(changed).action == "restored"
    assert library.read(changed.document_id).generation == 4
    assert len(library.read(changed.document_id).changes) == 4


def test_strategy_change_replaces_ids(tmp_path: Path) -> None:
    pdf = parsed("content " * 30)
    library = LocalLibrary(tmp_path, "test")
    library.replace(pdf)
    old = library.read(pdf.document_id).artifact.chunks[0]
    result = library.replace(pdf, ChunkConfig(max_chars=64, overlap=16))
    assert result.action == "updated"
    assert (
        library.get_chunk(pdf.document_id, old.chunk_id, pdf.document_revision) is None
    )


def test_wrong_library_and_path_ids_rejected(tmp_path: Path) -> None:
    library = LocalLibrary(tmp_path, "other")
    with pytest.raises(ValueError, match="wrong library"):
        library.replace(parsed("evidence"))
    with pytest.raises(ValueError, match="invalid document ID"):
        library.read("../outside")


def test_compare_and_swap_prevents_stale_update(tmp_path: Path) -> None:
    library = LocalLibrary(tmp_path, "test")
    pdf = parsed("evidence")
    library.replace(pdf)
    with pytest.raises(LibraryConflict, match="stale_generation"):
        LocalLibrary(tmp_path, "test").replace(
            parsed("stale change"), expected_generation=0
        )
    with pytest.raises(LibraryConflict):
        library.delete(pdf.document_id, expected_generation=0)
    assert library.read(pdf.document_id).generation == 1


def test_os_lock_coordinates_two_instances(tmp_path: Path) -> None:
    library = LocalLibrary(tmp_path, "test")
    with library._locked():
        with pytest.raises(LibraryConflict, match="library_busy"):
            LocalLibrary(tmp_path, "test").replace(parsed("content"))
    assert library.replace(parsed("content")).action == "created"


def test_interrupted_replace_keeps_previous_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = LocalLibrary(tmp_path, "test")
    pdf = parsed("old evidence")
    library.replace(pdf)
    before = library._path(pdf.document_id).read_bytes()

    def unavailable(*args):
        raise OSError("simulated filesystem error")

    monkeypatch.setattr("researchflow.retrieval.library.os.replace", unavailable)
    with pytest.raises(OSError):
        library.replace(parsed("new evidence"))
    assert library._path(pdf.document_id).read_bytes() == before
    assert not list(library.root.glob(".pending-*"))


def test_corrupt_manifest_does_not_silently_reset(tmp_path: Path) -> None:
    library = LocalLibrary(tmp_path, "test")
    pdf = parsed("content")
    library.replace(pdf)
    library._path(pdf.document_id).write_text("broken json")
    with pytest.raises(ValidationError):
        library.replace(pdf)


def test_missing_delete_is_idempotent(tmp_path: Path) -> None:
    result = LocalLibrary(tmp_path, "test").delete("a" * 64)
    assert result.action == "unchanged" and result.generation == 0
