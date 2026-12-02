"""Synthetic PDF inputs and actual disposable-process integration tests."""

import asyncio
import hashlib
import io
import struct
from pathlib import Path

import pdfplumber
import pytest
from pydantic import ValidationError

from researchflow.retrieval.contracts import PdfLimits, PdfResult
from researchflow.retrieval.pdf import PdfImporter
from researchflow.retrieval.worker import parse_snapshot


def make_pdf(
    texts: tuple[str, ...] = ("Synthetic page one", ""),
    encrypted: bool = False,
    streams: tuple[bytes, ...] | None = None,
) -> bytes:
    def rc4(key: bytes, data: bytes) -> bytes:
        state = list(range(256))
        j = 0
        for i in range(256):
            j = (j + state[i] + key[i % len(key)]) % 256
            state[i], state[j] = state[j], state[i]
        i = j = 0
        result = bytearray()
        for byte in data:
            i = (i + 1) % 256
            j = (j + state[i]) % 256
            state[i], state[j] = state[j], state[i]
            result.append(byte ^ state[(state[i] + state[j]) % 256])
        return bytes(result)

    # PDF standard security revision 2, for synthetic rejection tests only.
    padding = bytes.fromhex(
        "28bf4e5e4e758a4164004e56fffa01082e2e00b6d0683e802f0ca9fe6453697a"
    )
    padded = (b"secret" + padding)[:32]
    owner = rc4(hashlib.md5(padded).digest()[:5], padded)
    file_id = b"synthetic-pdf-id"
    key = hashlib.md5(padded + owner + struct.pack("<i", -4) + file_id).digest()[:5]
    user = rc4(key, padding)
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b""]
    kids = []
    for index, text in enumerate(texts):
        page_id = len(objects) + 1
        kids.append(f"{page_id} 0 R")
        stream = (
            streams[index]
            if streams is not None
            else f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
        )
        if encrypted:
            object_key = hashlib.md5(
                key + (page_id + 1).to_bytes(3, "little") + b"\0\0"
            ).digest()[:10]
            stream = rc4(object_key, stream)
        objects.extend(
            [
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> /Contents {page_id + 1} 0 R >>".encode(),
                f"<< /Length {len(stream)} >>\nstream\n".encode()
                + stream
                + b"\nendstream",
            ]
        )
    objects[1] = (
        f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>".encode()
    )
    extra = ""
    if encrypted:
        objects.append(
            f"<< /Filter /Standard /V 1 /R 2 /Length 40 /O <{owner.hex()}> /U <{user.hex()}> /P -4 >>".encode()
        )
        extra = (
            f" /Encrypt {len(objects)} 0 R /ID [<{file_id.hex()}> <{file_id.hex()}>]"
        )
    raw = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, obj in enumerate(objects, 1):
        offsets.append(len(raw))
        raw.extend(f"{number} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(raw)
    raw.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        raw.extend(f"{offset:010} 00000 n \n".encode())
    raw.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R{extra} >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(raw)


@pytest.mark.asyncio
async def test_opt_in_spacing_on_actual_positioned_pdf_and_versioned_chunks(tmp_path):
    from researchflow.retrieval.chunking import build_artifact

    raw = make_pdf(
        ("placeholder",),
        streams=(b"BT /F1 12 Tf 72 720 Td [(alpha) -160 (beta)] TJ ET",),
    )
    (tmp_path / "positioned.pdf").write_bytes(raw)
    default = await PdfImporter(tmp_path, "fixture").parse("positioned.pdf")
    tight = await PdfImporter(
        tmp_path, "fixture", PdfLimits(extraction_mode="tight-spacing-v1")
    ).parse("positioned.pdf")
    assert default.status == tight.status == "parsed"
    assert default.pages[0].text == "alphabeta"
    assert tight.pages[0].text == "alpha beta"
    assert (
        default.document_revision
        == tight.document_revision
        == hashlib.sha256(raw).hexdigest()
    )
    assert default.document_id == tight.document_id
    assert tight.parser_version == default.parser_version + "+tight-spacing-v1"
    assert (
        build_artifact(default).chunks[0].chunk_id
        != build_artifact(tight).chunks[0].chunk_id
    )


def test_unknown_extraction_strategy_rejected():
    with pytest.raises(ValidationError):
        PdfLimits(extraction_mode="unreviewed")


def test_unmapped_glyph_warning_preserves_source_text(monkeypatch):
    monkeypatch.setattr(
        "researchflow.retrieval.worker.Page.extract_text",
        lambda self, **kwargs: "Synthetic (cid:5) remains",
    )
    result = parse_snapshot(make_pdf(("Synthetic",)), PdfLimits())
    assert result["pages"][0]["text"] == "Synthetic (cid:5) remains"
    assert "Physical page 1" in result["warnings"][0]


@pytest.mark.asyncio
async def test_pages_provenance_idempotence_and_changed_revision(
    tmp_path: Path,
) -> None:
    path = tmp_path / "paper.pdf"
    raw = make_pdf()
    path.write_bytes(raw)
    importer = PdfImporter(tmp_path, "library")
    first = await importer.parse("paper.pdf", "https://example.org/paper.pdf")
    assert first.status == "parsed"
    assert [p.page_number for p in first.pages] == [1, 2]
    assert [p.text for p in first.pages] == ["Synthetic page one", ""]
    assert first.document_revision == hashlib.sha256(raw).hexdigest()
    assert first == await importer.parse("paper.pdf", "https://example.org/paper.pdf")
    path.write_bytes(make_pdf(("Changed text",)))
    changed = await importer.parse("paper.pdf")
    assert changed.document_id == first.document_id
    assert changed.document_revision != first.document_revision
    other = await PdfImporter(tmp_path, "other").parse("paper.pdf")
    assert other.document_id != first.document_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "content", "code"),
    [
        ("missing.pdf", None, "file_missing"),
        ("file.txt", b"%PDF-", "unsupported_type"),
        ("file.pdf", b"not a PDF", "invalid_pdf_header"),
        ("file.pdf", b"%PDF-broken", "invalid_pdf"),
    ],
)
async def test_invalid_inputs(
    tmp_path: Path, name: str, content: bytes | None, code: str
) -> None:
    if content is not None:
        (tmp_path / name).write_bytes(content)
    result = await PdfImporter(tmp_path, "library").parse(name)
    assert result.status == "failed" and result.error_code == code
    assert not result.pages


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["../outside.pdf", "D:/outside.pdf", "/outside.pdf"])
async def test_path_escape(tmp_path: Path, path: str) -> None:
    result = await PdfImporter(tmp_path, "library").parse(path)
    assert result.error_code == "path_outside_library"


@pytest.mark.asyncio
async def test_no_text_is_explicit(tmp_path: Path) -> None:
    (tmp_path / "blank.pdf").write_bytes(make_pdf(("", "")))
    result = await PdfImporter(tmp_path, "library").parse("blank.pdf")
    assert result.status == "no_text" and len(result.pages) == 2
    assert result.warnings


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("limits", "code"),
    [
        (PdfLimits(max_bytes=10), "file_too_large"),
        (PdfLimits(max_pages=1), "page_limit"),
        (PdfLimits(max_page_chars=3), "page_text_limit"),
        (PdfLimits(max_total_chars=3), "document_text_limit"),
        (PdfLimits(timeout_seconds=0.000001), "parse_timeout"),
    ],
)
async def test_real_worker_limits(tmp_path: Path, limits: PdfLimits, code: str) -> None:
    (tmp_path / "paper.pdf").write_bytes(make_pdf())
    result = await PdfImporter(tmp_path, "library", limits).parse("paper.pdf")
    assert result.error_code == code and not result.pages


@pytest.mark.asyncio
async def test_cancellation_reaps_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "paper.pdf").write_bytes(make_pdf())
    original = asyncio.create_subprocess_exec
    started = asyncio.Event()
    processes = []

    async def slow_worker(*args, **kwargs):
        process = await original(args[0], "-c", "import time; time.sleep(60)", **kwargs)
        processes.append(process)
        started.set()
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", slow_worker)
    importer = PdfImporter(tmp_path, "library")
    task = asyncio.create_task(importer.parse("paper.pdf"))
    await asyncio.wait_for(started.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert processes[0].returncode is not None
    # The per-importer queue lock is released after cancellation.
    monkeypatch.setattr(asyncio, "create_subprocess_exec", original)
    assert (await importer.parse("paper.pdf")).status == "parsed"


def test_contract_rejects_false_success() -> None:
    with pytest.raises(ValidationError):
        PdfResult(library_id="library", relative_path="paper.pdf", status="parsed")
    with pytest.raises(ValidationError):
        PdfLimits(timeout_seconds=float("nan"))


def test_empty_pdf() -> None:
    assert parse_snapshot(make_pdf(()), PdfLimits())["error_code"] == "empty_pdf"


@pytest.mark.asyncio
async def test_actual_encrypted_fixture(tmp_path: Path) -> None:
    raw = make_pdf(encrypted=True)
    with pdfplumber.open(io.BytesIO(raw), password="secret") as pdf:
        assert pdf.pages[0].extract_text() == "Synthetic page one"
    (tmp_path / "encrypted.pdf").write_bytes(raw)
    result = await PdfImporter(tmp_path, "library").parse("encrypted.pdf")
    assert result.error_code == "encrypted_pdf" and not result.pages


def test_encrypted_pdf_error_is_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Injected password error checks classification, not a genuine encrypted-file fixture."""
    from pdfminer.pdfdocument import PDFPasswordIncorrect

    def encrypted(*args, **kwargs):
        raise PDFPasswordIncorrect("sensitive parser detail")

    monkeypatch.setattr("researchflow.retrieval.worker.pdfplumber.open", encrypted)
    assert parse_snapshot(make_pdf(), PdfLimits()) == {"error_code": "encrypted_pdf"}


@pytest.mark.asyncio
async def test_symlink_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inject filesystem symlink detection without requiring Windows symlink privileges."""
    (tmp_path / "paper.pdf").write_bytes(make_pdf())
    importer = PdfImporter(tmp_path, "library")
    monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == "paper.pdf")
    assert (await importer.parse("paper.pdf")).error_code == "path_outside_library"


@pytest.mark.asyncio
async def test_start_failure_is_explicit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "paper.pdf").write_bytes(make_pdf())

    async def unavailable(*args, **kwargs):
        raise OSError("private host information")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", unavailable)
    result = await PdfImporter(tmp_path, "library").parse("paper.pdf")
    assert result.error_code == "parser_start_failed"
    assert "private" not in result.model_dump_json()
