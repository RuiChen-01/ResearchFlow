"""Local-only PDF import with immutable byte snapshot and killable parsing."""

import asyncio
import hashlib
import json
import os
from pathlib import Path
import stat
import sys

from researchflow.retrieval.contracts import PdfLimits, PdfResult


class InputError(Exception):
    """Safe stable input error code, without document contents."""


def _snapshot(root: Path, relative_path: str, max_bytes: int) -> bytes:
    candidate = Path(relative_path)
    if candidate.is_absolute() or candidate.drive or ".." in candidate.parts:
        raise InputError("path_outside_library")
    path = root / candidate
    # Disallow symlinks/junctions, including intermediate directories.
    current = root
    for part in candidate.parts:
        current = current / part
        if current.is_symlink() or (
            hasattr(current, "is_junction") and current.is_junction()
        ):
            raise InputError("path_outside_library")
    if not path.resolve().is_relative_to(root):
        raise InputError("path_outside_library")
    if path.suffix.lower() != ".pdf":
        raise InputError("unsupported_type")
    try:
        with path.open("rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise InputError("unsupported_type")
            if info.st_size > max_bytes:
                raise InputError("file_too_large")
            raw = handle.read(max_bytes + 1)
    except FileNotFoundError:
        raise InputError("file_missing") from None
    except OSError:
        raise InputError("file_unreadable") from None
    if len(raw) > max_bytes:
        raise InputError("file_too_large")
    if not raw.startswith(b"%PDF-"):
        raise InputError("invalid_pdf_header")
    return raw


class PdfImporter:
    """Serialize imports per library importer; owns and reaps each parser process."""

    def __init__(
        self, library_root: Path, library_id: str, limits: PdfLimits | None = None
    ) -> None:
        self.root = library_root.resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("library_root must be an existing directory")
        # Validate before any I/O or process start.
        PdfResult(
            library_id=library_id,
            relative_path="",
            status="failed",
            error_code="validation",
        )
        self.library_id = library_id
        self.limits = limits or PdfLimits()
        self._lock = asyncio.Lock()

    async def parse(
        self, relative_path: str, source_url: str | None = None
    ) -> PdfResult:
        """Parse a local snapshot; source_url is provenance only, never fetched."""
        fields = {
            "library_id": self.library_id,
            "relative_path": relative_path,
            "source_url": source_url,
        }
        # Reject malformed metadata even when the source file is missing.
        PdfResult(**fields, status="failed", error_code="validation")
        async with self._lock:
            try:
                raw = await asyncio.to_thread(
                    _snapshot, self.root, relative_path, self.limits.max_bytes
                )
            except InputError as exc:
                return PdfResult(**fields, status="failed", error_code=str(exc))
            revision = hashlib.sha256(raw).hexdigest()
            identity = hashlib.sha256(
                f"{self.library_id}\0{Path(relative_path).as_posix()}".encode()
            ).hexdigest()
            fields.update(document_id=identity, document_revision=revision)
            try:
                process = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-B",
                    "-m",
                    "researchflow.retrieval.worker",
                    self.limits.model_dump_json(),
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                )
            except OSError:
                return PdfResult(
                    **fields, status="failed", error_code="parser_start_failed"
                )
            try:
                output, _ = await asyncio.wait_for(
                    process.communicate(raw), self.limits.timeout_seconds
                )
            except TimeoutError:
                return PdfResult(**fields, status="failed", error_code="parse_timeout")
            finally:
                # Cancellation propagates after terminating and reaping the CPU worker.
                if process.returncode is None:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                    await process.wait()
            if process.returncode != 0:
                return PdfResult(
                    **fields, status="failed", error_code="parser_process_failed"
                )
            result = json.loads(output)
            if "error_code" in result:
                return PdfResult(
                    **fields, status="failed", error_code=result["error_code"]
                )
            pages = result["pages"]
            has_text = any(page["text"].strip() for page in pages)
            return PdfResult(
                **fields,
                status="parsed" if has_text else "no_text",
                pages=pages,
                parser_version=result["parser_version"],
                warnings=(
                    ("Reading order, tables, formulas and OCR are not verified.",)
                    if has_text
                    else (
                        "No extractable text; this does not establish that the PDF is scanned.",
                    )
                )
                + tuple(result.get("warnings", [])),
            )
