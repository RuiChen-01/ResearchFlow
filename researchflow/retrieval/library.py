"""Atomic per-document manifests, advisory locking and durable invalidation history."""

from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
from typing import Literal

from pydantic import Field

from researchflow.retrieval.chunking import (
    Chunk,
    ChunkConfig,
    DocumentArtifact,
    Model,
    build_artifact,
    validate_mapping,
)
from researchflow.retrieval.contracts import PdfResult


class LibraryConflict(Exception):
    """Concurrent mutation or caller generation mismatch; retry after rereading."""


class Change(Model):
    generation: int
    action: Literal["created", "updated", "deleted", "restored"]
    previous_revision: str | None
    current_revision: str | None
    invalidated_chunk_ids: tuple[str, ...]


class Manifest(Model):
    schema_version: Literal[1] = 1
    library_id: str
    document_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    generation: int = Field(strict=True, ge=1)
    deleted: bool = False
    artifact: DocumentArtifact | None
    changes: tuple[Change, ...]


class Mutation(Model):
    action: Literal["unchanged", "created", "updated", "deleted", "restored"]
    generation: int
    invalidated_chunk_ids: tuple[str, ...] = ()


class LocalLibrary:
    """Synchronous filesystem component: call via to_thread from async application code.

    The caller owns a trusted local data directory outside Git. This is a manifest
    store, not a vector database. No vector cleanup is claimed until index integration.
    """

    def __init__(self, root: Path, library_id: str) -> None:
        PdfResult(
            library_id=library_id,
            relative_path="",
            status="failed",
            error_code="validation",
        )
        self.root = root.resolve() / library_id
        self.root.mkdir(parents=True, exist_ok=True)
        self.library_id = library_id

    def _path(self, document_id: str) -> Path:
        import re

        if re.fullmatch(r"[0-9a-f]{64}", document_id) is None:
            raise ValueError("invalid document ID")
        return self.root / f"{document_id}.json"

    @contextmanager
    def _locked(self):
        # OS-owned advisory lock is released on close/process exit, including crash.
        with (self.root / ".manifest.lock").open("a+b") as handle:
            handle.seek(0, 2)
            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise LibraryConflict("library_busy") from None
            try:
                yield
            finally:
                handle.seek(0)
                if os.name == "nt":
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def read(self, document_id: str) -> Manifest | None:
        """Read an atomic snapshot and reject altered evidence, never fallback to empty."""
        path = self._path(document_id)
        try:
            raw = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        manifest = Manifest.model_validate_json(raw)
        if (
            manifest.library_id != self.library_id
            or manifest.document_id != document_id
        ):
            raise ValueError("manifest scope mismatch")
        if manifest.deleted != (manifest.artifact is None):
            raise ValueError("manifest deletion state mismatch")
        if manifest.artifact:
            pdf = manifest.artifact.pdf
            if pdf.library_id != self.library_id or pdf.document_id != document_id:
                raise ValueError("artifact scope mismatch")
            validate_mapping(manifest.artifact)
        if [change.generation for change in manifest.changes] != list(
            range(1, manifest.generation + 1)
        ):
            raise ValueError("manifest generation mismatch")
        return manifest

    def _write(self, manifest: Manifest) -> None:
        """Flush a new file then atomically replace; a failed write keeps old evidence."""
        path = self._path(manifest.document_id)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.root,
                prefix=".pending-",
                suffix=".json",
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
                handle.write(manifest.model_dump_json())
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def replace(
        self,
        pdf: PdfResult,
        config: ChunkConfig | None = None,
        *,
        expected_generation: int | None = None,
    ) -> Mutation:
        """Idempotent upsert; changed content/strategy atomically hides all old chunks."""
        if pdf.library_id != self.library_id:
            raise ValueError("wrong library")
        artifact = build_artifact(pdf, config)
        with self._locked():
            previous = self.read(pdf.document_id)
            generation = previous.generation if previous else 0
            if expected_generation is not None and generation != expected_generation:
                raise LibraryConflict("stale_generation")
            if (
                previous
                and previous.artifact
                and previous.artifact.fingerprint == artifact.fingerprint
            ):
                return Mutation(action="unchanged", generation=generation)
            old_artifact = previous.artifact if previous else None
            removed = (
                tuple(c.chunk_id for c in old_artifact.chunks) if old_artifact else ()
            )
            action = (
                "created"
                if previous is None
                else "restored"
                if previous.deleted
                else "updated"
            )
            change = Change(
                generation=generation + 1,
                action=action,
                previous_revision=old_artifact.pdf.document_revision
                if old_artifact
                else None,
                current_revision=pdf.document_revision,
                invalidated_chunk_ids=removed,
            )
            changes = (*previous.changes, change) if previous else (change,)
            self._write(
                Manifest(
                    library_id=self.library_id,
                    document_id=pdf.document_id,
                    generation=generation + 1,
                    artifact=artifact,
                    changes=changes,
                )
            )
            return Mutation(
                action=action, generation=generation + 1, invalidated_chunk_ids=removed
            )

    def delete(
        self, document_id: str, *, expected_generation: int | None = None
    ) -> Mutation:
        """Tombstone evidence without deleting the original PDF or its audit history."""
        with self._locked():
            previous = self.read(document_id)
            generation = previous.generation if previous else 0
            if expected_generation is not None and generation != expected_generation:
                raise LibraryConflict("stale_generation")
            if previous is None or previous.deleted:
                return Mutation(action="unchanged", generation=generation)
            removed = tuple(c.chunk_id for c in previous.artifact.chunks)
            change = Change(
                generation=generation + 1,
                action="deleted",
                previous_revision=previous.artifact.pdf.document_revision,
                current_revision=None,
                invalidated_chunk_ids=removed,
            )
            self._write(
                Manifest(
                    library_id=self.library_id,
                    document_id=document_id,
                    generation=generation + 1,
                    deleted=True,
                    artifact=None,
                    changes=(*previous.changes, change),
                )
            )
            return Mutation(
                action="deleted",
                generation=generation + 1,
                invalidated_chunk_ids=removed,
            )

    def get_chunk(
        self, document_id: str, chunk_id: str, document_revision: str
    ) -> Chunk | None:
        """Only current, live revision evidence is available through the read interface."""
        manifest = self.read(document_id)
        if (
            not manifest
            or not manifest.artifact
            or manifest.artifact.pdf.document_revision != document_revision
        ):
            return None
        return next(
            (c for c in manifest.artifact.chunks if c.chunk_id == chunk_id), None
        )
