"""Acquire typed snapshots for the shared preparation and evidence pipeline."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryFile

from pydantic import ValidationError

from exp.build.prepare.contracts import (
    GatewayInput,
    ImportInput,
    PreparationInput,
    PrepareInput,
    PrepareSource,
)
from exp.common.core.artifacts import SourceIdentity, canonical_json_bytes, sha256_json
from exp.common.project import ProjectStore
from exp.common.traces import Trace
from exp.common.traces.ingest.persistence import import_metadata
from exp.common.traces.ingest.preparation import PreparationInventory
from exp.common.traces.ingest.streaming import normalization_workspace
from exp.common.traces.sqlite import SQLiteTraceStore, TraceImportHeader
from exp.common.traces.sqlite_schema import trace_database_path
from exp.runtime.gateway.ingest.streaming import stage_gateway_capture
from exp.runtime.gateway.local_capture import local_capture_path


@dataclass(frozen=True)
class Snapshot:
    """One contiguous source in a temporary normalization workspace.

    Attributes:
        inventory: Private evidence, valid until the reader advances.
        source_id: Unique label within the preparation.
        namespace: Shared origin of verified copies, if supplied.
        source_format: Adapter that produced these canonical traces.
        source_bytes: Original file bytes, scoped capture bytes or retained canonical record bytes.
        import_id: Exact parent receipt for a stored canonical input, absent for live sources.
    """

    inventory: PreparationInventory
    source_id: str
    namespace: str | None
    source_format: str
    source_bytes: int
    import_id: str | None = None


def source_digest(item: PrepareSource) -> str:
    """Check the complete source bytes before sharing a redaction scope across workers."""
    try:
        with item.path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as exc:
        raise ValueError(
            f"Cannot prepare source {item.source_id}. Check format, encoding and access."
        ) from exc


@contextmanager
def file_snapshot(item: PrepareSource, digest: str) -> Iterator[Snapshot]:
    """Verify and normalize a declared file inside its private workspace."""
    with normalization_workspace(item.source) as normalized:
        inventory = PreparationInventory(normalized)
        try:
            normalized.file(
                item.path,
                record_transform=inventory.record,
                record_observer=inventory.observe,
                content_identity=True,
                compact=True,
            )
        except (ValueError, OSError) as exc:
            raise ValueError(
                f"Cannot prepare source {item.source_id}. Check format, encoding and access."
            ) from exc
        if normalized.source.sha256 != digest:
            raise ValueError(f"Source {item.source_id} changed during preparation. Retry.")
        yield Snapshot(
            inventory,
            item.source_id,
            item.namespace,
            item.source,
            (normalized.directory / "source").stat().st_size,
        )


def _gateway(root: Path, inputs: GatewayInput) -> Iterator[Snapshot]:
    """Read only unexpired records for the explicit native gateway identity."""
    path = inputs.path.expanduser() if inputs.path else local_capture_path(root)
    with normalization_workspace("chat-json") as normalized:
        inventory = PreparationInventory(normalized)
        try:
            size = stage_gateway_capture(
                normalized,
                path,
                identity_id=inputs.identity,
                on_record=inventory.add_snapshot_record,
                content_identity=True,
            )
        except (ValueError, sqlite3.Error, OSError) as exc:
            raise ValueError(
                "Cannot read gateway captures. Check --root or --traces and the gateway identity."
            ) from exc
        if not inventory.records:
            raise ValueError(
                "No retained gateway traffic for --identity. Check the scope and capture retention."
            )
        yield Snapshot(inventory, "gateway", None, "gateway", size)


def _stored(store: ProjectStore, inputs: ImportInput) -> Iterator[Snapshot | TraceImportHeader]:
    """Verify the full ordered import before processing its private disk spool."""
    imports = SQLiteTraceStore(trace_database_path(store.paths.root))
    with TemporaryFile() as spool:

        def collect(trace: Trace) -> None:
            """Keep the unverified prefix private until the final digest check succeeds."""
            spool.write(canonical_json_bytes(trace) + b"\n")

        header, _ = imports.visit_import(
            inputs.import_id, collect, project_id=store.paths.project_id
        )
        if "preparation_policy" in header.metadata:
            # Only the accompanying evidence graph knows which inputs were
            # distinct before redaction and which ones lost information.
            yield header
            return
        try:
            issues, identities = import_metadata(header.metadata)
        except ValidationError as exc:
            raise ValueError("Invalid trace import metadata. Restore a verified import.") from exc
        size = spool.tell()
        spool.seek(0)
        digest = header.source.sha256 or sha256_json(header.import_id)
        with normalization_workspace("import") as normalized:
            normalized.source = SourceIdentity(
                kind=header.source.kind, source_id=header.import_id, sha256=digest
            )
            normalized.identity_available = identities is not None
            normalized.issues.extend(issues)
            inventory = PreparationInventory(normalized)
            for line in spool:
                trace = Trace.model_validate_json(line)
                if trace.source.identity.sha256 not in (None, digest):
                    raise ValueError("Stored trace source changed. Restore the verified import.")
                inventory.add_imported_trace(trace, line.removesuffix(b"\n"))
            yield Snapshot(inventory, "source", None, header.source_format, size, header.import_id)


@contextmanager
def resolve_source(
    store: ProjectStore, inputs: PreparationInput
) -> Iterator[PrepareInput | Snapshot | TraceImportHeader]:
    """Resolve database selectors once and leave independent file reads to their workers."""
    if isinstance(inputs, GatewayInput):
        yield from _gateway(store.paths.root, inputs)
    elif isinstance(inputs, ImportInput):
        yield from _stored(store, inputs)
    else:
        yield inputs
