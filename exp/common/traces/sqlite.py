"""Content-addressed trace staging and atomic publication in the shared traffic database."""

from __future__ import annotations

import os
import sqlite3
import stat
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic, sleep

from pydantic import AwareDatetime, Field, TypeAdapter, ValidationError

from exp.common.core.artifacts import (
    ContractModel,
    JsonObject,
    SourceIdentity,
    canonical_json_bytes,
    sha256_bytes,
    sha256_json,
    stable_id,
    validate_artifact_id,
)
from exp.common.core.host_scope import require_host_scope
from exp.common.traces.sqlite_import import ImportRecord, PreparedImport, prepare_import
from exp.common.traces.sqlite_schema import TraceStoreError, initialize_schema, validate_schema
from exp.common.traces.trace import Trace, TraceSource

_JSON_OBJECT = TypeAdapter(JsonObject)


def _require_private_file(path: Path, *, optional: bool = False) -> None:
    """Reject unsafe storage without following symlinks or changing existing files.

    Args:
        path: Database or sidecar in an operator-controlled directory.
        optional: Allow an absent sidecar before SQLite creates it.

    Raises:
        OSError: Storage metadata cannot be read, or a required file is absent.
        TraceStoreError: Storage is not a regular file or grants group/other access.
    """
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        if optional:
            return
        raise
    if not stat.S_ISREG(mode):
        raise TraceStoreError(
            "Trace storage must be a regular file; use a database path without a file symlink."
        )
    if os.name == "posix" and mode & 0o077:
        raise TraceStoreError(
            "Trace storage requires owner-only file permissions; correct its permissions first."
        )


def _enable_wal(connection: sqlite3.Connection) -> None:
    """Retry WAL startup contention within the connection's existing busy timeout.

    SQLite can return BUSY immediately while promoting the journal lock, bypassing
    its busy handler. No import transaction has begun, so retrying this setup is safe.
    Ordinary statements retain the caller's busy timeout after setup completes.

    Args:
        connection: Validated database connection with no active transaction.

    Raises:
        sqlite3.OperationalError: The lock deadline expires or SQLite rejects setup.
        TraceStoreError: SQLite does not enable write-ahead logging.
    """
    timeout_ms = connection.execute("PRAGMA busy_timeout").fetchone()[0]
    deadline = monotonic() + timeout_ms / 1000
    connection.execute("PRAGMA busy_timeout=0")
    try:
        while True:
            try:
                if connection.execute("PRAGMA journal_mode=WAL").fetchone() != ("wal",):
                    raise TraceStoreError("Cannot enable WAL for the trace database.")
                return
            except sqlite3.OperationalError as exc:
                remaining = deadline - monotonic()
                if exc.sqlite_errorcode & 0xFF != sqlite3.SQLITE_BUSY or remaining <= 0:
                    raise
                sleep(min(0.01, remaining))
    finally:
        connection.execute(f"PRAGMA busy_timeout={timeout_ms}")


class TraceImportHeader(ContractModel):
    """Immutable normalization evidence independent of when a store received it.

    Attributes:
        import_id: Content identity of the complete normalized import.
        source_format: Declared normalizer, such as chat-json or gateway.
        source: Original file or scoped capture provenance.
        metadata: Producer-owned normalization issues and model-identity provenance.
    """

    import_id: str
    source_format: str = Field(min_length=1)
    source: SourceIdentity
    metadata: JsonObject


class TraceImportEvidence(TraceImportHeader):
    """An import with all of its verified records materialized.

    Attributes:
        traces: Exact normalized records in source order.
    """

    traces: tuple[Trace, ...]


class StoredTraceImport(TraceImportEvidence):
    """Canonical evidence and its local persistence receipt.

    Attributes:
        created_at: First successful persistence time, unchanged on repeated imports.
    """

    created_at: AwareDatetime


class TraceImportReceipt(ContractModel):
    """Committed import identity and counts for one project association.

    Attributes:
        project_id: Local project namespace, independent of gateway authentication.
        import_id: Immutable import selected by this project.
        trace_count: Number of accepted trace records in the import.
        new_records: Number of canonical records newly added to the shared store.
        already_linked: Whether this project already selected the same complete import.
    """

    project_id: str
    import_id: str
    trace_count: int = Field(ge=0)
    new_records: int = Field(ge=0)
    already_linked: bool


def _record(trace: Trace) -> JsonObject:
    """Separate per-import provenance from reusable canonical trace content."""
    return trace.model_dump(mode="json", exclude={"source"})


def _import_id(
    source_format: str, source: SourceIdentity, traces: Sequence[Trace], metadata: JsonObject
) -> str:
    """Bind an import to its source, ordered records, and complete normalization metadata."""
    return _identity(
        source_format,
        source,
        [
            {"sha256": sha256_json(_record(trace)), "source": trace.source.model_dump(mode="json")}
            for trace in traces
        ],
        metadata,
    )


def _identity(
    source_format: str, source: SourceIdentity, records: list[JsonObject], metadata: JsonObject
) -> str:
    """Bind the verified record digests and provenance to the immutable import."""
    return stable_id(
        "import",
        {
            "source_format": source_format,
            "source": source.model_dump(mode="json"),
            "records": list(records),
            "metadata": metadata,
        },
    )


class SQLiteTraceStore:
    """Shared immutable trace storage with atomic, idempotent project membership.

    Construction and reads create no files. Only import publication needs write authority.
    Native capture retains ownership of gateway_captures and its retention policy.
    Canonical imports preserve selected evidence independently of capture expiration.
    Project association is the publication boundary; unlinked staging is never readable.
    """

    def __init__(self, database_path: Path) -> None:
        """Bind the content database path without opening or creating it."""
        # Resolve directory aliases without hiding a symlink at the final filename.
        self.path = database_path.parent.resolve() / database_path.name

    @contextmanager
    def _connect(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        """Own one connection and report storage errors without exposing trace payloads."""
        try:
            # Reject unsafe orphaned sidecars before even creating an empty database.
            for suffix in ("-wal", "-shm", "-journal"):
                _require_private_file(Path(f"{self.path}{suffix}"), optional=True)
            if write:
                self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                require_host_scope(self.path.parent)
                try:
                    descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                except FileExistsError:
                    pass
                else:
                    os.close(descriptor)
            _require_private_file(self.path)
            mode = "rw" if write else "ro"
            connection = sqlite3.connect(f"{self.path.as_uri()}?mode={mode}", uri=True, timeout=5)
            try:
                connection.execute("PRAGMA foreign_keys=ON")
                validate_schema(connection)
                if write:
                    _enable_wal(connection)
                    connection.execute("PRAGMA synchronous=FULL")
                    connection.execute("BEGIN IMMEDIATE")
                    initialize_schema(connection)
                else:
                    connection.execute("BEGIN")
                yield connection
                if write:
                    connection.commit()
            finally:
                connection.close()
        except (OSError, sqlite3.Error) as exc:
            raise TraceStoreError(
                "Cannot access trace database; check its path, permissions, and free space."
            ) from exc

    def write_import(
        self,
        project_id: str,
        *,
        source_format: str,
        source: SourceIdentity,
        traces: Iterable[Trace],
        metadata: JsonObject,
    ) -> TraceImportReceipt:
        """Stage normalized evidence and atomically publish its complete project association.

        Args:
            project_id: Local namespace receiving this import.
            source_format: Explicit source loader name.
            source: Immutable source identity supplied by normalization.
            traces: Ordered accepted records; their original sources remain intact.
            metadata: All exclusions and model-span identity evidence from normalization.

        Returns:
            A receipt after atomic publication; interrupted staging remains hidden and retryable.

        Raises:
            TraceStoreError: Stored evidence conflicts or a write cannot complete.
            ValueError: A project or source name is invalid.
        """
        validate_artifact_id(project_id)
        if not source_format.strip():
            raise ValueError("source_format must not be empty")
        with prepare_import(source_format, source, traces, metadata) as prepared:
            return self.publish_prepared(project_id, source_format, source, metadata, prepared)

    def publish_prepared(
        self,
        project_id: str,
        source_format: str,
        source: SourceIdentity,
        metadata: JsonObject,
        prepared: PreparedImport,
    ) -> TraceImportReceipt:
        """Stage short transactions and atomically publish through project membership.

        Unlinked imports are private staging. Interrupted attempts can reuse their
        verified prefix, but read_import and list_imports never expose them. Published
        evidence is checked without filling in missing or corrupt records.
        """
        validate_artifact_id(project_id)
        if not source_format.strip():
            raise ValueError("source_format must not be empty")
        header = (
            source_format,
            canonical_json_bytes(source).decode(),
            canonical_json_bytes(metadata).decode(),
        )
        with self._connect(write=True) as connection:
            saved = connection.execute(
                "SELECT source_format,source,metadata FROM trace_imports WHERE import_id=?",
                (prepared.import_id,),
            ).fetchone()
            if saved is not None and saved != header:
                raise TraceStoreError("Stored import evidence differs from its immutable identity.")
            published = (
                connection.execute(
                    "SELECT 1 FROM trace_project_imports WHERE import_id=? LIMIT 1",
                    (prepared.import_id,),
                ).fetchone()
                is not None
            )
            if saved is None:
                connection.execute(
                    "INSERT INTO trace_imports VALUES (?, ?, ?, ?, ?)",
                    (prepared.import_id, *header, datetime.now(UTC).isoformat()),
                )
        new_records = 0
        ordinal = 0
        for batch in prepared.batches():
            with self._connect(write=not published) as connection:
                for record in batch:
                    new_records += self._stage_record(
                        connection, prepared.import_id, ordinal, record, published=published
                    )
                    ordinal += 1
        with self._connect(write=True) as connection:
            count, last = connection.execute(
                "SELECT COUNT(*),MAX(ordinal) FROM trace_import_records WHERE import_id=?",
                (prepared.import_id,),
            ).fetchone()
            if count != prepared.count or last != (prepared.count - 1 if prepared.count else None):
                raise TraceStoreError("Stored import evidence differs from its immutable identity.")
            if not connection.execute(
                "SELECT 1 FROM trace_project_imports WHERE import_id=? LIMIT 1",
                (prepared.import_id,),
            ).fetchone():
                connection.execute(
                    "UPDATE trace_imports SET created_at=? WHERE import_id=?",
                    (datetime.now(UTC).isoformat(), prepared.import_id),
                )
            linked = connection.execute(
                "INSERT OR IGNORE INTO trace_project_imports(project_id,import_id) VALUES (?, ?)",
                (project_id, prepared.import_id),
            ).rowcount
        return TraceImportReceipt(
            project_id=project_id,
            import_id=prepared.import_id,
            trace_count=prepared.count,
            new_records=new_records,
            already_linked=linked == 0,
        )

    @staticmethod
    def _stage_record(
        connection: sqlite3.Connection,
        import_id: str,
        ordinal: int,
        record: ImportRecord,
        *,
        published: bool,
    ) -> int:
        """Verify reusable bytes and membership, adding only unpublished evidence."""
        inserted = 0
        if not published:
            inserted = connection.execute(
                "INSERT OR IGNORE INTO trace_records VALUES (?, ?, ?)",
                (record.digest, record.trace_id, record.payload),
            ).rowcount
            connection.execute(
                "INSERT OR IGNORE INTO trace_import_records VALUES (?, ?, ?, ?)",
                (import_id, ordinal, record.digest, record.source),
            )
        saved = connection.execute(
            "SELECT r.trace_id,r.payload,m.record_sha256,m.source "
            "FROM trace_import_records m JOIN trace_records r "
            "ON r.record_sha256=m.record_sha256 WHERE m.import_id=? AND m.ordinal=?",
            (import_id, ordinal),
        ).fetchone()
        if saved != (record.trace_id, record.payload, record.digest, record.source):
            raise TraceStoreError("Stored import evidence differs from its immutable identity.")
        return inserted

    def list_imports(self, project_id: str) -> tuple[str, ...]:
        """Read project import identities in selection order without creating missing storage."""
        validate_artifact_id(project_id)
        if not self.path.exists() and not self.path.is_symlink():
            return ()
        with self._connect() as connection:
            if not connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='trace_project_imports'"
            ).fetchone():
                return ()
            return tuple(
                row[0]
                for row in connection.execute(
                    "SELECT import_id FROM trace_project_imports "
                    "WHERE project_id=? ORDER BY sequence",
                    (project_id,),
                )
            )

    def read_import(self, import_id: str) -> StoredTraceImport:
        """Read and verify a frozen import, including every source and normalization exclusion."""
        traces: list[Trace] = []
        header, created_at = self.visit_import(import_id, traces.append)
        return StoredTraceImport(
            import_id=import_id,
            source_format=header.source_format,
            source=header.source,
            metadata=header.metadata,
            created_at=created_at,
            traces=tuple(traces),
        )

    def visit_import(
        self, import_id: str, visit: Callable[[Trace], None], *, project_id: str | None = None
    ) -> tuple[TraceImportHeader, datetime]:
        """Verify a complete snapshot while allowing one-record-at-a-time inspection.

        When project_id is supplied, require its association in the same read
        transaction before delivering even the first record.

        Callbacks can observe an unverified prefix. Only a successful return establishes
        the integrity of the whole import. Consumers must defer publication until then.
        """
        if project_id is not None:
            validate_artifact_id(project_id)
        try:
            with self._connect() as connection:
                if (
                    project_id is not None
                    and not connection.execute(
                        "SELECT 1 FROM trace_project_imports WHERE project_id=? AND import_id=?",
                        (project_id, import_id),
                    ).fetchone()
                ):
                    raise TraceStoreError(
                        "Import is not associated with this project. Check PROJECT and --import-id."
                    )
                return self._scan(connection, import_id, visit)
        except ValidationError as exc:
            raise TraceStoreError(
                "Stored import is corrupt; restore it from a verified source."
            ) from exc

    @staticmethod
    def _scan(
        connection: sqlite3.Connection, import_id: str, visit: Callable[[Trace], None]
    ) -> tuple[TraceImportHeader, datetime]:
        """Verify ordered content and provenance within the caller's read transaction."""
        row = connection.execute(
            "SELECT source_format,source,metadata,created_at FROM trace_imports i "
            "WHERE import_id=? "
            "AND EXISTS(SELECT 1 FROM trace_project_imports p WHERE p.import_id=i.import_id)",
            (import_id,),
        ).fetchone()
        if row is None:
            raise TraceStoreError("Trace import was not found; select a saved import identity.")
        records: list[JsonObject] = []
        for ordinal, trace_id, digest, payload, source in connection.execute(
            "SELECT m.ordinal,r.trace_id,r.record_sha256,r.payload,m.source "
            "FROM trace_import_records m "
            "JOIN trace_records r ON r.record_sha256=m.record_sha256 "
            "WHERE m.import_id=? ORDER BY m.ordinal",
            (import_id,),
        ):
            content = _JSON_OBJECT.validate_json(payload)
            if (
                ordinal != len(records)
                or content.get("trace_id") != trace_id
                or sha256_bytes(payload.encode()) != digest
            ):
                raise TraceStoreError("Stored trace bytes do not match their content digest.")
            trace = Trace.model_validate(
                {**content, "source": TraceSource.model_validate_json(source)}
            )
            if sha256_json(_record(trace)) != digest:
                raise TraceStoreError("Stored import evidence differs from its immutable identity.")
            records.append({"sha256": digest, "source": trace.source.model_dump(mode="json")})
            visit(trace)
        header = TraceImportHeader(
            import_id=import_id,
            source_format=row[0],
            source=SourceIdentity.model_validate_json(row[1]),
            metadata=_JSON_OBJECT.validate_json(row[2]),
        )
        if _identity(header.source_format, header.source, records, header.metadata) != import_id:
            raise TraceStoreError("Stored import evidence differs from its immutable identity.")
        return header, TypeAdapter(AwareDatetime).validate_python(row[3])
