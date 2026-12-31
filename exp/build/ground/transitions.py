"""Private SQLite access to observed tool transitions for one Ground checkpoint."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import stat
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from exp.build.analyze.contracts import (
    FamilyEvidence,
    RecordedAction,
    RecordedInput,
    StateVocabulary,
)
from exp.build.ground.contracts import MemberSupport, Transition
from exp.build.ground.tools import Catalog
from exp.common.core.artifacts import (
    ArtifactInput,
    JsonValue,
    canonical_json_bytes,
    sha256_bytes,
)
from exp.common.core.files import fsync_directory_best_effort
from exp.common.project import ProjectStore
from exp.common.project.records import ProjectRecords
from exp.common.sqlite.connection import connect_database, read_database_snapshot

_SCHEMA = """
CREATE TABLE provenance (
    ground_id TEXT NOT NULL, ground_sha256 TEXT NOT NULL,
    analyze_id TEXT NOT NULL, analyze_sha256 TEXT NOT NULL, vocabulary_json TEXT
) STRICT;

CREATE TABLE families (
    family_id TEXT PRIMARY KEY, revision TEXT NOT NULL
) STRICT;

CREATE TABLE payloads (
    id INTEGER PRIMARY KEY, body TEXT NOT NULL
) STRICT;

CREATE TABLE states (
    state_id TEXT PRIMARY KEY,
    message_ids TEXT NOT NULL,
    tools INTEGER NOT NULL REFERENCES payloads,
    instructions INTEGER NOT NULL REFERENCES payloads,
    context INTEGER NOT NULL REFERENCES payloads,
    redacted INTEGER NOT NULL, truncated INTEGER NOT NULL,
    missing INTEGER NOT NULL, exact INTEGER NOT NULL
) STRICT;

CREATE TABLE requests (
    request_id TEXT PRIMARY KEY,
    family_id TEXT NOT NULL REFERENCES families,
    conversation_id TEXT NOT NULL, request_ordinal INTEGER NOT NULL,
    leakage_group_id TEXT NOT NULL, initial_state_id TEXT NOT NULL REFERENCES states,
    support TEXT NOT NULL, support_reason TEXT NOT NULL, held_out INTEGER NOT NULL,
    status TEXT NOT NULL, state_profile_json TEXT, origins_json TEXT NOT NULL
) STRICT;
CREATE INDEX requests_family ON requests(family_id, conversation_id, request_ordinal, request_id);
CREATE INDEX requests_conversation ON requests(conversation_id, request_ordinal, request_id);

CREATE TABLE calls (
    call_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL REFERENCES requests, call_index INTEGER NOT NULL,
    trace_ref TEXT NOT NULL, state_id TEXT NOT NULL REFERENCES states,
    status TEXT NOT NULL, UNIQUE(request_id, call_index)
) STRICT;

CREATE TABLE actions (
    action_id TEXT PRIMARY KEY, call_id TEXT NOT NULL REFERENCES calls,
    action_index INTEGER NOT NULL, span_id TEXT NOT NULL,
    tool_call_id TEXT, tool_name TEXT NOT NULL, operation_id TEXT,
    arguments_json TEXT NOT NULL, observation_id TEXT, result_span_id TEXT,
    observation_json TEXT, failed INTEGER NOT NULL,
    UNIQUE(call_id, action_index)
) STRICT;

CREATE VIEW transitions AS
SELECT r.family_id, r.request_id, r.conversation_id, r.request_ordinal,
       r.leakage_group_id, r.support, r.held_out, r.initial_state_id,
       r.status AS request_status, c.status AS call_status,
       c.trace_ref, c.call_index, c.state_id, a.*
FROM requests AS r JOIN calls AS c USING(request_id) JOIN actions AS a USING(call_id);
"""


def _transition(row: sqlite3.Row) -> Transition:
    """Decode one action without loading the potentially long history."""
    return Transition(
        family_id=row["family_id"],
        request_id=row["request_id"],
        conversation_id=row["conversation_id"],
        request_ordinal=row["request_ordinal"],
        leakage_group_id=row["leakage_group_id"],
        support=row["support"],
        held_out=bool(row["held_out"]),
        initial_state_id=row["initial_state_id"],
        trace_ref=row["trace_ref"],
        call_id=row["call_id"],
        call_index=row["call_index"],
        state_id=row["state_id"],
        action_index=row["action_index"],
        operation_id=row["operation_id"],
        action=RecordedAction(
            action_id=row["action_id"],
            observation_id=row["observation_id"],
            span_id=row["span_id"],
            result_span_id=row["result_span_id"],
            tool_call_id=row["tool_call_id"],
            name=row["tool_name"],
            arguments=json.loads(row["arguments_json"]),
            result=json.loads(row["observation_json"])
            if row["observation_json"] is not None
            else None,
            failed=bool(row["failed"]),
        ),
    )


@dataclass(frozen=True)
class TransitionIndex:
    """Read an offline index without holding a connection between lookups.

    Attributes:
        path: Private database path for local read-only SQL analysis.
        checkpoint: Verified Ground reference from which this database was derived.
    """

    path: Path
    checkpoint: ArtifactInput

    @contextmanager
    def _snapshot(self) -> Iterator[sqlite3.Connection]:
        """Check the file still belongs to this checkpoint on every independent read."""
        _require_private_path(self.path)
        with read_database_snapshot(self.path) as db:
            pin = db.execute("SELECT ground_id,ground_sha256 FROM provenance").fetchone()
            if not pin or tuple(pin) != (self.checkpoint.artifact_id, self.checkpoint.sha256):
                raise ValueError("Transition index lineage differs. Reload the exact checkpoint.")
            yield db

    def find(
        self,
        *,
        family_id: str | None = None,
        request_id: str | None = None,
        conversation_id: str | None = None,
        tool_name: str | None = None,
        operation_id: str | None = None,
    ) -> Iterator[Transition]:
        """Stream all matches, including unpaired, unsupported and held-out attempts.

        Supplied filters intersect. Conversation order uses the recorded turn
        and request ID to break ties across overlapping snapshots. Only actions
        from distinct calls in one recording have a recorded temporal order.
        """
        filters = {
            "family_id": family_id,
            "request_id": request_id,
            "conversation_id": conversation_id,
            "tool_name": tool_name,
            "operation_id": operation_id,
        }
        active = {k: v for k, v in filters.items() if v is not None}
        where = " AND ".join(f"{key} = ?" for key in active) or "1"
        query = (
            f"SELECT * FROM transitions WHERE {where} "
            "ORDER BY conversation_id,request_ordinal,request_id,call_index,action_index"
        )
        with self._snapshot() as db:
            for row in db.execute(query, tuple(active.values())):
                yield _transition(row)

    def state(self, state_id: str) -> RecordedInput:
        """Reconstruct a sanitized observation history without inventing hidden facts."""
        with self._snapshot() as db:
            row = db.execute(
                """SELECT s.*, t.body AS declarations, i.body AS policy, c.body AS settings
                   FROM states s JOIN payloads t ON t.id=s.tools
                   JOIN payloads i ON i.id=s.instructions JOIN payloads c ON c.id=s.context
                   WHERE s.state_id=?""",
                (state_id,),
            ).fetchone()
            if row is None:
                raise ValueError("Unknown state ID. Select an input from this transition index.")
            messages = db.execute(
                """SELECT p.body FROM json_each(?) m JOIN payloads p ON p.id=m.value
                   ORDER BY m.key""",
                (row["message_ids"],),
            )
            return RecordedInput(
                input_id=state_id,
                messages=tuple(json.loads(m[0]) for m in messages),
                instructions=json.loads(row["policy"]),
                context=json.loads(row["settings"]),
                tools=json.loads(row["declarations"]),
                missing=bool(row["missing"]),
                redacted=bool(row["redacted"]),
                truncated=bool(row["truncated"]),
                exact=bool(row["exact"]),
            )


def _json(value: JsonValue) -> str:
    """Keep recorded scalars and structured inputs distinct in SQLite."""
    return canonical_json_bytes(value).decode()


def _digest(path: Path) -> bytes:
    """Hash the closed database without loading the file into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def _receipts(store: ProjectStore) -> ProjectRecords:
    """Keep the expected file digest outside the private derived database."""
    return ProjectRecords(store.paths.root, store.paths.project_id, "ground-transitions")


def _index_path(store: ProjectStore, output_id: str) -> Path:
    """Locate this ground operation's derived database outside the portable bundle."""
    return store.paths.runtime_directory / "build-ground" / output_id / "transitions.db"


def _require_private_path(path: Path) -> None:
    """Require one private immutable file, without an unverified SQLite journal."""
    if path.is_symlink() or (
        path.exists()
        and (not path.is_file() or (os.name != "nt" and stat.S_IMODE(path.stat().st_mode) & 0o077))
    ):
        raise ValueError("Unsafe transition index. Restore a private regular database.")
    for suffix in ("-wal", "-shm", "-journal"):
        sibling = path.with_name(path.name + suffix)
        if sibling.exists() or sibling.is_symlink():
            raise ValueError("Unexpected transition journal. Close writers and rebuild the index.")


def cached_index(
    store: ProjectStore, output_id: str, reference: ArtifactInput
) -> TransitionIndex | None:
    """Check the pinned database before reuse. Absent derived data may be rebuilt."""
    path = _index_path(store, output_id)
    _require_private_path(path)
    if not path.exists():
        return None
    if _receipts(store).read(reference.sha256) != _digest(path):
        raise ValueError("Transition index digest differs. Remove the derived database and reload.")
    return TransitionIndex(path, reference)


class TransitionWriter:
    """Stream families into a staging database, sharing repeated messages and schemas."""

    def __init__(self, db: sqlite3.Connection, staging: Path, path: Path) -> None:
        """Start one transaction on a fresh private file."""
        self._db = db
        self._path = path
        self._staging = staging
        self._states: set[str] = set()
        self._payloads: dict[str, int] = {}
        db.execute("PRAGMA cache_size=-65536")
        db.executescript("BEGIN;" + _SCHEMA)

    def _payload(self, value: JsonValue) -> int:
        """Intern a single message, context, instruction or tool inventory."""
        raw = canonical_json_bytes(value)
        key = sha256_bytes(raw)
        found = self._payloads.get(key)
        if found is None:
            found = len(self._payloads) + 1
            self._db.execute("INSERT INTO payloads VALUES (?,?)", (found, raw.decode()))
            self._payloads[key] = found
        return found

    def _state(self, item: RecordedInput) -> None:
        """Store the actual ordered messages, even after compaction or a change of tools."""
        if item.input_id in self._states:
            return
        self._db.execute(
            "INSERT INTO states VALUES (?,?,?,?,?,?,?,?,?)",
            (
                item.input_id,
                _json([self._payload(m) for m in item.messages]),
                self._payload(item.tools),
                self._payload(item.instructions),
                self._payload(item.context),
                item.redacted,
                item.truncated,
                item.missing,
                item.exact,
            ),
        )
        self._states.add(item.input_id)

    def add_family(
        self,
        source: FamilyEvidence,
        catalog: Catalog,
        support: list[MemberSupport],
        held: set[str],
    ) -> None:
        """Record all members without making their actions eligible for simulation."""
        family = source.family
        self._db.execute("INSERT INTO families VALUES (?,?)", (family.family_id, family.revision))
        for request, member in zip(source.requests, support, strict=True):
            self._state(request.input)
            state = request.profile.state
            self._db.execute(
                "INSERT INTO requests VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    request.request_id,
                    family.family_id,
                    request.conversation_id,
                    request.ordinal,
                    request.leakage_group_id,
                    request.input.input_id,
                    member.status,
                    member.reason,
                    request.leakage_group_id in held,
                    request.status,
                    state.model_dump_json() if state else None,
                    _json([t.model_dump(mode="json") for t in request.traces]),
                ),
            )
            for pos, call in enumerate(request.calls):
                self._state(call.input)
                self._db.execute(
                    "INSERT INTO calls VALUES (?,?,?,?,?,?)",
                    (
                        call.call_id,
                        request.request_id,
                        pos,
                        call.trace_ref,
                        call.input.input_id,
                        call.status,
                    ),
                )
                for number, action in enumerate(call.actions):
                    op = (
                        catalog.lookup(call.input.input_id, action.name)
                        if member.status == "supported"
                        else None
                    )
                    self._db.execute(
                        "INSERT INTO actions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            action.action_id,
                            call.call_id,
                            number,
                            action.span_id,
                            action.tool_call_id,
                            action.name,
                            op.key if op else None,
                            _json(action.arguments),
                            action.observation_id,
                            action.result_span_id,
                            _json(action.result) if action.observation_id is not None else None,
                            action.failed,
                        ),
                    )

    def publish(
        self,
        store: ProjectStore,
        reference: ArtifactInput,
        upstream: ArtifactInput,
        vocabulary: StateVocabulary | None,
    ) -> TransitionIndex:
        """Expose the complete database only after Ground publishes a verified checkpoint."""
        self._db.execute(
            "INSERT INTO provenance VALUES (?,?,?,?,?)",
            (
                reference.artifact_id,
                reference.sha256,
                upstream.artifact_id,
                upstream.sha256,
                vocabulary.model_dump_json() if vocabulary else None,
            ),
        )
        self._db.execute("CREATE INDEX actions_operation ON actions(operation_id)")
        self._db.execute("CREATE INDEX actions_tool ON actions(tool_name)")
        self._db.commit()
        self._db.close()
        digest = _digest(self._staging)
        _receipts(store).write(reference.sha256, digest)
        os.replace(self._staging, self._path)
        fsync_directory_best_effort(self._path.parent)
        return TransitionIndex(self._path, reference)


@contextmanager
def stage_index(store: ProjectStore, output_id: str) -> Iterator[TransitionWriter]:
    """Stage a private rollback-journal database inside the Ground operation lock."""
    path = _index_path(store, output_id)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    _require_private_path(path)
    if path.exists():
        raise ValueError("Unexpected transition index. Check the project and output ID.")
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        staging = Path(stream.name)
    try:
        with closing(connect_database(staging, enable_wal=False)) as db:
            yield TransitionWriter(db, staging, path)
    finally:
        staging.unlink(missing_ok=True)
