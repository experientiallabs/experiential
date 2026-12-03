"""Transactional feedback, bounded experience replay, and restart-stable training batches."""

import hashlib
import json
import random
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from exp.common.traces.feedback import FeedbackInput, FeedbackReceipt
from exp.optimize.model.rl.config import LiveSettings
from exp.optimize.model.rl.live.records import Experience, ReplaySample

_BATCH = TypeAdapter(list[ReplaySample])
_SCHEMA = """
CREATE TABLE IF NOT EXISTS identity (id INTEGER PRIMARY KEY CHECK(id=1), run TEXT, db_id TEXT);
CREATE TABLE IF NOT EXISTS captures (
    request_id TEXT PRIMARY KEY, owner TEXT NOT NULL, created REAL NOT NULL,
    policy_step INTEGER, experience TEXT
);
CREATE TABLE IF NOT EXISTS observations (
    id TEXT PRIMARY KEY, request_id TEXT NOT NULL REFERENCES captures ON DELETE CASCADE,
    owner TEXT NOT NULL, idem TEXT, digest TEXT NOT NULL, created REAL NOT NULL,
    teacher_ids TEXT NOT NULL, uses INTEGER NOT NULL DEFAULT 0, UNIQUE(owner, idem)
);
CREATE INDEX IF NOT EXISTS observations_request ON observations(request_id);
CREATE TABLE IF NOT EXISTS batches (
    step INTEGER PRIMARY KEY, bytes BLOB NOT NULL, digest TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS published (
    id INTEGER PRIMARY KEY CHECK(id=1), step INTEGER NOT NULL
);
"""


class UnknownRequest(KeyError):
    """No request belongs to this caller."""


class FeedbackUnavailable(ValueError):
    """The request has no complete eligible capture."""


class RetryConflict(ValueError):
    """The idempotency key already acknowledges another submission."""


class BufferFull(ValueError):
    """The bounded observation ledger cannot accept another unique submission."""


class Checkpoint(BaseModel):
    """The exact reserved training batch included in a native Miles checkpoint.

    Attributes:
        database: Unique identity of the durable experience store.
        run_digest: Immutable model, optimizer, token policy, and replay configuration.
        next_step: First optimizer step not included in the checkpoint.
        batch_digest: SHA-256 of the last included batch.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    database: str
    run_digest: str
    next_step: int = Field(gt=0)
    batch_digest: str


class ReplayStore:
    """Keep inference receipts independent of optimizer progress on a persistent local volume."""

    def __init__(self, path: Path, run_digest: str, settings: LiveSettings, seed: int) -> None:
        """Create the store or verify it belongs to this exact configuration."""
        self.path, self.run_digest, self.settings, self.seed = path, run_digest, settings, seed
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=10)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(_SCHEMA)
            db.execute("INSERT OR IGNORE INTO identity VALUES(1,?,?)", (run_digest, uuid4().hex))
            stored, self.database = db.execute(
                "SELECT run,db_id FROM identity WHERE id=1"
            ).fetchone()
            if stored != run_digest:
                raise ValueError("Replay database belongs to a different run configuration")
            db.commit()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """Run one atomic operation on its own WAL connection."""
        with closing(sqlite3.connect(self.path, timeout=10)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE")
            with db:
                yield db

    def _expire(self, db: sqlite3.Connection) -> None:
        """Expire caller data and its feedback after the retention window."""
        db.execute(
            "DELETE FROM captures WHERE created < ?",
            (time.time() - self.settings.retention_seconds,),
        )

    def begin(self, owner: str) -> str:
        """Allocate a caller-owned response identity before sending the first stream byte."""
        request_id = "req-" + uuid4().hex
        with self._transaction() as db:
            self._expire(db)
            db.execute(
                "INSERT INTO captures(request_id,owner,created) VALUES(?,?,?)",
                (request_id, owner, time.time()),
            )
            db.execute(
                "DELETE FROM captures WHERE request_id IN (SELECT request_id FROM captures "
                "ORDER BY created DESC,rowid DESC LIMIT -1 OFFSET ?)",
                (self.settings.capacity,),
            )
        return request_id

    def finish(self, owner: str, request_id: str, capture: Experience) -> None:
        """Store the original tokens if this caller still owns a pending capture."""
        with self._transaction() as db:
            db.execute(
                "UPDATE captures SET policy_step=?,experience=? "
                "WHERE request_id=? AND owner=? AND experience IS NULL",
                (capture.policy_step, capture.model_dump_json(), request_id, owner),
            )

    def _existing(
        self, db: sqlite3.Connection, owner: str, key: str | None, digest: str
    ) -> FeedbackReceipt | None:
        """Recover the original receipt or report conflicting key reuse."""
        if key is None:
            return None
        row = db.execute(
            "SELECT id,request_id,created,digest FROM observations WHERE owner=? AND idem=?",
            (owner, key),
        ).fetchone()
        if row is None:
            return None
        if row[3] != digest:
            raise RetryConflict("Idempotency-Key already identifies a different observation")
        return FeedbackReceipt(
            id=UUID(row[0]), request_id=row[1], created_at=datetime.fromtimestamp(row[2], UTC)
        )

    @staticmethod
    def _capture(db: sqlite3.Connection, owner: str, request_id: str) -> str:
        """Look up only the authorized caller’s completed request."""
        row = db.execute(
            "SELECT experience FROM captures WHERE owner=? AND request_id=?", (owner, request_id)
        ).fetchone()
        if row is None:
            raise UnknownRequest(request_id)
        if row[0] is None:
            raise FeedbackUnavailable("The request has no completed training capture")
        return row[0]

    def feedback(
        self,
        owner: str,
        request_id: str,
        body: FeedbackInput,
        key: str | None,
        render: Callable[[Experience, FeedbackInput], list[int]],
    ) -> tuple[FeedbackReceipt, bool]:
        """Commit feedback once. Return the receipt and whether it was newly created."""
        digest = hashlib.sha256((request_id + "\n" + body.model_dump_json()).encode()).hexdigest()
        with self._transaction() as db:
            self._expire(db)
            if prior := self._existing(db, owner, key, digest):
                return prior, False
            captured = self._capture(db, owner, request_id)
        teacher = render(Experience.model_validate_json(captured), body)
        if not teacher or min(teacher) < 0:
            raise ValueError("Teacher prompt must contain valid token IDs")
        now = time.time()
        receipt = FeedbackReceipt(
            id=uuid4(), request_id=request_id, created_at=datetime.fromtimestamp(now, UTC)
        )
        with self._transaction() as db:
            self._expire(db)
            if prior := self._existing(db, owner, key, digest):
                return prior, False
            self._capture(db, owner, request_id)
            if (
                db.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
                >= 4 * self.settings.capacity
            ):
                raise BufferFull("The feedback ledger is full")
            db.execute(
                "INSERT INTO observations(id,request_id,owner,idem,digest,created,teacher_ids) "
                "VALUES(?,?,?,?,?,?,?)",
                (str(receipt.id), request_id, owner, key, digest, now, json.dumps(teacher)),
            )
        return receipt, True

    def reserve(self, step: int, count: int) -> list[ReplaySample]:
        """Freeze the batch and use counts atomically so a retry sees identical tokens."""
        with self._transaction() as db:
            self._expire(db)
            previous = db.execute(
                "SELECT bytes,digest FROM batches WHERE step=?", (step,)
            ).fetchone()
            if previous is not None:
                if hashlib.sha256(previous[0]).hexdigest() != previous[1]:
                    raise ValueError("Stored replay batch failed its digest check")
                return _BATCH.validate_json(previous[0])
            last = db.execute("SELECT MAX(step) FROM batches").fetchone()[0]
            if step != (0 if last is None else last + 1):
                raise ValueError("Missing replay history for the requested optimizer step")
            rows = db.execute(
                "SELECT o.id,o.request_id,o.uses FROM observations o "
                "JOIN captures c USING(request_id) "
                "WHERE c.policy_step BETWEEN ? AND ? AND o.uses < ? ORDER BY o.id",
                (step - self.settings.max_age_steps, step, self.settings.max_reuse),
            ).fetchall()
            random.Random(f"{self.seed}:{step}").shuffle(rows)
            rows.sort(key=lambda row: row[2])
            selected, seen = [], set()
            for observation, request_id, _ in rows:
                if request_id in seen:
                    continue
                seen.add(request_id)
                selected.append((observation, request_id))
                if len(selected) == count:
                    break
            if len(selected) != count:
                return []
            batch = []
            for observation, request_id in selected:
                encoded, ids = db.execute(
                    "SELECT c.experience,o.teacher_ids FROM observations o "
                    "JOIN captures c USING(request_id) WHERE o.id=?",
                    (observation,),
                ).fetchone()
                capture = Experience.model_validate_json(encoded)
                batch.append(
                    ReplaySample(
                        observation_id=observation,
                        request_id=request_id,
                        prompt_ids=capture.prompt_ids,
                        response_ids=capture.response_ids,
                        logprobs=capture.logprobs,
                        loss_mask=capture.loss_mask,
                        teacher_ids=json.loads(ids),
                        policy_step=capture.policy_step,
                        engine_version=capture.engine_version,
                    )
                )
                db.execute("UPDATE observations SET uses=uses+1 WHERE id=?", (observation,))
            payload = _BATCH.dump_json(batch)
            db.execute(
                "INSERT INTO batches VALUES(?,?,?)",
                (step, payload, hashlib.sha256(payload).hexdigest()),
            )
            # Miles checkpoints before it requests the following batch. Keep the last complete
            # checkpoint's selection alongside the in-flight one across a failed update or restart.
            db.execute("DELETE FROM batches WHERE step < ?", (step - 1,))
            return batch

    def publish(self, step: int) -> None:
        """Record the acknowledged policy before exposing it, including after a restart."""
        with self._transaction() as db:
            row = db.execute("SELECT step FROM published WHERE id=1").fetchone()
            if row is None:
                # A batch can only be reserved after serving that step.
                previous = db.execute("SELECT COALESCE(MAX(step),0) FROM batches").fetchone()[0]
            else:
                previous = row[0]
            if step not in (previous, previous + 1):
                raise ValueError("Cannot serve an older policy or skip a published optimizer step")
            db.execute(
                "INSERT INTO published VALUES(1,?) ON CONFLICT(id) DO UPDATE SET step=excluded.step",
                (step,),
            )

    def checkpoint(self, next_step: int) -> Checkpoint:
        """Bind the optimizer's completed step to its replay selection."""
        with self._transaction() as db:
            row = db.execute(
                "SELECT digest,bytes FROM batches WHERE step=?", (next_step - 1,)
            ).fetchone()
            if row is None:
                raise ValueError("The model checkpoint has no matching replay batch")
            if hashlib.sha256(row[1]).hexdigest() != row[0]:
                raise ValueError("Stored replay batch failed its digest check")
            return Checkpoint(
                database=self.database,
                run_digest=self.run_digest,
                next_step=next_step,
                batch_digest=row[0],
            )

    def restore(self, state: Checkpoint) -> int:
        """Verify that model and replay came from the same run, database and selection."""
        if self.checkpoint(state.next_step) != state:
            raise ValueError("The model and replay checkpoint identities differ")
        return state.next_step
