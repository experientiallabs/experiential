"""Tests for atomic immutable artifacts, corruption detection, and mutable review state."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import BaseModel, JsonValue

import exp.common.project.artifact_sqlite as artifact_sqlite
import exp.common.project.store as project_store_module
from exp.common.core.artifacts import (
    ArtifactEnvelope,
    canonical_json_bytes,
    canonical_jsonl_bytes,
)
from exp.common.project import (
    ArtifactAlreadyExistsError,
    ArtifactCorruptionError,
    ArtifactStoreError,
    ProjectConfig,
    ProjectStore,
    ProjectStoreError,
    artifact_input,
)
from exp.common.project.database import project_connection
from exp.common.project.manifests import ArtifactManifest
from exp.common.project.testing import RawArtifact


def _envelope() -> ArtifactEnvelope:
    """Create the immutable artifact envelope used by the store fixture."""
    return ArtifactEnvelope(
        schema_version=1,
        created_at=datetime(2026, 8, 11, tzinfo=UTC),
        code_revision="e7aad17",
    )


def _store(tmp_path: Path) -> ProjectStore:
    """Return one initialized ordinary Project store."""
    store = ProjectStore(tmp_path / ".exp", "support-project")
    store.initialize(ProjectConfig(project_id="support-project"))
    return store


def test_artifact_round_trip_is_digest_verified_and_immutable(tmp_path: Path) -> None:
    """Completed JSON artifacts round trip, reference by manifest digest, and never overwrite."""
    store = _store(tmp_path)
    manifest = store.artifacts.write_json(
        artifact_id="task-set-v1",
        artifact_type="task-set",
        envelope=_envelope(),
        files={"tasks.json": {"task_ids": ["task-1"]}},
    )

    stored = store.artifacts.read("task-set-v1")

    assert stored.manifest == manifest
    assert artifact_input(manifest).artifact_id == "task-set-v1"
    assert store.artifacts.read_bytes("task-set-v1", "tasks.json") == b'{"task_ids":["task-1"]}'
    jsonl_manifest = store.artifacts.write_jsonl(
        artifact_id="traces-v1",
        artifact_type="trace-set",
        envelope=_envelope(),
        files={"traces.jsonl": ({"trace_id": "trace-1"}, {"trace_id": "trace-2"})},
    )
    assert jsonl_manifest.files[0].path == "traces.jsonl"
    assert store.artifacts.read_bytes("traces-v1", "traces.jsonl") == (
        b'{"trace_id":"trace-1"}\n{"trace_id":"trace-2"}\n'
    )
    with pytest.raises(ArtifactAlreadyExistsError, match="immutable"):
        store.artifacts.write_json(
            artifact_id="task-set-v1",
            artifact_type="task-set",
            envelope=_envelope(),
            files={"tasks.json": {"task_ids": ["task-2"]}},
        )
    assert store.artifacts.read("task-set-v1").manifest == manifest


def test_write_or_replay_adopts_exact_replays_and_rejects_any_drift(tmp_path: Path) -> None:
    """Idempotent writes adopt the original materialization time and reject drifted evidence."""
    store = _store(tmp_path)
    envelope = _envelope()
    files = {
        "envelope.json": canonical_json_bytes(envelope),
        "records.jsonl": b'{"row":1}\n',
    }
    written, first_manifest = store.artifacts.write_or_replay(
        artifact_id="replay-v1",
        artifact_type="task-set",
        envelope=envelope,
        envelope_path="envelope.json",
        envelope_type=ArtifactEnvelope,
        files=files,
    )
    assert written == envelope
    later = envelope.model_copy(update={"created_at": datetime(2026, 8, 12, tzinfo=UTC)})
    replayed, manifest = store.artifacts.write_or_replay(
        artifact_id="replay-v1",
        artifact_type="task-set",
        envelope=later,
        envelope_path="envelope.json",
        envelope_type=ArtifactEnvelope,
        files={**files, "envelope.json": canonical_json_bytes(later)},
    )
    assert replayed == envelope
    assert manifest == first_manifest
    drifted_cases = {
        "payload differs from exact replay": {**files, "records.jsonl": b'{"row":2}\n'},
        "file set differs from exact replay": {"envelope.json": files["envelope.json"]},
    }
    for message, drifted_files in drifted_cases.items():
        with pytest.raises(ValueError, match=message):
            store.artifacts.write_or_replay(
                artifact_id="replay-v1",
                artifact_type="task-set",
                envelope=later,
                envelope_path="envelope.json",
                envelope_type=ArtifactEnvelope,
                files=drifted_files,
            )
    with pytest.raises(ValueError, match="envelope differs from exact replay"):
        store.artifacts.write_or_replay(
            artifact_id="replay-v1",
            artifact_type="task-set",
            envelope=later.model_copy(update={"code_revision": "forged"}),
            envelope_path="envelope.json",
            envelope_type=ArtifactEnvelope,
            files=files,
        )


def test_corruption_and_crash_do_not_create_valid_partial_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Digest mutation fails reads, and a failed commit leaves no valid partial artifact."""
    store = _store(tmp_path)
    store.artifacts.write_json(
        artifact_id="task-set-v1",
        artifact_type="task-set",
        envelope=_envelope(),
        files={"tasks.json": {"task_ids": ["task-1"]}},
    )
    (RawArtifact(store.paths, "task-set-v1") / "tasks.json").write_text(
        '{"task_ids":["task-2"]}', encoding="utf-8"
    )
    with pytest.raises(ArtifactCorruptionError, match="digest mismatch"):
        store.artifacts.read("task-set-v1")

    @contextmanager
    def fail_commit(root: Path, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        """Crash after all metadata writes but before the outer transaction commits."""
        with project_connection(root, write=write) as connection:
            yield connection
            if write:
                raise OSError("simulated crash before commit")

    monkeypatch.setattr(artifact_sqlite, "project_connection", fail_commit)
    with pytest.raises(OSError, match="simulated crash"):
        store.artifacts.write_json(
            artifact_id="task-set-v2",
            artifact_type="task-set",
            envelope=_envelope(),
            files={"tasks.json": {"task_ids": ["task-2"]}},
        )
    assert not store.artifacts.exists("task-set-v2")


def test_read_bytes_rechecks_the_exact_file_snapshot_after_full_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A replacement after `read` cannot make `read_bytes` return unchecked data."""
    store = _store(tmp_path)
    store.artifacts.write_json(
        artifact_id="task-set-v1",
        artifact_type="task-set",
        envelope=_envelope(),
        files={"tasks.json": {"task_ids": ["task-1"]}},
    )
    target = RawArtifact(store.paths, "task-set-v1") / "tasks.json"
    verified_read = store.artifacts.read

    def replace_after_verification(artifact_id: str) -> project_store_module.StoredArtifact:
        """Swap the underlying artifact after the original read is verified."""
        stored = verified_read(artifact_id)
        target.write_bytes(b'{"task_ids":["task-replaced"]}')
        return stored

    monkeypatch.setattr(store.artifacts, "read", replace_after_verification)

    assert store.artifacts.read_bytes("task-set-v1", "tasks.json") == b'{"task_ids":["task-1"]}'
    with pytest.raises(ArtifactCorruptionError, match="digest mismatch"):
        verified_read("task-set-v1")


def test_read_bytes_rejects_a_symlink_swapped_after_full_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A replacement symlink cannot escape an artifact after `read` verified it."""
    store = _store(tmp_path)
    payload = b"original" * 200_000
    store.artifacts.write(
        artifact_id="task-set-v1",
        artifact_type="task-set",
        envelope=_envelope(),
        files={"large.bin": payload},
    )
    target = store.paths.project_directory / "blobs" / hashlib.sha256(payload).hexdigest()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"outside")
    verified_read = store.artifacts.read

    def replace_after_verification(artifact_id: str) -> project_store_module.StoredArtifact:
        """Swap the backing blob after its bytes have been captured and verified."""
        stored = verified_read(artifact_id)
        target.unlink()
        target.symlink_to(outside)
        return stored

    monkeypatch.setattr(store.artifacts, "read", replace_after_verification)
    assert store.artifacts.read_bytes("task-set-v1", "large.bin") == payload
    with pytest.raises(ArtifactCorruptionError):
        verified_read("task-set-v1")


@pytest.mark.parametrize("separator", ["\u0085", "\u2028", "\u2029"])
@pytest.mark.parametrize("line_ending", [b"\n", b"\r\n"])
def test_jsonl_artifacts_preserve_unicode_separators_inside_strings(
    tmp_path: Path, separator: str, line_ending: bytes
) -> None:
    """JSONL uses physical newlines while Unicode text remains inside each record."""
    store = _store(tmp_path)
    payload = canonical_jsonl_bytes(
        [{"content": f"First{separator}paragraph"}, {"content": "Second record"}]
    ).replace(b"\n", line_ending)
    store.artifacts.write(
        artifact_id="unicode-text",
        artifact_type="trace-dataset",
        envelope=_envelope(),
        files={"traces.jsonl": payload},
    )
    assert store.artifacts.read_bytes("unicode-text", "traces.jsonl") == payload
    unsafe = canonical_jsonl_bytes(
        [
            {"content": f"First{separator}paragraph"},
            {"content": "sk-abcdefghijklmnopqrstuvwxyz123456"},
        ]
    ).replace(b"\n", line_ending)
    with pytest.raises(ArtifactStoreError, match="secret boundary"):
        store.artifacts.write(
            artifact_id="unsafe-unicode-text",
            artifact_type="trace-dataset",
            envelope=_envelope(),
            files={"traces.jsonl": unsafe},
        )


@pytest.mark.parametrize("relative_path", ["records.json", "records.jsonl"])
def test_invalid_json_is_not_reported_as_a_secret_violation(
    tmp_path: Path, relative_path: str
) -> None:
    """Invalid syntax is reported without printing input contents or misclassifying it."""
    store = _store(tmp_path)
    with pytest.raises(ArtifactStoreError, match="contains invalid JSON") as raised:
        store.artifacts.write(
            artifact_id="invalid-json",
            artifact_type="trace-dataset",
            envelope=_envelope(),
            files={relative_path: b'{"content":"private-incomplete-value'},
        )
    assert "private-incomplete-value" not in str(raised.value)


def test_secret_boundary_mutable_review_and_immutable_config(tmp_path: Path) -> None:
    """Artifacts reject credentials and only the review can change after initialization."""
    store = _store(tmp_path)
    with pytest.raises(ArtifactStoreError, match="api_key_env"):
        store.artifacts.write_json(
            artifact_id="unsafe-v1",
            artifact_type="task-set",
            envelope=_envelope(),
            files={"tasks.json": {"api_key_env": "OPENAI_API_KEY"}},
        )
    with pytest.raises(ArtifactStoreError, match="credential_ref"):
        store.artifacts.write_json(
            artifact_id="unsafe-variable-v1",
            artifact_type="task-set",
            envelope=_envelope(),
            files={"tasks.json": {"credential_ref": "OPENAI_API_KEY"}},
        )
    with pytest.raises(ArtifactStoreError, match="relative POSIX"):
        store.artifacts.write_json(
            artifact_id="unsafe-path-v1",
            artifact_type="task-set",
            envelope=_envelope(),
            files={"../tasks.json": {"task_ids": ["task-1"]}},
        )
    with pytest.raises(ArtifactStoreError, match="secret boundary"):
        store.artifacts.write(
            artifact_id="unsafe-text-v1",
            artifact_type="task-set",
            envelope=_envelope(),
            files={"notes.md": b"Use api-key environment configuration."},
        )

    store.write_review({"rubric_status": "draft-one"})
    store.write_review({"rubric_status": "draft-two"})

    assert store.read_review() == {"rubric_status": "draft-two"}
    with pytest.raises(ProjectStoreError, match="different immutable"):
        store.initialize(
            ProjectConfig(project_id="support-project", redacted_field_names=("email",))
        )


def _count_payload_scans(monkeypatch: pytest.MonkeyPatch) -> list[BaseModel | JsonValue]:
    """Record every structured payload scan (manifest scans are not counted)."""
    scanned: list[BaseModel | JsonValue] = []
    scan = project_store_module.assert_secret_free

    def counted(value: BaseModel | JsonValue) -> None:
        """Count one payload scan, then apply the real boundary."""
        if not isinstance(value, ArtifactManifest):
            scanned.append(value)
        scan(value)

    monkeypatch.setattr(project_store_module, "assert_secret_free", counted)
    return scanned


def test_a_verified_payload_is_secret_scanned_once_per_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rereading identical verified bytes skips the scan; their digest is still recomputed."""
    store = _store(tmp_path)
    store.artifacts.write_json(
        artifact_id="task-set-v1",
        artifact_type="task-set",
        envelope=_envelope(),
        files={"tasks.json": {"task_ids": ["task-1"]}},
    )
    project_store_module.SECRET_FREE_PAYLOADS.clear()
    scanned = _count_payload_scans(monkeypatch)
    digests: list[str] = []
    verify = artifact_sqlite.verified_payload

    def recorded(payload: bytes, digest: str) -> bytes:
        """Record every payload digest check."""
        digests.append(digest)
        return verify(payload, digest)

    monkeypatch.setattr(artifact_sqlite, "verified_payload", recorded)
    for _ in range(3):
        assert store.artifacts.read_bytes("task-set-v1", "tasks.json") == b'{"task_ids":["task-1"]}'
    assert len(scanned) == 1, "the scan result is reused under the verified digest"
    assert len(digests) == 3, "every read still verifies every payload digest"


def test_a_changed_payload_is_fully_reverified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Forged bytes fail their digest; a consistently rehashed forgery is scanned and refused."""
    store = _store(tmp_path)
    store.artifacts.write_json(
        artifact_id="task-set-v1",
        artifact_type="task-set",
        envelope=_envelope(),
        files={"tasks.json": {"task_ids": ["task-1"]}},
    )
    store.artifacts.read("task-set-v1")  # the clean payload's scan is now remembered
    scanned = _count_payload_scans(monkeypatch)
    raw = RawArtifact(store.paths, "task-set-v1")
    original_manifest = (raw / "manifest.json").read_bytes()
    forged = b'{"task_ids":["sk-' + b"a" * 32 + b'"]}'
    (raw / "tasks.json").write_bytes(forged)
    with pytest.raises(ArtifactCorruptionError, match="digest mismatch|differ from its manifest"):
        store.artifacts.read("task-set-v1")
    manifest = ArtifactManifest.model_validate_json(original_manifest)
    rehashed = manifest.model_copy(
        update={"files": (project_store_module.file_digest("tasks.json", forged),)}
    )
    (raw / "manifest.json").write_bytes(canonical_json_bytes(rehashed))
    for _ in range(2):  # a failing payload is never remembered
        with pytest.raises(ArtifactStoreError, match="secret boundary"):
            store.artifacts.read("task-set-v1")
    assert len(scanned) == 2


@pytest.mark.parametrize(
    "data",
    [
        b'{\n"password":[\n\n]\n}',
        b'{\n"rows":[\n{},\n{"password":"private-value"}\n]\n}',
        b'{\n"rows":[\n1\n],\n"tail":[\n"sk-abcdefghijklmnopqrstuvwxyz"\n]\n}',
    ],
)
def test_array_scanner_checks_fields_and_late_records(tmp_path: Path, data: bytes) -> None:
    """Sharing a document among record streams must preserve the entire credential boundary."""
    store = _store(tmp_path)
    with pytest.raises(ArtifactStoreError, match="secret boundary"):
        store.artifacts.write(
            artifact_id="unsafe-array",
            artifact_type="example",
            envelope=_envelope(),
            files={"index.json": data},
        )
    assert not store.artifacts.exists("unsafe-array")
