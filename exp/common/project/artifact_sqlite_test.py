"""Tests for SQLite artifact payloads and external digest references."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

from exp.common.core.artifacts import ArtifactEnvelope
from exp.common.project import ProjectStore
from exp.common.project.database import (
    project_connection,
)


def test_large_files_and_html_have_relative_digest_references(tmp_path: Path) -> None:
    """Database records own metadata while external immutable bytes remain portable."""
    store = ProjectStore(tmp_path, "project-a")
    large = b"large artifact\n" * 100_000
    files = {"large.bin": large, "report.html": b"<p>export</p>", "small.json": b"{}"}
    store.artifacts.write(
        artifact_id="result-a",
        artifact_type="result",
        envelope=ArtifactEnvelope(
            schema_version=1, created_at=datetime(2026, 9, 22, tzinfo=UTC), code_revision="test"
        ),
        files=files,
    )
    with project_connection(tmp_path) as connection:
        rows = connection.execute(
            "SELECT path, payload, blob_path FROM project_artifact_files ORDER BY path"
        ).fetchall()
    assert rows == [
        ("large.bin", None, f"projects/project-a/blobs/{hashlib.sha256(large).hexdigest()}"),
        (
            "report.html",
            None,
            f"projects/project-a/blobs/{hashlib.sha256(files['report.html']).hexdigest()}",
        ),
        ("small.json", b"{}", None),
    ]
    assert dict(store.artifacts.read("result-a").payloads) == files
    assert not (store.paths.project_directory / "artifacts").exists()
