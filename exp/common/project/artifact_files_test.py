"""Tests for publication of external project artifact files."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from exp.common.core.artifacts import ArtifactEnvelope
from exp.common.project import ProjectStore


def test_blob_publication_rejects_symlinked_project_ancestor(tmp_path: Path) -> None:
    """No metadata commits and no outside bytes are created through a directory redirect."""
    root, outside = tmp_path / "root", tmp_path / "outside"
    outside.mkdir()
    (root / "projects").mkdir(parents=True)
    (root / "projects" / "project-a").symlink_to(outside, target_is_directory=True)
    store = ProjectStore(root, "project-a")
    with pytest.raises(OSError):
        store.artifacts.write(
            artifact_id="result-a",
            artifact_type="result",
            envelope=ArtifactEnvelope(
                schema_version=1, created_at=datetime(2026, 9, 22, tzinfo=UTC), code_revision="test"
            ),
            files={"report.html": b"<p>export</p>"},
        )
    assert list(outside.iterdir()) == []
    assert not store.artifacts.exists("result-a")
