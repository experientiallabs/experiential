"""Tests for project SQLite configuration loading and immutable initialization."""

from __future__ import annotations

from pathlib import Path

import pytest

from exp.common.core.artifacts import canonical_json_bytes
from exp.common.project import (
    ProjectConfig,
    ProjectConfigError,
    load_project_config,
    write_project_config,
)
from exp.common.project.config_sqlite import read_config, write_config
from exp.common.project.paths import ProjectPaths


def test_project_config_round_trip_preserves_safe_local_metadata(tmp_path: Path) -> None:
    """Project configuration round-trips customer wiring without credential references."""
    path = ProjectPaths(tmp_path, "support-project")
    config = ProjectConfig(
        project_id="support-project",
        redacted_field_names=("email", "phone"),
    )

    write_project_config(path, config)

    assert load_project_config(path) == config
    assert "code_revision" not in read_config(path).decode()


def test_project_rejects_foreign_configuration(tmp_path: Path) -> None:
    """A project cannot silently discard an unsupported selection graph."""
    path = ProjectPaths(tmp_path, "support-project")
    write_config(
        path,
        canonical_json_bytes({"project_id": "support-project", "schema_version": 4, "build": {}}),
    )
    with pytest.raises(ProjectConfigError, match="fresh project"):
        load_project_config(path)


def test_project_config_rejects_secret_reference(tmp_path: Path) -> None:
    """Project configuration cannot become an alternate home for model credential configuration."""
    path = ProjectPaths(tmp_path, "support-project")
    write_config(
        path,
        canonical_json_bytes({"project_id": "support-project", "api_key_env": "OPENAI_API_KEY"}),
    )

    with pytest.raises(ProjectConfigError, match="api_key_env"):
        load_project_config(path)
