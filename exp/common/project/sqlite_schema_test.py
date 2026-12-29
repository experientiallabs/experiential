"""Tests for project schema validation before database initialization."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

from exp.common.project import ProjectStore
from exp.common.project.database import (
    content_database_path,
)
from exp.common.project.sqlite_schema import initialize_project_schema
from exp.common.sqlite.schema import ContentSchemaError


def test_incompatible_project_definition_is_rejected_before_wal_or_ddl(tmp_path: Path) -> None:
    """Known names and version do not authorize a malformed project's table definitions."""
    database = content_database_path(tmp_path)
    database.parent.mkdir()
    with sqlite3.connect(database) as connection:
        initialize_project_schema(connection)
        connection.execute("ALTER TABLE project_config_heads ADD COLUMN unexpected TEXT")
    os.chmod(database, 0o600)
    original = database.read_bytes()
    with pytest.raises(ContentSchemaError, match="Incompatible project table"):
        ProjectStore(tmp_path, "project-a").records.write("run", b"unchanged")
    assert database.read_bytes() == original
    assert not database.with_name("traffic.db-wal").exists()
