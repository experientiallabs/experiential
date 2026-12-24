"""Verify analysis markers and their referenced project-scoped input."""

import sqlite3
from pathlib import Path

import pytest

from exp.build.analyze.artifacts import load_analyzed_corpus
from exp.build.analyze.tests.support import analyzed_project
from exp.common.traces.sqlite_schema import trace_database_path


def test_prepared_import_and_analysis_pin_required(tmp_path: Path) -> None:
    """No downstream consumer may read an orphaned or unpinned analysis."""
    store, ref = analyzed_project(tmp_path)
    with pytest.raises(ValueError, match="digest"):
        load_analyzed_corpus(store, ref.model_copy(update={"sha256": "0" * 64}))
    with sqlite3.connect(trace_database_path(store.paths.root)) as database:
        database.execute(
            "DELETE FROM trace_project_imports WHERE project_id=?", (store.paths.project_id,)
        )
    with pytest.raises(ValueError, match="not associated"):
        load_analyzed_corpus(store, ref)
