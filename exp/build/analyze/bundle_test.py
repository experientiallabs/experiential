"""Private analysis transfers with canonical preparation and corruption detection."""

import json
from pathlib import Path

import pytest

from exp.build.analyze.artifacts import load_analyzed_corpus
from exp.build.analyze.bundle import (
    inspect_analyze_bundle,
    restore_analyze_bundle,
    write_analyze_bundle,
)
from exp.build.analyze.tests.support import KEY_ENV, analyzed_project
from exp.build.prepare.service import load_prepared_evidence
from exp.common.core.artifacts import canonical_json_bytes
from exp.common.project import ProjectConfig, ProjectStore
from exp.common.traces.sqlite import SQLiteTraceStore
from exp.common.traces.sqlite_schema import trace_database_path


def test_portable_analysis_without_the_original_project(tmp_path: Path) -> None:
    """Restore exactly one dependency chain without account or mutable execution state."""
    origin, ref = analyzed_project(tmp_path)
    output = load_analyzed_corpus(origin, ref)
    upstream = output.binding.upstream
    evidence = load_prepared_evidence(origin, upstream)
    (tmp_path / "orders.json").unlink()
    hidden = origin.paths.runtime_directory / "unrelated.txt"
    hidden.parent.mkdir(exist_ok=True, parents=True)
    hidden.write_text("unrelated private content")
    path = tmp_path / "portable.json"
    with pytest.raises(ValueError, match="exists"):
        write_analyze_bundle(origin, ref, hidden)
    write_analyze_bundle(origin, ref, path)
    assert path.stat().st_mode & 0o077 == 0
    raw = path.read_text()
    assert "unrelated private content" not in raw and KEY_ENV not in raw
    assert str(tmp_path) not in raw
    origin.paths.root.rename(tmp_path / "original-hidden")
    destination = ProjectStore(tmp_path / "new", "receiving")
    assert inspect_analyze_bundle(path, expected=ref) == (ref, output.report)
    assert not destination.paths.root.exists()
    assert restore_analyze_bundle(destination, path, expected=ref) == ref
    assert restore_analyze_bundle(destination, path) == ref
    assert len(destination.artifacts.list_ids()) == 4
    assert load_analyzed_corpus(destination, ref) == output
    assert load_prepared_evidence(destination, upstream) == evidence
    copy = tmp_path / "reexport.json"
    write_analyze_bundle(destination, ref, copy)
    assert copy.read_bytes() == path.read_bytes()


def test_analysis_bundle_preflight_rejects_every_altered_dependency(tmp_path: Path) -> None:
    """Verify report, marker, upstream, private import and expected pin before creating state."""
    store, ref = analyzed_project(tmp_path)
    path = tmp_path / "archive"
    write_analyze_bundle(store, ref, path)
    original = path.read_bytes()
    root = tmp_path / "clean"
    destination = ProjectStore(root, "fresh")
    with pytest.raises(ValueError, match="analysis bundle"):
        restore_analyze_bundle(
            destination, path, expected=ref.model_copy(update={"sha256": "0" * 64})
        )
    assert not root.exists()
    for keys, value in (
        (("schema_version",), 3),
        (("output", "schema_version"), 3),
        (("output", "result", "incident_embeddings"), {}),
        (("output", "result", "patterns"), []),
        (("output", "report", "patterns"), 0),
        (("output", "report", "assigned"), 100),
        (("checkpoint", "upstream", "sha256"), "0" * 64),
        (("prepared", "files", "report.json"), "untrusted data"),
        (("prepared", "imported", "metadata", "schema_version"), 999),
        (("prepared", "reference", "sha256"), "f" * 64),
        (("prepared", "files", "../../escaped"), "untrusted data"),
        (("manifest", "artifact_type"), "unrelated"),
    ):
        modified = json.loads(original)
        item = modified
        for key in keys[:-1]:
            item = item[key]
        item[keys[-1]] = value
        path.write_bytes(canonical_json_bytes(modified))
        with pytest.raises(ValueError, match="analysis bundle") as failure:
            restore_analyze_bundle(destination, path)
        assert "untrusted data" not in str(failure.value)
        assert not root.exists()
    assert not (tmp_path / "escaped").exists()


def test_conflicting_receipt_blocks_import_before_prepare_publication(tmp_path: Path) -> None:
    """Refuse even a valid bundle before restoring its predecessor over conflicting state."""
    store, ref = analyzed_project(tmp_path)
    path = tmp_path / "archive"
    write_analyze_bundle(store, ref, path)
    destination = ProjectStore(tmp_path / "conflict", "fresh")
    destination.initialize(ProjectConfig(project_id="fresh"))
    imports = SQLiteTraceStore(trace_database_path(destination.paths.root))
    assert not imports.list_imports("fresh")
    destination.artifacts.write(
        artifact_id=ref.artifact_id,
        artifact_type="conflict",
        envelope=load_analyzed_corpus(store, ref),
        files={"conflict.json": b"{}"},
    )
    with pytest.raises(ValueError, match="different artifact"):
        restore_analyze_bundle(destination, path)
    assert destination.artifacts.list_ids() == (ref.artifact_id,)
    assert not imports.list_imports("fresh")
