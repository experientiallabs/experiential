"""Verify scoped database input, source lineage and the common private evidence boundary."""

import json
import sqlite3
from pathlib import Path

import pytest

from exp.build.base.checkpoints import load_checkpoint
from exp.build.base.contracts import BuildStage
from exp.build.prepare.bundle import write_prepare_bundle
from exp.build.prepare.collection_test import _chat, _sources
from exp.build.prepare.contracts import GatewayInput, ImportInput
from exp.build.prepare.redaction import RedactionPolicy
from exp.build.prepare.service import (
    RECORDS_PATH,
    execute_prepare,
    load_preparation,
    plan_prepare,
    preparation_session,
)
from exp.common.core.artifacts import canonical_json_bytes, sha256_json
from exp.common.project import ProjectStore
from exp.common.traces.ingest.persistence import ingest_traces
from exp.common.traces.ingest.persistence_test import _source
from exp.common.traces.sqlite import SQLiteTraceStore
from exp.common.traces.sqlite_schema import TraceStoreError, trace_database_path
from exp.runtime.gateway.ingest.conversion_test import _database, _experience


def test_gateway_inventory_excludes_other_identities_and_expired_rows(tmp_path: Path) -> None:
    """Count only selected exchanges, including a conversion failure, with linked evidence."""
    store = ProjectStore(tmp_path / "root", "demo")
    db = tmp_path / "export.db"
    selected = _experience()
    selected.response["email"] = "private@example.com"
    invalid = _experience().model_copy(
        update={"experience_id": "invalid", "response_id": "invalid"}
    )
    context = invalid.request["exp_context"]
    assert isinstance(context, dict)
    request = context["request"]
    assert isinstance(request, dict)
    request["messages"] = []
    expired = _experience().model_copy(
        update={"experience_id": "expired", "response_id": "expired"}
    )
    _database(db, (selected, invalid, _experience("another"), expired))
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE gateway_captures SET expires_at=0 WHERE sequence=4")
    before = db.read_bytes()
    source = GatewayInput(
        path=db, identity="developer", redaction=RedactionPolicy(categories=("email",))
    )
    plan = plan_prepare(store, source)
    report = plan.report
    assert report.source_records == 2 and report.accepted_traces == 1
    assert report.exclusion_diagnostics == 1 and report.redactions
    rows_json = [item.model_dump(mode="json") for item in (selected, invalid)]
    assert report.source_sha256 == sha256_json(rows_json)
    assert report.source_bytes == len(canonical_json_bytes(rows_json))
    assert report.counts.tool_calls == 1
    assert not store.paths.root.exists()
    ref = execute_prepare(store, source, plan)
    output, evidence = load_preparation(store, ref)
    assert evidence.counts == report.counts and output.source_format == "gateway"
    marker = load_checkpoint(store.artifacts, ref, stage=BuildStage.PREPARE)
    rows = [
        json.loads(row)
        for row in store.artifacts.read_bytes(marker.output.artifact_id, RECORDS_PATH).splitlines()
    ]
    assert [r["mapping_status"] for r in rows] == ["accepted", "excluded"]
    assert rows[0]["original_record_sha256"] == sha256_json(selected)
    assert db.read_bytes() == before
    db.unlink()
    path = tmp_path / "private.json"
    write_prepare_bundle(store, ref, path)
    assert b"private@example.com" not in path.read_bytes()
    assert b"experience-another" not in path.read_bytes()


def test_gateway_snapshot_changes_require_a_new_preview(tmp_path: Path) -> None:
    """Unrelated appends leave the scoped digest stable and selected changes invalidate it."""
    store = ProjectStore(tmp_path / "root", "demo")
    db = tmp_path / "traffic.db"
    _database(db, (_experience(), _experience("another")))
    source = GatewayInput(identity="developer", path=db)
    plan = plan_prepare(store, source)
    with sqlite3.connect(db) as conn:
        conn.execute("DELETE FROM gateway_captures WHERE user_id='another'")
    assert plan_prepare(store, source).output_id == plan.output_id
    with sqlite3.connect(db) as conn:
        exchange = _experience().model_copy(update={"experience_id": "new", "response_id": "new"})
        conn.execute(
            "INSERT INTO gateway_captures VALUES(3,'developer','gateway',9999999999,?)",
            (exchange.model_dump_json(),),
        )
    with pytest.raises(ValueError, match="changed after preview"):
        execute_prepare(store, source, plan)
    assert not store.paths.root.exists()


def test_gateway_scope_required_and_missing_database_does_not_create_files(tmp_path: Path) -> None:
    """A missing database or empty scope cannot silently select another identity."""
    store = ProjectStore(tmp_path / "missing", "demo")
    with pytest.raises(ValueError, match="Cannot read gateway"):
        plan_prepare(store, GatewayInput(identity="user"))
    assert not store.paths.root.exists()
    db = tmp_path / "traffic.db"
    _database(db, (_experience(),))
    with pytest.raises(ValueError, match="No retained"):
        plan_prepare(store, GatewayInput(identity="demo", path=db))


def test_import_redacts_canonical_rows_without_raw_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preserve original tools and diagnostics while publishing only sanitized derivatives."""
    store = ProjectStore(tmp_path / "root", "project")
    original = _source(tmp_path, 2)
    original.write_text(
        original.read_text().replace("Acme is a company.", "Send to private@example.com.")
    )
    _, saved = ingest_traces(
        "project", root=store.paths.root, source_format="chat-json", path=original
    )
    assert saved
    original.unlink()
    database = SQLiteTraceStore(trace_database_path(store.paths.root))
    raw = database.read_import(saved.import_id)

    def forbid_read(*args: object) -> None:
        """Preparation must verify and spool without materializing an entire import."""
        pytest.fail("unexpected whole-import read")

    with monkeypatch.context() as patch:
        patch.setattr(SQLiteTraceStore, "read_import", forbid_read)
        source = ImportInput(import_id=saved.import_id, redaction=RedactionPolicy(mode="D"))
        plan = plan_prepare(store, source)
        assert database.list_imports("project") == (saved.import_id,)
        assert plan.report.exclusion_diagnostics == 1 and plan.report.source_records == 2
        assert plan.report.counts.tool_calls == 2
        ref = execute_prepare(store, source, plan)
        output, evidence = load_preparation(store, ref)
        assert plan_prepare(store, source).checkpoint == ref
    assert database.read_import(saved.import_id) == raw
    prepared = database.read_import(output.import_id)
    assert prepared.metadata["source_import_id"] == saved.import_id
    assert prepared.source.sha256 == raw.source.sha256
    assert prepared.traces[0].tools == raw.traces[0].tools
    assert "private@example.com" in raw.model_dump_json()
    assert "private@example.com" not in prepared.model_dump_json() + evidence.model_dump_json()
    assert str(original) not in prepared.model_dump_json()
    saved_input = ImportInput(import_id=output.import_id)
    replay = plan_prepare(store, saved_input)
    assert replay.checkpoint == ref
    assert replay.report.redaction.mode == "D"
    assert execute_prepare(store, saved_input, replay) == ref
    with pytest.raises(ValueError, match="another redaction policy"):
        plan_prepare(store, ImportInput(import_id=output.import_id, redaction=RedactionPolicy()))


def test_import_project_and_integrity_checks_precede_publication(tmp_path: Path) -> None:
    """A copied ID or damaged row never authorizes another project's evidence."""
    _, saved = ingest_traces(
        "first", root=tmp_path, source_format="chat-json", path=_source(tmp_path, 1)
    )
    assert saved
    source = ImportInput(import_id=saved.import_id)
    store = ProjectStore(tmp_path, "first")
    other = ProjectStore(tmp_path, "other")
    with pytest.raises(TraceStoreError, match="not associated"):
        plan_prepare(other, source)
    with preparation_session():
        plan_prepare(store, source)
        with pytest.raises(ValueError, match="changed"):
            plan_prepare(other, source)
    db = trace_database_path(tmp_path)
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE trace_imports SET metadata='{}'")
    with pytest.raises(TraceStoreError, match="immutable identity"):
        plan_prepare(store, source)
    assert not store.exists() and not other.exists()


def test_multi_source_import_keeps_independent_occurrence_scopes(tmp_path: Path) -> None:
    """Restore source labels so identical trace IDs in separate files cannot collide."""
    first = _chat(tmp_path / "a", "First request", "Done", "first")
    second = _chat(tmp_path / "b", "Second request", "Done", "second")
    inputs = _sources(first, second)
    store = ProjectStore(tmp_path / "root", "demo")
    ref = execute_prepare(store, inputs, plan_prepare(store, inputs))
    output, evidence = load_preparation(store, ref)
    first.path.unlink()
    second.path.unlink()
    source = ImportInput(import_id=output.import_id)
    plan = plan_prepare(store, source)
    assert [row.source_id for row in plan.report.sources] == ["first", "second"]
    again = execute_prepare(store, source, plan)
    _, restored = load_preparation(store, again)
    assert restored.counts == evidence.counts and restored.counts.requests == 2
    assert again == ref and restored == evidence
