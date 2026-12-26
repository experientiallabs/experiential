"""Exercise each non-file source through the standalone and full-build entry points."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from exp.cli.app import app
from exp.common.traces.ingest.persistence import ingest_traces
from exp.common.traces.sqlite import SQLiteTraceStore
from exp.common.traces.sqlite_schema import trace_database_path
from exp.runtime.gateway.ingest.conversion_test import _database, _experience


@pytest.mark.parametrize("kind", ["gateway", "import"])
def test_database_sources_drive_both_commands(tmp_path: Path, kind: str) -> None:
    """Preview the same source, then publish one reusable, transferable preparation."""
    root = tmp_path / "root"
    db = trace_database_path(root)
    if kind == "gateway":
        db.parent.mkdir(parents=True)
        _database(db, (_experience(), _experience("another")))
        options = ["--source", "gateway", "--identity", "developer"]
    else:
        export = tmp_path / "source.json"
        export.write_text('{"messages":[{"role":"user","content":"Hello"}]}')
        _, saved = ingest_traces("demo", root=root, source_format="chat-json", path=export)
        assert saved
        export.unlink()
        options = ["--import-id", saved.import_id]
    database = SQLiteTraceStore(db)
    initial = database.list_imports("demo")
    runner = CliRunner()
    args = ["demo", "--root", str(root), *options]
    for command in ("prepare", "run"):
        preview = runner.invoke(app, ["build", command, *args, "--dry-run"])
        assert "Accepted: 1 traces" in preview.output, preview.output
        if command == "prepare":
            assert preview.exit_code == 0
        else:
            assert "Analysis gateway unavailable" in " ".join(preview.output.split())
        assert database.list_imports("demo") == initial
        assert not (root / "projects").exists()
    bundle = tmp_path / "bundle.json"
    run = runner.invoke(app, ["build", "prepare", *args, "--bundle-out", str(bundle)])
    assert run.exit_code == 0 and bundle.is_file(), run.output
    assert len(database.list_imports("demo")) == len(initial) + 1
    repeat = runner.invoke(app, ["build", "prepare", *args, "--dry-run"])
    assert "Reuse: exact completed checkpoint" in repeat.output, repeat.output
    copy = runner.invoke(
        app,
        ["build", "prepare", "copy", "--root", str(tmp_path / "copy"), "--restore", str(bundle)],
    )
    assert copy.exit_code == 0, copy.output


@pytest.mark.parametrize("command", ["prepare", "run"])
@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--source", "gateway"], "--identity"),
        (["--identity", "default", "--source", "chat-json", "--traces", "a"], "--source gateway"),
        (
            ["--source", "gateway", "--identity", "default", "--traces", "a", "--traces", "b"],
            "--traces",
        ),
        (["--source", "gateway", "--identity", "a", "--source", "otlp"], "gateway"),
        (
            ["--import-id", "import-a", "--source", "gateway", "--identity", "default"],
            "--import-id",
        ),
        (["--import-id", "import-a", "--traces", "a"], "--import-id"),
        (["--import-id", "import-a", "--source-id", "other"], "--import-id"),
    ],
)
def test_database_inputs_are_exclusive(
    tmp_path: Path, command: str, args: list[str], message: str
) -> None:
    """Reject ambiguous selectors before accessing local traffic or making project state."""
    root = tmp_path / "state"
    result = CliRunner().invoke(app, ["build", command, "demo", "--root", str(root), *args])
    assert result.exit_code == 2 and message in result.output, result.output
    assert not root.exists()


@pytest.mark.parametrize(
    "selector", [["--import-id", "import-a"], ["--source", "gateway", "--identity", "demo"]]
)
def test_database_inputs_cannot_override_checkpoint_selection(
    tmp_path: Path, selector: list[str]
) -> None:
    """Disallow mixed restore or resume selectors before opening any database."""
    root = tmp_path / "state"
    for command, flag in (("prepare", "--restore"), ("run", "--input")):
        run = CliRunner().invoke(
            app, ["build", command, "demo", "--root", str(root), flag, "missing", *selector]
        )
        assert run.exit_code == 2 and flag in run.output, run.output
        assert not root.exists()
