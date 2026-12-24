"""Exercise public evaluation commands through the real root parser."""

import json
import socket
from pathlib import Path

import pytest
from typer.testing import CliRunner

from exp.cli.app import app
from exp.cli.eval import execute


def _inputs(path: Path) -> list[str]:
    """Create a private attempt and a deterministic deciding check."""
    (path / "rubric.json").write_text(
        '{"checks":[{"check_id":"reply","label":"Reply","question":"Said yes?",'
        '"rule":{"kind":"equals","value":"yes"}}]}'
    )
    (path / "input.json").write_text('{"rollout_id":"r1","final_answer":"yes"}')
    return [
        "eval",
        "judge",
        "--rollout",
        str(path / "input.json"),
        "--rubric",
        str(path / "rubric.json"),
    ]


def test_offline_default_and_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the installed command contract without reading keys or opening a socket."""

    def refuse(*args: object) -> None:
        """Detect any unintended credential or network access."""
        pytest.fail("offline command tried to connect or load keys")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(execute, "load_env_file", refuse)
    args = [*_inputs(tmp_path), "--out", str(tmp_path / "saved")]
    runner = CliRunner()
    preview = runner.invoke(app, [*args, "--dry-run"])
    assert preview.exit_code == 0 and "$0.000000" in preview.output
    assert not (tmp_path / "saved").exists()
    for options in ([], ["--offline"]):
        result = runner.invoke(app, [*args, *options])
        assert result.exit_code == 0, result.output
        assert "reward 1.0000" in result.output
        row = json.loads((tmp_path / "saved" / "judgments.jsonl").read_text())
        assert row["reward"] == 1 and row["cost_usd"] == 0
    bad = runner.invoke(app, [*args, "--offline", "--judge-model", "judge"])
    assert bad.exit_code == 2 and "offline" in bad.output


def test_harbor_preflight_needs_no_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Accept a plain Harbor Dockerfile and avoid starting a trial during preview."""
    monkeypatch.setenv("PATH", "")
    task = tmp_path / "task"
    for file in ("tests/test.sh", "instruction.md", "environment/Dockerfile"):
        path = task / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    (task / "task.toml").write_text('schema_version = "1.4"')
    out = tmp_path / "result"
    result = CliRunner().invoke(
        app,
        [
            "eval",
            "run",
            str(task),
            "--models",
            "alpha,beta",
            "--repeats",
            "2",
            "--dry-run",
            "--out",
            str(out),
            "--root",
            str(tmp_path / "no-root"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "4 trials" in result.output and "unavailable" in result.output
    assert not out.exists() and not (tmp_path / "no-root").exists()
