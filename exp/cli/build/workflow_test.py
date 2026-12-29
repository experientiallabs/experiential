"""Drive the staged CLI from raw traces or an explicit predecessor without paid traffic."""

import json
import re
from pathlib import Path
from zipfile import ZipFile

import pytest
from typer.testing import CliRunner

from exp.build.analyze.tests.support import analyzed_project
from exp.cli.app import app
from exp.cli.build.analysis_test import native_models


def test_full_run_from_raw_traces_through_gateway_to_harbor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The actual local gateway serves analysis and downstream stages reuse exact pins."""
    source = tmp_path / "traffic.jsonl"
    source.write_text(
        "".join(
            json.dumps(
                {
                    "id": f"t{i}",
                    "messages": [
                        {"role": "user", "content": f"{'Refund' if i % 2 else 'Booking'} case {i}"}
                    ],
                }
            )
            + "\n"
            for i in range(8)
        )
    )
    root = tmp_path / "root"
    config = tmp_path / "pipeline.toml"
    dest = tmp_path / "dataset"
    archive = tmp_path / "tasks.zip"
    runner = CliRunner()
    calls: list[str] = []
    args = [
        "build",
        "run",
        "demo",
        "--traces",
        str(source),
        "--source",
        "chat-json",
        "--root",
        str(root),
        "--config",
        str(config),
        "--out",
        str(dest),
        "--archive",
        str(archive),
    ]
    with native_models(root, monkeypatch, calls) as (url, key):
        config.write_text(
            f'[analyze]\ndecision_model="decision"\nllm_model="coding"\nmax_usd=3\n'
            f'[analyze.gateway]\nbase_url="{url}/v1"\n'
            "[analyze.tagging]\nauthor_size=8\npilot_size=8\nenvironment_limit=4\n"
            "shared_error_limit=4\nfamily_error_limit=4\n"
            '[ground]\nsimulator_model="coding"\n[sample]\nlimit=2\nseed=4\n'
        )
        preview = runner.invoke(app, [*args, "--dry-run"])
        assert preview.exit_code == 0, preview.output
        assert "Input: planned sample checkpoint" in preview.output
        assert not calls and not dest.exists() and not archive.exists()
        monkeypatch.setenv("EXP_GATEWAY_KEY", key)
        result = runner.invoke(app, [*args, "--yes"])
        assert result.exit_code == 0, (result.output, repr(result.exception))
        assert "Expected cost" in result.output and "Hard cap" in result.output
        pins = re.findall(r"Checkpoint: (\S+-checkpoint-[0-9a-f]+)", result.output)
        assert len(pins) == 5
        assert "Harbor tasks: 2" in result.output and len(list(dest.glob("tasks/*"))) == 2
        assert "decision" in calls and "review" in calls
        ordered = calls.copy()
        monkeypatch.delenv("EXP_GATEWAY_KEY")
        again = runner.invoke(app, args)
        assert again.exit_code == 0, again.output
        assert calls == ordered
        assert all(pin in again.output for pin in pins)
    with ZipFile(archive) as package:
        names = [n for n in package.namelist() if n.endswith("/tests/task.json")]
        assert len(names) == 2
        for name in names:
            task = json.loads(package.read(name))
            assert task["simulator_model"] == "coding"
            assert task["rubric"]["checks"]
            assert key not in str(task)


def test_standalone_stages_and_resume_at_analysis(
    tmp_path: Path,
) -> None:
    """Consume exact predecessors, materialize the selected subset and restore it elsewhere."""
    store, ref = analyzed_project(tmp_path)
    runner = CliRunner()
    args = ["demo", "--root", str(store.paths.root)]
    out = tmp_path / "first"
    bundle = tmp_path / "private.json"
    previous = f"{ref.artifact_id}@{ref.sha256}"
    for command, options in (
        ("ground", ["--review-mode", "disabled"]),
        ("sample", ["--limit", "1"]),
        ("export", ["--out", str(out), "--bundle-out", str(bundle)]),
    ):
        invocation = ["build", command, *args, "--input", previous, *options]
        before = store.artifacts.list_ids()
        preview = runner.invoke(app, [*invocation, "--dry-run"])
        assert preview.exit_code == 0, preview.output
        if command == "ground":
            assert "Expected cost: $0.000000" in preview.output
            assert "Upper bound: $0.000000" in preview.output
            assert "Hard cap: $0.000000" in preview.output
        assert store.artifacts.list_ids() == before and not out.exists()
        done = runner.invoke(app, invocation)
        assert done.exit_code == 0, done.output
        previous = done.output.split("Checkpoint: ")[1].split()[0]
    assert len(list(out.glob("tasks/*/task.toml"))) == 1
    resume = runner.invoke(
        app, ["build", "run", *args, "--input", ref.artifact_id, "--out", str(tmp_path / "all")]
    )
    assert resume.exit_code == 0, resume.output
    assert "Harbor tasks: 2" in resume.output and "Building analyze" not in resume.output
    fresh = tmp_path / "fresh"
    restore = ["build", "export", "copy", "--root", str(fresh), "--restore", str(bundle)]
    assert runner.invoke(app, [*restore, "--dry-run"]).exit_code == 0 and not fresh.exists()
    again = runner.invoke(app, restore)
    assert again.exit_code == 0 and previous in again.output
    assert len(list(fresh.rglob("task.toml"))) == 1
