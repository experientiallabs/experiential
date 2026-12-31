"""Drive the staged CLI from raw traces or an explicit predecessor without paid traffic."""

import json
import re
from pathlib import Path
from zipfile import ZipFile

import pytest
import tomli_w
from typer.testing import CliRunner

from exp.build.analyze.tests.support import KEY_ENV, analyzed_project, settings, tool
from exp.build.base.contracts import DEFAULT_CHAT_MODEL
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
                    "tools": [tool()],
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
    with native_models(root, calls) as (url, key):
        config.write_text(
            '[analyze]\nmax_usd=3\n[analyze.tools]\nmodel="embedder"\n'
            '[analyze.state]\nenabled=false\n[analyze.errors]\nmode="local"\n'
            "[analyze.families]\nmin_observations=0\n"
            f'[analyze.gateway]\nbase_url="{url}/v1"\n'
            '[ground]\ncompiler_model=false\nsimulator_model="coding"\n[sample]\nlimit=2\nseed=4\n'
            f'[sample.authoring]\nmodel="coding"\n[sample.gateway]\nbase_url="{url}/v1"\n'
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
        assert calls == ["embed", "author", "author"]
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
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Consume exact predecessors, materialize the selected subset and restore it elsewhere."""
    store, ref = analyzed_project(tmp_path)
    runner = CliRunner()
    args = ["demo", "--root", str(store.paths.root)]
    out = tmp_path / "first"
    bundle = tmp_path / "private.json"
    previous = f"{ref.artifact_id}@{ref.sha256}"
    calls: list[str] = []
    config = tmp_path / "sample.toml"
    run_config = tmp_path / "run.toml"
    with native_models(store.paths.root, calls) as (url, key):
        monkeypatch.setenv("EXP_GATEWAY_KEY", key)
        options_table = {"authoring": {"model": "coding"}, "gateway": {"base_url": f"{url}/v1"}}
        config.write_text(tomli_w.dumps(options_table))
        run_config.write_text(
            tomli_w.dumps(
                {"ground": {"compiler_model": False}, "sample": {**options_table, "limit": 2}}
            )
        )
        for command, options in (
            ("ground", ["--no-compiler", "--review-mode", "disabled", "--verbose"]),
            ("sample", ["--limit", "1", "--config", str(config)]),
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
            if command == "ground":
                assert "Private transition index:" in done.output
                assert len(list(store.paths.runtime_directory.rglob("transitions.db"))) == 1
            previous = done.output.split("Checkpoint: ")[1].split()[0]
        assert not list(out.rglob("transitions.db"))
        assert b"transitions.db" not in bundle.read_bytes()
        assert len(list(out.glob("tasks/*/task.toml"))) == 1
        resume = runner.invoke(
            app,
            [
                "build",
                "run",
                *args,
                "--input",
                ref.artifact_id,
                "--config",
                str(run_config),
                "--out",
                str(tmp_path / "all"),
            ],
        )
        assert resume.exit_code == 0, resume.output
        assert "Harbor tasks: 2" in resume.output and "Building analyze" not in resume.output
        assert calls == ["author", "author"]
    fresh = tmp_path / "fresh"
    restore = ["build", "export", "copy", "--root", str(fresh), "--restore", str(bundle)]
    assert runner.invoke(app, [*restore, "--dry-run"]).exit_code == 0 and not fresh.exists()
    again = runner.invoke(app, restore)
    assert again.exit_code == 0 and previous in again.output
    assert len(list(fresh.rglob("task.toml"))) == 1


def test_default_ground_compiler_is_visible_before_authorization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Show compiler calls even without fidelity review and reject restore overrides."""
    store, ref = analyzed_project(tmp_path)
    monkeypatch.delenv(KEY_ENV, raising=False)
    config = tmp_path / "ground.toml"
    config.write_text(tomli_w.dumps({"gateway": settings().model_dump(mode="json")}))
    args = [
        "build",
        "ground",
        "demo",
        "--root",
        str(store.paths.root),
        "--dry-run",
    ]
    runner = CliRunner()
    before = store.artifacts.list_ids()
    preview = runner.invoke(app, [*args, "--input", ref.artifact_id, "--config", str(config)])
    assert preview.exit_code == 0, preview.output
    assert (
        DEFAULT_CHAT_MODEL in preview.output
        and "World compiler" in preview.output
        and "Remaining passes: 2" in " ".join(preview.output.split())
    )
    assert "Review: disabled" in preview.output and "repair" in preview.output
    assert "Compiler reasoning: low" in preview.output
    config.write_text(
        tomli_w.dumps(
            {"gateway": settings().model_dump(mode="json"), "compiler_reasoning_effort": "none"}
        )
    )
    use = [*args, "--input", ref.artifact_id, "--config", str(config)]
    configured = runner.invoke(app, use)
    assert configured.exit_code == 0 and "Compiler reasoning: none" in configured.output
    override = runner.invoke(app, [*use, "--compiler-reasoning-effort", "high"])
    assert override.exit_code == 0 and "Compiler reasoning: high" in override.output
    assert "Completion limit: 8192 tokens" in override.output
    both = runner.invoke(app, [*use, "--no-compiler", "--compiler-reasoning-effort", "high"])
    assert both.exit_code and "--no-compiler" in both.output
    conflict = runner.invoke(app, [*args, "--no-compiler", "--compiler-model", DEFAULT_CHAT_MODEL])
    assert conflict.exit_code and "--no-compiler" in conflict.output
    assert store.artifacts.list_ids() == before
    rejected = runner.invoke(
        app, [*args, "--restore", str(config), "--compiler-model", DEFAULT_CHAT_MODEL]
    )
    assert rejected.exit_code != 0 and "--restore" in rejected.output


def test_ground_index_flags_and_standalone_or_pipeline_toml(tmp_path: Path) -> None:
    """Flags override configuration in both directions without changing identity."""
    store, ref = analyzed_project(tmp_path)
    runner = CliRunner()
    pin = ref.artifact_id + "@" + ref.sha256
    settings_path = tmp_path / "index.toml"
    args = ["demo", "--root", str(store.paths.root), "--input", pin, "--config", str(settings_path)]
    for command in ("ground", "run"):
        stage = {"compiler_model": False, "index_transitions": False}
        settings_path.write_text(
            tomli_w.dumps(
                {"ground": stage, "sample": {"gateway": settings().model_dump(mode="json")}}
                if command == "run"
                else stage
            )
        )
        preview = runner.invoke(app, ["build", command, *args, "--dry-run"])
        assert preview.exit_code == 0, preview.output
        assert "Transition indexing: off" in preview.output
    settings_path.write_text("compiler_model=false\nindex_transitions = true\n")
    skipped = runner.invoke(app, ["build", "ground", *args, "--no-index-transitions", "--verbose"])
    assert skipped.exit_code == 0, skipped.output
    assert "Transition indexing: off" in skipped.output
    assert "Private transition index:" not in skipped.output
    assert not list(store.paths.runtime_directory.rglob("transitions.db"))
    settings_path.write_text("compiler_model=false\nindex_transitions = false\n")
    enabled = runner.invoke(app, ["build", "ground", *args, "--index-transitions", "--verbose"])
    assert enabled.exit_code == 0, enabled.output
    assert "Private transition index:" in enabled.output
    assert "Reuse: exact completed checkpoint" in enabled.output
    assert len(list(store.paths.runtime_directory.rglob("transitions.db"))) == 1


def test_ground_stops_impossible_blocking_review_before_consent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Report the coverage gap and never prompt for an unachievable paid result."""
    store, ref = analyzed_project(tmp_path)
    monkeypatch.delenv(KEY_ENV, raising=False)
    config = tmp_path / "review.toml"
    config.write_text(
        tomli_w.dumps(
            {
                "gateway": settings().model_dump(mode="json"),
                "review_mode": "blocking",
                "compiler_model": DEFAULT_CHAT_MODEL,
            }
        )
    )
    args = [
        "build",
        "ground",
        "demo",
        "--root",
        str(store.paths.root),
        "--input",
        ref.artifact_id,
        "--config",
        str(config),
    ]
    runner = CliRunner()
    for extra in (["--dry-run"], ["--yes"]):
        result = runner.invoke(app, [*args, *extra])
        assert result.exit_code != 0
        assert "Blocking review" in result.output and "0/2" in result.output
        assert KEY_ENV not in result.output
    assert not list(store.paths.runtime_directory.rglob("transitions.db"))
