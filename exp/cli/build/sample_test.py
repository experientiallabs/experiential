"""Drive the standalone candidate CLI, including overrides and read-only planning."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import tomli_w
from typer.testing import CliRunner

from exp.build.analyze.tests.support import KEY_ENV, analyzed_project, settings
from exp.build.base.contracts import DEFAULT_CHAT_MODEL
from exp.build.ground.contracts import GroundInput
from exp.build.ground.service import execute_ground, plan_ground
from exp.cli.app import app
from exp.cli.build import workflow


def test_candidate_preview_and_published_receipt(tmp_path: Path) -> None:
    """Exercise selection overrides and reject task configuration or unrelated flags."""
    store, ref = analyzed_project(tmp_path)
    ground = GroundInput(compiler_model=None)
    pin = execute_ground(store, ref, ground, plan_ground(store, ref, ground))
    runner = CliRunner()
    config = tmp_path / "sample.toml"
    config.write_text('strategy="state"\nturns="opening"\nlimit=1\n')
    args = [
        "build",
        "sample",
        "demo",
        "--root",
        str(store.paths.root),
        "--input",
        pin.artifact_id,
        "--config",
        str(config),
        "--selection-only",
        "--verbose",
    ]
    before = store.artifacts.list_ids()
    blocked = runner.invoke(app, [*args, "--dry-run"])
    assert blocked.exit_code and "Enable state scoring" in blocked.output
    default = runner.invoke(app, [*args, "--strategy", "balanced", "--dry-run"])
    assert default.exit_code == 0 and "Candidates: 1" in default.output
    overrides = ["--strategy", "balanced", "--turns", "all", "--limit", "2"]
    preview = runner.invoke(app, [*args, *overrides, "--dry-run"])
    assert preview.exit_code == 0, preview.output
    assert "Candidates: 2" in preview.output and "Estimated cost: $0.000000" in preview.output
    assert store.artifacts.list_ids() == before
    done = runner.invoke(app, [*args, *overrides])
    assert done.exit_code == 0, done.output
    assert "Checkpoint: sample-checkpoint-" in done.output
    assert "No tasks generated" in done.output and "request-" in done.output
    assert "Refund my order" not in done.output
    conflict = runner.invoke(app, [*args, "--author-model", DEFAULT_CHAT_MODEL])
    assert conflict.exit_code and "--selection-only" in conflict.output
    config.write_text("max_turns=12\n")
    invalid = runner.invoke(app, args)
    assert invalid.exit_code and "sample.max_turns" in invalid.output


def test_author_preflight_shows_cost_and_requires_consent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A priced alias is resolved without credentials and denied consent never dispatches."""
    store, ref = analyzed_project(tmp_path)
    ground = GroundInput(compiler_model=None)
    checkpoint = execute_ground(store, ref, ground, plan_ground(store, ref, ground))
    config = tmp_path / "author.toml"
    config.write_text(
        tomli_w.dumps(
            {
                "gateway": settings().model_dump(mode="json"),
                "authoring": {"max_output_tokens": 2048, "max_repairs": 0},
            }
        )
    )
    monkeypatch.delenv(KEY_ENV, raising=False)
    args = [
        "build",
        "sample",
        "demo",
        "--root",
        str(store.paths.root),
        "--input",
        checkpoint.artifact_id,
        "--config",
        str(config),
        "--limit",
        "1",
        "--max-usd",
        "0.04",
    ]
    runner = CliRunner()
    before = store.artifacts.list_ids()
    plan = runner.invoke(app, [*args, "--dry-run"])
    assert plan.exit_code == 0, plan.output
    compact = " ".join(plan.output.split())
    assert "Max new calls: 1" in compact and "Additional cap: $0.040000" in compact
    assert "private observations" in compact and DEFAULT_CHAT_MODEL in compact
    assert "Author reasoning: high" in compact and "Completion limit: 2048" in compact
    assert "exp run --request-timeout 1800" in compact
    consent = Mock(return_value=False)
    monkeypatch.setattr(workflow, "require_spend_consent", consent)
    denied = runner.invoke(app, args)
    assert denied.exit_code == 1, denied.output
    assert consent.call_count == 1 and consent.call_args.kwargs["estimated_cost_usd"] == 0.04
    assert store.artifacts.list_ids() == before


def test_supplied_toml_roundtrip_from_sample_to_full_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both CLI shapes freeze the same exact task locally and hide private grading material."""
    store, upstream = analyzed_project(tmp_path)
    ground = GroundInput(compiler_model=None)
    ref = execute_ground(store, upstream, ground, plan_ground(store, upstream, ground))
    monkeypatch.delenv(KEY_ENV, raising=False)
    monkeypatch.delenv("EXP_GATEWAY_KEY", raising=False)
    scenario = """
[[scenarios]]
task_id = "scenario-42"
request = "Check order 42."
initial_state = { orders = { "42" = "open" } }
expected_answer = "private-answer"
tools = [{ name = "lookup", description = "Order lookup.", input_schema = { type = "object" } }]

[[rubric.checks]]
check_id = "order-status"
label = "Order status"
question = "Was the correct status reported?"
"""
    standalone = tmp_path / "sample.toml"
    standalone.write_text(scenario)
    pipeline = tmp_path / "run.toml"
    pipeline.write_text(scenario.replace("[[", "[[sample."))
    runner = CliRunner()
    args = ["demo", "--input", ref.artifact_id, "--root", str(store.paths.root), "--config"]
    conflict = runner.invoke(app, ["build", "sample", *args, str(standalone), "--selection-only"])
    assert conflict.exit_code and "--selection-only" in conflict.output
    direct = runner.invoke(app, ["build", "sample", *args, str(standalone)])
    assert direct.exit_code == 0, direct.output
    assert "Supplied scenarios: 1" in direct.output and "Stage spend: $0.000000" in direct.output
    assert "private-answer" not in direct.output
    pin = direct.output.split("Checkpoint: ")[1].split()[0]
    target = tmp_path / "harbor"
    run = runner.invoke(app, ["build", "run", *args, str(pipeline), "--out", str(target)])
    assert run.exit_code == 0 and pin in run.output, run.output
    (task,) = target.glob("tasks/*/tests/task.json")
    data = json.loads(task.read_text())
    assert data["task_id"] == "scenario-42"
    assert data["initial_state"] == {"orders": {"42": "open"}}
    assert data["reference"] == {"expected_answer": "private-answer"}
    assert [check["check_id"] for check in data["rubric"]["checks"]] == ["order-status"]
    public = (task.parent.parent / "instruction.md").read_text()
    assert "Check order 42." in public and "private-answer" not in public
    assert "Was the correct status reported?" not in public
