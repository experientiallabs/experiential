"""Bind the simulator used for all portable actions and the final grade."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from exp.cli.app import app
from exp.eval.harbor import execute_harbor, plan_harbor
from exp.runtime.harbor.relay import TrialRelay
from exp.runtime.harbor.runner import HARNESS_REVISION
from exp.runtime.models.gateway import GatewayModel, GatewaySession, GatewaySettings
from exp.runtime.simulation import driver


def _task(folder: Path, revision: str | None) -> None:
    """Create an actual portable snapshot with a declared or deferred simulator pin."""
    (folder / "environment").mkdir(parents=True)
    (folder / "tests").mkdir()
    (folder / "task.toml").write_text('schema_version = "1.4"')
    (folder / "environment/Dockerfile").write_text("FROM python:3.11")
    (folder / "instruction.md").write_text("Inspect the invoice.")
    (folder / "tests/test.sh").write_text("exit 1")
    (folder / "tests/driver.py").write_bytes(Path(driver.__file__).read_bytes())
    (folder / "tests/task.json").write_text(
        json.dumps(
            {
                "task_id": folder.name,
                "revision": "1" * 64,
                "simulator_model": "world",
                "simulator_revision": revision,
                "rubric": {
                    "checks": [{"check_id": "paid", "label": "Invoice", "question": "Paid?"}]
                },
                "max_turns": 10,
                "max_actions": 20,
            }
        )
    )


def _gateway(revision: str) -> GatewaySettings:
    """Price actor and simulator independently without a live alias."""

    def chat(pin: str) -> GatewayModel:
        """Return a priced immutable alias for a plan."""
        return GatewayModel(
            identity=pin,
            kind="chat",
            context_tokens=16384,
            max_output_tokens=2048,
            input_usd_per_million=1.0,
            output_usd_per_million=1.0,
        )

    return GatewaySettings(models={"actor": chat("actor-v1"), "world": chat(revision)})


def test_plan_freezes_unpinned_world_without_rewriting_packages(tmp_path: Path) -> None:
    """Changing the deployment invalidates a prior comparison but preserves the task ID."""
    _task(tmp_path / "invoice", None)
    gateway = _gateway("world-v1")
    first = plan_harbor(tmp_path, ["actor"], gateway=gateway, repeats=2)
    second = plan_harbor(tmp_path, ["actor"], gateway=_gateway("world-v2"), repeats=2)
    assert first.simulator_revisions == {"world": "world-v1"}
    assert first.tasks == second.tasks and first.tasks[0].simulator_revision is None
    assert all(t.simulator_revision == "world-v1" for t in first.trials)
    assert (
        first.identity != second.identity
        and first.trials[0].attempt_id != second.trials[0].attempt_id
    )
    bad = first.trials[0].model_copy(update={"simulator_revision": "other"})
    with pytest.raises(ValueError, match="Simulator revision"):
        TrialRelay(bad, Mock(spec=GatewaySession, fingerprint=gateway.fingerprint), gateway)


def test_explicit_simulator_pin_wins_and_conflicts_fail_early(tmp_path: Path) -> None:
    """Every use of one simulator alias must agree on the same deployment."""
    _task(tmp_path / "one", "world-v1")
    assert plan_harbor(tmp_path, ["actor"]).simulator_revisions == {"world": "world-v1"}
    with pytest.raises(ValueError, match="Simulator revision"):
        plan_harbor(tmp_path, ["actor"], gateway=_gateway("world-v2"))
    _task(tmp_path / "two", "world-v2")
    with pytest.raises(ValueError, match="Simulator revision"):
        plan_harbor(tmp_path, ["actor"])


def test_unresolved_simulator_is_preview_only(tmp_path: Path) -> None:
    """Refuse even a custom executor without a task or gateway revision."""
    _task(tmp_path / "tasks" / "one", None)
    plan = plan_harbor(tmp_path / "tasks", ["actor"])
    assert not plan.simulator_revisions and plan.estimated_cost_usd is None
    runner = Mock(revision=HARNESS_REVISION)
    with pytest.raises(ValueError, match="simulator revision"):
        execute_harbor(plan, out=tmp_path / "out", executor=runner, approved=True)
    runner.run.assert_not_called()
    assert not (tmp_path / "out").exists()


def test_cli_shows_resolved_and_missing_revisions(tmp_path: Path) -> None:
    """Expose reproducibility limitations before consent without fetching credentials."""
    _task(tmp_path / "tasks" / "one", None)
    config = tmp_path / "gateway.json"
    config.write_text(_gateway("world-v1").model_dump_json())
    args = [
        "eval",
        "run",
        str(tmp_path / "tasks"),
        "--models",
        "actor",
        "--dry-run",
        "--root",
        str(tmp_path / "empty"),
    ]
    preview = CliRunner().invoke(app, args)
    assert preview.exit_code == 0 and "world (unresolved)" in preview.output
    priced = CliRunner().invoke(app, [*args, "--gateway", str(config)])
    assert priced.exit_code == 0 and "world@world-v1" in priced.output
    assert not (tmp_path / "empty").exists()
