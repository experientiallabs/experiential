"""Compare and resume Harbor trials through the public, host-owned execution seam."""

from pathlib import Path

import pytest

from exp.common.models.unknown_outcome import DispatchOutcomeUnknown
from exp.eval.evidence import read_rollouts
from exp.eval.harbor import execute_harbor, plan_harbor, read_comparison
from exp.runtime.harbor.contracts import Trial, TrialResult
from exp.runtime.harbor.tasks import TaskSnapshot


def _task(root: Path) -> Path:
    """Create a minimal static third-party task."""
    task = root / "external"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "environment/Dockerfile").write_text("FROM python:3.11-slim-bookworm")
    (task / "tests/test.sh").write_text("echo 0.5 > /logs/verifier/reward.txt")
    (task / "instruction.md").write_text("Return the receipt.")
    (task / "task.toml").write_text('schema_version = "1.4"')
    return task


class _Host:
    """Meter trials externally and return one interrupted verifier outcome."""

    revision = "test-runner"

    def __init__(self) -> None:
        """Count actual attempts, excluding receipt replays."""
        self.calls: list[str] = []

    def run(self, trial: Trial, task: TaskSnapshot) -> TrialResult:
        """Preserve a genuine zero reward and a missing grade as distinct outcomes."""
        assert task.identity == trial.task
        self.calls.append(trial.attempt_id)
        if trial.model == "b" and trial.repeat == 1:
            return TrialResult(status="unscored", error_code="unavailable")
        return TrialResult(
            status="scored",
            reward=0.5 if trial.model == "a" else 0,
            final_answer="saved",
            cost_usd=0.25,
        )


def test_compare_resume_and_verify(tmp_path: Path) -> None:
    """Shared cohorts ignore missing grades without deleting measured outcomes."""
    host = _Host()
    plan = plan_harbor(_task(tmp_path), ["a", "b"], repeats=2, harness_revision=host.revision)
    out = tmp_path / "comparison"
    assert not out.exists() and plan.estimated_cost_usd is None
    with pytest.raises(ValueError, match="authorize"):
        execute_harbor(plan, out=out, executor=host)
    with pytest.raises(InterruptedError):
        execute_harbor(
            plan, out=out, executor=host, approved=True, should_stop=lambda: len(host.calls) == 1
        )
    report = execute_harbor(plan, out=out, executor=host, approved=True)
    first, second = report.models
    assert first.scored == 2 and second.scored == 1
    assert first.compared == second.compared == 1
    assert first.mean_reward == 0.5 and second.mean_reward == 0
    assert report.cost_usd is None
    assert read_comparison(out) == report
    assert execute_harbor(plan, out=out, executor=host, approved=True) == report
    assert len(host.calls) == len(set(host.calls)) == 4
    rows = read_rollouts(out / "rollouts.jsonl")
    assert [item.rollout_id for item in rows] == host.calls
    assert rows[1].final_answer == "saved" and rows[-1].reward is None
    (out / "rollouts.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        read_comparison(out)


def test_change_or_uncertain_charge_never_redispatches(tmp_path: Path) -> None:
    """Fail closed on an interrupted execution or changed task package."""

    class Broken(_Host):
        """Fail after a potentially billable dispatch."""

        def run(self, trial: Trial, task: TaskSnapshot) -> TrialResult:
            """Lose the receipt after admission."""
            self.calls.append(trial.attempt_id)
            raise RuntimeError("interrupted")

    host = Broken()
    task = _task(tmp_path)
    plan = plan_harbor(task, ["a"], harness_revision=host.revision)
    out = tmp_path / "output"
    with pytest.raises(RuntimeError, match="interrupted"):
        execute_harbor(plan, out=out, executor=host, approved=True)
    with pytest.raises(DispatchOutcomeUnknown):
        execute_harbor(plan, out=out, executor=host, approved=True)
    (task / "instruction.md").write_text("Another task.")
    with pytest.raises(ValueError, match="changed"):
        execute_harbor(plan, out=out, executor=host, approved=True)
    assert len(host.calls) == 1
