"""Run identity and durable paid-work recovery."""

from pathlib import Path

import pytest

from exp.common.models.unknown_outcome import DispatchOutcomeUnknown
from exp.common.project import ProjectStore
from exp.eval import (
    EvaluationCell,
    EvaluationDefaults,
    EvaluationRun,
    ModelEvaluationOptions,
    Rollout,
    execute_run,
    load_run,
    prepare_run,
    save_run,
)
from exp.eval.tests.comparison_test import _catalog, _Runtime, _tasks


def _prepare(project: ProjectStore) -> EvaluationRun:
    """Use sequential execution to make the first dispatch unambiguous."""
    return prepare_run(
        project,
        _catalog(),
        EvaluationDefaults(
            models=("alpha", "beta"),
            minimum_scenarios=1,
            options=ModelEvaluationOptions(maximum_concurrency=1),
        ),
        tasks=_tasks(),
        protocol=_Runtime.protocol,
        code_revision="test",
    )


def test_unknown_dispatch_never_silently_repeats(tmp_path: Path) -> None:
    """A lost reply blocks replay even after constructing a new project store."""

    class Interrupted(_Runtime):
        """Simulate a lost response after a candidate received work."""

        def rollout(self, cell: EvaluationCell) -> Rollout:
            """Record receipt of the request and disconnect."""
            self.calls[cell.cell_id] += 1
            raise TimeoutError

    project = ProjectStore(tmp_path, "orders")
    run = _prepare(project)
    runtime = Interrupted()
    with pytest.raises(TimeoutError):
        execute_run(project, run, runtime, provider_spend_consented=True)
    reopened = ProjectStore(tmp_path, "orders")
    interrupted = load_run(reopened, run.run_id)
    assert interrupted.status == "interrupted"
    with pytest.raises(DispatchOutcomeUnknown):
        execute_run(reopened, interrupted, runtime, provider_spend_consented=True)
    assert runtime.calls.total() == 1


def test_changed_task_or_grader_refused_before_execution(tmp_path: Path) -> None:
    """A mutable caller cannot replace a frozen task or swap graders on resume."""
    project = ProjectStore(tmp_path, "orders")
    run = _prepare(project)
    runtime = _Runtime()
    run.prepared.tasks[0].initial_context["order"] = 99
    with pytest.raises(ValueError, match="immutable"):
        save_run(project, run)
    with pytest.raises(ValueError, match="inputs"):
        execute_run(project, run, runtime, provider_spend_consented=True)
    fresh = load_run(project, run.run_id)
    runtime.protocol = runtime.protocol.model_copy(update={"revision": "new-rubric"})
    with pytest.raises(ValueError, match="protocol"):
        execute_run(project, fresh, runtime, provider_spend_consented=True)
    assert not runtime.calls
