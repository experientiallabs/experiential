"""Evaluation preparation rejects ambiguous model and task coordinates."""

from pathlib import Path

import pytest

from exp.common.project import ProjectStore
from exp.eval import EvaluationDefaults, list_runs, prepare_run
from exp.eval.tests.comparison_test import _catalog, _Runtime, _tasks


def test_duplicate_tasks_do_not_publish_a_partial_plan(tmp_path: Path) -> None:
    """One task ID must identify exactly one input across all repeats."""
    project = ProjectStore(tmp_path, "comparison")
    first, other = _tasks()
    with pytest.raises(ValueError, match="duplicate task"):
        prepare_run(
            project,
            _catalog(),
            EvaluationDefaults(models=("alpha", "beta"), minimum_scenarios=1),
            tasks=(first, other.model_copy(update={"task_id": first.task_id})),
            protocol=_Runtime.protocol,
            code_revision="test",
        )
    assert not list_runs(project)
    assert not project.artifacts.list_ids()
