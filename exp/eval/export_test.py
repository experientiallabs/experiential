"""Reports remain bound to the exact trial plan, even for identical tasks."""

from pathlib import Path

import pytest

from exp.common.project import ProjectStore
from exp.eval import execute_run, export_report, load_run
from exp.eval.runs_test import _prepare
from exp.eval.tests.comparison_test import _Runtime


def test_swapped_result_refused_before_export(tmp_path: Path) -> None:
    """A different run's genuine manifest cannot authorize exporting its results here."""
    project = ProjectStore(tmp_path, "support")
    runtime = _Runtime()
    first, second = _prepare(project), _prepare(project)
    execute_run(project, first, runtime, provider_spend_consented=True)
    completed = load_run(project, first.run_id)
    swapped = second.model_copy(update={"status": "completed", "result": completed.result})
    with pytest.raises(ValueError, match="manifests"):
        export_report(project, swapped)
    assert not list(project.paths.runtime_directory.rglob("report.json"))
