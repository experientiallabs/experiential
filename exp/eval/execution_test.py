"""Trials with missing measurements retain answers and leave the paired cohort."""

from pathlib import Path

from exp.common.project import ProjectStore
from exp.eval import EvaluationCell, Rollout, execute_run
from exp.eval.runs_test import _prepare
from exp.eval.tests.comparison_test import _Runtime


def test_missing_price_excludes_a_pair_without_erasing_scores(tmp_path: Path) -> None:
    """An unmetered reply is still graded and remains available for inspection."""

    class MissingMeter(_Runtime):
        """Lose the usage meter for one of two candidates on one task."""

        def rollout(self, cell: EvaluationCell) -> Rollout:
            """Return the actual reply even if its cost cannot be derived."""
            result = super().rollout(cell)
            if cell.task.task_id == "refund" and cell.candidate.alias == "alpha":
                return result.model_copy(update={"calls": ()})
            return result

    project = ProjectStore(tmp_path, "orders")
    evidence = execute_run(
        project, _prepare(project), MissingMeter(), provider_spend_consented=True
    )
    assert evidence.rows[0].candidate_cost_usd is None
    assert evidence.rows[0].score == 1
    assert evidence.rollouts[0].final_output is not None
    assert evidence.report.compared_cells == evidence.report.excluded_cells == 1
    for model in evidence.report.models:
        assert model.scored_cells == 2
        assert model.quality == 0
