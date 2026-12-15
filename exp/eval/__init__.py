"""Evaluate prepared tasks and export comparable model results.

Supply a sequence of TaskCase objects and an EvaluationRuntime that runs a trial
and grades its output. The protocol revision identifies the environment and rubric.

Example:
    Given a project, model catalog, prepared tasks and runtime, compare two candidates
    twice per task. The caller reviews the cost bound before authorizing execution.

    ```python
    from exp.eval import EvaluationDefaults, ModelEvaluationOptions, execute_run, prepare_run

    defaults = EvaluationDefaults(
        models=("alpha", "beta"), options=ModelEvaluationOptions(repeats=2)
    )
    run = prepare_run(
        project, catalog, defaults, tasks=tasks, protocol=runtime.protocol,
        code_revision=revision,
    )
    approved = confirm(run.prepared.cost.estimated_cost_usd)
    evidence = execute_run(project, run, runtime, provider_spend_consented=approved)
    ```

Use load_run and execute_run to resume. Completed comparisons can be read through
load_report_evidence without constructing the runtime.
"""

from exp.eval.contracts import (
    EvaluationCell,
    EvaluationProtocol,
    EvaluationRuntime,
    Judgment,
    ModelEvaluationOptions,
    Rollout,
    StopReason,
)
from exp.eval.export import ReportEvidence, export_report, load_report_evidence
from exp.eval.prepare import EvaluationDefaults, EvaluationRun
from exp.eval.report import EvaluationRow, candidate_usage_cost
from exp.eval.runs import execute_run, list_runs, load_run, prepare_run, save_run

__all__ = [
    "EvaluationCell",
    "EvaluationDefaults",
    "EvaluationProtocol",
    "EvaluationRow",
    "EvaluationRun",
    "EvaluationRuntime",
    "Judgment",
    "ModelEvaluationOptions",
    "ReportEvidence",
    "Rollout",
    "StopReason",
    "candidate_usage_cost",
    "execute_run",
    "export_report",
    "list_runs",
    "load_report_evidence",
    "load_run",
    "prepare_run",
    "save_run",
]
