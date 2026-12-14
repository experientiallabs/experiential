"""Present build stage previews and failures through the shared application service."""

from pathlib import Path

import typer
from rich.console import Console
from rich.text import Text

from exp.build.base.checkpoints import load_checkpoint
from exp.build.base.contracts import BuildStage
from exp.build.prepare.contracts import PrepareInput, PreparePlan, PrepareReport
from exp.build.prepare.service import REPORT_PATH, load_prepared_corpus
from exp.build.registry import BuildPlan
from exp.build.service import execute_build, plan_build
from exp.cli.shared.options import usage_error
from exp.cli.shared.theme import EXP_THEME
from exp.common.core.files import write_text_atomic
from exp.common.project import ArtifactStoreError, ProjectStore, ProjectStoreError

_console = Console(theme=EXP_THEME)


def dispatch(
    project: str,
    *,
    root: Path,
    stage: str | None,
    dry_run: bool,
    traces: Path | None = None,
    source: str | None = None,
) -> None:
    """Run the shared planner or executor without starting unavailable work.

    Args:
        project: Local project name.
        root: Artifact root.
        stage: One stage name, or None for the full pipeline.
        dry_run: Show readiness and cost information without execution or persistence.
        traces: Explicit local source file for prepare or run.
        source: Declared canonical source format.
    """
    selected = None if stage is None else BuildStage(stage)
    with usage_error(ValueError, ArtifactStoreError, ProjectStoreError):
        if (traces is None) != (source is None):
            raise ValueError("supply both --traces FILE and --source FORMAT")
        inputs = (
            None if traces is None or source is None else PrepareInput(path=traces, source=source)
        )
        if dry_run:
            plan = plan_build(project, root=root, stage=selected, prepare_input=inputs)
            render_plan(plan)
            if any(item.blockers for item in plan.stages):
                raise typer.Exit(1)
            return
        references = execute_build(project, root=root, stage=selected, prepare_input=inputs)
        store = ProjectStore(root, project)
        for reference in references:
            _console.print(Text(f"Checkpoint: {reference.artifact_id} sha256:{reference.sha256}"))
            if selected == BuildStage.PREPARE:
                output = load_prepared_corpus(store, reference)
                _console.print(
                    Text(f"Prepared {output.trace_count} traces. Provider spend: $0.000000")
                )
                _console.print(Text(f"Canonical import: {output.import_id}"))
                checkpoint = load_checkpoint(store.artifacts, reference, stage=BuildStage.PREPARE)
                report = PrepareReport.model_validate_json(
                    store.artifacts.read_bytes(checkpoint.output.artifact_id, REPORT_PATH)
                )
                _render_prepare(report)
                path = (
                    store.paths.runtime_directory
                    / "build-prepare"
                    / reference.artifact_id
                    / "report.txt"
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                write_text_atomic(path, report.model_dump_json(indent=2) + "\n")
                _console.print(Text(f"Output: {checkpoint.output.artifact_id}"))
                _console.print(Text(f"Report: {path}"))


def render_plan(plan: BuildPlan) -> None:
    """Show each stage's readiness without presenting an unavailable estimate as zero."""
    _console.print(Text(f"Build preflight: {plan.project}", style="bold"))
    for item in plan.stages:
        _console.print(Text(f"  {item.stage.value}: {item.purpose}"))
        if item.input_pending and item.prerequisite is not None:
            _console.print(Text(f"    Input: planned {item.prerequisite.value} checkpoint"))
        estimate = (
            "unavailable" if item.estimated_cost_usd is None else f"${item.estimated_cost_usd:.6f}"
        )
        _console.print(Text(f"    Estimated cost: {estimate}"))
        if isinstance(item, PreparePlan):
            _render_prepare(item.preview.report)
            _console.print(
                Text(
                    f"    Expected saved payload: {item.preview.expected_saved_bytes} bytes "
                    "(excluding storage overhead)"
                )
            )
            _console.print(
                Text(
                    "    Reuse: "
                    + ("exact completed checkpoint" if item.preview.checkpoint else "new handoff")
                )
            )
        for reason in item.blockers:
            _console.print(Text(f"    {reason}", style="yellow"))
    _console.print("Dry run: no provider calls, spend authorization, or checkpoints written.")


def _render_prepare(report: PrepareReport) -> None:
    """Present distinct record, trace, span and exclusion counts without false completeness."""
    _console.print(
        Text(
            f"    Source: {report.source_bytes} bytes, {report.source_records} decoded records; "
            f"{report.duplicate_records} exact transport duplicates removed"
        )
    )
    if report.unmapped_source_records:
        _console.print(
            Text(
                f"    Unmapped source records: {report.unmapped_source_records} "
                "(malformed records or adapter bookkeeping omissions)"
            )
        )
    _console.print(
        Text(
            f"    Accepted: {report.accepted_traces} traces, {report.accepted_spans} spans; "
            f"{report.exclusion_diagnostics} exclusion diagnostics"
        )
    )
    _console.print(
        Text(
            f"    Redactions: {report.redactions}; "
            f"anonymous record identities: {report.synthetic_identities}"
        )
    )
    _console.print(Text(f"    Policy: {report.policy}"))
    for issue in report.issues:
        _console.print(Text(f"    Excluded {issue.source_record}: {issue.message}", style="yellow"))
