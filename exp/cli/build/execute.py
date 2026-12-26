"""Present build previews, preparation receipts and verified transfers."""

from collections import Counter
from pathlib import Path

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.text import Text

from exp.build.analyze.contracts import AnalyzePreview
from exp.build.base.checkpoints import load_checkpoint
from exp.build.base.contracts import BuildStage
from exp.build.ground.contracts import GroundPreview
from exp.build.prepare.bundle import (
    inspect_prepare_bundle,
    restore_prepare_bundle,
    write_prepare_bundle,
)
from exp.build.prepare.contracts import (
    GatewayInput,
    ImportInput,
    PreparationInput,
    PrepareInput,
    PreparePlan,
    PrepareReport,
    PrepareSource,
)
from exp.build.prepare.redaction import RedactionPolicy
from exp.build.prepare.service import REPORT_PATH, load_prepared_corpus
from exp.build.registry import BuildPlan
from exp.build.service import execute_build, plan_build
from exp.cli.shared.options import usage_error
from exp.cli.shared.theme import EXP_THEME
from exp.common.core.artifacts import ArtifactInput
from exp.common.core.files import write_text_atomic
from exp.common.project import ArtifactStoreError, ProjectStore, ProjectStoreError
from exp.common.traces.sqlite_schema import TraceStoreError

_console = Console(theme=EXP_THEME)


def prepare_inputs(
    paths: list[Path],
    formats: list[str],
    labels: list[str],
    namespace: str | None,
    mode: str | None,
    categories: list[str],
    *,
    identity: str | None = None,
    import_id: str | None = None,
) -> PreparationInput | None:
    """Resolve one explicit source selection shared by Prepare and Run."""
    try:
        policy = RedactionPolicy.model_validate(
            {"mode": mode if mode is not None else "B", "categories": categories}
        )
        if import_id is not None:
            if paths or formats or labels or namespace is not None or identity is not None:
                raise ValueError("Use --import-id without file or gateway selectors.")
            return ImportInput(
                import_id=import_id, redaction=policy if mode is not None or categories else None
            )
        if any(fmt.strip().casefold() == "gateway" for fmt in formats):
            if not identity:
                raise ValueError("Supply --identity ID for --source gateway.")
            if len(formats) != 1 or len(paths) > 1 or labels or namespace is not None:
                raise ValueError(
                    "Use --source gateway with --identity and at most one --traces database. "
                    "Omit file labels and namespaces."
                )
            return GatewayInput(
                identity=identity, path=paths[0] if paths else None, redaction=policy
            )
        if identity is not None:
            raise ValueError("Use --identity only with --source gateway.")
        return _file_inputs(paths, formats, labels, namespace, policy, mode is not None)
    except ValidationError as exc:
        details = exc.errors(include_input=False, include_url=False)[0]
        field = ".".join(map(str, details["loc"])) or "preparation options"
        raise ValueError(
            f"Invalid {field}. {details['msg']}. See exp build prepare --help."
        ) from None


def _file_inputs(
    paths: list[Path],
    formats: list[str],
    labels: list[str],
    namespace: str | None,
    policy: RedactionPolicy,
    explicit_mode: bool,
) -> PrepareInput | None:
    """Bind the nth file, format and label to one typed source declaration."""
    if len(paths) != len(formats):
        raise ValueError("supply both --traces FILE and --source FORMAT once per source")
    if not labels and len(paths) == 1:
        labels = ["source"]
    if len(labels) != len(paths):
        raise ValueError("supply one unique --source-id per file in --traces order")
    if not paths:
        if namespace is not None or explicit_mode or policy.categories:
            raise ValueError("Choose a source before specifying preparation options.")
        return None
    sources = tuple(
        PrepareSource(path=path, source=fmt, source_id=label, namespace=namespace)
        for path, fmt, label in zip(paths, formats, labels, strict=True)
    )
    return PrepareInput(
        path=sources[0].path,
        source=sources[0].source,
        source_id=sources[0].source_id,
        namespace=namespace,
        additional_sources=sources[1:],
        redaction=policy,
    )


def dispatch(
    project: str,
    *,
    root: Path,
    dry_run: bool,
    traces: list[Path] | None = None,
    source: list[str] | None = None,
    source_id: list[str] | None = None,
    identity: str | None = None,
    import_id: str | None = None,
    identity_namespace: str | None = None,
    redaction: str | None = None,
    redact: list[str] | None = None,
    verbose: bool = False,
    bundle_out: Path | None = None,
    restore: Path | None = None,
) -> None:
    """Prepare trace evidence or verify a transferred preparation.

    Args:
        project: Local project name.
        root: Artifact root.
        dry_run: Show readiness and cost information without execution or persistence.
        traces: Explicit local source files for prepare or run.
        source: Declared formats paired with those files.
        source_id: Opaque source labels in matching order.
        identity: Explicit user scope for a gateway database.
        import_id: Project-associated normalization receipt.
        identity_namespace: Optional shared authority for exact duplicate identities.
        redaction: Pseudonymization or removal mode.
        redact: Selected identifier categories for B.
        verbose: Include safe record-level diagnostics.
        bundle_out: Optional destination for the completed checkpoint.
        restore: Optional verified bundle used in place of source files.
    """
    with usage_error(ValueError, ArtifactStoreError, ProjectStoreError, TraceStoreError):
        if restore is not None:
            if (
                identity is not None
                or import_id is not None
                or any(
                    (traces, source, source_id, identity_namespace, redaction, redact, bundle_out)
                )
            ):
                raise ValueError("use --restore alone with PROJECT, --root, --dry-run or --verbose")
            store = ProjectStore(root, project)
            if dry_run:
                reference, report = inspect_prepare_bundle(restore)
                _console.print(Text(f"Verified checkpoint: {reference.artifact_id}"))
                _render_prepare(report, verbose=verbose)
                _console.print("Estimated cost: $0.000000. Dry run: no writes.")
                return
            reference = restore_prepare_bundle(store, restore)
            prepare_receipt(store, reference, verbose=verbose)
            return
        inputs = prepare_inputs(
            traces or [],
            source or [],
            source_id or [],
            identity_namespace,
            redaction,
            redact or [],
            identity=identity,
            import_id=import_id,
        )
        if dry_run:
            plan = plan_build(project, root=root, stage=BuildStage.PREPARE, prepare_input=inputs)
            render_plan(plan, verbose=verbose)
            if any(item.blockers for item in plan.stages):
                raise typer.Exit(1)
            return
        (reference,) = execute_build(
            project, root=root, stage=BuildStage.PREPARE, prepare_input=inputs
        )
        store = ProjectStore(root, project)
        prepare_receipt(store, reference, verbose=verbose)
        if bundle_out is not None:
            write_prepare_bundle(store, reference, bundle_out)
            _console.print(Text(f"Private bundle: {bundle_out}"))


def prepare_receipt(store: ProjectStore, reference: ArtifactInput, *, verbose: bool) -> None:
    """Present a completed handoff and publish its readable local report."""
    _console.print(Text(f"Checkpoint: {reference.artifact_id} sha256:{reference.sha256}"))
    checkpoint = load_checkpoint(store.artifacts, reference, stage=BuildStage.PREPARE)
    output = load_prepared_corpus(store, reference)
    _console.print(Text(f"Prepared {output.trace_count} traces. Provider spend: $0.000000"))
    _console.print(Text(f"Canonical import: {output.import_id}"))
    report = PrepareReport.model_validate_json(
        store.artifacts.read_bytes(checkpoint.output.artifact_id, REPORT_PATH)
    )
    _render_prepare(report, verbose=verbose)
    path = store.paths.runtime_directory / "build-prepare" / reference.artifact_id / "report.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, report.model_dump_json(indent=2) + "\n")
    _console.print(Text(f"Output: {checkpoint.output.artifact_id}"))
    _console.print(Text(f"Report: {path}"))


def render_spend(preview: AnalyzePreview | GroundPreview) -> None:
    """Keep the first-pass forecast separate from authorization and cumulative spend."""
    remaining = max(0.0, preview.ceiling_usd - preview.accounted_usd)
    _console.print(Text(f"Expected cost: ${preview.expected_cost_usd:.6f} remaining"))
    _console.print(Text(f"Upper bound: ${preview.upper_bound_usd:.6f} before the cap"))
    _console.print(Text(f"Hard cap: ${preview.ceiling_usd:.6f} cumulative"))
    _console.print(
        Text(f"Accounted: ${preview.accounted_usd:.6f}   Remaining allowance: ${remaining:.6f}")
    )
    if preview.expected_cost_usd > remaining:
        _console.print(
            "Expected cost exceeds the remaining allowance. The stage may stop early.",
            style="yellow",
        )


def render_plan(plan: BuildPlan, *, verbose: bool = False) -> None:
    """Show each stage's readiness without presenting an unavailable estimate as zero."""
    _console.print(Text(f"Build preflight: {plan.project}", style="bold"))
    for item in plan.stages:
        _console.print(Text(f"  {item.stage.value}: {item.purpose}"))
        if item.input_pending and item.prerequisite is not None:
            _console.print(Text(f"    Input: planned {item.prerequisite.value} checkpoint"))
        estimate = (
            "unavailable" if item.estimated_cost_usd is None else f"${item.estimated_cost_usd:.6f}"
        )
        if item.estimated_cost_usd is None or item.stage not in (
            BuildStage.ANALYZE,
            BuildStage.GROUND,
        ):
            _console.print(Text(f"    Estimated cost: {estimate}"))
        if isinstance(item, PreparePlan):
            _render_prepare(item.preview.report, verbose=verbose)
            _console.print(
                Text(
                    f"    Expected saved payload: {item.preview.expected_saved_bytes} bytes "
                    "(excluding storage overhead)"
                )
            )
            _console.print(Text(f"    Output: {item.preview.output_id}"))
            reuse = "exact completed checkpoint" if item.preview.checkpoint else "new handoff"
            _console.print(Text(f"    Reuse: {reuse}"))
        for reason in item.blockers:
            _console.print(Text(f"    {reason}", style="yellow"))
    _console.print("Dry run: no provider calls, spend authorization, or checkpoints written.")


def _render_prepare(report: PrepareReport, *, verbose: bool) -> None:
    """Present per-source dispositions and distinct corpus-wide counts."""
    for source in report.sources:
        _console.print(
            Text(
                f"    {source.source_id} ({source.source_format}): "
                f"{source.source_records} records, {source.accepted_traces} traces, "
                f"{source.duplicate_records} duplicates, {source.redactions} redactions"
            )
        )
        reasons = Counter(i.reason for i in report.issues if i.source_id == source.source_id)
        for code, count in sorted(reasons.items()):
            _console.print(Text(f"      Exclusions ({code}): {count}"))
    counts = report.counts
    labels = {
        "Accepted": f"{report.accepted_traces} traces, {report.accepted_spans} spans",
        "Source records": report.source_records,
        "Unmapped source records": report.unmapped_source_records,
        "Transport duplicates": report.duplicate_records,
        "Exclusion diagnostics": report.exclusion_diagnostics,
        "Conversations": counts.conversations,
        "Requests": counts.requests,
        "Unique inputs": counts.unique_inputs,
        "Model invocations": counts.model_calls,
        "Tool calls": counts.tool_calls,
        "Unanswered": counts.unanswered,
        "Replayable exchanges": counts.replayable,
        "Leakage groups": counts.leakage_groups,
        "Evidence warnings": counts.issues,
        "Redaction": report.redaction.mode,
        "Additional categories": ", ".join(report.redaction.effective_categories) or "none",
        "Redactions": report.redactions,
        "Policy": report.policy,
    }
    for label, value in labels.items():
        _console.print(Text(f"    {label}: {value}"))
    if any(s.source_format in {"gateway", "experiential"} for s in report.sources):
        _console.print(
            "    Totals include submitted history, which can repeat. See --verbose for counts."
        )
    if not report.redaction.effective_categories:
        _console.print(
            "    Only credentials are scrubbed. Personal and task identifiers may remain."
        )
    else:
        _console.print("    Detection is heuristic. Treat the prepared evidence as private.")
        if report.redaction.mode == "D":
            _console.print("    Removal can break links between task details. Review before reuse.")
    if verbose:
        for line in report.diagnostics:
            _console.print(Text(f"      {line}"))
