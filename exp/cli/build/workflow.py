"""Present complete builds and individual world, task and Harbor operations."""

import sqlite3
import tomllib
from pathlib import Path
from typing import Literal

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.text import Text

from exp.build.analyze.artifacts import load_analyzed_corpus
from exp.build.analyze.contracts import AnalyzeInput, AnalyzePlan
from exp.build.base.contracts import BuildStage, StagePlan
from exp.build.bundle import read_build_bundle, write_build_bundle
from exp.build.export.contracts import ExportInput, ExportPlan
from exp.build.export.service import load_export
from exp.build.ground.contracts import GroundInput, GroundPlan
from exp.build.ground.service import load_grounding
from exp.build.sample.contracts import SampleInput, SamplePlan
from exp.build.sample.service import load_sample, sampling_session
from exp.build.service import execute_build, plan_build
from exp.cli.build.analysis import checkpoint_reference, render_analysis_preview
from exp.cli.build.analysis_settings import analysis_settings
from exp.cli.build.execute import prepare_inputs, prepare_receipt, render_plan, render_spend
from exp.cli.shared.consent import require_spend_consent
from exp.cli.shared.options import usage_error
from exp.cli.shared.theme import EXP_THEME
from exp.common.core.artifacts import ArtifactInput, ContractModel
from exp.common.core.files import write_text_atomic
from exp.common.core.locks import FileLockTimeout
from exp.common.project import ArtifactStoreError, ProjectStore, ProjectStoreError
from exp.common.traces.sqlite_schema import TraceStoreError

_console = Console(theme=EXP_THEME)


class _Configuration(ContractModel):
    """Trusted build settings by stage, with no persisted credentials.

    Attributes:
        analyze: Tool and state clustering with actor checks.
        ground: Optional simulator and fidelity controls.
        sample: Candidate selection and private task authoring settings.
        export: Optional exact package selection.
    """

    analyze: AnalyzeInput | None = None
    ground: GroundInput | None = None
    sample: SampleInput | None = None
    export: ExportInput | None = None


def _configuration(
    command: str,
    path: Path | None,
    *,
    simulator_model: str | None,
    compiler_model: str | Literal[False] | None,
    index_transitions: bool | None,
    compiler_reasoning_effort: str | None = None,
    review_mode: str | None,
    family_ids: list[str] | None,
    seed: int | None,
    limit: int | None,
    max_usd: float | None,
    author_model: str | Literal[False] | None = None,
    strategy: str | None = None,
    turns: str | None = None,
    partition: str | None = None,
    focus: list[str] | None = None,
) -> _Configuration:
    """Parse one stage table or a complete run document before opening a project."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8")) if path else {}
    except (OSError, ValueError):
        raise ValueError(
            "Cannot read build settings. Check the TOML file and permissions."
        ) from None
    if command == "run" and "analyze" in data:
        if not isinstance(data["analyze"], dict):
            raise ValueError("Use an [analyze] table in the build configuration.")
        data["analyze"] = analysis_settings(data["analyze"], {}, config_path=path)
    if command == "sample" and author_model is not None:
        if author_model is False:
            if data.get("scenarios"):
                raise ValueError("Use --selection-only for recorded requests without scenarios.")
            data["authoring"] = False
        else:
            section = data.get("authoring", {})
            if section is False:
                section = {}
            if not isinstance(section, dict):
                raise ValueError("Use an [authoring] table in the sampling configuration.")
            data["authoring"] = {**section, "model": author_model}
    if command != "run":
        for key, value in (
            ("simulator_model", simulator_model),
            ("compiler_model", compiler_model),
            ("compiler_reasoning_effort", compiler_reasoning_effort),
            ("index_transitions", index_transitions),
            ("review_mode", review_mode),
            ("family_ids", family_ids),
            ("seed", seed),
            ("limit", limit),
            ("strategy", strategy),
            ("turns", turns),
            ("partition", partition),
            ("focus", focus),
            ("max_usd", max_usd),
        ):
            if value is not None:
                data[key] = value
        data = {command: data}
    try:
        # TOML has no null value. False explicitly disables these paid steps.
        for stage, option in (("ground", "compiler_model"), ("sample", "authoring")):
            section = data.get(stage)
            if isinstance(section, dict) and section.get(option) is False:
                section[option] = None
        return _Configuration.model_validate(data)
    except ValidationError as exc:
        detail = exc.errors(include_input=False, include_context=False, include_url=False)[0]
        field = ".".join(str(item) for item in detail["loc"])
        raise ValueError(
            f"Invalid build setting {field}. Check the stage options and TOML types."
        ) from None


def _details(plan: StagePlan, *, verbose: bool) -> None:
    """Render counts, reuse and conditional costs without showing private content."""
    if isinstance(plan, AnalyzePlan):
        render_analysis_preview(plan, verbose=verbose)
        return
    if isinstance(plan, GroundPlan):
        g = plan.preview
        _console.print(
            Text(f"Families: {g.families}   Requests: {g.requests}   Review: {g.review_mode}")
        )
        _console.print(
            "Transition indexing: on" if g.index_transitions else "Transition indexing: off"
        )
        if g.compiler_model:
            passes = sum(row.compiler_calls for row in g.selection)
            _console.print(Text(f"World compiler: {g.compiler_model}   Remaining passes: {passes}"))
            effort = g.compiler_reasoning_effort or "deployment default"
            _console.print(
                Text(
                    f"Compiler reasoning: {effort}   "
                    f"Completion limit: {g.compiler_completion_tokens} tokens"
                )
            )
            if passes:
                _console.print("The upper bound includes one repair per new compiler pass.")
        render_spend(g)
        if verbose or g.review_mode != "disabled":
            for family in g.selection:
                _console.print(
                    Text(
                        f"  {family.family_ref.family_id}   Supported: {family.supported}   "
                        f"Operations: {family.coverage.operations}   "
                        f"Observed: {family.coverage.observed}   "
                        f"Failure only: {family.coverage.failure_only}   "
                        f"Unobserved: {family.coverage.unobserved}   "
                        f"Value links: {family.coverage.links}   Held-out cases: {family.probes}   "
                        f"Compiler passes: {family.compiler_calls}   Calls: {family.calls}   "
                        f"Expected: ${family.expected_usd:.6f}   "
                        f"Bound: ${family.bound_usd:.6f}"
                    )
                )
    elif isinstance(plan, SamplePlan):
        if plan.preview.supplied:
            _console.print(Text(f"Supplied scenarios: {plan.preview.supplied}"))
        if plan.preview.author_model:
            _console.print(
                Text(
                    f"Author: {plan.preview.author_model}   Max new calls: {plan.preview.calls}   "
                    f"Additional cap: ${plan.preview.estimated_cost_usd:.6f}"
                )
            )
            effort = plan.preview.author_reasoning_effort or "deployment default"
            _console.print(
                Text(
                    f"Author reasoning: {effort}   "
                    f"Input limit: {plan.preview.author_input_tokens} tokens   "
                    f"Completion limit: {plan.preview.author_completion_tokens} tokens "
                    "including reasoning"
                )
            )
            if plan.preview.calls:
                if effort == "high":
                    _console.print(
                        "For long calls on a local gateway, use exp run --request-timeout 1800."
                    )
                _console.print(
                    "The author can receive requests, tools and private observations. "
                    "Generating scenario checks also sends the supplied starting facts."
                )
        s = plan.preview.report
        _console.print(
            Text(
                f"Strategy: {s.strategy}   Eligible: {s.eligible}   Candidates: {s.selected}   "
                f"Rejected: {s.rejected}   Shortfall: {s.shortfall}"
            )
        )
        if verbose:
            for title, counts in (
                ("Skipped", s.skipped),
                ("Environment", s.environments),
                ("Partition", s.partitions),
                ("Coverage", s.coverage),
            ):
                for key, count in sorted(counts.items()):
                    _console.print(Text(f"  {title} {key}: {count}"))
    elif isinstance(plan, ExportPlan):
        e = plan.preview
        _console.print(
            Text(f"Harbor tasks: {len(e.task_refs)}   Estimated bytes: {e.estimated_bytes}")
        )
    else:
        return
    if plan.preview.checkpoint:
        _console.print(
            Text(f"Reuse: exact completed checkpoint {plan.preview.checkpoint.artifact_id}")
        )
    if verbose and plan.input_checkpoint:
        _console.print(
            Text(f"Input: {plan.input_checkpoint.artifact_id}@{plan.input_checkpoint.sha256}")
        )
        _console.print(Text(f"Output: {plan.planned_output_id}"))


def _receipt(
    store: ProjectStore, stage: BuildStage, reference: ArtifactInput, *, verbose: bool
) -> None:
    """Save a local content-free report for each completed stage, including partial runs."""
    if stage == BuildStage.PREPARE:
        prepare_receipt(store, reference, verbose=verbose)
        return
    _console.print(Text(f"Checkpoint: {reference.artifact_id} sha256:{reference.sha256}"))
    if stage == BuildStage.ANALYZE:
        analysis = load_analyzed_corpus(store, reference).report
        _console.print(
            Text(f"Approved families: {len(analysis.families)}   Assigned: {analysis.assigned}")
        )
        report = analysis
    elif stage == BuildStage.GROUND:
        reader = load_grounding(store, reference)
        g = reader.report
        _console.print(
            Text(
                f"Usable worlds: {g.usable}/{g.families}   Supported: {g.supported} "
                f"  Review: {g.review_mode}"
            )
        )
        if verbose or g.review_mode == "advisory":
            for key, status in g.reviews.items():
                _console.print(Text(f"  {key}: {status}"))
        if verbose:
            index = reader.transition_index()
            if index is not None:
                _console.print(Text(f"Private transition index: {index.path}"))
            for world in reader.usable_environments:
                _console.print(Text(f"  World: {world.environment_id}@{world.revision}"))
        report = g
    elif stage == BuildStage.SAMPLE:
        sample = load_sample(store, reference)
        if sample.authored:
            report = sample.authored.report
            _console.print(
                Text(
                    f"Authored {report.accepted} tasks from {report.attempted} candidates. "
                    f"Private assets: {report.assets}"
                )
            )
            if report.supplied:
                _console.print(Text(f"Supplied scenarios: {report.supplied}"))
            for reason, count in report.rejected.items():
                _console.print(Text(f"  Excluded {reason}: {count}"))
            if verbose:
                for task in sample.authored.tasks:
                    _console.print(Text(f"  {task.ref.task_id}@{task.ref.revision}"))
        else:
            report = sample.selection.report
            _console.print(
                Text(f"Selected {report.selected} candidates for authoring. No tasks generated.")
            )
            if verbose:
                for candidate in sample.selection.candidates:
                    _console.print(
                        Text(
                            f"  {candidate.request_id}  {candidate.partition}  "
                            f"{len(candidate.other_recordings) + 1} recording(s)"
                        )
                    )
    else:
        dataset = load_export(store, reference)
        _console.print(
            Text(f"Harbor tasks: {dataset.report.tasks}   Verification: {dataset.verification}")
        )
        report = dataset.report
    path = (
        store.paths.runtime_directory
        / f"build-{stage.value}"
        / reference.artifact_id
        / "report.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, report.model_dump_json(indent=2) + "\n")
    _console.print(Text(f"Stage spend: ${report.spent_usd:.6f}   Report: {path}"))


def dispatch_workflow(
    project: str,
    *,
    root: Path,
    command: str,
    dry_run: bool,
    checkpoint: str | None = None,
    config: Path | None = None,
    traces: list[Path] | None = None,
    source: list[str] | None = None,
    source_id: list[str] | None = None,
    identity: str | None = None,
    import_id: str | None = None,
    identity_namespace: str | None = None,
    redaction: str | None = None,
    redact: list[str] | None = None,
    simulator_model: str | None = None,
    compiler_model: str | Literal[False] | None = None,
    index_transitions: bool | None = None,
    compiler_reasoning_effort: str | None = None,
    review_mode: str | None = None,
    family_ids: list[str] | None = None,
    seed: int | None = None,
    limit: int | None = None,
    author_model: str | Literal[False] | None = None,
    strategy: str | None = None,
    turns: str | None = None,
    partition: str | None = None,
    focus: list[str] | None = None,
    max_usd: float | None = None,
    yes: bool = False,
    verbose: bool = False,
    out: Path | None = None,
    archive: Path | None = None,
    bundle_out: Path | None = None,
    restore: Path | None = None,
) -> None:
    """Bind one command, authorize each exact paid plan and report durable checkpoints."""
    stage = None if command == "run" else BuildStage(command)
    with (
        sampling_session(),
        usage_error(
            ValueError, ArtifactStoreError, ProjectStoreError, TraceStoreError, FileLockTimeout
        ),
    ):
        try:
            store = ProjectStore(root, project)

            def before(plan: StagePlan) -> None:
                """Request consent only after the exact predecessor resolves."""
                _console.print(Text(f"Building {plan.stage.value}"))
                _details(plan, verbose=verbose)
                cost = plan.estimated_cost_usd
                if cost is None or cost > 0:
                    if not require_spend_consent(
                        _console,
                        root=root,
                        yes=yes,
                        estimated_cost_usd=cost,
                        command=f"exp build {plan.stage.value}",
                    ):
                        raise typer.Exit(1)

            def after(name: BuildStage, ref: ArtifactInput) -> None:
                """Expose the verified identity before any subsequent work starts."""
                _receipt(store, name, ref, verbose=verbose)

            if restore is not None:
                if (
                    stage is None
                    or any(
                        x is not None
                        for x in (
                            config,
                            checkpoint,
                            bundle_out,
                            simulator_model,
                            compiler_model,
                            compiler_reasoning_effort,
                            index_transitions,
                            review_mode,
                            seed,
                            limit,
                            author_model,
                            strategy,
                            turns,
                            partition,
                            focus,
                            max_usd,
                        )
                    )
                    or family_ids
                    or yes
                ):
                    raise ValueError("Use --restore without stage inputs or options.")
                ref = read_build_bundle(restore, stage, destination=None if dry_run else store)
                if dry_run:
                    _console.print(Text(f"Verified checkpoint: {ref.artifact_id}"))
                    _console.print("Estimated cost: $0.000000. No project or output written.")
                    return
                after(stage, ref)
            else:
                source_input = prepare_inputs(
                    traces or [],
                    source or [],
                    source_id or [],
                    identity_namespace,
                    redaction,
                    redact or [],
                    identity=identity,
                    import_id=import_id,
                )
                if checkpoint and source_input:
                    raise ValueError("Choose --input or a preparation source, not both.")
                owner = stage.prerequisite.value if stage and stage.prerequisite else "build"
                upstream = checkpoint_reference(store, checkpoint, owner) if checkpoint else None
                settings = _configuration(
                    command,
                    config,
                    simulator_model=simulator_model,
                    compiler_model=compiler_model,
                    compiler_reasoning_effort=compiler_reasoning_effort,
                    index_transitions=index_transitions,
                    review_mode=review_mode,
                    family_ids=family_ids or None,
                    seed=seed,
                    limit=limit,
                    author_model=author_model,
                    strategy=strategy,
                    turns=turns,
                    partition=partition,
                    focus=focus,
                    max_usd=max_usd,
                )
                if dry_run:
                    plan = plan_build(
                        project,
                        root=root,
                        stage=stage,
                        input_checkpoint=upstream,
                        prepare_input=source_input,
                        analyze_input=settings.analyze,
                        ground_input=settings.ground,
                        sample_input=settings.sample,
                        export_input=settings.export,
                    )
                    render_plan(plan, verbose=verbose)
                    for item in plan.stages:
                        _details(item, verbose=verbose)
                    if any(item.blockers for item in plan.stages):
                        raise typer.Exit(1)
                    return
                refs = execute_build(
                    project,
                    root=root,
                    stage=stage,
                    input_checkpoint=upstream,
                    prepare_input=source_input,
                    analyze_input=settings.analyze,
                    ground_input=settings.ground,
                    sample_input=settings.sample,
                    export_input=settings.export,
                    before_stage=before,
                    after_stage=after,
                )
                ref = refs[-1]
                if bundle_out is not None:
                    write_build_bundle(store, stage or BuildStage.EXPORT, ref, bundle_out)
                    _console.print(Text(f"Private bundle: {bundle_out}"))
            if stage in (None, BuildStage.EXPORT):
                dataset = load_export(store, ref)
                dest = (
                    out
                    or store.paths.runtime_directory / "build-export" / ref.artifact_id / "dataset"
                )
                dataset.materialize(dest)
                _console.print(Text(f"Private Harbor dataset: {dest}"))
                if archive:
                    dataset.write_archive(archive)
                    _console.print(Text(f"Private Harbor ZIP: {archive}"))
        except ValidationError:
            raise ValueError(
                "Invalid saved build data. Verify the checkpoint and configuration."
            ) from None
        except (OSError, sqlite3.Error):
            raise ValueError(
                "Cannot access build files. Check permissions and available space."
            ) from None
