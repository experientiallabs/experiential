"""Interactive end-to-end build wizard over existing EXP product services.

Before spend authorization the wizard may persist normalized traces and deterministic task/split
evidence as resumable checkpoints. Provider setup may authenticate for read-only model discovery,
but planning never performs paid inference or generation, builds RAG or world-model artifacts, or
selects a completed project build.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from exp.cli.build.providers import (
    configure_build_providers as _configure_build_providers,
)
from exp.cli.build.providers import (
    require_replay_role_overrides as _require_replay_role_overrides,
)
from exp.cli.build.source import project_for_build
from exp.cli.build.summary import learning_lines
from exp.cli.build.traces import load_build_traces
from exp.cli.build.wizard_screens import (
    WizardBuildPlan,
)
from exp.cli.build.wizard_screens import (
    select_trace as _select_trace,
)
from exp.cli.build.wizard_screens import (
    select_workflow as _select_workflow,
)
from exp.cli.shared.consent import SpendBudget, require_spend_consent
from exp.cli.shared.progress import progress_display
from exp.common.core.money import exact_usd
from exp.common.models import (
    ModelCatalog,
    load_model_catalog,
)
from exp.common.project import (
    ProjectBudgetConfiguration,
    ProjectConfig,
    ProjectRetrievalConfiguration,
    ProjectStore,
)
from exp.common.release_revision import installed_release_revision
from exp.common.tasks import load_task_set
from exp.common.traces import load_trace_dataset
from exp.optimize.evaluation.judging.artifacts import read_review_state
from exp.optimize.evaluation.judging.provisional import bootstrap_provisional_judge
from exp.optimize.evaluation.judging.service import (
    commit_manual_judge_setup,
    prepare_manual_judge_calibration,
    prepare_manual_judge_setup,
)
from exp.runtime.models import RuntimeModelCatalog
from exp.simulation.build import build_project


def run_build_wizard(
    project: str,
    *,
    source: str | None,
    root: Path,
    world_model: str | None,
    judge: str | None,
    embedder: str | None,
    top_k: int,
    maximum_build_cost_usd: float,
    providers: tuple[str, ...],
    console: Console,
    retry_incomplete: bool = False,
) -> None:
    """Run one resumable interactive project build with optional judge calibration.

    Args:
        project: Safe local project identifier.
        source: Explicit trace-source choice, or None to recognize the selected export.
        root: Local EXP artifact root.
        world_model: Optional world-model alias override.
        judge: Optional judge alias override.
        embedder: Optional embedder alias override.
        top_k: Serving retrieval result limit.
        maximum_build_cost_usd: Embedding budget requiring confirmation when exceeded.
        providers: Repeatable provider names that skip the opening provider list.
        console: Interactive terminal for prompts and progress.
        retry_incomplete: Replace an interrupted learning trace, buying it again.

    Raises:
        ValueError: Existing state or a selected wizard input is invalid.
    """
    code_revision = installed_release_revision()
    console.print(
        Panel(
            "Let's create a world model. Press Enter to accept the [dim]default[/dim] in brackets.",
            title="[bold cyan]exp build[/bold cyan]",
            border_style="cyan",
        )
    )
    _require_replay_role_overrides(
        root,
        project,
        world_model=world_model,
        judge=judge,
        embedder=embedder,
    )
    selection = _select_workflow(console=console)
    existing = _completed_build_plan(
        root,
        project,
        world_model=world_model,
        judge=judge,
        embedder=embedder,
    )
    if existing is None:
        if not selection.build:
            raise ValueError(
                "the build step was not selected and no completed grounded build exists; "
                "include the build step to create one"
            )
        chosen_source, trace_path = _select_trace(source, console=console)
        plan = _prepare_new_build(
            project,
            trace_path=trace_path,
            source=chosen_source,
            root=root,
            world_model=world_model,
            judge=judge,
            embedder=embedder,
            top_k=top_k,
            maximum_build_cost_usd=maximum_build_cost_usd,
            code_revision=code_revision,
            providers=providers,
            console=console,
        )
    else:
        catalog = _configure_build_providers(
            root,
            project,
            providers=providers,
            world_model=world_model,
            judge=judge,
            embedder=embedder,
            console=console,
        )
        plan = replace(existing, catalog=catalog)
    catalog = plan.catalog
    build_estimate = 0.0 if plan.build_reused else plan.build_estimate_usd
    total_estimate = build_estimate
    budgets = [SpendBudget("embedding", build_estimate, maximum_build_cost_usd)]
    if (total_estimate is None or total_estimate > 0) and not require_spend_consent(
        console,
        root=root,
        yes=False,
        estimated_cost_usd=total_estimate,
        command=f"exp build {project}",
        additional_budgets=budgets,
    ):
        console.print("Stopped before paid build work.")
        return

    run_judge = selection.judge_rubric or selection.judge_calibration
    total_stages = 2 + (1 if run_judge else 0)
    if not plan.build_reused:
        console.print(f"[bold]1/{total_stages} Simulation and RAG indexes[/bold]")
        from exp.cli.build.app import _complete_grounded_build, _validated_role_snapshots

        assert plan.completed is not None
        runtime_catalog = RuntimeModelCatalog(catalog)
        world_snapshot, embedder_snapshot, _embedder_capabilities = _validated_role_snapshots(
            runtime_catalog,
            plan.selected,
        )
        with progress_display(console) as progress:
            _complete_grounded_build(
                ProjectStore(root, project),
                plan.completed,
                selected=plan.selected,
                runtime_catalog=runtime_catalog,
                world_snapshot=world_snapshot,
                embedder_snapshot=embedder_snapshot,
                top_k=top_k,
                estimate=plan.build_estimate_usd,
                maximum_build_cost_usd=max(maximum_build_cost_usd, build_estimate or 0.0),
                provider_spend_authorized=True,
                trace_import_id=plan.trace_import_id,
                trace_source=plan.source,
                progress=progress,
            )
    else:
        console.print(
            f"[bold]1/{total_stages} Simulation and RAG indexes[/bold] [green]reused[/green]"
        )

    store = ProjectStore(root, project)
    console.print(f"[bold]2/{total_stages} Learning from traces[/bold]")
    _learn_from_traces(
        store,
        project=project,
        root=root,
        code_revision=code_revision,
        retry_incomplete=retry_incomplete,
        console=console,
    )
    if run_judge:
        console.print(f"[bold]3/{total_stages} Judge syllabus[/bold]")
        _ensure_judge_calibration(
            store,
            catalog,
            created_at=datetime.now(UTC),
            code_revision=code_revision,
            edit_rubric=selection.judge_rubric,
            console=console,
        )
        if selection.judge_calibration:
            _run_selected_judge_calibration(root, project, console=console)
    console.print("[green]Complete[/green] Scenarios and world-model grounding are ready.")


def _learn_from_traces(
    store: ProjectStore,
    *,
    project: str,
    root: Path,
    code_revision: str,
    retry_incomplete: bool,
    console: Console,
) -> None:
    """Run the build's default learning stage and print its result lines, as ``-t`` builds do.

    Args:
        store: Project with the completed grounded build.
        project: Project name, for the command a refusal names.
        root: Local EXP root holding the consent settings.
        code_revision: Exact producer revision for new learning evidence.
        retry_incomplete: Replace an interrupted learning trace, buying it again.
        console: Interactive terminal for the spend question and results.
    """
    # Deferred: learning loads the fidelity lifecycle (startup-isolation gate).
    from exp.cli.build.learning import learn_with_report

    learning, report = learn_with_report(
        console,
        store,
        project=project,
        root=root,
        yes=False,
        non_interactive=False,
        code_revision=code_revision,
        retry_incomplete=retry_incomplete,
        command=f"exp build {project}",
    )
    for line in learning_lines(learning):
        console.print(line)
    if report is not None:
        console.print(Text(f"Report: {report}"))


def _ensure_judge_calibration(
    store: ProjectStore,
    catalog: ModelCatalog,
    *,
    created_at: datetime,
    code_revision: str,
    edit_rubric: bool = False,
    console: Console | None = None,
) -> None:
    """Create the judge syllabus and bootstrap only absent calibration state.

    Args:
        store: Project-local artifact and review store.
        catalog: Static catalog containing the selected judge identity.
        created_at: Time for any newly materialized setup or calibration evidence.
        code_revision: Exact producer revision for any new immutable evidence.
        edit_rubric: Whether a fresh syllabus opens the interactive rubric editor
            instead of committing the task-success default silently.
        console: Interactive terminal, required when ``edit_rubric`` is set.

    Raises:
        ValueError: A completed audit awaits explicit human approval without a selected
            calibration pointer.
    """
    state = read_review_state(store)
    if state is not None:
        if state.approved_calibration is not None or state.provisional_calibration is not None:
            return
        if state.audit is not None:
            raise ValueError(
                "judge calibration audit awaits explicit approval; rerun "
                f"`exp config judge calibrate {store.paths.project_id}` and approve it"
            )
    else:
        setup_plan = prepare_manual_judge_setup(
            store,
            catalog,
            created_at=created_at,
            code_revision=code_revision,
        )
        if edit_rubric:
            assert console is not None
            from exp.cli.judge.rubric import maybe_edit_setup_plan
            from exp.common.judging import render_rubric_table

            console.print(render_rubric_table(setup_plan.dimensions, width=console.width))
            setup_plan = maybe_edit_setup_plan(setup_plan, console=console)
        commit_manual_judge_setup(store, setup_plan, confirmed=True)
    calibration_plan = prepare_manual_judge_calibration(store)
    bootstrap_provisional_judge(
        store,
        catalog,
        calibration_plan,
        created_at=created_at,
        code_revision=code_revision,
    )


def _run_selected_judge_calibration(
    root: Path,
    project: str,
    *,
    console: Console,
) -> None:
    """Run the separately consented human judge calibration step.

    Args:
        root: Local artifact root.
        project: Project whose judge examples are reviewed.
        console: Terminal receiving the saved-calibration status.
    """
    store = ProjectStore(root, project)
    state = read_review_state(store)
    if state is not None and state.approved_calibration is not None:
        console.print("[dim]calibration[/dim] Approved human calibration already exists")
        return
    from exp.cli.judge.app import judge_calibrate

    judge_calibrate(
        project=project,
        root=root,
        sample_size=5,
        label=None,
        judgment=None,
        input_price=None,
        output_price=None,
        maximum_input_tokens=32_768,
        maximum_cost_usd=None,
        yes=False,
        approve=False,
        accept_insufficient_labels=False,
        non_interactive=False,
        transcript_character_limit=1_200,
        page=False,
    )


def _prepare_new_build(
    project: str,
    *,
    trace_path: Path,
    source: str,
    root: Path,
    world_model: str | None,
    judge: str | None,
    embedder: str | None,
    top_k: int,
    maximum_build_cost_usd: float,
    code_revision: str,
    providers: tuple[str, ...],
    console: Console,
) -> WizardBuildPlan:
    """Materialize deterministic build evidence and return a credential-free plan.

    Args:
        project: Local project identifier.
        trace_path: Validated trace export or source declaration.
        source: Canonical trace source.
        root: Local EXP root.
        world_model: Optional world-model override.
        judge: Optional judge override.
        embedder: Optional embedder override.
        top_k: Serving retrieval result limit.
        maximum_build_cost_usd: Embedding budget requiring confirmation when exceeded.
        code_revision: Installed producer revision.
        providers: Repeatable provider names that skip the opening provider list.
        console: Interactive terminal.

    Returns:
        Complete provider-free plan with deterministic persisted evidence.

    Raises:
        ValueError: Traces, confirmed model roles, or existing project settings are invalid.
    """
    from exp.cli.build.app import (
        _embedding_cost_ceiling,
        _reuse_completed_grounded_artifacts,
        _selected_roles,
        _validated_role_snapshots,
    )

    normalized, import_id = load_build_traces(project, root=root, path=trace_path, source=source)
    catalog = _configure_build_providers(
        root,
        project,
        providers=providers,
        world_model=world_model,
        judge=judge,
        embedder=embedder,
        console=console,
    )
    selected = _selected_roles(
        catalog,
        world_model=None,
        judge=None,
        embedder=None,
    )
    runtime = RuntimeModelCatalog(catalog)
    world_snapshot, embedder_snapshot, embedder_capabilities = _validated_role_snapshots(
        runtime, selected
    )
    store = project_for_build(
        root,
        ProjectConfig(
            project_id=project,
            trace_source=source,
            trace_import_id=import_id,
            models=selected,
            retrieval=ProjectRetrievalConfiguration(top_k=top_k),
            budgets=ProjectBudgetConfiguration(
                maximum_build_cost_usd=exact_usd(maximum_build_cost_usd)
            ),
        ),
    )
    completed = build_project(
        normalized,
        store,
        created_at=datetime.now(UTC),
        code_revision=code_revision,
    )
    built = _reuse_completed_grounded_artifacts(
        store,
        completed,
        world_alias=selected.world_model,
        world_snapshot=world_snapshot,
        embedder_snapshot=embedder_snapshot,
        top_k=top_k,
    )
    tasks = completed.artifacts.mining.tasks
    return WizardBuildPlan(
        trace_path=trace_path,
        trace_import_id=import_id,
        source=source,
        catalog=catalog,
        selected=selected,
        tasks=tasks,
        completed=completed,
        accepted_traces=len(completed.artifacts.trace_dataset.dataset.trace_ids),
        invalid_traces=completed.artifacts.trace_dataset.dataset.invalid_trace_count,
        fit_tasks=sum(task.partition == "fit" for task in tasks),
        held_out_tasks=sum(task.partition == "held_out" for task in tasks),
        build_estimate_usd=_embedding_cost_ceiling(completed, embedder_capabilities),
        build_reused=built is not None,
    )


def _completed_build_plan(
    root: Path,
    project: str,
    *,
    world_model: str | None,
    judge: str | None,
    embedder: str | None,
) -> WizardBuildPlan | None:
    """Read a completed grounded build as the next resumable wizard checkpoint.

    Args:
        root: Local EXP root.
        project: Existing project identifier.
        world_model: Optional world-model override.
        judge: Optional judge override.
        embedder: Optional embedder override.

    Returns:
        Verified completed-build plan, or ``None`` before grounded selection.
    """
    store = ProjectStore(root, project)
    if not store.exists() or not store.model_catalog_path.exists():
        return None
    config = store.load_project()
    if config.build is None or config.models is None or config.trace_source is None:
        return None
    selected = config.models
    overrides = (world_model, judge, embedder)
    if any(overrides) and overrides != (
        selected.world_model,
        selected.judge,
        selected.embedder,
    ):
        raise ValueError("role overrides differ from the completed grounded build")
    catalog = load_model_catalog(store.model_catalog_path)
    traces = load_trace_dataset(store.artifacts, config.build.trace_dataset.artifact_id)
    tasks = load_task_set(store.artifacts, config.build.task_set.artifact_id).tasks
    return WizardBuildPlan(
        trace_path=None,
        trace_import_id=config.trace_import_id,
        source=config.trace_source,
        catalog=catalog,
        selected=selected,
        tasks=tasks,
        completed=None,
        accepted_traces=len(traces.traces),
        invalid_traces=traces.dataset.invalid_trace_count,
        fit_tasks=sum(task.partition == "fit" for task in tasks),
        held_out_tasks=sum(task.partition == "held_out" for task in tasks),
        build_estimate_usd=0.0,
        build_reused=True,
    )
