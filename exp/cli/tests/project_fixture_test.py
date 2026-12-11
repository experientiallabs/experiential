"""Prepare grounded evaluation projects and learned memory for CLI integration tests."""

import io
from datetime import UTC, datetime
from pathlib import Path

from rich.console import Console

from exp.cli.evaluation.learning import run_learning
from exp.cli.evaluation.learning_summary import LearningSummary, learning_lines, save_details
from exp.cli.evaluation.miss_retest import run_miss_retest
from exp.cli.shared.progress import ProgressDisplay
from exp.cli.shared.theme import EXP_THEME
from exp.common.models import ModelCatalog, load_model_catalog
from exp.common.project import ProjectConfig, ProjectRetrievalConfiguration, ProjectStore
from exp.common.release_revision import installed_release_revision
from exp.optimize.evaluation.grounding.indexing import (
    complete_grounded_build,
    embedding_cost_ceiling,
    selected_roles,
    validated_role_snapshots,
)
from exp.optimize.evaluation.grounding.source import load_stored_build_import, project_for_build
from exp.optimize.evaluation.grounding.traces import load_build_traces
from exp.optimize.evaluation.learning.recall import resolve_memory_recall
from exp.optimize.evaluation.learning.traces import learned_runs, learning_curve, learning_plan
from exp.runtime.models import RuntimeModelCatalog
from exp.simulation.build import build_project
from exp.simulation.world_model.runtime import load_grounded_world_model_artifact


def learn_and_retest(
    console: Console,
    store: ProjectStore,
    *,
    project: str,
    root: Path,
    yes: bool,
    non_interactive: bool,
    code_revision: str,
    retry_incomplete: bool = False,
    details: Console | None = None,
    pipeline: ProgressDisplay | None = None,
    command: str | None = None,
    evidence_reading: bool | None = None,
    dream_every: int | None = None,
) -> LearningSummary:
    """The build's default pipeline: learn from every trace, then retest the misses.

    Args:
        console: Build command's terminal owner.
        store: Built project.
        project: Project name.
        root: Local ``.exp`` root holding the consent settings.
        yes: Explicit authorization of the undefined-cost warning.
        non_interactive: Disable terminal questions.
        code_revision: Exact producing implementation identity.
        retry_incomplete: Resume an interrupted trace in place.
        details: Where the full learning and retest output is written; defaults to ``console``.
        pipeline: The build's single progress line, with ``learning`` and ``retest`` phases.
        command: The exact build command a refusal tells the operator to run again.
        evidence_reading: Enable bounded readers, or follow the recorded learning plan.
        dream_every: Consolidation interval, or follow the recorded learning plan.

    Returns:
        What ran, for the build's summary.
    """
    details = details or console
    catalog = load_model_catalog(store.model_catalog_path)
    recall = resolve_memory_recall(catalog)
    if recall is None:
        if evidence_reading or dream_every is not None:
            raise ValueError(
                "evidence reading and dreaming require a native decision model for memory recall; "
                "add one to the model catalog and run the build again"
            )
        console.print(
            "[yellow]note[/yellow] the simulator was built without learning: learning needs a "
            "native decision model to recall memory (for example cloudflare/clef-flash on the "
            "Experiential gateway). Add one to the model catalog and run the build again."
        )
        return LearningSummary()
    tool_less = _tool_less_world_model(store, catalog, recall)
    if tool_less is not None:
        console.print(
            f"[yellow]note[/yellow] the simulator was built without learning: learning needs a "
            f"tool-capable world model, and {tool_less!r} declares no tool support. Choose a "
            "world model with tool support and run the build again."
        )
        return LearningSummary(recall=recall)
    outcome = run_learning(
        details,
        store,
        project=project,
        root=root,
        recall_alias=recall,
        maximum_attempts=None,
        yes=yes,
        non_interactive=non_interactive,
        code_revision=code_revision,
        retry_incomplete=retry_incomplete,
        terminal=console,
        progress=None if pipeline is None else pipeline.phase("learning"),
        pause=None if pipeline is None else pipeline.paused,
        command=command,
        evidence_reading=evidence_reading,
        dream_every=dream_every,
    )
    if outcome is None:
        return LearningSummary(recall=recall)
    curve = learning_curve(store, "all")
    plan = learning_plan(store, scope="all")
    missed = [result for _, _, result in learned_runs(store, plan) if result.exact < result.steps]
    if not missed:
        if pipeline is not None:
            pipeline.complete("retest")
        return LearningSummary(recall=recall, outcome=outcome, curve=curve)
    details.print()
    retest = run_miss_retest(
        project,
        len(missed),
        root=root,
        yes=yes,
        non_interactive=non_interactive,
        dry_run=False,
        retry_incomplete=retry_incomplete,
        details=details,
        terminal=console,
        progress=None if pipeline is None else pipeline.phase("retest"),
        pause=None if pipeline is None else pipeline.paused,
        command=command,
    )
    return LearningSummary(recall=recall, outcome=outcome, curve=curve, retest=retest)


def learn_with_report(
    console: Console,
    store: ProjectStore,
    *,
    project: str,
    root: Path,
    yes: bool,
    non_interactive: bool,
    code_revision: str,
    retry_incomplete: bool = False,
    pipeline: ProgressDisplay | None = None,
    command: str | None = None,
    evidence_reading: bool | None = None,
    dream_every: int | None = None,
) -> tuple[LearningSummary, Path | None]:
    """Run the build's learning stage and save its full output as the learning report.

    Args:
        console: Build command's terminal owner.
        store: Built project.
        project: Project name.
        root: Local ``.exp`` root holding the consent settings.
        yes: Explicit authorization of the undefined-cost warning.
        non_interactive: Disable terminal questions.
        code_revision: Exact producing implementation identity.
        retry_incomplete: Replace an interrupted trace, buying its calls again.
        pipeline: The build's single progress line, with ``learning`` and ``retest`` phases.
        command: The exact build command a refusal tells the operator to run again.
        evidence_reading: Enable bounded readers, or follow the recorded learning plan.
        dream_every: Consolidation interval, or follow the recorded learning plan.

    Returns:
        What ran, and ``runtime/learning/<lineage>/report.txt`` when learning ran.
    """
    buffer = io.StringIO()
    details = Console(file=buffer, width=110, theme=EXP_THEME, no_color=True)
    learning = learn_and_retest(
        console,
        store,
        project=project,
        root=root,
        yes=yes,
        non_interactive=non_interactive,
        code_revision=code_revision,
        retry_incomplete=retry_incomplete,
        details=details,
        pipeline=pipeline,
        command=command,
        evidence_reading=evidence_reading,
        dream_every=dream_every,
    )
    if learning.outcome is None:
        return learning, None
    return learning, save_details(
        store, "learning", learning.outcome.plan.lineage, buffer.getvalue()
    )


def _tool_less_world_model(store: ProjectStore, catalog: ModelCatalog, recall: str) -> str | None:
    """The build's world-model alias when it declares no tool support, which trace replay needs."""
    plan = learning_plan(store, recall, "all")
    alias = load_grounded_world_model_artifact(store.artifacts, plan.world_model).model_alias
    _, capabilities = RuntimeModelCatalog(catalog).snapshot(alias)
    return None if capabilities.supports_tools else alias


def prepare_fixture(
    project: str,
    *,
    root: Path,
    trace_file: Path | None = None,
    source: str = "otlp",
    import_id: str | None = None,
    learn: bool = False,
    evidence_reading: bool | None = None,
    dream_every: int | None = None,
) -> str:
    """Construct real saved evidence for evaluation tests using explicit library operations.

    Args:
        project: Test project identifier.
        root: Root containing the test model catalog.
        trace_file: Local input corpus when an import is not supplied.
        source: Explicit source format of the local corpus.
        import_id: Exact saved corpus to reuse.
        learn: Whether to learn simulator memory using the shared evaluation lifecycle.
        evidence_reading: Optional investigation reader policy for the learning fixture.
        dream_every: Optional learning-memory consolidation interval.

    Returns:
        Captured setup and learning presentation for integration assertions.
    """
    catalog = load_model_catalog(root / "models.toml")
    roles = selected_roles(catalog, world_model=None, judge=None, embedder=None)
    runtime = RuntimeModelCatalog(catalog)
    world, embedder, capabilities = validated_role_snapshots(runtime, roles)
    if import_id is not None:
        source, normalized = load_stored_build_import(root, project, import_id)
    else:
        assert trace_file is not None
        normalized, import_id = load_build_traces(
            project, root=root, path=trace_file, source=source
        )
    store = project_for_build(
        root,
        ProjectConfig(
            project_id=project,
            trace_source=source,
            trace_import_id=import_id,
            models=roles,
            retrieval=ProjectRetrievalConfiguration(top_k=5),
        ),
    )
    revision = installed_release_revision()
    built = build_project(normalized, store, created_at=datetime.now(UTC), code_revision=revision)
    estimate = embedding_cost_ceiling(built, capabilities)
    complete_grounded_build(
        store,
        built,
        selected=roles,
        runtime_catalog=runtime,
        world_snapshot=world,
        embedder_snapshot=embedder,
        top_k=5,
        estimate=estimate,
        maximum_build_cost_usd=max(5.0, estimate or 0.0),
        provider_spend_authorized=True,
        trace_import_id=import_id,
        trace_source=source,
    )
    output = io.StringIO()
    console = Console(file=output, width=160, no_color=True)
    tasks = built.artifacts.mining.tasks
    console.print(
        f"split {sum(t.partition == 'fit' for t in tasks)} fit / "
        f"{sum(t.partition == 'held_out' for t in tasks)} held out"
    )
    if learn:
        summary, report = learn_with_report(
            console,
            store,
            project=project,
            root=root,
            yes=True,
            non_interactive=True,
            code_revision=revision,
            evidence_reading=evidence_reading,
            dream_every=dream_every,
        )
        for line in learning_lines(summary):
            console.print(line)
        if report is not None:
            console.print(f"Report: {report}")
    return output.getvalue()
