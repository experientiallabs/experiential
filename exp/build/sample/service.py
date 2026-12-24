"""Publish locally constructed interactive suites and load verified task bindings."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import ClassVar

from exp.build.base.contracts import BuildStage, StagePlan
from exp.build.base.publication import completed_result, load_result, output_id, publish_result
from exp.build.ground.contracts import Grounding
from exp.build.ground.service import load_grounding
from exp.build.sample.contracts import (
    CandidateOutcome,
    InteractiveSuite,
    ResolvedTask,
    SampleInput,
    SamplePlan,
    SamplePreview,
    SampleReport,
    SampleResult,
    SimulationBinding,
    Suite,
    SuiteRef,
    TaskRef,
)
from exp.build.sample.engine import sample_tasks
from exp.common.core.artifacts import ArtifactInput
from exp.common.project import ProjectStore
from exp.common.release_revision import installed_execution_revision


class _Reader:
    """Index an already verified selection without copying the worlds into storage."""

    def __init__(
        self, checkpoint: ArtifactInput, suite: InteractiveSuite, grounding: Grounding
    ) -> None:
        """Cache identity and workload indexes for all subsequent lookups."""
        self.checkpoint = checkpoint
        self.suite_ref: SuiteRef = suite.suite_ref
        self.outcomes: tuple[CandidateOutcome, ...] = suite.outcomes
        self.report: SampleReport = suite.report
        self._tasks = {task.ref: task for task in suite.tasks}
        self.task_refs = tuple(self._tasks)
        self._grounding = grounding
        self._counts = Counter(task.origin.conversation_id for task in suite.tasks)

    def resolve(self, ref: TaskRef) -> ResolvedTask:
        """Bind the exact world and make independent copies of all mutable evidence."""
        task = self._tasks.get(ref)
        if task is None:
            raise ValueError("Unknown task or revision. Select a reference from this suite.")
        start = task.initialization
        world = self._grounding.environment(task.environment)
        conversation = task.origin.conversation_id
        return ResolvedTask(
            ref=ref,
            title=task.title,
            origin=task.origin,
            actor=task.actor,
            grading=task.grading,
            episode=task.episode,
            simulation=SimulationBinding(
                environment=world,
                initial_state=start.initial_state,
                goal=start.goal,
                policy=start.policy,
                permissions=start.permissions,
            ),
            weight=1.0 / self._counts[conversation] if conversation else 1.0,
        ).model_copy(deep=True)


def load_suite(store: ProjectStore, reference: ArtifactInput) -> Suite:
    """Verify a sample checkpoint and resolve its private interactive tasks on demand.

    Args:
        store: Project authorized for the entire dependency chain.
        reference: Exact sample checkpoint including its manifest digest.

    Returns:
        A reader with independent actor and trusted simulator projections.

    Raises:
        ValueError: Any dependency is missing, changed or inconsistent with the suite.
    """
    output = load_result(store, reference, BuildStage.SAMPLE, SampleResult)
    suite = output.suite
    if output.inputs != (suite.ground_checkpoint,):
        raise ValueError("Sample lineage changed. Restore a verified suite.")
    grounding = load_grounding(store, suite.ground_checkpoint)
    if sample_tasks(grounding, suite.settings) != suite:
        raise ValueError("Sample contents differ from the bound evidence. Restore the suite.")
    return _Reader(reference, suite, grounding)


def _prepare(
    store: ProjectStore, upstream: ArtifactInput, inputs: SampleInput
) -> tuple[SamplePreview, InteractiveSuite]:
    """Resolve the complete deterministic candidate inventory with no provider calls."""
    key = output_id(BuildStage.SAMPLE, upstream, inputs)
    checkpoint = completed_result(store, BuildStage.SAMPLE, upstream, key)
    suite = sample_tasks(load_grounding(store, upstream), inputs)
    if checkpoint:
        saved = load_result(store, checkpoint, BuildStage.SAMPLE, SampleResult)
        if saved.suite != suite:
            raise ValueError("Sample no longer matches its checkpoint. Restore the original.")
    return SamplePreview(
        upstream=upstream,
        output_id=key,
        checkpoint=checkpoint,
        suite_ref=suite.suite_ref,
        report=suite.report,
    ), suite


def plan_sample(store: ProjectStore, upstream: ArtifactInput, inputs: SampleInput) -> SamplePreview:
    """Preview exact local task selection, exclusions, coverage and reuse without writing."""
    return _prepare(store, upstream, inputs)[0]


def execute_sample(
    store: ProjectStore,
    upstream: ArtifactInput,
    inputs: SampleInput,
    preview: SamplePreview,
) -> ArtifactInput:
    """Revalidate and publish the exact suite that was previewed.

    Args:
        store: Destination owning the verified evidence.
        upstream: Grounding checkpoint supplying worlds and eligible requests.
        inputs: Explicit selection, episode and grading settings.
        preview: Approved local selection from plan_sample.

    Returns:
        The exact completed sampling checkpoint, including on replay.

    Raises:
        ValueError: Inputs changed or the suite cannot be published.
    """
    current, suite = _prepare(store, upstream, inputs)
    if current != preview:
        raise ValueError("Sampling preview changed. Preview the selected worlds again.")
    if current.checkpoint:
        return current.checkpoint
    output = SampleResult(
        inputs=(upstream,),
        created_at=datetime.now(UTC),
        code_revision=installed_execution_revision(),
        suite=suite,
    )
    return publish_result(store, BuildStage.SAMPLE, upstream, current.output_id, output)


@dataclass(frozen=True)
class SampleStage:
    """Bind task selection and rubric construction to the stage protocol.

    Attributes:
        sample_input: Optional caller overrides for local task construction.
    """

    name: ClassVar[BuildStage] = BuildStage.SAMPLE
    purpose: ClassVar[str] = "Construct tasks with initial conditions, objectives and rubrics"
    sample_input: SampleInput | None = None

    def plan(
        self,
        store: ProjectStore,
        *,
        input_checkpoint: ArtifactInput | None = None,
        predecessor_scheduled: bool = False,
    ) -> StagePlan:
        """Resolve exact input or describe the missing or scheduled dependency."""
        if input_checkpoint is None:
            return StagePlan(
                stage=self.name,
                purpose=self.purpose,
                prerequisite=BuildStage.GROUND,
                input_pending=predecessor_scheduled,
                estimated_cost_usd=0,
                blockers=()
                if predecessor_scheduled
                else ("sample requires --input GROUND_CHECKPOINT. Run exp build ground first.",),
            )
        return SamplePlan(
            purpose=self.purpose,
            prerequisite=BuildStage.GROUND,
            input_checkpoint=input_checkpoint,
            preview=plan_sample(store, input_checkpoint, self.sample_input or SampleInput()),
            estimated_cost_usd=0,
        )

    def execute(self, store: ProjectStore, plan: StagePlan) -> ArtifactInput:
        """Execute only the authorized preview of a completed grounding."""
        if not isinstance(plan, SamplePlan) or plan.input_checkpoint is None:
            raise ValueError("Sampling requires a saved grounding. Use --input GROUND_CHECKPOINT.")
        return execute_sample(
            store, plan.input_checkpoint, self.sample_input or SampleInput(), plan.preview
        )
