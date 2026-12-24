"""Plan and execute bound stages through implementation-independent contracts."""

from collections.abc import Callable

from exp.build.base.checkpoints import load_checkpoint
from exp.build.base.contracts import BuildStage, StagePlan
from exp.build.base.errors import StageUnavailableError
from exp.build.base.interfaces import Stage
from exp.common.core.artifacts import ArtifactInput
from exp.common.project import ProjectStore


def _plan_stage(
    store: ProjectStore,
    handler: Stage,
    input_checkpoint: ArtifactInput | None,
    *,
    predecessor_scheduled: bool = False,
) -> StagePlan:
    """Require a handler to plan against exactly the input the runner authorized.

    Args:
        store: Project that owns the checkpoint.
        handler: Bound stage implementation.
        input_checkpoint: Verified saved input, when available.
        predecessor_scheduled: Whether a pending stage will publish the input first.

    Returns:
        The typed preview with its dependency checked.

    Raises:
        ValueError: The handler changed its stage or input, or accepted a missing predecessor.
    """
    plan = handler.plan(
        store,
        input_checkpoint=input_checkpoint,
        predecessor_scheduled=predecessor_scheduled,
    )
    if plan.stage != handler.name or plan.prerequisite != handler.name.prerequisite:
        raise ValueError("stage preview does not match the selected build stage")
    if plan.input_checkpoint != input_checkpoint or plan.input_pending != predecessor_scheduled:
        raise ValueError("stage preview requires its exact completed input checkpoint")
    if (
        plan.prerequisite is not None
        and input_checkpoint is None
        and not predecessor_scheduled
        and not plan.blockers
    ):
        raise ValueError(
            f"{handler.name.value} requires a completed {plan.prerequisite.value} checkpoint"
        )
    return plan


def plan_stages(
    store: ProjectStore,
    stages: tuple[Stage, ...],
    *,
    input_checkpoint: ArtifactInput | None = None,
) -> tuple[StagePlan, ...]:
    """Preview every selected stage before any stage can publish work.

    Args:
        store: Project whose existing inputs may be inspected.
        stages: One bound handler or the scheduled handlers in checkpoint order.
        input_checkpoint: Exact predecessor for the first selected stage.

    Returns:
        Ordered previews with pending inputs for scheduled predecessors.

    Raises:
        ValueError: The input checkpoint, stage order or preview identity is invalid.
    """
    if not stages:
        raise ValueError("select at least one build stage")
    if input_checkpoint is not None:
        prerequisite = stages[0].name.prerequisite
        if prerequisite is None:
            raise ValueError("only a downstream stage accepts an input checkpoint")
        load_checkpoint(store.artifacts, input_checkpoint, stage=prerequisite)
    plans: list[StagePlan] = []
    for handler in stages:
        if plans and plans[-1].stage != handler.name.prerequisite:
            raise ValueError("schedule build stages in checkpoint order")
        plans.append(
            _plan_stage(
                store,
                handler,
                None if plans else input_checkpoint,
                predecessor_scheduled=bool(plans),
            )
        )
    return tuple(plans)


def execute_stages(
    store: ProjectStore,
    stages: tuple[Stage, ...],
    *,
    input_checkpoint: ArtifactInput | None = None,
    before_stage: Callable[[StagePlan], None] | None = None,
    after_stage: Callable[[BuildStage, ArtifactInput], None] | None = None,
) -> tuple[ArtifactInput, ...]:
    """Preflight the pipeline and bind each exact predecessor before execution.

    Args:
        store: Project in which the stages can publish verified outputs.
        stages: Ordered handlers bound to the requested inputs.
        input_checkpoint: Exact predecessor for the first selected stage.
        before_stage: Called with the exact executable plan, may raise to deny consent.
        after_stage: Called with the verified result so progress survives later failures.

    Returns:
        Completed checkpoint references in stage order.

    Raises:
        StageUnavailableError: Preflight or an exact-input preview blocked execution.
        ValueError: A stage changed its planned identity or produced an invalid handoff.
    """
    plans = plan_stages(store, stages, input_checkpoint=input_checkpoint)
    blockers = tuple(reason for item in plans for reason in item.blockers)
    if blockers:
        raise StageUnavailableError(
            "Build cannot start: " + "; ".join(blockers) + ". "
            "No work was started. Use `exp build --help` to inspect the stage commands."
        )
    previous = input_checkpoint
    completed: list[ArtifactInput] = []
    for handler, item in zip(stages, plans, strict=True):
        # Pending stages can determine exact cost and readiness only after their inputs exist.
        current = _plan_stage(store, handler, previous)
        if current.stage != item.stage:
            raise ValueError("stage identity changed during preflight; inspect a new dry run")
        if (
            item.planned_output_id is not None
            and current.planned_output_id != item.planned_output_id
        ):
            raise ValueError(
                f"{item.stage.value} source or policy changed during preflight; "
                "inspect a new dry run and retry"
            )
        if current.blockers:
            raise StageUnavailableError(
                f"Build stopped before {item.stage.value}: "
                + "; ".join(current.blockers)
                + ". Completed checkpoints remain available for reuse."
            )
        if before_stage is not None:
            before_stage(current)
        reference = handler.execute(store, current)
        checkpoint = load_checkpoint(store.artifacts, reference, stage=item.stage)
        if checkpoint.upstream != previous:
            raise ValueError("stage output names a different upstream checkpoint")
        if (
            current.planned_output_id is not None
            and checkpoint.output.artifact_id != current.planned_output_id
        ):
            raise ValueError("stage output differs from its planned identity")
        completed.append(reference)
        if after_stage is not None:
            after_stage(item.stage, reference)
        previous = reference
    return tuple(completed)
