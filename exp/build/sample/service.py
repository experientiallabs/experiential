"""Select candidates and optionally compile private task definitions from verified evidence."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import ClassVar, Literal

from exp.build.base.checkpoints import load_checkpoint_marker
from exp.build.base.contracts import BuildStage, StagePlan
from exp.build.base.errors import StageUnavailableError
from exp.build.base.publication import completed_result, load_result, output_id, publish_result
from exp.build.ground.contracts import Grounding
from exp.build.ground.service import load_grounding
from exp.build.sample.authoring import batch
from exp.build.sample.authoring.assets import TaskReader
from exp.build.sample.authoring.contracts import AuthorPin
from exp.build.sample.contracts import (
    Candidate,
    SampleInput,
    SamplePlan,
    SamplePreview,
    SampleResult,
    Selection,
    Suite,
)
from exp.build.sample.engine import CandidatePool, supplied_selection
from exp.common.core.artifacts import ArtifactInput, ContractModel, sha256_json
from exp.common.core.locks import file_write_lock
from exp.common.project import ProjectStore
from exp.common.release_revision import installed_execution_revision
from exp.runtime.models.gateway import GatewaySettings
from exp.runtime.transport.contracts import JsonHttpTransport

_POOLS: ContextVar[dict[tuple[ArtifactInput, tuple[str, ...]], CandidatePool] | None] = ContextVar(
    "sample_pools", default=None
)


@contextmanager
def sampling_session() -> Iterator[None]:
    """Reuse compact measurements only within one command, never expanded histories."""
    token = _POOLS.set({})
    try:
        yield
    finally:
        _POOLS.reset(token)


def _select(grounding: Grounding, inputs: SampleInput) -> tuple[Selection, tuple[Candidate, ...]]:
    """Verify Ground on every read and reuse only the same scoped projection."""
    upstream = grounding.checkpoint
    saved = inputs.model_copy(update={"gateway": GatewaySettings(), "max_usd": None})
    if not inputs.include_recorded:
        return supplied_selection(upstream, saved), ()
    pools = _POOLS.get()
    key = (upstream, inputs.environment_ids)
    pool = pools.get(key) if pools is not None else None
    if pool is None:
        pool = CandidatePool.collect(grounding, inputs.environment_ids)
        if pools is not None:
            pools[key] = pool
    selection = pool.select(saved)
    return selection, pool.replacements(selection)


class _Binding(ContractModel):
    """Bind exact execution settings without deployment secrets or mutable caps.

    Attributes:
        inputs: Selection and authoring policy.
        pin: Effective deployment identity when generation is enabled.
        limit_scope: Bind checkpoints to per-family admission semantics.
    """

    inputs: SampleInput
    pin: AuthorPin | None
    limit_scope: Literal["family"] = "family"


def _verify(
    output: SampleResult,
    ground: Grounding,
    selection: Selection,
    operation: str,
    replacements: tuple[Candidate, ...],
) -> None:
    """Verify every reusable decision from the immediate predecessor without inference."""
    if (
        output.inputs != (ground.checkpoint,)
        or output.selection != selection
        or _blockers(selection)
        or bool(selection.settings.authoring or selection.settings.scenarios)
        != bool(output.authored)
    ):
        raise ValueError("Sample differs from the bound evidence. Rebuild the selection.")
    if output.authored:
        batch.verify(
            ground, selection, output.authored, output.code_revision, operation, replacements
        )


def _load(store: ProjectStore, reference: ArtifactInput) -> tuple[SampleResult, Grounding]:
    """Verify saved selections and all private bindings using only their original inputs."""
    output = load_result(store, reference, BuildStage.SAMPLE, SampleResult)
    ground = load_grounding(store, output.inputs[0])
    selection, replacements = _select(ground, output.selection.settings)
    key = load_checkpoint_marker(
        store.artifacts, reference, stage=BuildStage.SAMPLE
    ).output.artifact_id
    _verify(output, ground, selection, key, replacements)
    return output, ground


def load_sample(store: ProjectStore, reference: ArtifactInput) -> SampleResult:
    """Read verified Sample output, including author decisions and content-addressed assets."""
    return _load(store, reference)[0]


def load_candidates(store: ProjectStore, reference: ArtifactInput) -> Selection:
    """Return recorded candidates only. Supplied scenarios do not consume draw slots."""
    return load_sample(store, reference).selection


def load_suite(store: ProjectStore, reference: ArtifactInput) -> Suite:
    """Resolve a verified authored suite, refusing incomplete candidate-only builds."""
    output, ground = _load(store, reference)
    if not output.authored:
        raise StageUnavailableError(
            "Export requires authored tasks. Run exp build sample with authoring enabled."
        )
    return TaskReader(ground, output.authored)


@dataclass(frozen=True)
class _Work:
    """Private resources bound to the preview and discarded after execution.

    Attributes:
        preview: Authorization with exact cost ceiling.
        selection: Ordered first choices within each family.
        gateway: Effective gateway configuration.
        generation: Optional preflighted prompts and receipt keys.
        producer: Installed revision at planning time.
    """

    preview: SamplePreview
    selection: Selection
    gateway: GatewaySettings
    generation: batch.Batch | None
    producer: str


def _prepare(store: ProjectStore, upstream: ArtifactInput, inputs: SampleInput) -> _Work:
    """Resolve local selection and conservative costs without constructing a client."""
    # Revalidate nested caller data and take a detached snapshot before authorization.
    inputs = SampleInput.model_validate(
        {
            **inputs.model_dump(),
            "gateway": inputs.gateway.model_copy(deep=True),
            "max_usd": inputs.max_usd,
        }
    )
    gateway, pin = batch.resolve_gateway(store, inputs)
    producer = installed_execution_revision()
    ground = load_grounding(store, upstream)
    selection, replacements = _select(ground, inputs)
    key = output_id(BuildStage.SAMPLE, upstream, _Binding(inputs=selection.settings, pin=pin))
    checkpoint = completed_result(store, BuildStage.SAMPLE, upstream, key)
    author = inputs.authoring.bounded(pin.model) if inputs.authoring and pin else None
    preview = SamplePreview(
        upstream=upstream,
        output_id=key,
        checkpoint=checkpoint,
        selection_sha256=sha256_json(selection),
        report=selection.report,
        blockers=_blockers(selection),
        supplied=len(inputs.scenarios),
        author_model=author.model if author else None,
        author_reasoning_effort=author.reasoning_effort if author else None,
        author_input_tokens=author.max_input_tokens if author else 0,
        author_completion_tokens=author.max_output_tokens if author else 0,
    )
    generation = None
    if checkpoint:
        output = load_result(store, checkpoint, BuildStage.SAMPLE, SampleResult)
        _verify(output, ground, selection, key, replacements)
        if output.authored and output.authored.pin != pin:
            raise ValueError("Authoring deployment changed. Restore the original settings.")
    elif (pin or inputs.scenarios) and not preview.blockers:
        generation = batch.prepare(ground, selection, pin, producer, replacements)
        preview = batch.estimate(store, inputs, generation, preview)
    return _Work(preview, selection, gateway, generation, producer)


def _blockers(selection: Selection) -> tuple[str, ...]:
    """Explain how to recover from a selection with too few usable candidates."""
    inputs = selection.settings
    if not inputs.include_recorded or selection.report.selected >= (inputs.required_count or 1):
        return ()
    hint = {
        "skill": "Use Analyze with decision error checks and select assessed skills.",
        "state": "Enable state scoring in Analyze and choose positive tags.",
        "error": "Select confirmed incidents or decision conflicts.",
    }.get(inputs.strategy, "Check the turn, partition and score filters.")
    return (
        f"Only {selection.report.selected} usable candidates. {hint} "
        "Check the count and attempt limits",
    )


def plan_sample(store: ProjectStore, upstream: ArtifactInput, inputs: SampleInput) -> SamplePreview:
    """Preview exact local candidate selection, exclusions, coverage and reuse without writing."""
    return _prepare(store, upstream, inputs).preview


def execute_sample(
    store: ProjectStore,
    upstream: ArtifactInput,
    inputs: SampleInput,
    preview: SamplePreview,
    *,
    transport: JsonHttpTransport | None = None,
) -> ArtifactInput:
    """Revalidate and publish the exact selection that was previewed.

    Args:
        store: Destination owning the verified evidence.
        upstream: Grounding checkpoint supplying worlds and eligible requests.
        inputs: Explicit candidate selection policy.
        preview: Approved selection and budget from plan_sample.
        transport: Optional caller-owned gateway transport with verified pins.

    Returns:
        The exact completed sampling checkpoint, including on replay.

    Raises:
        ValueError: Inputs changed or the selection cannot be published.
    """
    if preview.blockers:
        raise StageUnavailableError(" ".join(preview.blockers))
    if preview.upstream != upstream:
        raise ValueError("Sampling preview changed. Preview the selected worlds again.")
    path = store.paths.runtime_directory / "build-sample" / preview.output_id / "active"
    with file_write_lock(path, what="sampling", timeout_s=1):
        work = _prepare(store, upstream, inputs)
        if work.preview != preview:
            raise ValueError("Sampling preview changed. Preview the selected worlds again.")
        if preview.checkpoint:
            return preview.checkpoint
        authored = None
        if work.generation:
            authored = batch.run(
                store, work.selection, work.generation, work.gateway, preview, transport
            )
        output = SampleResult(
            inputs=(upstream,),
            created_at=datetime.now(UTC),
            code_revision=work.producer,
            selection=work.selection,
            authored=authored,
        )
        return publish_result(store, BuildStage.SAMPLE, upstream, preview.output_id, output)


@dataclass(frozen=True)
class SampleStage:
    """Bind candidate selection to the stage protocol.

    Attributes:
        sample_input: Optional caller overrides for local candidate selection.
    """

    name: ClassVar[BuildStage] = BuildStage.SAMPLE
    purpose: ClassVar[str] = "Select candidates and prepare private tasks"
    sample_input: SampleInput | None = None

    def plan(
        self,
        store: ProjectStore,
        *,
        input_checkpoint: ArtifactInput | None = None,
        predecessor_scheduled: bool = False,
    ) -> StagePlan:
        """Resolve exact input or describe the missing or scheduled dependency."""
        inputs = self.sample_input or SampleInput()
        if input_checkpoint is None:
            blockers = ()
            if predecessor_scheduled:
                try:
                    batch.resolve_gateway(store, inputs)
                except ValueError as exc:
                    blockers = (str(exc),)
            else:
                blockers = (
                    "sample requires --input GROUND_CHECKPOINT. Run exp build ground first.",
                )
            return StagePlan(
                stage=self.name,
                purpose=self.purpose,
                prerequisite=BuildStage.GROUND,
                input_pending=predecessor_scheduled,
                estimated_cost_usd=None if inputs.needs_authoring else 0,
                blockers=blockers,
            )
        preview = plan_sample(store, input_checkpoint, self.sample_input or SampleInput())
        return SamplePlan(
            purpose=self.purpose,
            prerequisite=BuildStage.GROUND,
            input_checkpoint=input_checkpoint,
            preview=preview,
            blockers=preview.blockers,
            estimated_cost_usd=preview.estimated_cost_usd,
        )

    def execute(self, store: ProjectStore, plan: StagePlan) -> ArtifactInput:
        """Execute only the authorized preview of a completed grounding."""
        if not isinstance(plan, SamplePlan) or plan.input_checkpoint is None:
            raise ValueError("Sampling requires a saved grounding. Use --input GROUND_CHECKPOINT.")
        return execute_sample(
            store, plan.input_checkpoint, self.sample_input or SampleInput(), plan.preview
        )
