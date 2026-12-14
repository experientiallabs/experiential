"""Typed stage plans and immutable checkpoint envelopes for environment builds."""

from enum import StrEnum
from typing import Literal

from pydantic import Field, model_validator

from exp.common.core.artifacts import (
    ArtifactEnvelope,
    ArtifactInput,
    ContractModel,
    sorted_unique_inputs,
)
from exp.optimize.build.prepare_contracts import PreparePreview


class BuildStage(StrEnum):
    """The ordered stages of a trace-to-environment build."""

    PREPARE = "prepare"
    ANALYZE = "analyze"
    GROUND = "ground"
    SAMPLE = "sample"
    EXPORT = "export"


class StagePlan(ContractModel):
    """A provider-free preview of one stage, including unavailable work.

    Attributes:
        stage: Stage whose work is described.
        purpose: User-facing description of its output.
        prerequisite: Stage supplying its input, or None for trace preparation.
        input_checkpoint: Exact saved upstream checkpoint when explicitly supplied.
        input_pending: Whether an earlier scheduled stage will supply the input during run.
        estimated_cost_usd: Estimated new provider spend, or None when unavailable.
        prepare: Parsed local inventory for prepare, absent for other stages.
        blockers: Reasons execution cannot start. An unavailable stage always supplies one.
    """

    stage: BuildStage
    purpose: str
    prerequisite: BuildStage | None
    input_checkpoint: ArtifactInput | None = None
    input_pending: bool = False
    estimated_cost_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    blockers: tuple[str, ...] = ()
    prepare: PreparePreview | None = None

    @model_validator(mode="after")
    def require_coherent_input(self) -> "StagePlan":
        """A pending dependency names a predecessor and cannot also be a saved checkpoint."""
        if self.input_pending and (self.prerequisite is None or self.input_checkpoint is not None):
            raise ValueError("pending stage inputs require a predecessor without a checkpoint")
        return self


class BuildPlan(ContractModel):
    """The selected stage previews in execution order.

    Attributes:
        project: Validated local project identifier.
        stages: One selected stage or the complete ordered pipeline.
    """

    project: str
    stages: tuple[StagePlan, ...]


class StageCheckpoint(ArtifactEnvelope):
    """A completed stage's output and exact upstream checkpoint.

    Attributes:
        schema_version: Checkpoint schema, fixed at one.
        stage: Stage that produced the saved output.
        upstream: Exact predecessor checkpoint, absent only for prepare.
        output: Exact stage output artifact, distinct from checkpoint artifacts.
            Its domain schema belongs to that stage.
    """

    schema_version: Literal[1] = 1
    stage: BuildStage
    upstream: ArtifactInput | None = None
    output: ArtifactInput

    @model_validator(mode="after")
    def require_exact_inputs(self) -> "StageCheckpoint":
        """Bind the checkpoint to its output and, for downstream stages, its predecessor."""
        if (self.stage == BuildStage.PREPARE) != (self.upstream is None):
            raise ValueError("only prepare checkpoints omit an upstream checkpoint")
        if self.upstream is not None and self.output.artifact_id == self.upstream.artifact_id:
            raise ValueError("stage output must be distinct from its upstream checkpoint")
        expected = (
            (self.output,)
            if self.upstream is None
            else sorted_unique_inputs(self.upstream, self.output)
        )
        if self.inputs != expected:
            raise ValueError("checkpoint inputs must bind its upstream checkpoint and output")
        return self
