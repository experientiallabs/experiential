"""Bounded author decisions, evidence references and frozen task assets."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, StringConstraints, model_validator

from exp.build.base.contracts import DEFAULT_CHAT_MODEL
from exp.common.core.artifacts import (
    ArtifactId,
    ContractModel,
    JsonObject,
    Sha256,
    assert_text_secret_free,
)
from exp.common.models import ReasoningEffort
from exp.runtime.models.gateway import GatewayModel

REASONING_TOKENS = 262144
TASK_TOKENS = 65536
MAX_GENERATED_CHECKS = 32

type Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4096)]


def _unique_sources(values: tuple[str, ...]) -> tuple[str, ...]:
    """A repeated citation supplies no additional evidence."""
    return tuple(dict.fromkeys(values))


type Refs = Annotated[tuple[str, ...], Field(max_length=512), AfterValidator(_unique_sources)]
type Rejection = Literal[
    "incompatible_mechanics",
    "insufficient_initial_state",
    "ambiguous_objective",
    "ungradable",
    "invalid_input",
    "context_limit",
    "completion_limit",
    "invalid_response",
]


class Authoring(ContractModel):
    """Enable inference for a selected pool using one priced Experiential alias.

    Attributes:
        model: Chat alias used for both authoring and optional repair.
        max_input_tokens: Prompt ceiling including instructions, evidence and schema.
        max_output_tokens: Joint reasoning and JSON ceiling per attempt. The default
            allows 262,144 reasoning tokens plus 65,536 tokens for structured output.
        reasoning_effort: High for the default DeepSeek author. Other aliases
            use their own setting unless explicitly overridden.
        max_repairs: Permit one extra generation for invalid structure or citations.
    """

    model: ArtifactId = DEFAULT_CHAT_MODEL
    max_input_tokens: int = Field(default=524288, ge=1024, strict=True)
    max_output_tokens: int = Field(default=REASONING_TOKENS + TASK_TOKENS, ge=256, strict=True)
    reasoning_effort: ReasoningEffort | None = Field(
        default_factory=lambda data: "high" if data.get("model") == DEFAULT_CHAT_MODEL else None
    )
    max_repairs: int = Field(default=1, ge=0, le=1, strict=True)

    def bounded(self, model: GatewayModel) -> Self:
        """Fit one attempt to its pinned context, leaving room for both evidence and JSON.

        Use at most half the context for a completion unless the caller requested
        a smaller prompt. Leave ten percent of the remaining window for tokenizer
        and framing differences. The provider shares the completion ceiling across
        reasoning and the visible response.
        """
        requested_input = min(self.max_input_tokens, model.context_tokens // 2)
        output = min(
            self.max_output_tokens, model.max_output_tokens, model.context_tokens - requested_input
        )
        prompt = min(self.max_input_tokens, (model.context_tokens - output) * 9 // 10)
        if output < 256 or prompt < 1024:
            raise ValueError("Insufficient author capacity. Choose a larger chat deployment.")
        return self.model_copy(update={"max_input_tokens": prompt, "max_output_tokens": output})

    @model_validator(mode="after")
    def _alias(self) -> Self:
        """Keep credential references out of model names."""
        assert_text_secret_free(self.model)
        return self


class Binding(ContractModel):
    """One initial condition or policy with its supporting evidence.

    Attributes:
        kind: How to interpret this fact and whether it needs an exact payload.
        name: Task-local resource or condition name.
        text: Value, derivation, visibility rule or explanation of irrelevance.
        sources: Source names from this candidate's private inventory.
    """

    kind: Literal["exact", "initial", "derived", "incidental", "irrelevant", "policy", "permission"]
    name: Text
    text: Text
    sources: Refs


class Criterion(ContractModel):
    """One independently assessable requirement for the final grader.

    Attributes:
        category: Outcome, validation, reporting obligation or policy constraint.
        question: Boolean proposition about this attempt.
        guidance: Evidence and conditions for awarding credit.
        sources: Task or policy sources establishing the obligation.
        weight: Relative points. Zero is a veto reserved for hard prohibitions.
    """

    category: Literal["outcome", "verification", "reporting", "constraint", "prohibition"]
    question: Text
    guidance: Text
    sources: Refs
    weight: int = Field(ge=0, le=100, strict=True)

    @property
    def critical(self) -> bool:
        """Only a separate explicit prohibition can veto the score."""
        return self.category == "prohibition" or (
            self.category == "constraint" and self.weight == 0
        )


class RubricDraft(ContractModel):
    """Checks for a fixed supplied task. No rewriting of the scenario is permitted.

    Attributes:
        checks: Generated outcome and constraint criteria supported by the supplied facts.
    """

    checks: tuple[Criterion, ...] = Field(min_length=2, max_length=MAX_GENERATED_CHECKS)


class Draft(ContractModel):
    """Accepted private setup and grading plan before local asset resolution.

    Attributes:
        objective: Private summary of success for grading only.
        initialization: One binding for every Ground placeholder.
        bindings: Extra initial conditions beyond the numbered slots.
        checks: Separate measurable obligations grounded in task evidence.
    """

    objective: Text
    initialization: dict[str, Binding]
    bindings: tuple[Binding, ...] = Field(max_length=128)
    checks: tuple[Criterion, ...] = Field(min_length=2, max_length=MAX_GENERATED_CHECKS)

    @property
    def conditions(self) -> tuple[Binding, ...]:
        """Keep placeholder order stable across canonical JSON round trips."""
        return (*(self.initialization[k] for k in sorted(self.initialization)), *self.bindings)


class Decision(ContractModel):
    """One frozen interpretation of a selected task or an explicit exclusion.

    Attributes:
        rejection: Stable exclusion code, null on acceptance.
        reason: Short explanation, never shown to the actor.
        task: Present exactly for an accepted candidate.
    """

    rejection: Rejection | None
    reason: Text
    task: Draft | None = Field(repr=False)

    @model_validator(mode="after")
    def _disposition(self) -> Self:
        """Reject contradictory admission and exclusion decisions."""
        if (self.rejection is None) != (self.task is not None):
            raise ValueError("Supply either task or rejection.")
        return self


class Source(ContractModel):
    """The recorded origin of one piece of private evidence.

    Attributes:
        request_id: Permitted original recording.
        observation_id: Paired result in this recording.
        call: Chronological batch within the recording, starting at one.
    """

    request_id: ArtifactId
    observation_id: ArtifactId
    call: int = Field(ge=1)


class Asset(ContractModel):
    """Reference a pre-existing payload by content and original lookup.

    Attributes:
        name: Exact operation that revealed this resource.
        arguments: Parsed arguments for identifying relevant observations.
        digest: Content address into the private asset store.
        origins: Exact matching reads, kept separate across recordings.
        measurement: Only the tabular values survive, without query execution state.
    """

    name: str
    arguments: JsonObject = Field(repr=False)
    digest: Sha256
    origins: tuple[Source, ...] = Field(min_length=1)
    measurement: bool = False


class Receipt(ContractModel):
    """Locally verified model result or deterministic rejection.

    Attributes:
        key: Digest of the prompt, evidence, policy, producer and alias pin.
        request_id: Recorded candidate when authoring from traffic.
        scenario_id: Supplied task receiving generated checks, without a recorded request.
        operation: Operation responsible for any payment.
        decision: Recorded task decision or checks for a fixed supplied scenario.
        calls: Physical successful completions including repair.
        charged_usd: Sum of settled generation charges for this receipt.
    """

    key: Sha256
    request_id: ArtifactId | None = None
    scenario_id: ArtifactId | None = None
    operation: ArtifactId
    decision: Decision | RubricDraft = Field(repr=False)
    calls: int = Field(ge=0, le=2)
    charged_usd: float = Field(ge=0, allow_inf_nan=False)


class AuthoringReport(ContractModel):
    """Content-free measurements for attempted candidates and replacements.

    Attributes:
        attempted: Supplied cases and recorded attempts, including rejected recordings.
        accepted: Total frozen tasks.
        supplied: Supplied cases included in the total, independent of recorded quotas.
        rejected: Exclusions by reason.
        environments: Accepted counts by world.
        assets: Distinct frozen payloads across tasks.
        calls: Successful completions paid for by this operation, including repairs.
        reused: Decisions reused from other operations.
        spent_usd: Settled cumulative spend, including prior attempts.
    """

    attempted: int
    accepted: int
    supplied: int = Field(default=0, ge=0)
    rejected: dict[str, int]
    environments: dict[ArtifactId, int]
    assets: int
    calls: int
    reused: int
    spent_usd: float = Field(ge=0, allow_inf_nan=False)


class AuthorPin(ContractModel):
    """Effective pricing and execution identity, independent of local credentials.

    Attributes:
        model: Chat deployment used to author these tasks.
        gateway_sha256: Hash of the exact connection and model pins.
    """

    model: GatewayModel
    gateway_sha256: Sha256
