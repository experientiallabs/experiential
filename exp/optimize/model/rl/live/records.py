"""Immutable replay records for a single request and sampled policy revision."""

from typing import Annotated, Literal, NotRequired, TypedDict

from pydantic import BaseModel, ConfigDict, Field, model_validator

from exp.common.core.artifacts import JsonObject
from exp.optimize.model.rl.dapo import Token


class ChatRequest(TypedDict):
    """Normalized fields read by the live endpoint; supported OpenAI options pass through.

    Attributes:
        model: Configured serving alias.
        messages: Original text and function-call history.
        tools: Optional function definitions for generation and teacher rendering.
        max_tokens: Normalized output-token limit.
        chat_template_kwargs: Pinned template options for this policy.
    """

    model: str
    messages: list[JsonObject]
    tools: NotRequired[list[JsonObject]]
    max_tokens: int
    chat_template_kwargs: dict[str, bool]


class Experience(BaseModel):
    """One completed, single-policy TITO request.

    Attributes:
        messages: Original OpenAI messages used to render the privileged teacher view.
        tools: Function definitions that were available to the model.
        response: Original generated response text including tool calls and reasoning.
        prompt_ids: Exact input sequence consumed by the engine.
        response_ids: Unmodified continuation including any stop tokens.
        logprobs: Behavior log probability for each continuation position.
        loss_mask: One for a sampled token, zero for unsampled positions.
        policy_step: Successful training steps already served at generation.
        engine_version: Actual version in the engine's decode metadata.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)
    messages: list[JsonObject] = Field(min_length=1)
    tools: list[JsonObject] = Field(default_factory=list)
    response: str
    prompt_ids: list[Token] = Field(min_length=1)
    response_ids: list[Token] = Field(min_length=1)
    logprobs: list[Annotated[float, Field(le=0)]]
    loss_mask: list[Literal[0, 1]]
    policy_step: int = Field(ge=0)
    engine_version: int = Field(ge=0)

    @model_validator(mode="after")
    def check_alignment(self) -> "Experience":
        """Require the log probability and training mask for every sampled response ID."""
        if len(self.response_ids) != len(self.logprobs) or len(self.logprobs) != len(
            self.loss_mask
        ):
            raise ValueError("TITO tokens, probabilities and loss mask must align")
        if not any(self.loss_mask):
            raise ValueError("The request has no sampled token")
        return self


class ReplaySample(BaseModel):
    """Training-only data frozen at selection so request eviction cannot affect recovery.

    Attributes:
        observation_id: Unique feedback observation selected.
        request_id: Owning model request.
        prompt_ids: Exact student prompt tokens.
        response_ids: Exact sampled continuation.
        logprobs: Per-position sampling probabilities in log space.
        loss_mask: Per-position training ownership.
        teacher_ids: Privileged teacher prompt rendered using the pinned tokenizer.
        policy_step: Served policy step at collection.
        engine_version: Original engine weight version.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    observation_id: str
    request_id: str
    prompt_ids: list[int]
    response_ids: list[int]
    logprobs: list[float]
    loss_mask: list[Literal[0, 1]]
    teacher_ids: list[int]
    policy_step: int
    engine_version: int
