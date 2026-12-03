# Copyright (c) 2026 Experiential Labs. All rights reserved.
"""Differentiable SDPO loss, matching the CLaaS full-logit and top-k contracts."""

from collections.abc import Callable, Mapping
from typing import Protocol

import torch
from pydantic import BaseModel, ConfigDict, Field

from exp.optimize.model.rl.divergence import token_divergence as token_divergence
from exp.optimize.model.rl.projection import chunked_divergence, response_bounds
from exp.optimize.model.rl.runtime import TeacherMetadata, current_runtime, teacher_inputs


class LossBackend(Protocol):
    """True vocabulary size comes from the pinned Megatron backend configuration."""

    vocab_size: int


class LossArgs(Protocol):
    """The Miles settings used by the loss extension."""

    backend: LossBackend
    rollout_temperature: float
    true_on_policy_mode: bool


class LossBatch(BaseModel):
    """Validate the native transport boundary before the teacher uses any token IDs.

    Attributes:
        unconcat_tokens: Per-sequence concatenated prompt and response IDs.
        response_lengths: Number of continuation tokens for each sequence.
        target_tokens: Privileged teacher prefix IDs by sequence.
        rollout_log_probs: Behavior-policy log probabilities aligned with each response.
    """

    model_config = ConfigDict(extra="ignore", arbitrary_types_allowed=True)
    unconcat_tokens: list[torch.Tensor] = Field(min_length=1, max_length=1)
    response_lengths: list[int] = Field(min_length=1, max_length=1)
    target_tokens: list[list[int]] = Field(min_length=1, max_length=1)
    rollout_log_probs: list[torch.Tensor] = Field(min_length=1, max_length=1)


def loss_function(
    args: LossArgs,
    batch: Mapping[str, object],
    hidden_states: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Distill the privileged EMA teacher onto exact student response positions."""

    if args.true_on_policy_mode:
        raise ValueError("SDPO applies its own temperature; true_on_policy_mode must be disabled")
    runtime = current_runtime()
    fields = LossBatch.model_validate(batch)
    tokens, lengths, prompts, old = (
        fields.unconcat_tokens,
        fields.response_lengths,
        fields.target_tokens,
        fields.rollout_log_probs,
    )
    if hidden_states.ndim != 3 or hidden_states.shape[0] != 1:
        raise ValueError("SDPO requires the native output hook's [1, sequence, hidden] states")
    sequence, length = tokens[0], lengths[0]
    metadata = TeacherMetadata(
        teacher_prompt_ids=prompts[0], response_ids=sequence[-length:].tolist()
    )
    privileged = teacher_inputs([sequence], [length], [metadata], runtime.config)[0]
    teacher = runtime.score_teacher(privileged, length)
    if runtime.project is None:
        raise RuntimeError("Native output hook did not provide the frozen head")
    start, end = response_bounds(sequence.numel(), length)
    result = chunked_divergence(
        hidden_states[0, start:end],
        teacher,
        runtime.project,
        runtime.config.algorithm,
        response_ids=sequence[-length:],
        old_log_probs=old[0],
    )
    loss = sum_of_sample_mean(result.losses)
    metrics = {"loss": loss.detach(), "sdpo/jsd": loss.detach()}
    metrics.update(
        {f"sdpo/{key}": sum_of_sample_mean(value).detach() for key, value in result.metrics.items()}
    )
    return loss, metrics
