# Copyright (c) 2026 Experiential Labs. All rights reserved.
"""Differentiable SDPO loss, matching the CLaaS full-logit and top-k contracts."""

import math
from collections.abc import Callable, Mapping
from typing import Protocol

import torch
from pydantic import BaseModel, ConfigDict, Field

from exp.optimize.model.rl.config import Algorithm


class LossBackend(Protocol):
    """True vocabulary size comes from the pinned Megatron backend configuration."""

    vocab_size: int


class LossArgs(Protocol):
    """The Miles settings used by the loss extension."""

    backend: LossBackend
    rollout_temperature: float
    true_on_policy_mode: bool


def _tail(log_probs: torch.Tensor) -> torch.Tensor:
    """Append the same stable aggregate tail bucket used by CLaaS/veRL."""
    log_mass = log_probs.logsumexp(-1, keepdim=True).clamp(max=-1e-7)
    return torch.cat((log_probs, torch.log(-torch.expm1(log_mass))), dim=-1)


def token_divergence(
    student_logits: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    config: Algorithm,
    *,
    response_ids: torch.Tensor | None = None,
    old_log_probs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute one differentiable divergence per sampled response token.

    Teacher probabilities are normalized over the same true vocabulary, then
    detached. A top-k mode selects the student's support, retaining the remaining
    mass as one bucket when requested. The temperature is applied exactly once.
    """
    if student_logits.ndim != 2 or student_logits.shape != teacher_log_probs.shape:
        raise ValueError("Student and teacher must have matching [response, vocabulary] shapes")
    if not torch.isfinite(student_logits).all() or not torch.isfinite(teacher_log_probs).all():
        raise ValueError("Non-finite student logits or teacher probabilities")
    student = (student_logits.float() / config.temperature).log_softmax(-1)
    teacher = teacher_log_probs.detach().to(device=student.device, dtype=student.dtype)
    if not torch.allclose(teacher.logsumexp(-1), torch.zeros_like(teacher[:, 0]), atol=1e-4):
        raise ValueError("Teacher log probabilities must be normalized over the true vocabulary")
    sampled_logp = None
    if config.is_clip is not None:
        if response_ids is None or old_log_probs is None:
            raise ValueError(
                "Importance clipping requires exact response IDs and old log probabilities"
            )
        sampled_logp = student.gather(-1, response_ids.long().reshape(-1, 1)).squeeze(-1)
    if config.top_k is not None:
        if config.top_k >= student.shape[-1]:
            raise ValueError(
                "top_k must be smaller than the vocabulary; use null for full vocabulary"
            )
        indices = student.detach().topk(config.top_k, dim=-1).indices
        student, teacher = student.gather(-1, indices), teacher.gather(-1, indices)
        if config.add_tail:
            student, teacher = _tail(student), _tail(teacher)
        else:
            student = student - student.logsumexp(-1, keepdim=True)
            teacher = teacher - teacher.logsumexp(-1, keepdim=True)
    match config.alpha:
        case 0.0:
            terms = teacher.exp() * (teacher - student)
        case 1.0:
            terms = student.exp() * (student - teacher)
        case alpha:
            mixture = torch.logaddexp(student + math.log1p(-alpha), teacher + math.log(alpha))
            terms = (1 - alpha) * student.exp() * (student - mixture)
            terms = terms + alpha * teacher.exp() * (teacher - mixture)
    losses = terms.sum(-1)
    if sampled_logp is not None and old_log_probs is not None:
        if old_log_probs.shape != sampled_logp.shape:
            raise ValueError("Old log probabilities must align with sampled response positions")
        ratio = (sampled_logp - old_log_probs.to(sampled_logp)).detach().clamp(-20, 20).exp()
        losses = losses * ratio.clamp(max=config.is_clip)
    return losses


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
    from exp.optimize.model.rl.projection import chunked_divergence, response_bounds
    from exp.optimize.model.rl.runtime import TeacherMetadata, current_runtime, teacher_inputs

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
