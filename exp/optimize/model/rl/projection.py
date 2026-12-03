# Copyright (c) 2026 Experiential Labs. All rights reserved.
"""Exact full-vocabulary SDPO without retaining response-by-vocabulary tensors."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import torch
from torch.utils.checkpoint import checkpoint

from exp.optimize.model.rl.config import Algorithm
from exp.optimize.model.rl.divergence import token_divergence


class ProjectionConfig(Protocol):
    """Megatron settings that affect the frozen vocabulary projection."""

    use_mup: bool
    mtp_num_layers: int | None


@dataclass(frozen=True)
class ProjectionResult:
    """Response-aligned losses and detached diagnostic vectors.

    Attributes:
        losses: Differentiable loss per sampled response position.
        metrics: Detached per-position diagnostic tensors.
    """

    losses: torch.Tensor
    metrics: dict[str, torch.Tensor]


def response_bounds(total_length: int, response_length: int) -> tuple[int, int]:
    """Select hidden states predicting every sampled token, including EOS."""
    if response_length <= 0 or total_length <= response_length:
        raise ValueError("SDPO requires a nonempty prompt and response")
    return total_length - response_length - 1, total_length - 1


def _validate_head(
    hidden_states: torch.Tensor,
    output_layer: torch.nn.Module,
    output_weight: torch.Tensor | None,
    config: ProjectionConfig,
) -> None:
    """Refuse paths where cached teacher states no longer represent the same head."""
    if hidden_states.ndim != 3 or hidden_states.shape[1] != 1:
        raise ValueError("SDPO output processing requires [sequence, 1, hidden] states")
    if config.mtp_num_layers:
        raise ValueError("SDPO output processing does not support MTP")
    if any(value.requires_grad for value in output_layer.parameters()) or (
        output_weight is not None and output_weight.requires_grad
    ):
        raise ValueError("SDPO hidden-state caching requires a frozen output head")


def hidden_output(
    *,
    hidden_states: torch.Tensor,
    output_layer: torch.nn.Module,
    output_weight: torch.Tensor | None,
    config: ProjectionConfig,
    **unused: object,
) -> torch.Tensor:
    """Bypass vocabulary projection after Megatron's final decoder normalization."""
    del unused
    _validate_head(hidden_states, output_layer, output_weight, config)
    if hidden_states.dtype != torch.bfloat16:
        raise ValueError("The approved SDPO teacher cache requires BF16 hidden states")
    return hidden_states.transpose(0, 1).contiguous()


def chunked_divergence(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    project: Callable[[torch.Tensor], torch.Tensor],
    config: Algorithm,
    *,
    response_ids: torch.Tensor,
    old_log_probs: torch.Tensor | None = None,
) -> ProjectionResult:
    """Recompute each projection and divergence during backward to bound memory.

    The teacher cache stays on CPU. Both vocabulary projections and the JSD
    graph live inside a non-reentrant checkpoint, so backward retains hidden
    states rather than full-vocabulary probabilities across the response.
    """
    if student_hidden.ndim != 2 or student_hidden.shape != teacher_hidden.shape:
        raise ValueError("Student and teacher must have matching [response, hidden] shapes")
    if teacher_hidden.device.type != "cpu" or teacher_hidden.requires_grad:
        raise ValueError("Teacher hidden states must be detached and cached on CPU")
    if response_ids.numel() != student_hidden.shape[0] or (
        old_log_probs is not None and old_log_probs.numel() != student_hidden.shape[0]
    ):
        raise ValueError("SDPO response metadata must align with hidden states")

    def chunk_loss(
        student: torch.Tensor,
        teacher: torch.Tensor,
        ids: torch.Tensor,
        old: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project only this chunk, including on checkpoint recomputation."""
        with torch.no_grad():
            teacher_logits = project(teacher.to(device=student.device, dtype=student.dtype))
            teacher_log_probs = (teacher_logits.float() / config.temperature).log_softmax(-1)
        logits = project(student)
        losses = token_divergence(
            logits, teacher_log_probs, config, response_ids=ids, old_log_probs=old
        )
        with torch.no_grad():
            logp = (logits.float() / config.temperature).log_softmax(-1)
            selected = logp.gather(-1, ids.long()[:, None]).squeeze(-1)
            teacher_selected = teacher_log_probs.gather(-1, ids.long()[:, None]).squeeze(-1)
            if old is None:
                raise ValueError("SDPO diagnostics require behavior-policy log probabilities")
            gap = selected - old.to(selected)
            ratio = gap.clamp(-20, 20).exp()
            stats = torch.stack(
                (
                    -(logp.exp() * logp).sum(-1),
                    teacher_selected - selected,
                    gap,
                    ratio,
                    (ratio > config.is_clip).float() if config.is_clip else torch.zeros_like(ratio),
                )
            )
        return losses, stats

    losses, statistics = [], []
    for start in range(0, student_hidden.shape[0], config.projection_chunk_size):
        end = start + config.projection_chunk_size
        loss, stats = checkpoint(
            chunk_loss,
            student_hidden[start:end],
            teacher_hidden[start:end],
            response_ids[start:end],
            old_log_probs[start:end] if old_log_probs is not None else None,
            use_reentrant=False,
        )
        losses.append(loss)
        statistics.append(stats)
    names = (
        "entropy",
        "teacher_student_log_ratio",
        "student_behavior_log_ratio",
        "importance_ratio",
        "importance_clip_fraction",
    )
    return ProjectionResult(
        torch.cat(losses), dict(zip(names, torch.cat(statistics, dim=1), strict=True))
    )


def make_projector(
    output_layer: torch.nn.Module,
    output_weight: torch.Tensor | None,
    runtime_gather_output: bool | None,
    scale_logits: Callable[[torch.Tensor], torch.Tensor],
    config: ProjectionConfig,
    vocab_size: int,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Preserve the frozen native head, tied weights, true vocabulary, and MuP scaling."""

    def project(states: torch.Tensor) -> torch.Tensor:
        """Project only a bounded response chunk, including during backward recomputation."""
        logits, _ = output_layer(
            states.unsqueeze(1), weight=output_weight, runtime_gather_output=runtime_gather_output
        )
        if config.use_mup:
            logits = scale_logits(logits)
        return logits[:, 0, :vocab_size]

    return project
