"""Per-token full-vocabulary and top-k feedback distillation divergence."""

import math

import torch

from exp.optimize.model.rl.config import Algorithm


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
