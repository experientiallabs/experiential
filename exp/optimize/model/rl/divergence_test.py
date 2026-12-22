# Copyright (c) 2026 Experiential Labs. All rights reserved.
"""Numerical, gradient, and synthetic optimizer coverage of the native loss."""

import json
from pathlib import Path

import pytest
import torch

from exp.optimize.model.rl.config import Algorithm
from exp.optimize.model.rl.divergence import token_divergence


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("top_k", [None, 3])
def test_equal_distributions_have_zero_loss_and_gradient(alpha: float, top_k: int | None) -> None:
    """Distribution matching is a stationary point for every supported divergence."""
    torch.manual_seed(1)
    student = torch.randn(4, 7, requires_grad=True)
    teacher = (student.detach() / 0.7).log_softmax(-1).requires_grad_()
    loss = token_divergence(student, teacher, Algorithm(alpha=alpha, top_k=top_k)).mean()
    loss.backward()
    assert abs(loss.item()) < 1e-6
    assert student.grad is not None and student.grad.abs().max() < 1e-6
    assert teacher.grad is None


def test_loss_moves_student_toward_teacher() -> None:
    """A real optimizer update improves agreement on fixed synthetic teacher probabilities."""
    student = torch.nn.Parameter(torch.tensor([[2.0, -1.0, 0.0]]))
    teacher = torch.tensor([[-2.0, 3.0, 0.0]]).log_softmax(-1)
    config = Algorithm(temperature=1)
    optimizer = torch.optim.AdamW([student], lr=0.1)
    before = token_divergence(student, teacher, config).item()
    for _ in range(8):
        optimizer.zero_grad()
        token_divergence(student, teacher, config).mean().backward()
        optimizer.step()
    assert token_divergence(student, teacher, config).item() < before
    assert torch.isfinite(student).all()


def test_full_vocabulary_is_not_top_k_forward_kl() -> None:
    """The proposed full-JSD objective must not silently become a different PR's loss."""
    student = torch.tensor([[0.0, -1.0, -2.0, -3.0]], requires_grad=True)
    teacher = torch.tensor([[-3.0, -2.0, -1.0, 0.0]]).log_softmax(-1)
    jsd = token_divergence(student, teacher, Algorithm(temperature=1)).item()
    forward = token_divergence(student, teacher, Algorithm(temperature=1, alpha=0)).item()
    top_k = token_divergence(student, teacher, Algorithm(temperature=1, top_k=1)).item()
    assert 0 < jsd < 0.693148
    assert jsd != pytest.approx(forward)
    assert jsd != pytest.approx(top_k)


def test_importance_ratio_is_detached_and_clipped() -> None:
    """Importance weighting rescales the divergence gradient without a second policy term."""
    logits = torch.tensor([[2.0, 1.0, 0.0]], requires_grad=True)
    teacher = torch.tensor([[0.0, 1.0, 2.0]]).log_softmax(-1)
    unweighted = token_divergence(logits, teacher, Algorithm(temperature=1)).sum()
    (base_gradient,) = torch.autograd.grad(unweighted, logits)
    weighted = token_divergence(
        logits,
        teacher,
        Algorithm(temperature=1, is_clip=2),
        response_ids=torch.tensor([0]),
        old_log_probs=torch.tensor([-5.0]),
    )
    weighted.sum().backward()
    assert logits.grad is not None
    assert torch.allclose(logits.grad, 2 * base_gradient)


def test_invalid_teacher_distribution_fails() -> None:
    """Unnormalized scores cannot masquerade as a full-vocabulary teacher."""
    with pytest.raises(ValueError, match="normalized"):
        token_divergence(torch.zeros(1, 3), torch.zeros(1, 3), Algorithm())


def test_reference_loss_and_gradients() -> None:
    """Match CLaaS across KL endpoints, JSD, top-k tail, clipping, and masked tokens."""
    fixture = json.loads((Path(__file__).parent / "fixtures/claas-loss-golden.json").read_text())
    teacher = (torch.tensor(fixture["teacher_logits"]) / fixture["temperature"]).log_softmax(-1)
    mask = torch.tensor(fixture["mask"])
    for case in fixture["cases"]:
        student = torch.tensor(fixture["student_logits"], requires_grad=True)
        config = Algorithm(
            alpha=case["alpha"],
            top_k=case["top_k"],
            is_clip=case["is_clip"],
            temperature=fixture["temperature"],
        )
        tokens = token_divergence(
            student,
            teacher,
            config,
            response_ids=torch.tensor(fixture["response_ids"]),
            old_log_probs=torch.tensor(fixture["old_log_probs"]),
        )
        loss = (tokens * mask).sum() / mask.sum()
        loss.backward()
        assert torch.allclose(loss, torch.tensor(case["loss"]), atol=2e-7, rtol=2e-6)
        assert student.grad is not None
        assert torch.allclose(student.grad, torch.tensor(case["gradient"]), atol=2e-7, rtol=2e-5)
        assert student.grad[1].abs().sum() == 0
