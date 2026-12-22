# Copyright (c) 2026 Experiential Labs. All rights reserved.
"""Check exact objective, causal alignment, and retained-memory bounds on CPU."""

from types import SimpleNamespace

import pytest
import torch

from exp.optimize.model.rl.config import Algorithm
from exp.optimize.model.rl.loss import token_divergence
from exp.optimize.model.rl.projection import (
    chunked_divergence,
    hidden_output,
    make_projector,
)


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_chunked_loss_and_hidden_gradients_match(alpha: float, dtype: torch.dtype) -> None:
    """Chunking preserves all-token full-vocabulary loss and student gradients."""
    torch.manual_seed(128)
    head = torch.randn(71, 13, dtype=dtype) / 4
    student = torch.randn(19, 13, dtype=dtype, requires_grad=True)
    teacher = torch.randn_like(student)
    reference = student.detach().clone().requires_grad_()
    config = Algorithm(alpha=alpha, projection_chunk_size=4)

    def project(hidden: torch.Tensor) -> torch.Tensor:
        """Represent a fixed language-model head with a small vocabulary."""
        return hidden @ head.T

    expected = token_divergence(
        project(reference), (project(teacher).float() / config.temperature).log_softmax(-1), config
    )
    actual = chunked_divergence(
        student,
        teacher,
        project,
        config,
        response_ids=torch.arange(19),
        old_log_probs=torch.zeros(19),
    ).losses
    torch.testing.assert_close(actual, expected)
    actual.mean().backward()
    expected.mean().backward()
    torch.testing.assert_close(student.grad, reference.grad)
    assert teacher.grad is None


def test_saved_autograd_tensors_exclude_vocabulary_graph() -> None:
    """Long responses retain hidden states, not one vocabulary graph per chunk."""
    student = torch.randn(257, 11, requires_grad=True)
    teacher = torch.randn_like(student)
    head = torch.randn(503, 11)
    shapes: list[tuple[int, ...]] = []

    def record(tensor: torch.Tensor) -> torch.Tensor:
        """Record tensors retained by autograd without changing their values."""
        shapes.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda value: value):
        loss = chunked_divergence(
            student,
            teacher,
            lambda value: value @ head.T,
            Algorithm(projection_chunk_size=16),
            response_ids=torch.ones(257, dtype=torch.long),
            old_log_probs=torch.zeros(257),
        )
    assert shapes
    assert all(503 not in shape for shape in shapes)
    assert all(not shape or shape[0] <= 16 for shape in shapes)
    loss.losses.mean().backward()
    assert student.grad is not None
    assert torch.isfinite(student.grad).all()


class FrozenHead(torch.nn.Module):
    """Exercise the native head's separate tied-weight argument and output layout."""

    def forward(
        self,
        hidden: torch.Tensor,
        *,
        weight: torch.Tensor,
        runtime_gather_output: bool | None,
    ) -> tuple[torch.Tensor, None]:
        """Project through the supplied frozen embedding matrix."""
        assert runtime_gather_output is None
        return hidden @ weight.T, None


def test_frozen_tied_head_projection_and_scaling() -> None:
    """Use native head scaling and ignore padded vocabulary entries."""
    states = torch.randn(8, 5, requires_grad=True)
    weight = torch.randn(11, 5)
    project = make_projector(
        FrozenHead(),
        weight,
        None,
        lambda logits: logits * 0.3,
        SimpleNamespace(use_mup=True, mtp_num_layers=0),
        7,
    )
    torch.testing.assert_close(project(states), (states @ weight.T)[:, :7] * 0.3)


def test_teacher_processor_bypasses_head_and_requires_bf16() -> None:
    """No teacher vocabulary projection occurs before detached hidden-state caching."""
    hidden = torch.randn(9, 1, 5, dtype=torch.bfloat16)
    kwargs = {
        "output_layer": FrozenHead(),
        "output_weight": torch.randn(7, 5),
        "config": SimpleNamespace(use_mup=False, mtp_num_layers=0),
    }
    torch.testing.assert_close(
        hidden_output(hidden_states=hidden, **kwargs), hidden.transpose(0, 1)
    )
    with pytest.raises(ValueError, match="BF16"):
        hidden_output(hidden_states=hidden.float(), **kwargs)
    kwargs["config"].mtp_num_layers = 1
    with pytest.raises(ValueError, match="MTP"):
        hidden_output(hidden_states=hidden, **kwargs)
