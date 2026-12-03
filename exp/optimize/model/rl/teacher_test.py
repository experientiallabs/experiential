# Copyright (c) 2026 Experiential Labs. All rights reserved.
"""Teacher timing and full-state recovery checks using real adapter tensors."""

from pathlib import Path

import pytest
import torch

from exp.optimize.model.rl.teacher import TeacherState


@pytest.mark.parametrize("rate", [0.0, 0.01, 1.0])
def test_teacher_updates_and_restores(rate: float, tmp_path: Path) -> None:
    """Teacher rate is applied after the update, and recovery preserves the exact state."""
    parameter = torch.nn.Parameter(torch.tensor([2.0, 4.0]))
    parameters = {"lora_A": parameter}
    state = TeacherState(parameters, rate, "approved-config")
    with torch.no_grad():
        parameter.add_(2)
    state.update(parameters, 0)
    assert torch.allclose(state.weights["lora_A"], torch.tensor([2.0, 4.0]) + rate * 2)
    actor = parameter.detach().clone()
    substitutes = state.functional_parameters(parameters)
    assert torch.allclose(substitutes["lora_A"], state.weights["lora_A"])
    assert not substitutes["lora_A"].requires_grad
    assert torch.equal(parameter, actor)
    state.save(tmp_path, 0)
    resumed = TeacherState(parameters, rate, "approved-config")
    resumed.restore(tmp_path, 0)
    assert torch.equal(resumed.weights["lora_A"], state.weights["lora_A"])
    with pytest.raises(ValueError, match="exactly one"):
        resumed.update(parameters, 0)
    with pytest.raises(ValueError, match="configuration"):
        TeacherState(parameters, rate, "different-config").restore(tmp_path, 0)


@pytest.mark.parametrize("recompute", [False, True])
def test_functional_teacher_preserves_student_graph(recompute: bool) -> None:
    """Teacher scoring preserves student gradients and parameter identity."""
    from torch.utils.checkpoint import checkpoint

    class Model(torch.nn.Module):
        """A real trainable adapter with optional activation recomputation."""

        def __init__(self) -> None:
            """Create an adapter whose EMA will differ from the student."""
            super().__init__()
            self.adapter = torch.nn.Linear(3, 3)

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            """Exercise recomputation with the same parameter references as the optimizer."""
            return (
                checkpoint(self.adapter, value, use_reentrant=False)
                if recompute
                else self.adapter(value)
            )

    torch.manual_seed(5)
    model = Model()
    parameters = dict(model.named_parameters())
    teacher = TeacherState(parameters, 0.01, "config")
    with torch.no_grad():
        for parameter in parameters.values():
            parameter.add_(1)
    value = torch.ones(2, 3)
    model(value).square().mean().backward()
    expected = {}
    for name, parameter in parameters.items():
        assert parameter.grad is not None
        expected[name] = parameter.grad.clone()
    model.zero_grad(set_to_none=True)
    student = model(value)
    versions = {name: parameter._version for name, parameter in parameters.items()}
    with torch.no_grad():
        scored = torch.func.functional_call(
            model, teacher.functional_parameters(parameters), (value,)
        )
    assert not torch.equal(student, scored)
    student.square().mean().backward()
    for name, parameter in parameters.items():
        assert dict(model.named_parameters())[name] is parameter
        assert parameter._version == versions[name]
        torch.testing.assert_close(parameter.grad, expected[name])
