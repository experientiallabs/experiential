# Copyright (c) 2026 Experiential Labs. All rights reserved.
"""Current-policy, frozen, and EMA teachers that share the actor's frozen base."""

from collections.abc import Mapping, Sequence
from io import BytesIO
from pathlib import Path

import torch

from exp.common.core.files import write_bytes_atomic


def trainable_parameters(models: Sequence[torch.nn.Module]) -> dict[str, torch.nn.Parameter]:
    """Identify the LoRA tensors whose values may differ between actor and teacher."""
    parameters = {
        f"{index}.{name}": parameter
        for index, model in enumerate(models)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    if not parameters:
        raise ValueError("SDPO requires nonempty trainable adapter parameters")
    return parameters


class TeacherState:
    """Own teacher adapter state and its exact optimizer-step/checkpoint identity."""

    def __init__(
        self, parameters: Mapping[str, torch.nn.Parameter], rate: float, digest: str
    ) -> None:
        """Initialize the teacher from the unmodified starting student."""
        self.rate = rate
        self.digest = digest
        self.completed_rollout_id = -1
        self.weights = {
            name: parameter.detach().float().cpu().clone() for name, parameter in parameters.items()
        }

    def _validate_parameters(self, parameters: Mapping[str, torch.nn.Parameter]) -> None:
        """Refuse a teacher snapshot belonging to another adapter layout."""
        if parameters.keys() != self.weights.keys():
            raise ValueError("Teacher and student adapter parameter names differ")
        if any(parameters[name].shape != value.shape for name, value in self.weights.items()):
            raise ValueError("Teacher and student adapter shapes differ")

    def functional_parameters(
        self, parameters: Mapping[str, torch.nn.Parameter]
    ) -> dict[str, torch.Tensor]:
        """Return detached substitutes without writing into the live student's tensors.

        ``torch.func.functional_call`` installs these tensor objects for the teacher
        forward only. Student autograd version counters and optimizer references
        remain intact, including when activation checkpointing recomputes the student.
        """
        self._validate_parameters(parameters)
        return {name: self.weights[name].to(value).clone() for name, value in parameters.items()}

    def update(self, parameters: Mapping[str, torch.nn.Parameter], rollout_id: int) -> None:
        """Advance once after a successful optimizer update, never after a retry."""
        self._validate_parameters(parameters)
        if rollout_id != self.completed_rollout_id + 1:
            raise ValueError("Teacher updates must advance exactly one fresh rollout at a time")
        for name, value in parameters.items():
            self.weights[name].lerp_(value.detach().float().cpu(), self.rate)
        self.completed_rollout_id = rollout_id

    def save(self, directory: Path, rollout_id: int) -> None:
        """Publish teacher state atomically after the native Miles checkpoint completes."""
        if rollout_id != self.completed_rollout_id:
            raise ValueError("Checkpoint and teacher optimizer-step identities differ")
        directory.mkdir(parents=True, exist_ok=True)
        buffer = BytesIO()
        torch.save(
            {
                "config_sha256": self.digest,
                "completed_rollout_id": rollout_id,
                "teacher_update_rate": self.rate,
                "weights": self.weights,
            },
            buffer,
        )
        write_bytes_atomic(directory / "sdpo.pt", buffer.getvalue())

    def restore(self, directory: Path, expected_rollout_id: int) -> None:
        """Load only tensor/primitive state and require the exact configuration and step."""
        payload = torch.load(directory / "sdpo.pt", map_location="cpu", weights_only=True)
        if payload["config_sha256"] != self.digest or payload["teacher_update_rate"] != self.rate:
            raise ValueError("Resume configuration differs from the checkpoint")
        if payload["completed_rollout_id"] != expected_rollout_id:
            raise ValueError("Actor and teacher checkpoint steps differ")
        weights = payload["weights"]
        if weights.keys() != self.weights.keys() or any(
            value.shape != self.weights[name].shape or not torch.isfinite(value).all()
            for name, value in weights.items()
        ):
            raise ValueError("Invalid teacher adapter checkpoint")
        self.weights = weights
        self.completed_rollout_id = expected_rollout_id
