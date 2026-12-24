"""Project role assignments and their explicit reasoning-effort contracts."""

from __future__ import annotations

from pydantic import Field, field_validator, model_validator

from exp.common.core.artifacts import ContractModel
from exp.common.models.model import ReasoningEffort


class ModelRoles(ContractModel):
    """Candidate identities bound to a frozen gateway selector.

    Attributes:
        candidates: Ordered aliases for this policy.
        incumbent: Optional baseline from the candidate set.
        candidate_reasoning_efforts: Optional overrides for individual candidates.
    """

    candidates: tuple[str, ...] = ()
    incumbent: str | None = None
    candidate_reasoning_efforts: dict[str, ReasoningEffort] = Field(default_factory=dict)

    @field_validator("candidates")
    @classmethod
    def _require_unique_candidates(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        """Reject repeated aliases in the ordered candidate set."""
        if len(set(value)) != len(value):
            raise ValueError("candidate aliases must not repeat")
        return value

    @model_validator(mode="after")
    def _require_role_bound_reasoning_efforts(self) -> ModelRoles:
        """Require every role-specific effort to name a currently assigned role alias.

        Returns:
            The validated roles.

        Raises:
            ValueError: An effort is declared for an unassigned role or unknown candidate.
        """
        unknown = sorted(set(self.candidate_reasoning_efforts).difference(self.candidates))
        if unknown:
            raise ValueError(
                "candidate_reasoning_efforts name unassigned candidates: " + ", ".join(unknown)
            )
        return self
