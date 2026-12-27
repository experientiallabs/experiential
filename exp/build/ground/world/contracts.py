"""Typed world claims and their provenance for offline verification."""

from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, model_validator

from exp.common.core.artifacts import ArtifactId, ContractModel, Sha256
from exp.common.models import ReasoningEffort
from exp.runtime.models.gateway import GatewayModel

type Statement = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=720, pattern=r"^[^\x00-\x1f]+$"
    ),
]
type Citation = Annotated[int, Field(strict=True, ge=1)]


class CompilerPin(ContractModel):
    """Gateway identity for both compilation passes.

    Attributes:
        alias: Chat alias authorized for compilation.
        model: Pinned deployment, rates and context limits.
        reasoning_effort: Optional reasoning setting for both passes and repairs.
    """

    alias: ArtifactId
    model: GatewayModel
    reasoning_effort: ReasoningEffort | None = None


class Claim(ContractModel):
    """A single environmental rule with an explicit evidential basis.

    Attributes:
        text: Family-wide guidance, independent of specific tasks.
        basis: Confidence category assigned by the compiler.
        ops: One-based references to relevant operations. Optional anchors for assumptions.
    """

    text: Statement
    basis: Literal["inferred", "assumed"]
    ops: tuple[Citation, ...] = Field(max_length=32)

    @model_validator(mode="after")
    def _support(self) -> Self:
        """Require distinct citations for evidence-based claims only."""
        if (self.basis != "assumed" and not self.ops) or len(set(self.ops)) != len(self.ops):
            raise ValueError("Use distinct operation numbers. Inferences require citations.")
        return self


class Component(Claim):
    """A persistent or derived part of the shared environment.

    Attributes:
        name: Unique, domain-specific name.
        kind: Core to the family or needed only for some workflows.
    """

    name: Statement
    kind: Literal["core", "conditional"]


class Placeholder(ContractModel):
    """Describe what an episode must bind without supplying its values.

    Attributes:
        fact: Meaning of the initial data or policy parameter.
        when: Circumstances in which this fact matters.
        depends_on: Other facts or relationships constraining this binding.
        unknown: Consequence if the necessary information is unavailable.
    """

    fact: Statement
    when: Statement
    depends_on: Statement
    unknown: Statement


class WorldModel(ContractModel):
    """Reusable mechanics and starting requirements for a private text simulator.

    Attributes:
        scope: Boundary of the modeled environment.
        components: Core and conditional state, including relationships and derivation.
        transitions: Preconditions, side effects and failure semantics for actions.
        observations: What operations can reveal under different access and timing conditions.
        invariants: Consistency rules across steps and alternative paths.
        initialization: Required kinds of episode facts and treatment of unknowns.
        limits: Unresolved mechanics within the shared world.
    """

    scope: Statement
    components: tuple[Component, ...] = Field(min_length=1, max_length=32)
    transitions: tuple[Claim, ...] = Field(min_length=1, max_length=64)
    observations: tuple[Claim, ...] = Field(min_length=1, max_length=32)
    invariants: tuple[Claim, ...] = Field(min_length=1, max_length=32)
    initialization: tuple[Placeholder, ...] = Field(min_length=1, max_length=12)
    limits: tuple[Statement, ...] = Field(max_length=8)

    @model_validator(mode="after")
    def _anchored(self) -> Self:
        """Require a coherent core and operation evidence for both state and behavior."""
        if len({item.name.casefold() for item in self.components}) != len(self.components):
            raise ValueError("Use distinct component names.")
        if not any(c.kind == "core" and c.basis == "inferred" for c in self.components) or not any(
            item.basis == "inferred" for item in self.transitions
        ):
            raise ValueError("Ground a core component and a transition in the operation catalog.")
        return self


class Compilation(ContractModel):
    """Pinned text generation for a single family, independent of review results.

    Attributes:
        evidence_sha256: Digest of construction evidence and compiler instructions.
        draft_sha256: Digest of the initial proposal examined during revision.
        model: Checked final model used for simulation.
    """

    evidence_sha256: Sha256
    draft_sha256: Sha256
    model: WorldModel
