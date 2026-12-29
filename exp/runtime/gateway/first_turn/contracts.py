"""First-turn model selection inputs and content-free persistence contracts."""

from __future__ import annotations

from typing import Annotated, Literal, Protocol, Self

from pydantic import Field, StringConstraints, model_validator

from exp.common.core.artifacts import ContractModel, Sha256
from exp.runtime.gateway.contracts import GatewayAliasName
from exp.runtime.gateway.decisions_contracts import DecisionRequest
from exp.runtime.transport.contracts import RequestDeadline

_Tag = Annotated[str, Field(pattern=r"^[a-z][A-Za-z0-9]{0,63}$")]
_Identifier = Annotated[str, Field(min_length=1)]


class RoutingRule(ContractModel):
    """One question and the direct model selected when its answer matches.

    Attributes:
        question: Resolved yes/no question, including any pinned revision's text.
        model: Destination model to authorize on a match.
        tag: Unique question identifier for the score and decision, default route.
        definition: Optional classification guidance following the question.
        threshold: Inclusive lower bound for yes, default 0.5.
        when: Match yes by default, or no when false.
    """

    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)
    ]
    model: GatewayAliasName
    tag: _Tag = "route"
    definition: str = Field(default="", max_length=4000)
    threshold: float = Field(default=0.5, gt=0, le=1, strict=True, allow_inf_nan=False)
    when: bool = Field(default=True, strict=True)


class RoutingPolicy(ContractModel):
    """An active first-turn policy resolved by the host.

    Attributes:
        default_model: Direct destination when no rule matches or targeting excludes the caller.
        rules: One to eight questions scored together in order of priority.
        max_wait_ms: Maximum scoring time in milliseconds, default 2000, at most 5000.
    """

    default_model: GatewayAliasName
    rules: tuple[RoutingRule, ...] = Field(min_length=1, max_length=8)
    max_wait_ms: int = Field(default=2000, ge=1, le=5000, strict=True)

    @property
    def models(self) -> frozenset[str]:
        """Return every destination the host must check before advertising a route."""
        return frozenset((self.default_model, *(rule.model for rule in self.rules)))

    @model_validator(mode="after")
    def _validate_rules(self) -> Self:
        """Reject ambiguous question names and single-destination routes."""
        if len({rule.tag for rule in self.rules}) != len(self.rules):
            raise ValueError("Give every routing question a unique tag.")
        if len(self.models) < 2:
            raise ValueError("Choose at least two different destination models.")
        return self


class RouteScope(ContractModel):
    """Request authority and retention settings supplied by the gateway.

    Attributes:
        alias: Routed alias requested by the caller.
        revision: Immutable policy revision, changed whenever policy or question text changes.
        organization_id: Authenticated namespace for the caller.
        identity_id: Authenticated identity within the namespace.
        owner_id: Owner of conversation state within that identity.
        virtual_key_id: Nonsecret key identifier for idempotency, never the credential.
        generation: Optional storage generation invalidating earlier conversation decisions.
        session_id: Optional conversation identifier resolved by the host.
        store: Allow conversation storage by default. A request can opt out independently.
    """

    alias: GatewayAliasName
    revision: _Identifier
    organization_id: _Identifier
    identity_id: _Identifier
    owner_id: _Identifier
    virtual_key_id: _Identifier
    generation: int | None = Field(default=None, ge=0)
    session_id: _Identifier | None = None
    store: bool = Field(default=True, strict=True)


class RoutingPin(ContractModel):
    """Content-free result eligible for storage under a scoped digest.

    Attributes:
        model: Original destination, subject to authorization on every use.
        score: Winning probability when available. Operation pins carry only the model.
    """

    model: GatewayAliasName
    score: float | None = Field(default=None, ge=0, le=1, strict=True, allow_inf_nan=False)


class RoutingChoice(RoutingPin):
    """Model selection for one request.

    Attributes:
        decision: How this request selected the model. Only rule and default indicate
            a new verdict, even when reuse carries the original probability.
        tag: Matching question on a newly scored rule decision, absent otherwise.
    """

    decision: Literal["rule", "default", "reuse", "continuation", "untargeted"]
    tag: _Tag | None = None


class RoutingScorer(Protocol):
    """One host-authorized call to a decision model."""

    def __call__(self, request: DecisionRequest, deadline: RequestDeadline, /) -> bytes:
        """Return bounded decision response bytes within the given deadline.

        Raise PermissionError for a refused dispatch and another exception for
        transient failures. A timed-out call occupies its slot until it returns.
        """
        ...


class RoutingPins(Protocol):
    """Atomic store for content-free first-turn choices shared by gateway workers.

    Reads and failed claims never extend expiry. Both methods must raise on
    unavailability and use bounded waits. The host owns the store's lifetime.
    """

    def get(self, key: Sha256) -> RoutingPin | None:
        """Return a live choice or None on a definitive miss."""
        ...

    def claim(self, key: Sha256, proposal: RoutingPin) -> tuple[RoutingPin, bool]:
        """Atomically insert if absent. Return the live winner and whether this call won."""
        ...
