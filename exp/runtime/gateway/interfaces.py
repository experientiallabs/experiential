"""Injected gateway service interfaces with no storage or provider implementation."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from exp.common.core.artifacts import ArtifactId
from exp.common.models.gateway_catalog import ExactModelDeployment
from exp.runtime.gateway.contracts import (
    AttemptId,
    AuthorizationSnapshot,
    GatewayEvent,
    GatewayFailure,
    GatewayRequest,
    ProjectSelection,
    ProjectTarget,
)
from exp.runtime.gateway.embeddings_contracts import ServingRequest
from exp.runtime.gateway.execution_snapshot import ExecutionSnapshot


class GatewayControlStore(Protocol):
    """Authority for identities, grants, aliases, and immutable revisions.

    Use the shared failures in ``exp.runtime.gateway.store_errors`` for storage and
    credential failures. Reserve ``InvalidVirtualKeyError`` for an unknown, expired,
    revoked or disabled credential. A host can refuse a valid key on a particular
    route with a caller-safe ``GatewayProtocolError`` from ``exp.runtime.gateway.contracts``.
    """

    def authenticate_key(self, *, raw_key: str) -> None:
        """Validate a virtual key before parsing a full content-bearing request.

        Raises:
            InvalidVirtualKeyError: The key or its owning authority is invalid.
            GatewayProtocolError: The host explicitly refused the request for this key.
        """
        ...

    def authenticated_identity(self, *, raw_key: str) -> tuple[str, str]:
        """Return the organization and identity IDs owning one valid key.

        Raises:
            InvalidVirtualKeyError: The key is invalid, including revocation since validation.
            GatewayProtocolError: The host explicitly refused the request for this key.
        """
        ...

    def authorize_request(
        self,
        *,
        raw_key: str,
        alias: str,
        request: ServingRequest,
        deadline_monotonic: float,
        app_referer: str | None = None,
        app_title: str | None = None,
        client_ip: str | None = None,
    ) -> AuthorizationSnapshot:
        """Authenticate, authorize, and freeze authority before route selection.

        ``app_referer`` and ``app_title`` carry the caller's OpenRouter-style app identity
        (the ``HTTP-Referer`` and ``X-Title`` request headers) for content-free attribution.
        ``client_ip`` is the caller IP from the TRUSTED proxy hop (``X-Real-IP``, else the
        rightmost ``X-Forwarded-For`` entry), frozen onto the snapshot for the hosted
        authority's per-key IP allow/deny enforcement; ``None`` when unavailable.

        Raises:
            InvalidVirtualKeyError: The key or its owning authority is invalid.
            AliasNotGrantedError: The authenticated identity lacks an active grant.
            ZdrRoutingUnavailableError: The requested retention guarantee cannot be verified.
            GatewayStoreError: A store invariant prevents confirmation of serving authority.
        """
        ...

    def granted_aliases(self, *, raw_key: str) -> tuple[str, ...]:
        """Return active aliases explicitly granted to the key-derived identity."""
        ...

    def granted_alias_authorities(self, *, raw_key: str) -> tuple[tuple[str, str, str], ...]:
        """Return granted alias, active revision, and catalog digest triples."""
        ...


class SecretResolver(Protocol):
    """Late-bound resolver for opaque provider credential references."""

    def resolve(self, reference: str) -> str:
        """Resolve one configured reference without logging or persisting its value."""
        ...


class AttemptLedger(Protocol):
    """Content-free persistence seam for request and provider-attempt accounting.

    Every method resolves only after its write is durable, so callers keep
    write-through semantics regardless of how an implementation batches or
    schedules the underlying commits.
    """

    async def accept_request(self, *, authorization: AuthorizationSnapshot) -> None:
        """Persist one accepted request before selection or provider dispatch."""
        ...

    async def start_attempt(
        self,
        *,
        snapshot: ExecutionSnapshot,
        deployment: ExactModelDeployment,
        attempt_ordinal: int,
        route_depth: int,
        maximum_cost_nano_usd: int | None = None,
        reserved_input_tokens: int | None = None,
        reserved_output_tokens: int | None = None,
        route_reason: str | None = None,
        fallback_reason: str | None = None,
        dispatch_reason: str | None = None,
        preferred_deployment: ExactModelDeployment | None = None,
    ) -> AttemptId:
        """Atomically reserve cost and persist one attempt before provider dispatch."""
        ...

    async def finish_attempt(
        self,
        *,
        attempt_id: AttemptId,
        terminal_event: GatewayEvent | None,
        failure: GatewayFailure | None,
        finalize_request: bool = True,
        first_token_at: datetime | None = None,
    ) -> None:
        """Settle one physical attempt and optionally finalize its parent request.

        ``first_token_at`` is the wall-clock time this attempt streamed its first token,
        surfaced only for the winning attempt and left ``None`` for attempts that produced
        no token.
        """
        ...

    async def finish_request(
        self,
        *,
        authorization: AuthorizationSnapshot,
        failure: GatewayFailure,
        certify_no_effects: bool = False,
        web_search_requests: int = 0,
    ) -> bool:
        """Terminalize work, returning a committed no-effects certificate.

        ``web_search_requests`` retains completed gateway searches with no model attempt.
        Persist it atomically with the failure as provider expense, without customer charge.
        Nonzero search usage must never receive a no-effects certificate.
        Certification defaults false and requires trusted admission without paid prework.
        The terminal write and attempt-absence check serialize with attempt creation.
        Historical failures and any prior attempt remain uncertified; failed writes raise.
        """
        ...


class ProjectTargetResolver(Protocol):
    """Runtime seam that consumes learned selection without executing a provider."""

    async def select(
        self,
        *,
        target: ProjectTarget,
        request: GatewayRequest,
        episode_namespace: tuple[ArtifactId, ArtifactId, ArtifactId, str],
        deadline_monotonic: float,
    ) -> ProjectSelection:
        """Resolve one direct or project target to a frozen exact logical model."""
        ...

    def select_blocking(
        self,
        *,
        target: ProjectTarget,
        request: GatewayRequest,
        episode_namespace: tuple[ArtifactId, ArtifactId, ArtifactId, str],
        deadline_monotonic: float,
    ) -> ProjectSelection:
        """Resolve one project target synchronously for callers without an event loop."""
        ...

    def authorize_deployment_hint(
        self,
        *,
        target: ProjectTarget,
        deployment: ExactModelDeployment,
    ) -> None:
        """Require one carrier deployment to belong to the frozen activation."""
        ...


class GatewayClock(Protocol):
    """Injectable wall and monotonic clock for deadlines and persisted timestamps."""

    def now(self) -> datetime:
        """Return the current timezone-aware wall-clock time."""
        ...

    def monotonic(self) -> float:
        """Return the process-local monotonic time in seconds."""
        ...
