"""Structural component contracts for the native gateway control plane."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from exp.common.models.gateway_catalog import ExactModelDeployment
from exp.runtime.gateway.contracts import (
    AttemptId,
    AuthorizationSnapshot,
    GatewayEvent,
    GatewayFailure,
    GatewayRequest,
    GatewayServiceTierAdmission,
    GatewayServiceTierSettlement,
)
from exp.runtime.gateway.execution_snapshot import ExecutionSnapshot
from exp.runtime.gateway.interfaces import GatewayControlStore
from exp.runtime.gateway.response_extensions import GatewayResponseExtensions

if TYPE_CHECKING:
    from exp.runtime.gateway.routing import GatewayRoute
    from exp.runtime.gateway.video.store import VideoJobStore
    from exp.runtime.models.registry import ResolvedModel


class SyncWriteLedger(Protocol):
    """Synchronous durable write surface the native data plane settles through.

    Methods are called from data-plane worker threads with no event loop and
    must return only after their write is durable. The local engine satisfies
    this with the group-commit facade; a hosted store satisfies it with its
    own thread-safe synchronous ledger (for example one SQL call per method
    on a pooled connection).
    """

    def accept_request(self, *, authorization: AuthorizationSnapshot) -> None:
        """Durably accept one authorized request."""
        ...

    def start_attempt(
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
        service_tier: GatewayServiceTierAdmission | None = None,
    ) -> AttemptId:
        """Durably mark one provider dispatch before network work."""
        ...

    def finish_attempt(
        self,
        *,
        attempt_id: AttemptId,
        terminal_event: GatewayEvent | None,
        failure: GatewayFailure | None,
        finalize_request: bool = True,
        first_token_at: datetime | None = None,
        retry_after_seconds: int | None = None,
        ratelimit_limit_requests: int | None = None,
        ratelimit_remaining_requests: int | None = None,
        ratelimit_limit_tokens: int | None = None,
        ratelimit_remaining_tokens: int | None = None,
        upstream_provider: str | None = None,
        web_search_requests: int = 0,
        tool_search_requests: int = 0,
        service_tier: GatewayServiceTierSettlement | None = None,
    ) -> None:
        """Durably settle one attempt exactly once.

        The ``retry_after_seconds`` and ``ratelimit_*`` values are the
        provider's own rate-limit response headers, normalized, present on
        successes and failures alike when the data plane harvested any; a
        hosted ledger persists them per attempt for calibration analytics.
        ``upstream_provider`` is the upstream an aggregator rung (OpenRouter)
        named as having served the attempt in its response metadata, so a
        zero-data-retention dispatch records which retention-free upstream
        answered; ``None`` on every rung that names none.
        ``web_search_requests`` counts the gateway-executed web searches billed
        to the attempt, never a provider meter; the hosted ledger prices them
        per attempt, and the engine omits the keyword entirely at zero.
        ``tool_search_requests`` counts the gateway-executed tool-search rounds
        billed to the attempt under the same rules: never a provider meter,
        priced by the hosted ledger, omitted entirely at zero.
        """
        ...

    def finish_request(
        self,
        *,
        authorization: AuthorizationSnapshot,
        failure: GatewayFailure,
        certify_no_effects: bool = False,
        web_search_requests: int = 0,
    ) -> bool:
        """Finalize work and certify no paid effects under the dispatch write fence.

        ``web_search_requests`` retains completed gateway searches with no model attempt.
        Persist it atomically with the failure as provider expense, without customer charge.
        Nonzero search usage must never receive a no-effects certificate.
        Certification defaults false and requires trusted admission without paid prework.
        Return true only after commit. Any prior attempt or uncertified terminal failure
        returns false; persistence failures raise instead of certifying.
        """
        ...


@runtime_checkable
class LedgerCallbackCleanup(Protocol):
    """Optional cleanup for resources the ledger retains between worker callbacks."""

    def release_callback_resources(self) -> None:
        """Discard idle resources while keeping active and future operations valid."""
        ...


@runtime_checkable
class SettlementPricer(Protocol):
    """Optional ledger capability: price a decided settlement before terminal bytes flush.

    A write ledger that also implements this lets a live stream flush its
    terminal frames once the settlement is priced, before it is durable; the
    settlement then lands through ``finish_attempt`` with its usual retries,
    recovery sweep and shutdown drain. A ledger without it (the local engine)
    keeps every terminal frame behind a durable settlement.
    """

    def price_attempt(
        self,
        *,
        attempt_id: AttemptId,
        terminal_event: GatewayEvent | None,
        failure: GatewayFailure | None,
        finalize_request: bool = True,
        first_token_at: datetime | None = None,
        retry_after_seconds: int | None = None,
        ratelimit_limit_requests: int | None = None,
        ratelimit_remaining_requests: int | None = None,
        ratelimit_limit_tokens: int | None = None,
        ratelimit_remaining_tokens: int | None = None,
        upstream_provider: str | None = None,
        web_search_requests: int = 0,
        tool_search_requests: int = 0,
        service_tier: GatewayServiceTierSettlement | None = None,
    ) -> None:
        """Price one decided settlement, writing nothing.

        Takes exactly the keywords the following ``finish_attempt`` receives,
        so a host can describe the charge that write will record (for example
        on the response) without waiting on its durable settlement. It must
        neither write nor wait on settlement contention. Raising is safe: the
        data plane then settles before any terminal byte.
        """
        ...


@runtime_checkable
class ResponseExtensionSource(Protocol):
    """Optional ledger capability: additive members for a finished completion.

    A write ledger that also implements this is asked, right after a
    finalizing ``price_attempt`` or ``finish_attempt`` returns, for the members
    it wants on that request's response (for example the settled cost as
    ``usage.cost``). The data plane stamps them on the terminal payload before
    the bytes leave, so a host never rewrites response bodies itself. A ledger
    without it (the local engine) leaves every response as the data plane
    renders it.
    """

    def take_response_extensions(self, request_id: str) -> GatewayResponseExtensions | None:
        """Return and forget the members for one finalized request, or ``None``.

        Called on the data plane's settlement worker thread, after the price
        or settle this request's terminal bytes wait on; it must not block on
        settlement contention. Raising is safe: the response then carries no
        extensions and the settlement outcome is unchanged.
        """
        ...


class BatchPlane(Protocol):
    """Synchronous batch callbacks for the native worker threads.

    Each request carries the caller's key. Authenticate it before serving files
    or jobs and return a JSON envelope with the status and body on success or
    failure. The host owns polling and shutdown independently of the relay.
    """

    def batch_create(self, argument: str) -> str:
        """Submit an encoded job and return its receipt."""
        ...

    def batch_retrieve(self, argument: str) -> str:
        """Read the authorized job identified by the encoded request."""
        ...

    def batch_list(self, argument: str) -> str:
        """List jobs visible to the encoded caller."""
        ...

    def batch_cancel(self, argument: str) -> str:
        """Request cancellation of the selected job."""
        ...

    def file_create(self, argument: str) -> str:
        """Store the submitted batch input and return its file metadata."""
        ...

    def file_retrieve(self, argument: str) -> str:
        """Read metadata for the selected batch file."""
        ...

    def file_content(self, argument: str) -> str:
        """Read the contents of an authorized batch file."""
        ...

    def is_batch_model(self, *, alias: str) -> bool:
        """Return whether the alias accepts batch requests."""
        ...


class NativeRouteResolver(Protocol):
    """Resolve only the caller's authorized revision without provider dispatch.

    Concurrent workers may hold authorizations across a catalog refresh. Resolve
    each one against its pinned digest or raise GatewayRoutingError.
    """

    def requires_model_chain_authority(self, authorization: AuthorizationSnapshot) -> bool:
        """Classify the selected root in the normalized catalog before routing."""
        ...

    def resolve_direct(self, authorization: AuthorizationSnapshot) -> GatewayRoute:
        """Return the ordered direct pool or reject a project target."""
        ...

    def resolve_project_blocking(
        self,
        *,
        authorization: AuthorizationSnapshot,
        request: GatewayRequest,
        episode_namespace: tuple[str, str, str, str],
    ) -> GatewayRoute:
        """Select within the caller's episode and raise ProviderDeadlineExceeded on timeout."""
        ...

    def resolve_deployment_hint(
        self,
        authorization: AuthorizationSnapshot,
        deployment_id: str,
    ) -> GatewayRoute:
        """Pin an authorized issuer or raise ReasoningCarrierIssuerUnavailableError if gone."""
        ...


class NativeRuntimeCatalog(Protocol):
    """Read one frozen runtime catalog without dispatching inference."""

    def requires_model_chain_authority(self, *, pool_id: str) -> bool:
        """Classify the authored pool or raise ValueError for an unknown root."""
        ...

    def resolve(self, alias: str) -> ResolvedModel:
        """Bind a deployment's client or raise a connection or credential error."""
        ...


class NativeGatewayComponents(Protocol):
    """Engine-neutral components required by the native control plane."""

    @property
    def store(self) -> GatewayControlStore:
        """Return the authority store."""
        ...

    @property
    def ledger(self) -> SyncWriteLedger:
        """Return the synchronous durable ledger.

        The control plane settles through this thread-safe ledger when no
        separate writer is supplied. A ledger serving native usage reports
        also provides a content-free usage snapshot.
        """
        ...

    @property
    def write_ledger(self) -> SyncWriteLedger | None:
        """Return a dedicated synchronous writer, or None to write through ``ledger``.

        The composition owns the writer and keeps it available until the
        control plane drains. A host without this attribute uses ``ledger``.
        """
        ...

    @property
    def batches(self) -> BatchPlane | None:
        """Return batch callbacks, or None to disable batch and file routes.

        A host without this attribute receives the same disabled response.
        """
        ...

    @property
    def video_jobs(self) -> VideoJobStore | None:
        """Return the optional durable store enabling ``/v1/videos``.

        Hosts without it return ``None`` (or omit the attribute) and every
        video route answers a uniform 404. A host serving several workers
        must back it with storage every worker shares, since any worker may
        answer a poll for a job another worker created; every worker's
        background poller then polls the same open jobs, which settlement's
        exactly-once ledger write and the store's compare-and-set absorb.
        """
        ...

    @property
    def routes(self) -> NativeRouteResolver:
        """Return the resolver for authorized direct, project and continuation routes."""
        ...

    @property
    def accounting_healthy(self) -> bool:
        """Return whether this composition's durable accounting can still land.

        The bridge's readiness callback reads this beside its own settlement
        latch. The local composition reports its group-commit writer's
        liveness (a crashed or closed writer can no longer make any terminal
        write durable); a hosted composition reports its own store health.
        """
        ...

    @property
    def reconciled_expired_requests(self) -> int:
        """Return startup-reconciled request count."""
        ...

    @property
    def reconciled_unknown_attempts(self) -> int:
        """Return startup-reconciled attempt count."""
        ...

    @property
    def runtime_catalogs(self) -> Mapping[tuple[str, str], NativeRuntimeCatalog]:
        """Return the current generation's catalogs keyed by alias revision and digest."""
        ...

    @property
    def organization_id(self) -> str:
        """Return the organization used by the local usage endpoint."""
        ...
