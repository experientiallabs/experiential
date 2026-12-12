"""Structural component contracts for the native gateway control plane."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, runtime_checkable

from exp.common.models.gateway_catalog import ExactModelDeployment
from exp.runtime.gateway.contracts import (
    AttemptId,
    AuthorizationSnapshot,
    GatewayEvent,
    GatewayFailure,
    GatewayServiceTierAdmission,
    GatewayServiceTierSettlement,
)
from exp.runtime.gateway.execution_snapshot import ExecutionSnapshot
from exp.runtime.gateway.group_commit import GroupCommitAttemptLedger
from exp.runtime.gateway.interfaces import GatewayControlStore
from exp.runtime.gateway.response_extensions import GatewayResponseExtensions
from exp.runtime.gateway.routing import CatalogRouteResolver
from exp.runtime.gateway.video.store import VideoJobStore
from exp.runtime.models import RuntimeModelCatalog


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


@dataclass(frozen=True)
class AdmissionTiming:
    """Where one request spent its accept-to-first-attempt interval.

    The four stages tile the interval from the durable accept to the first
    ``start_attempt`` ledger call; the ledger's own reservation follows it.
    A stage is ``None`` when its mark is unavailable (a data plane too old to
    send the permit wait, or an admit path that did not stamp its reply).

    Attributes:
        admit_tail_ms: Accept durable to admit's reply: capture, routing and
            reply encoding on the admitting bridge thread.
        handoff_ms: Admit's reply to the first ``start_attempt`` entering
            Python: the data plane, its dispatch permit, the bridge queue and
            interpreter acquisition.
        permit_wait_ms: The part of ``handoff_ms`` spent waiting for the
            active-dispatch permit, as the data plane measured it.
        selection_ms: ``start_attempt`` entry to the ledger reservation call:
            payload decode, rung selection and the input-token estimate.
    """

    admit_tail_ms: float | None
    handoff_ms: float | None
    permit_wait_ms: int | None
    selection_ms: float


@runtime_checkable
class AdmissionTimingRecorder(Protocol):
    """Optional ledger capability: learn a request's accept-to-first-attempt stages.

    A host that reports accept-to-first-attempt as a routing cost implements
    this to split queueing from its own work. Called once per request, right
    after its first attempt is reserved, on a data-plane thread: it must
    neither write nor block (carry the value into the host's own later
    settlement). Raising is safe and is ignored.
    """

    def note_admission_timing(self, *, attempt_id: AttemptId, timing: AdmissionTiming) -> None:
        """Remember the stages of the request whose first attempt this is."""
        ...


def admission_timing(
    *,
    accepted: float | None,
    replied: float | None,
    entered: float,
    reserving: float,
    permit_wait_ms: object,
) -> AdmissionTiming:
    """Build the stage breakdown from monotonic marks and the boundary permit wait."""
    permit = (
        permit_wait_ms
        if isinstance(permit_wait_ms, int)
        and not isinstance(permit_wait_ms, bool)
        and permit_wait_ms >= 0
        else None
    )
    return AdmissionTiming(
        admit_tail_ms=None if accepted is None or replied is None else _ms(replied - accepted),
        handoff_ms=None if replied is None else _ms(entered - replied),
        permit_wait_ms=permit,
        selection_ms=_ms(reserving - entered),
    )


def _ms(seconds: float) -> float:
    """Non-negative milliseconds, rounded to microseconds."""
    return round(max(seconds, 0.0) * 1000, 3)


def note_admission_timing(ledger: object, attempt_id: AttemptId, timing: AdmissionTiming) -> None:
    """Hand a first attempt's stage breakdown to a ledger that records it.

    A ledger without the capability is a no-op, and a recorder failure never
    fails the dispatch.
    """
    if not isinstance(ledger, AdmissionTimingRecorder):
        return
    with contextlib.suppress(Exception):
        ledger.note_admission_timing(attempt_id=attempt_id, timing=timing)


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


class NativeGatewayComponents(Protocol):
    """Engine-neutral components required by the native control plane."""

    @property
    def store(self) -> GatewayControlStore:
        """Return the authority store."""
        ...

    @property
    def ledger(self) -> SyncWriteLedger:
        """Return the synchronous durable ledger.

        The control plane reads content-free reports through this object and,
        when :attr:`write_ledger` is ``None``, also settles through it, so a
        hosted implementation must be thread-safe for data-plane callers.
        """
        ...

    @property
    def write_ledger(self) -> GroupCommitAttemptLedger | None:
        """Return the local engine's shared group-commit writer, if any.

        The local composition provides the batching writer so both engines
        share fsync batches. Hosted compositions over their own stores return
        ``None`` (or omit the attribute); the control plane then settles
        directly through :attr:`ledger`.
        """
        ...

    @property
    def batches(self) -> object | None:
        """Return the optional batch control plane serving /v1/batches.

        Hosts without the batch lane return ``None`` (or omit the attribute);
        the control plane then answers every batch route with a uniform
        not-enabled error. The returned object is a
        ``exp.runtime.gateway.batch.BatchControlPlane``; the loose annotation
        keeps the synchronous components importable without the batch package.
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
    def routes(self) -> CatalogRouteResolver:
        """Return the direct-route resolver."""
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
    def runtime_catalogs(self) -> Mapping[tuple[str, str], RuntimeModelCatalog]:
        """Return runtime catalogs keyed by alias revision and digest."""
        ...

    @property
    def organization_id(self) -> str:
        """Return the organization used by the local usage endpoint."""
        ...
