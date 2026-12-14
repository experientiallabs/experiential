"""Route resolution, wire building and in-flight state for the native data plane.

The native engine executes the certified waterfall. This module resolves wire
routes at admission and reserves dispatch through ``start_attempt`` before I/O.
Retry decisions and their disclosures live in native_retry. The bridge
module owns boundary encoding.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from exp.common.core.artifacts import JsonObject
from exp.common.models.gateway_catalog import (
    ExactModelDeployment,
)
from exp.runtime.gateway.attempt_tokens import PromptTokenMemo
from exp.runtime.gateway.contracts import (
    AuthorizationSnapshot,
    GatewayFailure,
    GatewayRequest,
    GatewayServiceTierAdmission,
)
from exp.runtime.gateway.embeddings_contracts import ServingRequest
from exp.runtime.gateway.execution_resolution import (
    _require_deployment_identity,
    _resolved_wire_profile,
)
from exp.runtime.gateway.execution_resolution import alias_native_blockers as alias_native_blockers
from exp.runtime.gateway.guardrails.session import GuardrailSession
from exp.runtime.gateway.health import (
    DeploymentHealthKey,
)
from exp.runtime.gateway.model_plan import project_stage_selection
from exp.runtime.gateway.native_capture import PendingCapture
from exp.runtime.gateway.native_components import NativeRuntimeCatalog
from exp.runtime.gateway.native_content_filter import rung_upstream
from exp.runtime.gateway.native_dead_rungs import ADMISSION_DEAD_ERRORS, DeadRung, dead_rung
from exp.runtime.gateway.native_fallback_rules import (
    rung_family_index,
)
from exp.runtime.gateway.native_responses import ContinuationContext
from exp.runtime.gateway.native_settlement import deployment_operation_key
from exp.runtime.gateway.reasoning_carrier import ReasoningCarrierAuthority, ReasoningHistoryPrefix
from exp.runtime.gateway.reasoning_display import reasoning_output_hidden
from exp.runtime.gateway.recovery import FrozenRecoveryBinding
from exp.runtime.gateway.request_policy import RequestAttemptPolicy, attempt_policy
from exp.runtime.gateway.routing import GatewayRoute, GatewayRoutingError
from exp.runtime.gateway.rung_admission import RungLoadKey
from exp.runtime.gateway.tool_search.plan import ToolSearchState
from exp.runtime.models.providers.base import GatewayWireProfile
from exp.runtime.models.providers.errors import ProviderCapabilityError, ProviderParameterError
from exp.runtime.models.providers.openrouter_routing import (
    openrouter_cache_writes_within_reads,
    openrouter_chat_wire,
)
from exp.runtime.models.providers.protocol import GatewayDispatchSigner, NativeWireClient

if TYPE_CHECKING:
    from exp.runtime.gateway.lifecycle import LocalGatewayComponents
    from exp.runtime.gateway.native_explicit_cache import NativeCacheState


class NativeDialectUnavailableError(RuntimeError):
    """The resolved provider has no native dialect, so the route cannot serve."""


@dataclass(frozen=True)
class FrozenDispatchBinding:
    """Exact admitted destination and body identity for one signed route depth.

    Attributes:
        url: Exact provider endpoint selected for dispatch.
        body_sha256: Digest of the exact body to be signed.
    """

    url: str
    body_sha256: str


@dataclass
class InflightRequest:
    """One admitted request awaiting its terminal settlement.

    Binds the frozen route, budget-sized provider request, attempt counters
    and retention facts needed for dispatch reservations and settlement.

    Attributes:
        attempt_service_tiers: Frozen pricing authority keyed by physical attempt, initially
            empty; untiered and customer-managed attempts have no entry.
        recovery_observed_at: First validated terminal receipt epoch per reserved attempt;
            retries never renew cache residency or failure cooldowns.
        recovery_observation_lock: Serializes recovery timestamps, effects and frozen estimates
            for this request only, never held across ledger I/O or host callbacks.
        estimated_cache_fractions: First cached-fraction sample used to price each attempt's
            disconnect estimate; retained retries reuse it without creating observed warmth.
        execution_lock: Serializes reservation, settlement and abandonment for this request
            only, so cleanup cannot replace an observed meter while it is being committed.
        pending_abandon: Terminal failure retained while a reservation is in flight.
        abandon_write_failed: Whether abandonment attempted durable cleanup and failed;
            waiting for an active execution alone is not an accounting failure.
        settlement_write_failed: Whether the retained terminal write needs recovery;
            an observed meter waiting for its first commit does not fence admission.
        refused_write: Whether the latest failed terminal write was a deliberate
            ledger refusal, which stays retained but fences no organization.
        ordinary_attempt_counts: Per-route failure-retry counts, initialized from physical
            counts; semantic tool turns and reasoning-repair successors do not increment them.
        attempt_policy: Effective caller bounds, defaulting to the operator's retry mechanics.
        verified_warm_deployment_id: Exact scoped warm destination, or None without evidence.
        verified_warm_until_monotonic: Admission's nonrenewable warmth expiry, initially zero.
        recovery_scoped: Whether admission requires exact scoped evidence, default False.
        recovery_bindings: Frozen private wire bindings by deployment, initially empty.
        recovery_recorded_attempts: Attempts whose recovery effects already ran, initially empty.
        recovery_reason: Optional content-free reason for the admitted recovery placement.
        denied_destination_pools: Exactly bound destination-only budget refusals in this request.
        no_paid_prework: Trusted admission without possible paid prework, default false.
        web_search_requests: Completed gateway searches awaiting terminal settlement.
        explicit_cache_state: Private marked-prefix plans and durable operation bindings,
            absent unless a host provides explicit cache spending authority.
        input_reservation: The reservation and the request object it counted.
        prompt_tokens: The admission's tokenizer pass, released by the first reservation.
        reasoning_history: Admission's open history hash that sealing resumes, or None.
        guardrails: The single request-owned policy and response-release lifecycle.
        pending_capture: Public context awaiting the same session's input approval, or None.
        authorization: Frozen identity, route and request authority.
        route: Ordered serving route for this request.
        request: Canonical input used to authorize and dispatch this request.
        deadline_monotonic: Absolute deadline on the monotonic clock.
        attempt_counts: Physical attempts already started at each route depth. Empty by default.
        throttle_redials: Throttle retries already used on each deployment. Empty by default.
        throttle_redial_budgets: Maximum throttle retries available at each depth. Empty by
            default.
        total_attempts: Physical attempts across all deployments. Defaults to 0.
        active_attempt_id: Attempt currently authorized for dispatch, if any.
        attempt_depths: Route depth associated with each started attempt. Empty by default.
        pending_settlement: Final accounting input waiting for a durable write.
        continuation: Saved response state needed for this continuation.
        signers: Per-deployment signing callbacks. Empty by default.
        dispatch_bindings: Frozen URL and body identities used when signing. Empty by default.
        reasoning_carrier_authorities: Issuers allowed to replay retained reasoning. Empty by
            default.
        tier_forwarded_by_depth: Whether the requested service tier was sent at each depth. Empty
            by default.
        reserved_output_tokens_by_depth: Output allowance reserved for each deployment. Empty by
            default.
        affinity_fingerprint: Identity used to keep related requests on one deployment.
        cache_recorded_attempts: Attempts already included in the cache estimate. Empty by default.
        sticky_preferred: Whether a sticky assignment set the preferred deployment. Defaults to
            False.
        resolved_wires: Resolved provider profiles for the route.
        public_request: Caller request before serving-specific transformations.
        tool_search: Tool discovery state for this request.
    """

    authorization: AuthorizationSnapshot
    route: GatewayRoute
    request: ServingRequest
    deadline_monotonic: float
    no_paid_prework: bool = field(default=False, kw_only=True)
    web_search_requests: int = field(default=0, kw_only=True)
    attempt_counts: list[int] = field(default_factory=list)
    ordinary_attempt_counts: list[int] = field(default_factory=list)
    attempt_policy: RequestAttemptPolicy = field(default_factory=RequestAttemptPolicy)
    # Only post-backoff redials spend the admission's cache-scaled schedule,
    # not retryable-class redials. Without admission, use full rung budgets.
    throttle_redials: list[int] = field(default_factory=list)
    throttle_redial_budgets: tuple[int, ...] = ()
    total_attempts: int = 0
    active_attempt_id: str | None = None
    # Every reserved attempt's route depth, for health recording at settle.
    attempt_depths: dict[str, int] = field(default_factory=dict)
    attempt_service_tiers: dict[str, GatewayServiceTierAdmission] = field(default_factory=dict)
    estimated_cache_fractions: dict[str, float] = field(default_factory=dict)
    # Retain the first observed settlement before waiting for the execution gate.
    # The sweep replays it verbatim if delivery fails.
    pending_settlement: JsonObject | None = None
    settlement_write_failed: bool = False
    execution_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    pending_abandon: GatewayFailure | None = None
    abandon_write_failed: bool = False
    refused_write: bool = False
    # Responses-only retention facts consumed by ``remember`` after a
    # successful terminal; chat attempts carry ``None``.
    continuation: ContinuationContext | None = None
    guardrails: GuardrailSession | None = field(default=None, repr=False)
    pending_capture: PendingCapture | None = field(default=None, repr=False)
    # One signer per route deployment, for body-signing dialects (Bedrock
    # SigV4); ``None`` at a depth whose dialect serializes its own payload.
    signers: tuple[GatewayDispatchSigner | None, ...] = ()
    dispatch_bindings: tuple[FrozenDispatchBinding | None, ...] = ()
    reasoning_carrier_authorities: tuple[ReasoningCarrierAuthority | None, ...] = ()
    # Whether each route depth FORWARDS the requested service tier to its provider
    # (``GatewayWireProfile.forwards_tier``), so the reprice applies the per-tier
    # card only on a depth that emits the tier. Empty on tier-less surfaces.
    tier_forwarded_by_depth: tuple[bool, ...] = ()
    # Exact finite output bound frozen alongside each admitted provider payload.
    reserved_output_tokens_by_depth: tuple[int, ...] = ()
    # The request's tenant-isolated affinity fingerprint on a
    # ``maximize_cache_affinity`` pool (None elsewhere), captured at admission
    # so dispatch reservation can read and refresh the worker-local sticky
    # binding and apply the fresh-session spill threshold.
    affinity_fingerprint: bytes | None = None
    # Only this admission's tenant/prefix/credential-verified recovery choice is
    # warm on scoped routes. Unscoped sticky bindings cannot supply that evidence.
    verified_warm_deployment_id: str | None = None
    verified_warm_until_monotonic: float = 0
    recovery_scoped: bool = False
    # Attempts whose settled usage already fed the cache-priority EWMA: a
    # settlement can land through the direct path AND the retained-settlement
    # sweep (both idempotent at the ledger), so the fold is guarded to exactly
    # once per attempt.
    cache_recorded_attempts: set[str] = field(default_factory=set)
    # Whether the route's depth 0 was chosen by a live sticky binding rather
    # than rendezvous order, for the ``affinity_sticky`` disclosure.
    sticky_preferred: bool = False
    recovery_bindings: dict[str, FrozenRecoveryBinding] = field(default_factory=dict, repr=False)
    recovery_recorded_attempts: set[str] = field(default_factory=set)
    recovery_observed_at: dict[str, float] = field(default_factory=dict)
    recovery_observation_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    recovery_reason: str | None = None
    denied_destination_pools: set[str] = field(default_factory=set)
    # Rebuild material for gateway tool-search rounds: the admitted wires and
    # the public request ``build_rung_dispatch`` needs again, plus the search
    # state; ``None`` on requests the gateway runs no tool search for.
    resolved_wires: tuple[tuple[GatewayWireProfile, NativeWireClient], ...] | None = None
    public_request: GatewayRequest | None = None
    tool_search: ToolSearchState | None = None
    explicit_cache_state: NativeCacheState | None = field(default=None, repr=False)
    input_reservation: tuple[ServingRequest, int] | None = field(default=None, repr=False)
    prompt_tokens: PromptTokenMemo = field(default_factory=PromptTokenMemo, repr=False)
    reasoning_history: ReasoningHistoryPrefix | None = field(default=None, repr=False)

    def reserved_input_tokens(self) -> int:
        """Return the input-token reservation, tokenizing the request's prompt at most once."""
        request = self.request
        if (memo := self.input_reservation) is None or memo[0] is not request:
            memo = self.input_reservation = (request, self.prompt_tokens.reservation(request))
        return memo[1]

    def __post_init__(self) -> None:
        """Size the per-deployment attempt counters to the frozen route."""
        if isinstance(self.request, GatewayRequest):
            self.attempt_policy = attempt_policy(self.request.gateway)
        if not self.attempt_counts:
            self.attempt_counts = [0 for _ in self.route.deployments]
        if not self.ordinary_attempt_counts:
            self.ordinary_attempt_counts = list(self.attempt_counts)
        if not self.throttle_redials:
            self.throttle_redials = [0 for _ in self.route.deployments]
        if not self.throttle_redial_budgets:
            self.throttle_redial_budgets = tuple(
                0 if stage.throttle_redial is None else stage.throttle_redial.max_attempts
                for depth in range(len(self.route.deployments))
                for stage in (self.route.snapshot.stage_for_depth(depth),)
            )


def deployment_health_key(
    authorization: AuthorizationSnapshot,
    deployment: ExactModelDeployment,
) -> DeploymentHealthKey:
    """Return the revision-isolated health key for one certified deployment."""
    return (
        authorization.catalog_sha256,
        deployment.deployment_id,
        deployment.connection_sha256,
    )


def rung_load_key(deployment: ExactModelDeployment) -> RungLoadKey:
    """Return one deployment's physical-lane load key (never revision-scoped)."""
    return (deployment.deployment_id, deployment.connection_sha256)


@dataclass(frozen=True)
class DispatchableRoute:
    """The dispatchable subset of a frozen route resolved at admission.

    ``indexes`` and ``resolved_wires`` are aligned and hold only the rungs that
    resolved; ``dead`` names every rung skipped because it was operationally
    dead at admission, in route order, for the health circuit and metrics.

    Attributes:
        indexes: Original indexes of the retained deployments.
        resolved_wires: Resolved provider profiles for the route.
        dead: Deployments excluded during resolution and their reasons.
    """

    indexes: tuple[int, ...]
    resolved_wires: tuple[tuple[GatewayWireProfile, NativeWireClient], ...]
    dead: tuple[DeadRung, ...]


def _authorized_runtime_catalog(
    runtime_catalogs: Mapping[tuple[str, str], NativeRuntimeCatalog],
    route: GatewayRoute,
) -> NativeRuntimeCatalog:
    """Return the frozen runtime catalog for the route's authorized revision."""
    authorization = route.snapshot.authorization
    catalog = runtime_catalogs.get((authorization.alias_revision_id, authorization.catalog_sha256))
    if catalog is None:
        raise GatewayRoutingError("runtime catalog is not loaded for the authorized revision")
    return catalog


def _resolve_deployment_profile(
    catalog: NativeRuntimeCatalog,
    deployment: ExactModelDeployment,
) -> tuple[GatewayWireProfile, NativeWireClient]:
    """Resolve one route deployment's identity-checked native wire profile.

    Raises:
        NativeDialectUnavailableError: The provider has no native-dialect
            implementation, so no engine can serve it.
        ModelConnectionError: The alias provider cannot be constructed in the
            approved shape (drift, missing endpoint, unsupported provider).
        ModelCredentialError: The connection's credential is absent.
        ProviderCapabilityError: The client cannot carry a catalog-declared
            capability.
        ValueError: A resolved client drifts from the frozen deployment.
    """
    resolved = catalog.resolve(deployment.source_alias)
    _require_deployment_identity(deployment, resolved)
    client = resolved.client
    if not isinstance(client, NativeWireClient):
        raise NativeDialectUnavailableError(
            f"provider {deployment.provider!r} has no native wire profile"
        )
    try:
        # Intersect the client's wire profile with the frozen catalog
        # capability contract before payload bytes are frozen.
        return _resolved_wire_profile(deployment, resolved), client
    except ProviderCapabilityError as exc:
        if exc.capability != "native_data_plane":
            raise
        raise NativeDialectUnavailableError(
            f"provider {deployment.provider!r} has no native dialect implementation"
        ) from exc


def resolve_route_profiles(
    runtime_catalogs: Mapping[tuple[str, str], NativeRuntimeCatalog],
    route: GatewayRoute,
) -> tuple[tuple[GatewayWireProfile, NativeWireClient], ...]:
    """Resolve every route deployment's public wire profile for the data plane.

    Every deployment is resolved and identity-checked before any ledger write
    or billable dispatch, so a drifted runtime catalog can never bill against
    a frozen route. The check is structural (``NativeWireClient``), not a concrete HTTP base
    class: a non-HTTP client such as the bounded Bedrock adapter satisfies it
    too as long as it implements ``gateway_wire_profile``.

    This is the all-or-nothing resolver used off the request hot path (for
    example the replay-scope probe); request admission uses
    :func:`dispatchable_route_profiles`, which narrows past an operationally
    dead rung instead of failing the whole route.

    Args:
        runtime_catalogs: Revision and catalog digests mapped to frozen
            runtime catalogs.
        route: Resolved ordered route.

    Returns:
        One ``(profile, client)`` pair per deployment, in route order, with
        the model identity filled from the resolved snapshot when the
        profile leaves it empty. The client rides alongside its profile so
        body-signing dialects can freeze their dispatch signer at admission.

    Raises:
        NativeDialectUnavailableError: A route deployment's provider has no
            native-dialect implementation.
        GatewayRoutingError: The authorized catalog is not loaded.
        ValueError: A resolved client drifts from the frozen deployment.
    """
    catalog = _authorized_runtime_catalog(runtime_catalogs, route)
    return tuple(
        _resolve_deployment_profile(catalog, deployment) for deployment in route.deployments
    )


def dispatchable_route_profiles(
    runtime_catalogs: Mapping[tuple[str, str], NativeRuntimeCatalog],
    route: GatewayRoute,
    *,
    reread: Callable[[], Mapping[tuple[str, str], NativeRuntimeCatalog]] | None = None,
) -> DispatchableRoute:
    """Resolve a frozen route, narrowing past any rung dead at admission.

    A rung whose provider client cannot be constructed right now (a lost
    credential, a drifted connection, or a capability drift) is skipped so a
    live fallback still serves, instead of the whole request failing on a dead
    lead. The caller feeds each skipped rung into the deployment health circuit
    (so it recovers on its own when it heals) and narrows the served route with
    :func:`select_route_deployments`, keeping accounting anchored to the rung
    that actually serves.

    A provider with no native dialect is a structural fault no engine can
    serve, so it still raises ``NativeDialectUnavailableError`` (escalation)
    rather than being narrowed past.

    Args:
        runtime_catalogs: Revision and catalog digests mapped to frozen
            runtime catalogs.
        route: Resolved ordered route.
        reread: Optional accessor for the catalogs as they stand now. When
            every rung is dead, the route resolves once more against it before
            the caller declares the route unavailable: a catalog refresh swaps
            the runtime catalogs (and their credential environment) with one
            assignment, and an admission caught across that swap must not fail
            a route the new generation serves (gemini-3.1-flash-lite's one
            Vertex rung, 7 such 503s an hour for one tenant, each landing on
            the "gateway catalog refreshed" line, production 2026-10-19).

    Returns:
        The dispatchable rung indexes with their resolved wires, plus every
        rung skipped as operationally dead.

    Raises:
        NativeDialectUnavailableError: A route deployment's provider has no
            native-dialect implementation.
        GatewayRoutingError: The authorized catalog is not loaded.
    """
    dispatchable = _dispatchable_once(runtime_catalogs, route)
    if reread is None or dispatchable.indexes or not dispatchable.dead:
        return dispatchable
    return _dispatchable_once(reread(), route)


def _dispatchable_once(
    runtime_catalogs: Mapping[tuple[str, str], NativeRuntimeCatalog],
    route: GatewayRoute,
) -> DispatchableRoute:
    """Resolve every rung of ``route`` once; see :func:`dispatchable_route_profiles`."""
    catalog = _authorized_runtime_catalog(runtime_catalogs, route)
    indexes: list[int] = []
    resolved_wires: list[tuple[GatewayWireProfile, NativeWireClient]] = []
    dead: list[DeadRung] = []
    for index, deployment in enumerate(route.deployments):
        try:
            resolved = _resolve_deployment_profile(catalog, deployment)
        except ADMISSION_DEAD_ERRORS as exc:
            dead.append(dead_rung(index, deployment, exc))
            continue
        indexes.append(index)
        resolved_wires.append(resolved)
    return DispatchableRoute(tuple(indexes), tuple(resolved_wires), tuple(dead))


def select_route_deployments(
    route: GatewayRoute,
    indexes: tuple[int, ...],
) -> GatewayRoute:
    """Return a route narrowed to ordered compatible deployment indexes.

    Args:
        route: Frozen ordered deployment route selected for the request.
        indexes: Strictly increasing indexes into the route deployments.

    Returns:
        The original route when every deployment remains, otherwise a new
        execution snapshot naming exactly the compatible deployments.

    Raises:
        ValueError: The selection is empty, unordered, repeated, or out of range.
    """
    deployments = route.deployments
    if route.resolved_route_id is not None and 0 not in indexes:
        raise ProviderParameterError(
            message=(
                "The requested route cannot serve this request. "
                "Choose another route or omit gateway.routing.route_id."
            ),
            param="gateway.routing.route_id",
            code="invalid_parameter",
        )
    if not indexes:
        raise ValueError("a narrowed route requires at least one deployment")
    if indexes != tuple(sorted(set(indexes))):
        raise ValueError("route deployment indexes must be unique and ordered")
    if indexes[0] < 0 or indexes[-1] >= len(deployments):
        raise ValueError("route deployment index is out of range")
    if indexes == tuple(range(len(deployments))):
        return route
    selected = tuple(deployments[index] for index in indexes)
    # A copy, so every per-request route fact (pins, placement) rides along.
    return route.model_copy(
        update={
            "snapshot": project_stage_selection(route.snapshot, indexes),
            "deployment": selected[0],
            "fallback_deployments": selected[1:],
        }
    )


def reorder_route_deployments(
    route: GatewayRoute,
    order: tuple[int, ...],
) -> GatewayRoute:
    """Return the route with its deployments in the given permutation.

    Unlike :func:`select_route_deployments` this changes dispatch order
    without narrowing: ``order`` must be a permutation of every current
    deployment index.

    Args:
        route: Frozen ordered deployment route selected for the request.
        order: Permutation of ``range(len(route.deployments))``.

    Returns:
        The original route when the order is unchanged, otherwise a new
        execution snapshot naming the same deployments in dispatch order.

    Raises:
        ValueError: The order is not a permutation of the route.
    """
    deployments = route.deployments
    if sorted(order) != list(range(len(deployments))):
        raise ValueError("route reorder requires a permutation of every deployment")
    if order == tuple(range(len(deployments))):
        return route
    if route.snapshot.model_stages and tuple(
        route.snapshot.stage_for_depth(i).stage_index for i in order
    ) != tuple(route.snapshot.stage_for_depth(i).stage_index for i in range(len(deployments))):
        raise ValueError("route scheduling cannot cross a model reference boundary")
    selected = tuple(deployments[index] for index in order)
    # A copy, so every per-request route fact (pins, placement) rides along.
    return route.model_copy(
        update={
            "snapshot": project_stage_selection(route.snapshot, order),
            "deployment": selected[0],
            "fallback_deployments": selected[1:],
        }
    )


def deployment_wire_entry(
    route: GatewayRoute,
    deployment: ExactModelDeployment,
    profile: GatewayWireProfile,
    upstream_payload: JsonObject,
    upstream_body: str | None = None,
    headers: dict[str, str] | None = None,
    stop_sequences: Sequence[str] = (),
    serialize_tool_calls: bool = False,
    throttle_redial_budget: int = 0,
    zdr_constrained: bool = False,
    native_tool_translation: Mapping[str, tuple[str, str | None, bool]] | None = None,
    capture_logprobs: bool = False,
) -> JsonObject:
    """Build one deployment's wire configuration for the admitted route.

    Args:
        route: Resolved ordered route owning the deployment.
        deployment: The certified deployment this entry dispatches to.
        profile: The deployment's resolved wire profile.
        upstream_payload: The fully built provider payload for this
            deployment's dialect and model identity.
        upstream_body: The exact frozen body string for body-signing
            dialects (Bedrock SigV4). When present it is sent verbatim, so
            ``upstream_payload`` is nulled out rather than doubling the
            boundary bytes for a value the data plane must not
            re-serialize.
        headers: Optional per-request headers overriding the profile's
            static wire headers (a beta token joining exactly the requests
            that carry its gated field).
        stop_sequences: Caller stop sequences the data plane must enforce on
            this rung's stream because the provider wire has no stop field
            (OpenAI Responses). Empty when the provider honours them itself.
        serialize_tool_calls: The caller sent ``parallel_tool_calls: false``
            and this rung's wire has no such control, so the data plane keeps
            one tool call per turn on its stream.
        throttle_redial_budget: How many post-backoff redials a throttle on
            this rung is worth for THIS request under the pool's
            ``throttle_redial`` schedule (the full schedule when the
            requesting organization's cached fraction here meets any
            authored threshold, a proportional share below it), so the data
            plane backs off and re-dials the rung that many times before the
            ladder advances. Zero keeps the rung failover-only.
        zdr_constrained: The payload was tightened to OpenRouter's ZDR routing
            constraint (``snapshot.zdr_constrained_deployment_ids``); the data
            plane echoes ``x-gateway-zdr-constrained: true`` when it serves.
        capture_logprobs: ``capture_logprobs_eligible``: the data plane may ask this
            rung for capture-only probabilities when the collector enables them.
        native_tool_translation: Mapping for restoring original tool names and call shapes on the
            return path.

    Returns:
        The JSON-compatible wire entry consumed by the data plane.
    """
    capabilities = deployment.gateway.capabilities
    stage = route.snapshot.stage_for_depth(
        route.snapshot.deployment_ids.index(deployment.deployment_id)
    )
    return {
        "provider": deployment.provider,
        "upstream": rung_upstream(deployment),  # the content-filter walk's provider identity
        "deployment_id": deployment.deployment_id,
        "exact_model_id": deployment.exact_model_id,
        "dialect": profile.dialect,
        "url": profile.url,
        "headers": dict(profile.headers) if headers is None else dict(headers),
        "model_id": profile.model_id,
        # A customer-managed (BYOK) rung: a rejected credential or exhausted
        # provider account there is the customer's own configuration, so the
        # data plane surfaces it as their 400 instead of operator deadness.
        "billing_customer_managed": profile.billing_customer_managed,
        "tenant_origin": profile.tenant_origin,  # opaque failures, tenant socket policy
        "timeout_seconds": profile.timeout_seconds,
        "upstream_payload": None if upstream_body is not None else upstream_payload,
        "upstream_body": upstream_body,
        "fireworks_reasoning_route_sha256": profile.fireworks_reasoning_route_sha256,
        "hunyuan_reasoning_route_sha256": profile.hunyuan_reasoning_route_sha256,
        "reasoning_output_exposed": profile.reasoning_output_exposed,
        "reasoning_output_hidden": reasoning_output_hidden(deployment.capabilities),
        # Gateway-emulated stop sequences: the stream is cut at the first
        # match and terminates with a stop-sequence reason. Empty for rungs
        # whose payload already carries the caller's stop field.
        "stop_sequences": list(stop_sequences),
        "serialize_tool_calls": serialize_tool_calls,
        # OpenRouter's Gemini rungs report cache writes as a subset of cache
        # reads (the creating call reads the written prefix back); the data
        # plane separates the two legs before settlement.
        "cache_writes_within_reads": (
            openrouter_chat_wire(deployment.provider, profile.dialect)
            and openrouter_cache_writes_within_reads(profile.model_id)
        ),
        # Codex native tools translated to function tools on a foreign wire;
        # the data plane inverts the tool-call responses back to the native
        # (namespaced / custom) shape the caller declared. Empty on native
        # Responses routes and every non-Codex request.
        "native_tool_translation": {
            mangled: list(origin) for mangled, origin in (native_tool_translation or {}).items()
        },
        # Mixed chat image output needs a larger bounded SSE frame and must
        # never regenerate an image after an empty completion.
        "image_output": (
            deployment.capabilities is not None and deployment.capabilities.emits_images
        ),
        # How many times a throttle here is re-dialed with backoff before
        # failover (the pool's schedule scaled by this request's cache at
        # stake); zero keeps the historical failover-only throttle.
        "throttle_redial_budget": throttle_redial_budget,
        "throttle_redial": None
        if stage.throttle_redial is None
        else stage.throttle_redial.model_dump(mode="json"),
        "idempotency_key": deployment_operation_key(route, deployment),
        # First-byte allowance overrides; absent ones take the serving defaults.
        "time_to_first_byte_base_seconds": capabilities.time_to_first_byte_base_seconds,
        "time_to_first_byte_seconds_per_million_input_tokens": (
            capabilities.time_to_first_byte_seconds_per_million_input_tokens
        ),
        "time_to_first_token_base_seconds": capabilities.time_to_first_token_base_seconds,
        # Failover-only tokens (`native_fallback_rules`): never a first-dial or unmatched successor.
        "failover_only_on": (
            None if capabilities.failover_only_on is None else list(capabilities.failover_only_on)
        ),
        "zdr_constrained": zdr_constrained,
        "code_assist_envelope": profile.code_assist_envelope is not None,  # nested answers
        "capture_logprobs": capture_logprobs,
        "rung_family": rung_family_index(route, deployment),  # throttle redial reserve
        **route.snapshot.public_provider_member(deployment.deployment_id),
    }


def native_serving_blockers(components: LocalGatewayComponents) -> tuple[str, ...]:
    """Name every loaded alias the native engine cannot serve, with reasons.

    Diagnostic over the ready generation: the catalog build already excludes an
    unservable alias, so this returns empty on a healthy worker. It stays as the
    all-or-nothing gate for the single-alias owned project gateway, whose one
    alias has nothing else to fall back to.

    Args:
        components: Loaded local gateway components.

    Returns:
        One display-safe blocker per unservable alias, in sorted alias order.
    """
    state = components.reloader.state
    blockers: list[str] = []
    for alias, revision_id, catalog_sha256 in sorted(state.authorities):
        runtime_catalog = state.runtime_catalogs.get((revision_id, catalog_sha256))
        normalized = state.normalized_catalogs.get((revision_id, catalog_sha256))
        if runtime_catalog is None or normalized is None:
            blockers.append(f"{alias}: the authorized catalog snapshot is not loaded")
            continue
        reasons = alias_native_blockers(alias, normalized, runtime_catalog)
        if reasons:
            blockers.append(f"{alias}: {', '.join(reasons)}")
    return tuple(blockers)
