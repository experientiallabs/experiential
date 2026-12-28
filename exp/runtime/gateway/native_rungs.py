"""Per-rung dispatch construction for the native bridge.

Admission hands the bridge an ordered route; this module turns one rung of
it into everything the data plane needs for that deployment: the frozen wire
entry, the dispatch signer, the frozen-body binding and the reasoning-carrier
authority. Rungs are shaped independently so a control (``parallel_tool_calls``
today) can be honored natively on one rung and emulated on the next without
the route-level request changing.

A rung the host flagged in ``snapshot.zdr_constrained_deployment_ids`` is
frozen with OpenRouter's zero-data-retention routing constraint on its payload
and the metadata opt-in header on its dispatch; a flagged rung on any other
wire fails closed here, never dispatching unconstrained.

A Chat Completions or Responses request with no cache marker of its own gets
Anthropic's five-minute automatic prompt caching on an Anthropic Messages or
Bedrock Converse rung (``automatic_prompt_caching``), unless the request is
routed under zero data retention or the organization, the operator or the rung
turned it off.

A Claude plan rung (``prepends_claude_code_billing_header``) leads its system
prompt with Claude Code's billing-header block after every other shaping, so a
Chat, Responses or Messages caller is served on the plan with its own system
content kept in order after the block (``claude_plan_billing``). An Antigravity
plan rung (``code_assist_envelope``) likewise nests its finished Gemini body in
the Cloud Code Assist envelope last (``code_assist_envelope``).

A rung whose authored dispatch policy sets ``upstream_priority`` (a self-hosted
vLLM lane) carries the caller's admission level as vLLM's ``priority`` field.

A rung whose authored dispatch policy sets ``upstream_session_id`` names the
conversation on every request (``x-session-id``, plus a ``session_id`` body
field on the OpenAI wires) so an upstream that pins sessions to cache-holding
servers keeps each conversation on one. Novita's origin gets the header
without authoring (``with_session_affinity``).

OpenRouter's sampling extras (``repetition_penalty``, ``min_p``, ``top_a``) are
set on each rung whose wire carries them and disclosed as dropped on the rest
(``rung_sampling_extras``), so the same request is honored on an OpenRouter or
self-hosted vLLM rung and served without them on a strict one.

A replayed tool call whose argument text encodes no JSON object reaches each
rung in the form its wire carries (``history_tool_arguments``); a rung that
sends the object stand-in discloses it. OpenAI's ``original`` image detail
likewise rides OpenAI's own API and is sent, disclosed, as ``high`` elsewhere
(``image_detail``).
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlsplit

from exp.common.core.artifacts import JsonObject, sha256_bytes
from exp.common.models.catalog import BillingSource
from exp.common.models.gateway_catalog import ExactModelDeployment
from exp.runtime.gateway.automatic_prompt_caching import (
    automatic_prompt_caching_applies,
    with_automatic_prompt_caching,
)
from exp.runtime.gateway.class_throttles import fast_on_rung, upstream_priority
from exp.runtime.gateway.contracts import AuthorizationSnapshot, GatewayApiSurface, GatewayRequest
from exp.runtime.gateway.native_admission import shape_parallel_tool_calls
from exp.runtime.gateway.native_dispatch import frozen_dispatch
from exp.runtime.gateway.native_execution import FrozenDispatchBinding, deployment_wire_entry
from exp.runtime.gateway.prompt_cache_affinity import provider_session_id
from exp.runtime.gateway.reasoning_carrier import (
    ReasoningCarrierAuthority,
    reasoning_carrier_authority,
    scheme_for_profile,
)
from exp.runtime.gateway.routing import GatewayRoute
from exp.runtime.gateway.rung_probe import AdmissionMemo
from exp.runtime.gateway.sampling_extras import (
    OPENROUTER_SAMPLING_EXTRAS,
    VLLM_SAMPLING_EXTRAS,
    SamplingExtraName,
    forward_sampling_extras,
)
from exp.runtime.models.providers import (
    emulated_gateway_capabilities,
    emulated_stop_sequences,
    require_gateway_provider,
)
from exp.runtime.models.providers.anthropic import safeguards_for_upstream
from exp.runtime.models.providers.base import GatewayWireProfile
from exp.runtime.models.providers.bedrock_requests import without_unaccepted_cache_points
from exp.runtime.models.providers.claude_plan_billing import with_claude_code_billing_header
from exp.runtime.models.providers.code_assist_envelope import wrap_code_assist_request
from exp.runtime.models.providers.errors import ProviderCapabilityError
from exp.runtime.models.providers.generation_parameter_validation import bounded_output_request
from exp.runtime.models.providers.history_tool_arguments import (
    history_tool_argument_disclosures,
)
from exp.runtime.models.providers.image_detail import original_image_detail_disclosures
from exp.runtime.models.providers.logprobs import (
    capture_logprobs_eligible,
    require_chat_logprobs,
    require_responses_logprobs,
)
from exp.runtime.models.providers.openrouter_routing import (
    constrain_openrouter_reasoning_off,
    constrain_openrouter_zero_data_retention,
    forward_provider_preferences,
    openrouter_chat_wire,
    openrouter_metadata_headers,
)
from exp.runtime.models.providers.protocol import (
    GatewayDispatchSigner,
    NativeWireClient,
    developer_role_rewrite_disclosure,
)
from exp.runtime.models.providers.wire_messages import anthropic_request_headers

NOVITA_HOST = "api.novita.ai"
"""Novita's origin host: its rungs pin a conversation by ``x-session-id``."""

SESSION_ID_HEADER = "x-session-id"
"""The header Novita, and any rung authored with ``upstream_session_id``, pins sessions by."""

SESSION_ID_BODY_FIELD = "session_id"
"""The body field an ``upstream_session_id`` rung names the conversation in."""

SESSION_ID_BODY_DIALECTS = frozenset({"openai_compatible", "openai_responses"})
"""The JSON wires the ``session_id`` body field is added on; others get the header only."""

_SESSION_FALLBACK_PREFIX = "xplr-"
"""The prefix of a per-request session id (caching off, or no conversation opening)."""

ZDR_CONSTRAINT_CAPABILITY = "zero_data_retention_constraint"
"""The capability a flagged rung's wire must express, named on the refusal."""

UPSTREAM_PRIORITY_DIALECTS = frozenset({"openai_compatible", "openai_responses"})
"""The wires a vLLM server answers, where its ``priority`` body field exists."""

UPSTREAM_PRIORITY = {2: 0, 1: 1, 0: 2}
"""vLLM ``priority`` per ``AuthorizationSnapshot.priority_admission`` level.

Pro 0, paying 1, free 2: vLLM's priority scheduler runs the lowest value
first and, when KV runs out, preempts the highest value first.
"""


@dataclass(frozen=True, slots=True)
class RungDispatch:
    """One deployment's frozen dispatch material plus its shaping disclosures.

    Attributes:
        wire_entry: The rung's frozen wire payload entry.
        signer: Per-dispatch request signer, or ``None`` for an unsigned wire.
        binding: Frozen dispatch binding, or ``None`` when the rung has none.
        carrier_authority: Reasoning-carrier authority for replayed reasoning.
        parallel_disclosure: Parallel-tool-call shaping disclosure, if any.
        output_disclosure: Output-token shaping disclosure, if any.
        developer_disclosure: Developer-role shaping disclosure, if any.
        reserved_output_tokens: Output tokens the reservation holds.
        sampling_disclosures: Sampling parameters the rung did not send.
        history_argument_disclosures: Replayed tool arguments the rung reshaped.
        image_detail_disclosures: The ``original`` image detail sent as ``high``
            on this rung; empty when the rung forwards it or no image asked for it.
    """

    wire_entry: JsonObject
    signer: GatewayDispatchSigner | None
    binding: FrozenDispatchBinding | None
    carrier_authority: ReasoningCarrierAuthority | None
    parallel_disclosure: str | None
    output_disclosure: str | None
    developer_disclosure: str | None
    reserved_output_tokens: int
    sampling_disclosures: tuple[str, ...] = ()
    history_argument_disclosures: tuple[str, ...] = ()
    image_detail_disclosures: tuple[str, ...] = ()

    @property
    def disclosures(self) -> tuple[str, ...]:
        """Every per-rung shaping disclosure this dispatch publishes."""
        return tuple(
            disclosure
            for disclosure in (
                self.parallel_disclosure,
                self.output_disclosure,
                self.developer_disclosure,
                *self.sampling_disclosures,
                *self.history_argument_disclosures,
                *self.image_detail_disclosures,
            )
            if disclosure is not None
        )


def build_rung_dispatch(
    route: GatewayRoute,
    deployment: ExactModelDeployment,
    profile: GatewayWireProfile,
    client: NativeWireClient,
    *,
    provider_request: GatewayRequest,
    public_request: GatewayRequest,
    authorization: AuthorizationSnapshot,
    throttle_redial_budget: int = 0,
    memo: AdmissionMemo | None = None,
) -> RungDispatch:
    """Preflight, shape and freeze ``provider_request`` for one route rung.

    ``throttle_redial_budget`` rides onto the wire entry unchanged: it is
    the admission-time count of post-backoff redials a throttle on this rung
    is worth under the pool's ``throttle_redial`` schedule for this request.
    ``memo`` is the admission's reuse of equal rungs' preflight and payload
    build (``rung_probe``): rungs that differ only by credential share one
    payload object, so every shaping step below copies what it changes.
    """
    memo = AdmissionMemo() if memo is None else memo
    require_gateway_provider(deployment.provider)
    memo.preflight(
        provider_request,
        deployment.gateway.capabilities,
        model_capabilities=deployment.capabilities,
        public_stream=public_request.stream,
        route_provider=deployment.provider,
        emulated_capabilities=emulated_gateway_capabilities(
            profile.dialect, emulate_parallel_tool_calls=True
        ),
    )
    rung_request, parallel_disclosure = shape_parallel_tool_calls(
        provider_request, deployment.gateway.capabilities
    )
    developer_disclosure = developer_role_rewrite_disclosure(
        profile.dialect, provider_request, deployment.gateway.capabilities
    )
    capabilities = deployment.capabilities
    rung_request, output_bound = bounded_output_request(
        profile,
        rung_request,
        model_maximum_output_tokens=(
            capabilities.maximum_output_tokens if capabilities is not None else None
        ),
        context_window_tokens=(
            capabilities.context_window_tokens if capabilities is not None else None
        ),
    )
    output_disclosure = (
        f"max_tokens->default({output_bound};{profile.dialect};declared_bound)"
        if provider_request.maximum_output_tokens is None
        and rung_request.maximum_output_tokens is not None
        else None
    )
    if rung_request.surface == GatewayApiSurface.CHAT_COMPLETIONS:
        require_chat_logprobs((profile,), rung_request)
    require_responses_logprobs((profile,), rung_request)
    # Auto-mode safeguards ride only an attempt on Anthropic's own API; the
    # payload and the beta header below both read this per-rung request.
    rung_request = safeguards_for_upstream(profile.url, rung_request)
    # Rungs that shaped the request alike hold one object, so they share the build.
    rung_request = memo.shaped_request(provider_request, rung_request)
    upstream_payload = memo.stream_payload(profile, rung_request, capabilities, deployment.provider)
    zdr_constrained = deployment.deployment_id in route.snapshot.zdr_constrained_deployment_ids
    if automatic_prompt_caching_applies(
        deployment, profile, rung_request, authorization, zdr_constrained=zdr_constrained
    ):
        # A Chat or Responses caller with no markers of its own: ask an
        # Anthropic-wire rung for its five-minute automatic cache.
        upstream_payload = with_automatic_prompt_caching(upstream_payload, profile.dialect)
        if profile.cache_point_positions is not None:
            # A Bedrock rung that declares its checkpoint positions keeps the
            # gateway's own breakpoint only where the model accepts one.
            upstream_payload = without_unaccepted_cache_points(
                upstream_payload, profile.cache_point_positions
            )
    upstream_payload, sampling_disclosures = forward_sampling_extras(
        upstream_payload,
        rung_request.sampling_extras,
        rung_sampling_extras(deployment, profile.dialect),
    )
    if rung_request.provider_preferences is not None and openrouter_chat_wire(
        deployment.provider, profile.dialect
    ):
        # Only the caller's data-policy keys reach OpenRouter; routing keys
        # were resolved against our own rungs at admission.
        upstream_payload = forward_provider_preferences(
            upstream_payload, rung_request.provider_preferences
        )
    if openrouter_chat_wire(deployment.provider, profile.dialect):
        # After the caller's preferences, which replace the provider object.
        upstream_payload = constrain_openrouter_reasoning_off(upstream_payload)
    dispatch_policy = deployment.gateway.dispatch
    if (
        dispatch_policy is not None
        and dispatch_policy.upstream_priority
        and profile.dialect in UPSTREAM_PRIORITY_DIALECTS
    ):
        # Only a rung the host authored as self-hosted vLLM: every other
        # provider would receive an unknown field.
        upstream_payload = {
            **upstream_payload,
            "priority": upstream_priority(authorization, deployment, UPSTREAM_PRIORITY),
        }
        if fast_on_rung(authorization, deployment):
            # vLLM bills no processing tier: a :fast request's tier is ours
            # to serve (class_throttles), so the field never reaches it.
            upstream_payload.pop("service_tier", None)
    if (
        dispatch_policy is not None
        and dispatch_policy.access_programs
        and profile.dialect == "openai_responses"
    ):
        # Deployment-authored OpenAI access-program opt-ins (Daybreak). The
        # caller never sends these: the Messages lane has no such field, so the
        # host injects them for the one lane an operator authored with them.
        # Only the Responses wire carries access_programs; every other provider
        # would receive an unknown field.
        upstream_payload = {
            **upstream_payload,
            "access_programs": dict(dispatch_policy.access_programs),
        }
    authored_session_id = (
        upstream_session_id(rung_request, authorization)
        if dispatch_policy is not None and dispatch_policy.upstream_session_id
        else None
    )
    if authored_session_id is not None and profile.dialect in SESSION_ID_BODY_DIALECTS:
        # Only a rung the host authored for it: a strict upstream may refuse
        # an unknown body field.
        upstream_payload = memo.session_tagged_payload(
            upstream_payload, SESSION_ID_BODY_FIELD, authored_session_id
        )
    if profile.dialect == "anthropic_messages" and profile.prepends_claude_code_billing_header:
        # A Claude plan serves only payloads led by Claude Code's billing-header
        # block; last, so every caller shaping above keeps its order after it.
        upstream_payload = with_claude_code_billing_header(upstream_payload)
    if profile.code_assist_envelope is not None:
        # An Antigravity plan rung: nest the finished Gemini body in the Code
        # Assist envelope, last, so every shaping above lands inside it.
        upstream_payload = wrap_code_assist_request(
            upstream_payload,
            profile.code_assist_envelope,
            session_id=rung_request.provider_session_id,
        )
    request_headers = (
        anthropic_request_headers(dict(profile.headers), rung_request)
        if profile.dialect == "anthropic_messages"
        else None
    )
    if zdr_constrained:
        upstream_payload, request_headers = zdr_constrained_dispatch(
            deployment, profile, upstream_payload
        )
    request_headers = with_session_affinity(
        profile, rung_request, request_headers, authored_session_id=authored_session_id
    )
    upstream_payload = memo.identified_payload(
        profile,
        upstream_payload,
        openai_identifier=authorization.openai_safety_identifier
        or public_request.safety_identifier,
        gemini_identifier=authorization.gemini_safety_identifier,
        anthropic_identifier=(
            authorization.anthropic_safety_identifier
            if deployment.provider == "anthropic"
            and deployment.billing_source is BillingSource.HOST_MANAGED
            and not profile.prepends_claude_code_billing_header
            else None
        ),
    )
    upstream_body, signer = frozen_dispatch(profile, client, upstream_payload)
    wire_entry = deployment_wire_entry(
        route,
        deployment,
        profile,
        upstream_payload,
        upstream_body,
        headers=request_headers,
        stop_sequences=emulated_stop_sequences(profile.dialect, rung_request),
        serialize_tool_calls=rung_request.serialize_tool_calls,
        throttle_redial_budget=throttle_redial_budget,
        native_tool_translation=rung_request.native_tool_translation,
        zdr_constrained=zdr_constrained,
        capture_logprobs=capture_logprobs_eligible(profile, rung_request, caller=public_request),
    )
    binding = (
        None
        if signer is None or upstream_body is None
        else FrozenDispatchBinding(
            url=profile.url,
            body_sha256=sha256_bytes(upstream_body.encode("utf-8")),
        )
    )
    carrier_scheme = scheme_for_profile(profile)
    carrier_authority = (
        None
        if carrier_scheme is None
        else reasoning_carrier_authority(
            authorization=authorization,
            exact_model_id=deployment.exact_model_id,
            pool_id=route.snapshot.stage_for_depth(
                route.snapshot.deployment_ids.index(deployment.deployment_id)
            ).pool_id,
            deployment=deployment,
            profile=profile,
            scheme=carrier_scheme,
        )
    )
    return RungDispatch(
        wire_entry=wire_entry,
        signer=signer,
        binding=binding,
        carrier_authority=carrier_authority,
        parallel_disclosure=parallel_disclosure,
        output_disclosure=output_disclosure,
        developer_disclosure=developer_disclosure,
        reserved_output_tokens=output_bound,
        sampling_disclosures=sampling_disclosures,
        history_argument_disclosures=history_tool_argument_disclosures(profile, rung_request),
        image_detail_disclosures=original_image_detail_disclosures(profile, rung_request),
    )


def rung_sampling_extras(
    deployment: ExactModelDeployment, dialect: str
) -> frozenset[SamplingExtraName]:
    """The OpenRouter sampling extras one rung's wire carries.

    OpenRouter's Chat Completions wire documents all three. A compatible rung
    declaring ``supports_vllm_sampling`` takes ``repetition_penalty`` and
    ``min_p`` without requiring priority scheduling. An authored
    ``upstream_priority`` policy also declares a self-hosted vLLM wire and
    carries those same extras. Neither declaration supports ``top_a``.
    Every other wire carries none: the catalog's generic
    ``openai-compatible`` provider also covers resellers (Groq, Mistral, xAI,
    Cerebras and others) that refuse unknown body fields with a 400, and a
    provider 400 does not fail over, so the extras are dropped there with
    disclosure rather than sent.

    Args:
        deployment: The rung.
        dialect: The rung's resolved wire dialect.

    Returns:
        The extras to set on this rung's payload.
    """
    if openrouter_chat_wire(deployment.provider, dialect):
        return OPENROUTER_SAMPLING_EXTRAS
    policy = deployment.gateway.dispatch
    vllm_sampling = deployment.gateway.capabilities.supports_vllm_sampling
    priority_vllm = policy is not None and policy.upstream_priority
    if dialect == "openai_compatible" and (vllm_sampling or priority_vllm):
        return VLLM_SAMPLING_EXTRAS
    return frozenset()


def zdr_constrained_dispatch(
    deployment: ExactModelDeployment,
    profile: GatewayWireProfile,
    upstream_payload: JsonObject,
) -> tuple[JsonObject, dict[str, str]]:
    """Tighten one flagged rung's payload and headers to OpenRouter's ZDR constraint.

    Args:
        deployment: The flagged rung.
        profile: Its resolved wire profile.
        upstream_payload: The payload the dialect built for it.

    Returns:
        The payload with ``provider.zdr`` / ``provider.data_collection`` forced
        strict and the rung's headers plus the OpenRouter metadata opt-in.

    Raises:
        ProviderCapabilityError: The rung is not an OpenRouter Chat Completions
            wire, so no request field can express the constraint; the request
            fails closed rather than dispatching to a retaining upstream.
    """
    if not openrouter_chat_wire(deployment.provider, profile.dialect):
        raise ProviderCapabilityError(capability=ZDR_CONSTRAINT_CAPABILITY)
    return (
        constrain_openrouter_zero_data_retention(upstream_payload),
        openrouter_metadata_headers(dict(profile.headers)),
    )


def with_session_affinity(
    profile: GatewayWireProfile,
    rung_request: GatewayRequest,
    request_headers: dict[str, str] | None,
    *,
    authored_session_id: str | None = None,
) -> dict[str, str] | None:
    """Name the conversation in ``x-session-id`` where the upstream pins by session.

    A rung authored with ``upstream_session_id`` always gets the header, with
    ``authored_session_id`` (:func:`upstream_session_id`). A rung served from
    Novita's origin gets it unauthored whenever admission derived a
    ``provider_session_id``. Either value is tenant-namespaced, never the
    caller's raw key. Every other rung, and a Novita request with no session
    id (prompt caching off, or no user turn), keeps its headers unchanged.

    Args:
        profile: The rung's resolved wire profile.
        rung_request: The request this rung dispatches.
        request_headers: Per-request headers already composed, or ``None`` for
            the profile's static headers.
        authored_session_id: The id an ``upstream_session_id`` rung sends, or
            ``None`` when the rung is not authored for it.

    Returns:
        The headers to dispatch with, the profile's static ones merged in when
        the session header is added.
    """
    session_id = authored_session_id
    if session_id is None and (urlsplit(profile.url).hostname or "").lower() == NOVITA_HOST:
        session_id = rung_request.provider_session_id
    if session_id is None:
        return request_headers
    base = dict(profile.headers) if request_headers is None else request_headers
    return {**base, SESSION_ID_HEADER: session_id}


def upstream_session_id(rung_request: GatewayRequest, authorization: AuthorizationSnapshot) -> str:
    """Return the conversation id an ``upstream_session_id`` rung sends, always one.

    Admission's ``provider_session_id`` when it derived one (the caller's
    ``prompt_cache_key``, else the conversation's opening, both namespaced by
    organization and identity), else the same derivation run here. An
    organization with prompt caching off is promised no gateway-derived cache
    affinity and no forwarded ``prompt_cache_key`` (``prompt_caching``), so
    each of its requests is its own session, keyed on its request id, as is
    a request with no user turn to open on.

    Args:
        rung_request: The request this rung dispatches.
        authorization: Frozen authority for the accepted request.

    Returns:
        An ``xpls-`` digest stable across the conversation's turns, or an
        ``xplr-`` digest of the request id when caching is off or the
        conversation has no opening.
    """
    if rung_request.provider_session_id is not None:
        return rung_request.provider_session_id
    derived = (
        None
        if authorization.prompt_caching_disabled
        else provider_session_id(
            rung_request,
            organization_id=str(authorization.organization_id),
            identity_id=str(authorization.identity_id),
        )
    )
    if derived is not None:
        return derived
    digest = sha256_bytes(
        "\x1f".join(
            (str(authorization.organization_id), "request", authorization.request_id)
        ).encode()
    )
    return f"{_SESSION_FALLBACK_PREFIX}{digest[:48]}"
