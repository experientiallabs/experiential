"""Rung capability probing, with per-admission reuse of what only a rung's wire semantics decide.

A route usually repeats one wire: the same provider model on several
credentials, or several lanes of one pool. Admission probes every rung
(capability preflight and a trial payload build, once per selection pass)
and then builds every rung's dispatch payload, so on a long prompt each of
those whole-history walks would repeat once per rung and pass.
:class:`AdmissionMemo` keeps each outcome for the admission that computed it
and hands the same result to every later rung whose inputs are equal.

Equal means: the very same request object (never an equal copy built
elsewhere), and an equal wire profile once its credential-only fields are
cleared (:func:`wire_semantics`). Per-rung shaping (the output bound, the
parallel-tool-call control, Anthropic safeguards) copies the request it
changes, so :meth:`AdmissionMemo.shaped_request` hands every rung whose shaping
of one source request produced an equal copy that one copy, and those rungs
then share their checks and build. Payload builders and preflight
never read those fields: the credential travels in the rung's own headers, and
the receipt and recovery binding are dispatch and recovery evidence. A
payload is therefore exactly what an uncached build returns, and rungs that
share one hold the same object, which the admission reply encodes once.
Callers treat a returned payload as frozen: every later per-rung shaping step
copies what it changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from exp.common.core.artifacts import JsonObject
from exp.common.models import ModelCapabilities
from exp.common.models.catalog import GatewayDeploymentCapabilities
from exp.runtime.gateway.contracts import GatewayRequest
from exp.runtime.gateway.native_image_output import image_aware_stream_payload
from exp.runtime.gateway.native_reasoning import rung_provider_request
from exp.runtime.gateway.routing import GatewayRoute
from exp.runtime.gateway.surfaces import GatewayApiSurface, prompt_parameter
from exp.runtime.models.providers import emulated_gateway_capabilities, preflight_gateway_request
from exp.runtime.models.providers.anthropic import ANTHROPIC_BASE_URL
from exp.runtime.models.providers.base import GatewayWireProfile
from exp.runtime.models.providers.errors import (
    ProviderCapabilityError,
    ProviderParameterError,
    ProviderResponseError,
)
from exp.runtime.models.providers.gemini_requests import with_gemini_safety_identifier
from exp.runtime.models.providers.generation_parameter_validation import bounded_output_request
from exp.runtime.models.providers.openai_payloads import with_openai_safety_identifier
from exp.runtime.models.providers.protocol import NativeWireClient

_ResolvedWires = tuple[tuple[GatewayWireProfile, NativeWireClient], ...]


def _with_anthropic_identifier(payload: JsonObject, url: str, identifier: str | None) -> JsonObject:
    """Override only direct Messages metadata without mutating a shared body."""
    if identifier is None or url != f"{ANTHROPIC_BASE_URL}/messages":
        return payload
    metadata = payload.get("metadata")
    fields = metadata if isinstance(metadata, dict) else {}
    return {**payload, "metadata": {**fields, "user_id": identifier}}


def wire_semantics(profile: GatewayWireProfile) -> GatewayWireProfile:
    """Return ``profile`` without the fields that only identify its credential.

    Two rungs on different keys for the same provider model compare equal
    here, and everything a payload builder or preflight reads is unchanged.

    Args:
        profile: One resolved rung's wire profile.

    Returns:
        The profile with empty headers, no credential receipt and no recovery
        binding (``profile`` itself when it carries none of them).
    """
    if (
        not profile.headers
        and profile.credential_receipt is None
        and profile.recovery_binding is None
    ):
        return profile
    return replace(profile, headers={}, credential_receipt=None, recovery_binding=None)


@dataclass(frozen=True)
class _PayloadKey:
    """The inputs one stream payload build reads.

    Attributes:
        profile: The rung's wire semantics (:func:`wire_semantics`).
        request: The exact request object the build shaped.
        capabilities: The deployment's model capabilities.
        provider: The deployment's catalog provider.
    """

    profile: GatewayWireProfile
    request: GatewayRequest
    capabilities: ModelCapabilities | None
    provider: str

    def matches(self, other: _PayloadKey) -> bool:
        """Whether ``other`` reads exactly these inputs (the request by identity)."""
        return (
            self.request is other.request
            and self.provider == other.provider
            and self.capabilities == other.capabilities
            and self.profile == other.profile
        )


@dataclass(frozen=True)
class _PreflightKey:
    """The inputs one capability preflight reads.

    Attributes:
        request: The exact request object checked.
        capabilities: The deployment's protocol capabilities.
        model_capabilities: The deployment's model capabilities.
        public_stream: The caller's declared streaming intent.
        route_provider: The deployment's catalog provider.
        emulated_capabilities: Capabilities the data plane emulates on the rung.
    """

    request: GatewayRequest
    capabilities: GatewayDeploymentCapabilities
    model_capabilities: ModelCapabilities | None
    public_stream: bool | None
    route_provider: str
    emulated_capabilities: frozenset[str]

    def matches(self, other: _PreflightKey) -> bool:
        """Whether ``other`` checks exactly these inputs (the request by identity)."""
        return (
            self.request is other.request
            and self.public_stream == other.public_stream
            and self.route_provider == other.route_provider
            and self.emulated_capabilities == other.emulated_capabilities
            and self.capabilities == other.capabilities
            and self.model_capabilities == other.model_capabilities
        )


@dataclass
class AdmissionMemo:
    """Outcomes one admission already computed, reused for equal rungs.

    Only successes are kept: a rejecting rung raises again on its own inputs,
    so every refusal keeps its exact exception. The memo holds its keys'
    requests alive, so an identity match can never be a recycled object. It
    lives for one admission and is never retained on the in-flight request.

    Attributes:
        payloads: Built stream payloads with the inputs that produced them.
        labeled: Provider-specific copies, shared only for the same body, endpoint and ID.
        preflights: Inputs whose capability preflight passed.
        shaped: Per-rung shaped copies, each with the source request it was shaped from.
        session_tagged: Payload copies carrying a ``session_id`` body field, each
            with the source payload and the id it was tagged with.
    """

    payloads: list[tuple[_PayloadKey, JsonObject]] = field(default_factory=list)
    labeled: list[tuple[JsonObject, tuple[str, str, str], JsonObject]] = field(
        default_factory=list, repr=False
    )
    preflights: list[_PreflightKey] = field(default_factory=list)
    shaped: list[tuple[GatewayRequest, GatewayRequest]] = field(default_factory=list)
    session_tagged: list[tuple[JsonObject, str, JsonObject]] = field(
        default_factory=list, repr=False
    )

    @property
    def builds(self) -> int:
        """Payload builds actually run (every other request for one was reused)."""
        return len(self.payloads)

    def shaped_request(self, source: GatewayRequest, shaped: GatewayRequest) -> GatewayRequest:
        """Return one rung's shaped request, as the very object an equal earlier shaping returned.

        Per-rung shaping copies ``source`` whenever it changes a field, so two
        rungs that shape it the same way would hold equal but distinct requests
        and never share a check or a payload build. Comparing such copies is
        cheap: a copy shares every unchanged field's value with ``source``.

        Args:
            source: The request the rung's shaping started from.
            shaped: The request that shaping returned for this rung.

        Returns:
            ``shaped`` itself when it is ``source`` or new, else the earlier,
            equal copy of the same ``source``.
        """
        if shaped is source:
            return shaped
        for known_source, known in self.shaped:
            if known_source is source and known == shaped:
                return known
        self.shaped.append((source, shaped))
        return shaped

    def stream_payload(
        self,
        profile: GatewayWireProfile,
        request: GatewayRequest,
        capabilities: ModelCapabilities | None,
        provider: str,
    ) -> JsonObject:
        """Return :func:`image_aware_stream_payload` for one rung, building it once per inputs.

        Args:
            profile: The rung's resolved wire profile.
            request: The rung's shaped provider request.
            capabilities: The deployment's model capabilities.
            provider: The deployment's catalog provider.

        Returns:
            The payload, shared with every earlier rung of equal inputs; the
            caller must not mutate it.

        Raises:
            ProviderCapabilityError: As the builder raises for this rung.
            ProviderParameterError: As the builder raises for this rung.
            ProviderResponseError: As the builder raises for this rung.
        """
        key = _PayloadKey(wire_semantics(profile), request, capabilities, provider)
        for known, payload in self.payloads:
            if known.matches(key):
                return payload
        payload = image_aware_stream_payload(profile, request, capabilities, provider)
        self.payloads.append((key, payload))
        return payload

    def session_tagged_payload(
        self, payload: JsonObject, field_name: str, session_id: str
    ) -> JsonObject:
        """Share one copy of ``payload`` carrying ``field_name: session_id`` across equal rungs.

        Rungs that differ only by credential hold one payload object; tagging
        each with its own copy would make the admission reply write the body
        once per rung. The source is compared by identity and kept alive here.

        Args:
            payload: The rung's payload before the session field.
            field_name: The body field that names the conversation.
            session_id: The conversation id to set.

        Returns:
            The tagged copy an earlier equal call returned, else a new one.
        """
        for source, known, tagged in self.session_tagged:
            if source is payload and known == session_id:
                return tagged
        tagged = {**payload, field_name: session_id}
        self.session_tagged.append((payload, session_id, tagged))
        return tagged

    def identified_payload(
        self,
        profile: GatewayWireProfile,
        payload: JsonObject,
        *,
        openai_identifier: str | None,
        gemini_identifier: str | None,
        anthropic_identifier: str | None = None,
    ) -> JsonObject:
        """Share a labeled copy across credentials without changing the preflight payload.

        The admission reply writes a repeated body just once by object identity.
        Keep the source alive and compare by identity to avoid a full history scan.
        """
        if profile.code_assist_envelope is not None:
            return payload
        if profile.dialect == "gemini_generate_content":
            identifier, attach = gemini_identifier, with_gemini_safety_identifier
        elif profile.dialect == "anthropic_messages":
            identifier, attach = anthropic_identifier, _with_anthropic_identifier
        else:
            identifier, attach = openai_identifier, with_openai_safety_identifier
        if identifier is None:
            return payload
        key = (profile.dialect, profile.url, identifier)
        for source, known, labeled in self.labeled:
            if source is payload and key == known:
                return labeled
        labeled = attach(payload, profile.url, identifier)
        if labeled is not payload:
            self.labeled.append((payload, key, labeled))
        return labeled

    def preflight(
        self,
        request: GatewayRequest,
        capabilities: GatewayDeploymentCapabilities,
        *,
        model_capabilities: ModelCapabilities | None,
        public_stream: bool | None,
        route_provider: str,
        emulated_capabilities: frozenset[str],
    ) -> None:
        """Run :func:`preflight_gateway_request` unless equal inputs already passed it.

        Args:
            request: The rung's shaped provider request.
            capabilities: The deployment's protocol capabilities.
            model_capabilities: The deployment's model capabilities.
            public_stream: The caller's declared streaming intent.
            route_provider: The deployment's catalog provider.
            emulated_capabilities: Capabilities the data plane emulates on the rung.

        Raises:
            ProviderCapabilityError: A present request feature is unsupported.
        """
        key = _PreflightKey(
            request,
            capabilities,
            model_capabilities,
            public_stream,
            route_provider,
            emulated_capabilities,
        )
        if any(known.matches(key) for known in self.preflights):
            return
        preflight_gateway_request(
            request,
            capabilities,
            model_capabilities=model_capabilities,
            public_stream=public_stream,
            route_provider=route_provider,
            emulated_capabilities=emulated_capabilities,
        )
        self.preflights.append(key)


def protocol_compatible_indexes(
    route: GatewayRoute,
    resolved_wires: _ResolvedWires,
    provider_request: GatewayRequest,
    *,
    public_stream: bool | None,
    emulate_parallel_tool_calls: bool = False,
    memo: AdmissionMemo | None = None,
) -> tuple[tuple[int, ...], tuple[ProviderParameterError | ProviderCapabilityError, ...]]:
    """Select rungs that pass capability preflight and payload build.

    Args:
        route: Frozen route aligned with ``resolved_wires``.
        resolved_wires: Ordered wire profiles and clients per deployment.
        provider_request: Streaming-forced request to validate.
        public_stream: The caller's declared streaming intent.
        emulate_parallel_tool_calls: Admit ``parallel_tool_calls`` as emulated.
        memo: The admission's reuse of equal rungs' checks and builds; a
            fresh one (reuse within this call only) when omitted.

    Returns:
        Ordered compatible indexes and every rung's rejection in route
        order, so the caller can distinguish a route-wide capability gap
        from rungs declining for different reasons. A payload builder that
        cannot represent the conversation as sent (for example an assistant
        turn with neither text nor a tool call) counts as a rung rejection
        on ``messages``, so a caller-shaped transcript is refused with a
        field-specific 400 instead of escaping admission as an internal
        failure.
    """
    memo = AdmissionMemo() if memo is None else memo
    indexes: list[int] = []
    errors: list[ProviderParameterError | ProviderCapabilityError] = []
    for index, (deployment, (profile, _client)) in enumerate(
        zip(route.deployments, resolved_wires, strict=True)
    ):
        # Each rung is probed with the request IT would dispatch: a
        # reasoning-pinned route's fallback rung sees the request without the
        # pinned provider's sealed reasoning, exactly as the dispatch build
        # shapes it, so the builder's foreign-block rejection never narrows a
        # legitimate failover rung out of the ladder.
        source = rung_request = rung_provider_request(route, deployment, provider_request)
        try:
            capabilities = deployment.capabilities
            rung_request, _bound = bounded_output_request(
                profile,
                rung_request,
                model_maximum_output_tokens=(
                    capabilities.maximum_output_tokens if capabilities is not None else None
                ),
                context_window_tokens=(
                    capabilities.context_window_tokens if capabilities is not None else None
                ),
            )
            rung_request = memo.shaped_request(source, rung_request)
            memo.preflight(
                rung_request,
                deployment.gateway.capabilities,
                model_capabilities=deployment.capabilities,
                public_stream=public_stream,
                route_provider=deployment.provider,
                emulated_capabilities=emulated_gateway_capabilities(
                    profile.dialect, emulate_parallel_tool_calls=emulate_parallel_tool_calls
                ),
            )
            memo.stream_payload(profile, rung_request, capabilities, deployment.provider)
        except (ProviderParameterError, ProviderCapabilityError) as exc:
            errors.append(exc)
            continue
        except ProviderResponseError as exc:
            errors.append(_unrepresentable_messages_error(exc, rung_request.surface))
            continue
        indexes.append(index)
    return tuple(indexes), tuple(errors)


def _unrepresentable_messages_error(
    exc: ProviderResponseError, surface: GatewayApiSurface
) -> ProviderParameterError:
    """Turn a payload builder's transcript rejection into a prompt-field parameter error.

    ``exc`` is the builder's gateway-authored reason the conversation cannot be
    encoded on this wire; ``surface`` names the field it arrived in. The result is
    a field-specific pre-dispatch rejection the shared admit handler maps to a
    caller-facing invalid request.
    """
    return ProviderParameterError(
        message=(
            f"This model route cannot encode the conversation as sent: {exc}. "
            "Fix the message history or choose a different model."
        ),
        param=prompt_parameter(surface),
        code="invalid_parameter",
    )
