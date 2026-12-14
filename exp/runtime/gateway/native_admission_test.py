"""Rung-preference units; admission coercions are exercised e2e in native_bridge_test.py."""

import base64
from typing import Literal, cast

import pytest

from exp.common.core.artifacts import JsonObject
from exp.common.models.catalog import (
    BillingSource,
    GatewayDeploymentCapabilities,
    GatewayDeploymentMetadata,
    GatewayRungDispatchPolicy,
    GatewayServiceTierPrices,
    GatewayTokenPrices,
)
from exp.common.models.content import (
    AudioContentPart,
    DocumentContentPart,
    ImageContentPart,
    MediaHandle,
    TextContentPart,
    VideoContentPart,
)
from exp.common.models.gateway_catalog import ExactModelDeployment, FailoverMode
from exp.common.models.gateway_chains import ModelExecutionStage
from exp.common.models.model import ModelCapabilities, ToolCall
from exp.runtime.anthropic_protocol.requests import decode_messages
from exp.runtime.gateway.affinity import (
    affinity_fingerprint,
    affinity_seed_material,
    affinity_weighted_rungs,
    rendezvous_order,
)
from exp.runtime.gateway.contracts import (
    AuthorizationSnapshot,
    DirectTarget,
    GatewayApiSurface,
    GatewayFailure,
    GatewayFailureClass,
    GatewayMessage,
    GatewayNamedToolChoice,
    GatewayRequest,
    GatewayToolDefinition,
)
from exp.runtime.gateway.execution_snapshot import ExecutionSnapshot
from exp.runtime.gateway.health import DeploymentHealthRegistry
from exp.runtime.gateway.native_accounting import NativeAttemptAccounting
from exp.runtime.gateway.native_admission import (
    _affinity_ordered_rungs,
    _prefer_cache_capable_rungs,
    admitted_route_requests,
    protocol_compatible_indexes,
    route_rejection,
    shape_parallel_tool_calls,
)
from exp.runtime.gateway.native_dispatch import NativeWireClient
from exp.runtime.gateway.native_execution import deployment_health_key
from exp.runtime.gateway.prompt_caching import (
    PROMPT_CACHING_BEST_EFFORT,
    PROMPT_CACHING_OFF_SUFFIX,
)
from exp.runtime.gateway.prompt_size import MAXIMUM_BYTES_PER_TOKEN, TEMPLATE_RESERVE_TOKENS
from exp.runtime.gateway.reasoning_blocks import ExposedReasoningContentBlock
from exp.runtime.gateway.recovery import SessionRecoveryRegistry
from exp.runtime.gateway.routing import GatewayRoute
from exp.runtime.gateway.sticky_affinity import StickySpillRegistry
from exp.runtime.gateway.tool_contracts import GatewayAllowedToolsChoice
from exp.runtime.models.providers.allowed_tools import ALLOWED_TOOLS_DISCLOSURE
from exp.runtime.models.providers.base import GatewayWireProfile
from exp.runtime.models.providers.dialect_dispatch import (
    IMAGE_INPUT_DROP_DISCLOSURE,
    IMAGE_INPUT_PLACEHOLDER,
    TOOL_RESULT_DOCUMENT_DROP_DISCLOSURE,
    dialect_stream_payload,
    image_input_notice,
)
from exp.runtime.models.providers.errors import ProviderCapabilityError, ProviderParameterError
from exp.runtime.models.providers.streaming_requests import route_generation_parameter_requests
from exp.runtime.openai_protocol.requests import decode_chat, decode_responses


def _deployment(
    deployment_id: str,
    *,
    provider: str = "openai-compatible",
    gateway: GatewayDeploymentMetadata | None = None,
) -> ExactModelDeployment:
    """Build one exact deployment for rung-preference tests."""
    return ExactModelDeployment(
        deployment_id=deployment_id,
        source_alias=deployment_id,
        exact_model_id="exact-one",
        connection=f"connection-{deployment_id}",
        provider=provider,
        provider_model="provider-model",
        connection_sha256="b" * 64,
        capabilities_sha256="c" * 64,
        capabilities=ModelCapabilities(maximum_output_tokens=128_000),
        gateway=gateway or GatewayDeploymentMetadata(),
    )


def _mixed_route(
    failover_mode: str,
    deployments: tuple[ExactModelDeployment, ...] = (),
    surface: GatewayApiSurface = GatewayApiSurface.MESSAGES,
) -> GatewayRoute:
    """Build one two-rung route whose FIRST rung drops cache markers."""
    deployments = deployments or (_deployment("shim"), _deployment("native"))
    authorization = AuthorizationSnapshot(
        request_id="request-one",
        organization_id="organization-one",
        identity_id="identity-one",
        virtual_key_id="key-one",
        alias="public-model",
        alias_revision_id="revision-one",
        target=DirectTarget(pool_id="pool-one"),
        surface=surface,
        catalog_sha256="a" * 64,
        canonical_request_sha256="d" * 64,
        deadline_monotonic=1.0,
    )
    return GatewayRoute(
        snapshot=ExecutionSnapshot(
            authorization=authorization,
            exact_model_id="exact-one",
            pool_id="pool-one",
            deployment_ids=tuple(item.deployment_id for item in deployments),
            failover_mode=cast(FailoverMode, failover_mode),
        ),
        deployment=deployments[0],
        fallback_deployments=deployments[1:],
        route_reason="direct",
    )


def _wires() -> tuple[tuple[GatewayWireProfile, NativeWireClient], ...]:
    """Pair one marker-dropping and one marker-honoring rung, shim first."""
    shim = GatewayWireProfile(dialect="openai_compatible", url="https://shim.test")
    native = GatewayWireProfile(dialect="anthropic_messages", url="https://anthropic.test")
    client = cast(NativeWireClient, object())
    return ((shim, client), (native, client))


def _marked_request() -> GatewayRequest:
    """Build one Messages request carrying a system cache marker."""
    return GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(
            GatewayMessage(
                role="system",
                content="cached prompt",
                provider_text_blocks=(
                    {
                        "type": "text",
                        "text": "cached prompt",
                        "cache_control": {"type": "ephemeral"},
                    },
                ),
            ),
            GatewayMessage(role="user", content="hi"),
        ),
    )


def test_omitted_cap_narrows_past_unbounded_rungs_without_limiting_survivors() -> None:
    """Unknown metadata fails closed per rung rather than poisoning a bounded fallback."""
    unknown = _deployment("unknown").model_copy(update={"capabilities": None})
    bounded = _deployment("bounded", provider="anthropic")
    route = _mixed_route("maximize_availability", (unknown, bounded))
    wires = _wires()
    indexes, errors = protocol_compatible_indexes(
        route, wires, _marked_request(), public_stream=False
    )
    assert indexes == (1,)
    assert len(errors) == 1
    assert isinstance(errors[0], ProviderParameterError)
    assert errors[0].param == "max_tokens"
    assert "Supply an explicit max_tokens" in str(errors[0])


def test_context_only_metadata_excludes_required_wire_but_keeps_optional_sibling() -> None:
    """One context-only fallback never grants Anthropic an unsupported output maximum."""
    metadata = ModelCapabilities(context_window_tokens=200_000)
    deployments = (
        _deployment("optional").model_copy(update={"capabilities": metadata}),
        _deployment("required", provider="anthropic").model_copy(update={"capabilities": metadata}),
    )
    route = _mixed_route("maximize_availability", deployments)
    indexes, errors = protocol_compatible_indexes(
        route, _wires(), _marked_request(), public_stream=False
    )
    assert indexes == (0,)
    assert len(errors) == 1
    assert isinstance(errors[0], ProviderParameterError)
    assert "no declared output maximum" in str(errors[0])


def test_remote_url_refusal_outranks_a_text_only_rung_refusing_every_image() -> None:
    """A text-only rung ahead of an inline-only rung reports the URL, not the image."""
    text_only = ProviderCapabilityError(capability="image_input")
    inline_only = ProviderCapabilityError(capability="image_url_input")
    assert route_rejection((text_only, inline_only, inline_only)) is inline_only
    assert route_rejection((inline_only, text_only)) is inline_only


def test_route_rejection_keeps_the_first_rung_without_a_url_refusal() -> None:
    """Mixed rejections that never name the URL surface the first rung's reason."""
    tools = ProviderCapabilityError(capability="function_tools")
    parameter = ProviderParameterError(message="unsupported", param="top_k", code="unsupported")
    text_only = ProviderCapabilityError(capability="image_input")
    assert route_rejection((tools, text_only)) is tools
    assert route_rejection((parameter, text_only)) is parameter
    assert route_rejection((text_only,)) is text_only


def test_cache_marked_requests_dispatch_marker_honoring_rungs_first() -> None:
    """maximize_cache pools put the marker-carrying wire ahead of the shim.

    The haiku-4.5 incident shape: a certified waterfall paired a native
    Anthropic rung with an aggregator shim, and every marked session that
    dispatched on the shim billed its full context uncached (~10x). The
    pool's whole policy is prefix-cache preservation, so the marker-honoring
    rung dispatches first; certified order still decides everything else.
    """
    route, wires = _prefer_cache_capable_rungs(
        _mixed_route("maximize_cache"), _wires(), _marked_request()
    )
    assert route.deployment.deployment_id == "native"
    assert tuple(item.deployment_id for item in route.fallback_deployments) == ("shim",)
    assert wires[0][0].dialect == "anthropic_messages"

    # A markerless request keeps the certified order.
    plain = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="hi"),),
    )
    route, wires = _prefer_cache_capable_rungs(_mixed_route("maximize_cache"), _wires(), plain)
    assert route.deployment.deployment_id == "shim"

    # maximize_availability pools keep their certified order untouched.
    route, wires = _prefer_cache_capable_rungs(
        _mixed_route("maximize_availability"), _wires(), _marked_request()
    )
    assert route.deployment.deployment_id == "shim"

    # A route with no marker-honoring rung (or only such rungs) is unchanged;
    # the dropped markers are disclosed elsewhere.
    client = cast(NativeWireClient, object())
    shim = (GatewayWireProfile(dialect="openai_compatible", url="https://shim.test"), client)
    route, wires = _prefer_cache_capable_rungs(
        _mixed_route("maximize_cache"),
        (shim, shim),
        _marked_request(),
    )
    assert route.deployment.deployment_id == "shim"


@pytest.mark.parametrize("pinned", [False, True])
def test_staged_marker_ordering_is_owned_by_stage_scheduler(pinned: bool) -> None:
    """Rank stage markers once, while preserving a live reasoning issuer."""
    route = _mixed_route("maximize_cache")
    stage = ModelExecutionStage(
        stage_index=0,
        exact_model_id=route.snapshot.exact_model_id,
        pool_id=route.snapshot.pool_id,
        deployment_ids=route.snapshot.deployment_ids,
        failover_mode="maximize_cache",
    )
    route = route.model_copy(
        update={
            "snapshot": route.snapshot.model_copy(update={"model_stages": (stage,)}),
            "reasoning_pinned_deployment_id": "shim" if pinned else None,
        }
    )
    wires = _wires()
    request = _marked_request()
    unchanged, unchanged_wires = _prefer_cache_capable_rungs(route, wires, request)
    assert unchanged is route
    assert unchanged_wires is wires
    ordered, ordered_wires, _placement = _affinity_ordered_rungs(
        unchanged,
        unchanged_wires,
        request,
        accounting=_affinity_accounting(),
        authorization=route.snapshot.authorization,
        continuation=None,
    )
    expected = ("shim", "native") if pinned else ("native", "shim")
    assert ordered.snapshot.deployment_ids == expected
    assert ordered.snapshot.model_stages[0].deployment_ids == expected
    assert ordered_wires[0][0].dialect == ("openai_compatible" if pinned else "anthropic_messages")


def test_reasoning_pin_holds_the_issuing_rung_first_only_while_it_survives() -> None:
    """Ordering never demotes a live issuing rung, and a stale pin changes nothing.

    While the rung that sealed the request's reasoning is still on the route
    it leads (it alone can replay the thinking), so neither the cache-marker
    preference nor affinity rendezvous reorders past it. Once admission has
    narrowed that rung out as dead every survivor runs without the reasoning,
    and the pool's normal ordering applies to them exactly as on a plain route.
    """
    pinned = _mixed_route("maximize_cache").model_copy(
        update={
            "route_reason": "reasoning_continuation",
            "reasoning_pinned_deployment_id": "shim",
        }
    )
    route, wires = _prefer_cache_capable_rungs(pinned, _wires(), _marked_request())
    assert route is pinned
    assert wires[0][0].dialect == "openai_compatible"
    # The issuing rung ("issuer") was narrowed out at admission: the pin is
    # stale and the marker-honoring rung is dispatched first as usual.
    stale = pinned.model_copy(update={"reasoning_pinned_deployment_id": "issuer"})
    route, wires = _prefer_cache_capable_rungs(stale, _wires(), _marked_request())
    assert route.deployment.deployment_id == "native"
    assert route.reasoning_pinned_deployment_id == "issuer"
    assert wires[0][0].dialect == "anthropic_messages"

    affinity_route, affinity_wires = _affinity_fixture()
    live_pin = affinity_route.model_copy(
        update={
            "route_reason": "reasoning_continuation",
            "reasoning_pinned_deployment_id": "dep-openrouter",
        }
    )
    rendezvous, _wires_out, _placement = _affinity_ordered_rungs(
        affinity_route,
        affinity_wires,
        _session_request("session-pinned"),
        accounting=_affinity_accounting(),
        authorization=affinity_route.snapshot.authorization,
        continuation=None,
    )
    ordered, ordered_wires, placement = _affinity_ordered_rungs(
        live_pin,
        affinity_wires,
        _session_request("session-pinned"),
        accounting=_affinity_accounting(),
        authorization=live_pin.snapshot.authorization,
        continuation=None,
    )
    assert ordered is live_pin
    assert ordered_wires is affinity_wires
    assert placement.fingerprint is not None
    stale_pin = live_pin.model_copy(update={"reasoning_pinned_deployment_id": "dep-dead"})
    reordered, _wires_out, _placement = _affinity_ordered_rungs(
        stale_pin,
        affinity_wires,
        _session_request("session-pinned"),
        accounting=_affinity_accounting(),
        authorization=stale_pin.snapshot.authorization,
        continuation=None,
    )
    assert _order(reordered) == _order(rendezvous)
    assert reordered.reasoning_pinned_deployment_id == "dep-dead"


def test_video_requests_skip_rungs_whose_wire_cannot_carry_them() -> None:
    """A waterfall lands a video on the Gemini rung, past Anthropic and inline-only Bedrock."""
    video_route = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(
            supports_streaming=True,
            supports_video_input=True,
            supports_video_url_input=True,
        )
    )
    inline_only = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(
            supports_streaming=True, supports_video_input=True
        )
    )
    deployments = (
        _deployment("claude", provider="anthropic"),
        _deployment("nova", provider="bedrock", gateway=inline_only),
        _deployment("gemini", provider="gemini", gateway=video_route),
    )
    route = _mixed_route("maximize_availability", deployments, GatewayApiSurface.CHAT_COMPLETIONS)
    client = cast(NativeWireClient, object())
    wires = (
        (GatewayWireProfile(dialect="anthropic_messages", url="https://anthropic.test"), client),
        (GatewayWireProfile(dialect="bedrock_converse_stream", url="https://bedrock.test"), client),
        (GatewayWireProfile(dialect="gemini_generate_content", url="https://gemini.test"), client),
    )
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(
            GatewayMessage(
                role="user",
                content="describe",
                content_parts=(
                    VideoContentPart(url="https://example.com/clip.mp4"),
                    TextContentPart(text="describe"),
                ),
            ),
        ),
        stream=True,
        include_usage=True,
    )
    indexes, errors = protocol_compatible_indexes(route, wires, request, public_stream=False)
    assert indexes == (2,)
    capabilities = [
        error.capability for error in errors if isinstance(error, ProviderCapabilityError)
    ]
    assert capabilities == ["video_input", "video_url_input"]
    assert len(errors) == 2


def test_oversized_inline_media_skips_the_bedrock_rung() -> None:
    """Inline videos that jointly exceed Converse's 25 MB payload cap fall through to Gemini."""
    video_route = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(
            supports_streaming=True, supports_video_input=True
        )
    )
    deployments = (
        _deployment("nova", provider="bedrock", gateway=video_route),
        _deployment("gemini", provider="gemini", gateway=video_route),
    )
    route = _mixed_route("maximize_availability", deployments, GatewayApiSurface.CHAT_COMPLETIONS)
    client = cast(NativeWireClient, object())
    wires = (
        (GatewayWireProfile(dialect="bedrock_converse_stream", url="https://bedrock.test"), client),
        (GatewayWireProfile(dialect="gemini_generate_content", url="https://gemini.test"), client),
    )
    chunk = base64.b64encode(b"\0" * (10 * 1024 * 1024)).decode()
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(
            GatewayMessage(
                role="user",
                content="describe",
                content_parts=(
                    VideoContentPart(media_type="video/mp4", data=chunk),
                    VideoContentPart(media_type="video/mp4", data=chunk),
                    TextContentPart(text="describe"),
                ),
            ),
        ),
        stream=True,
        include_usage=True,
    )
    indexes, errors = protocol_compatible_indexes(route, wires, request, public_stream=False)
    assert indexes == (1,)
    assert len(errors) == 1
    assert isinstance(errors[0], ProviderParameterError)
    assert errors[0].param == "messages"


def test_unrepresentable_assistant_turn_is_a_messages_rejection_not_an_internal_error() -> None:
    """An assistant turn with empty text and no tool call is refused on ``messages``.

    The Converse payload builder cannot encode such a turn and reports it as a
    response-contract violation; admission must surface that as a
    field-specific parameter rejection so the caller receives a 400 instead of
    the request escaping as an internal admission failure.
    """
    streaming = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(supports_streaming=True)
    )
    deployments = (_deployment("ministral", provider="bedrock", gateway=streaming),)
    route = _mixed_route("maximize_availability", deployments, GatewayApiSurface.CHAT_COMPLETIONS)
    client = cast(NativeWireClient, object())
    wires = (
        (GatewayWireProfile(dialect="bedrock_converse_stream", url="https://bedrock.test"), client),
    )
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(
            GatewayMessage(role="user", content="hello"),
            GatewayMessage(role="assistant", content=""),
            GatewayMessage(role="user", content="again"),
        ),
        stream=True,
        include_usage=True,
    )
    indexes, errors = protocol_compatible_indexes(route, wires, request, public_stream=False)
    assert indexes == ()
    assert len(errors) == 1
    assert isinstance(errors[0], ProviderParameterError)
    assert errors[0].param == "messages"
    assert errors[0].code == "invalid_parameter"
    assert "assistant messages need text or a tool call" in str(errors[0])


def test_media_handle_requests_land_only_on_the_uploading_providers_rung() -> None:
    """A waterfall skips undeclared and foreign-provider rungs for a handle.

    An OpenAI Files handle passes an Anthropic rung that declares handles
    (wrong provider), an OpenAI rung that never declared them, and lands on
    the declared OpenAI rung. When no rung can serve, the provider mismatch
    is the rejection the caller sees.
    """
    handles = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(
            supports_streaming=True,
            supports_image_input=True,
            supports_media_handle_input=True,
        )
    )
    inline_only = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(
            supports_streaming=True, supports_image_input=True
        )
    )
    deployments = (
        _deployment("claude", provider="anthropic", gateway=handles),
        _deployment("gpt-inline", provider="openai", gateway=inline_only),
        _deployment("gpt-files", provider="openai", gateway=handles),
    )
    route = _mixed_route("maximize_availability", deployments, GatewayApiSurface.RESPONSES)
    client = cast(NativeWireClient, object())
    wires = (
        (GatewayWireProfile(dialect="anthropic_messages", url="https://anthropic.test"), client),
        (GatewayWireProfile(dialect="openai_responses", url="https://openai.test"), client),
        (GatewayWireProfile(dialect="openai_responses", url="https://openai.test"), client),
    )
    request = GatewayRequest(
        surface=GatewayApiSurface.RESPONSES,
        messages=(
            GatewayMessage(
                role="user",
                content="describe",
                content_parts=(
                    ImageContentPart(handle=MediaHandle(provider="openai", reference="file-abc")),
                    TextContentPart(text="describe"),
                ),
            ),
        ),
        stream=True,
        include_usage=True,
    )
    indexes, errors = protocol_compatible_indexes(route, wires, request, public_stream=False)
    assert indexes == (2,)
    capabilities = [
        error.capability for error in errors if isinstance(error, ProviderCapabilityError)
    ]
    assert capabilities == ["media_handle_provider", "media_handle_input"]

    without_openai = _mixed_route(
        "maximize_availability", deployments[:2], GatewayApiSurface.RESPONSES
    )
    indexes, errors = protocol_compatible_indexes(
        without_openai, wires[:2], request, public_stream=False
    )
    assert indexes == ()
    rejection = route_rejection(errors)
    assert isinstance(rejection, ProviderCapabilityError)
    assert rejection.capability == "media_handle_provider"
    assert rejection.detail is not None and "uploaded to openai" in rejection.detail


def test_audio_requests_skip_rungs_whose_wire_cannot_carry_them() -> None:
    """A clip lands on the declared Chat rung, past Anthropic, Bedrock, and undeclared Gemini."""
    audio_route = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(
            supports_streaming=True, supports_audio_input=True
        )
    )
    deployments = (
        _deployment("claude", provider="anthropic"),
        _deployment("nova", provider="bedrock", gateway=audio_route),
        _deployment("gemini", provider="gemini"),
        _deployment("router", provider="openrouter", gateway=audio_route),
    )
    route = _mixed_route("maximize_availability", deployments, GatewayApiSurface.CHAT_COMPLETIONS)
    client = cast(NativeWireClient, object())
    wires = (
        (GatewayWireProfile(dialect="anthropic_messages", url="https://anthropic.test"), client),
        (GatewayWireProfile(dialect="bedrock_converse_stream", url="https://bedrock.test"), client),
        (GatewayWireProfile(dialect="gemini_generate_content", url="https://gemini.test"), client),
        (GatewayWireProfile(dialect="openai_compatible", url="https://openrouter.test"), client),
    )
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(
            GatewayMessage(
                role="user",
                content="what is said",
                content_parts=(
                    AudioContentPart(media_type="audio/wav", data="UklGRgAAAABXQVZF"),
                    TextContentPart(text="what is said"),
                ),
            ),
        ),
        stream=True,
        include_usage=True,
    )
    indexes, errors = protocol_compatible_indexes(route, wires, request, public_stream=False)
    assert indexes == (3,)
    capabilities = [
        error.capability for error in errors if isinstance(error, ProviderCapabilityError)
    ]
    assert capabilities == ["audio_input", "audio_input", "audio_input"]
    assert len(errors) == 3


def test_mixed_waterfall_drops_the_tier_to_serve_the_preserving_rung() -> None:
    """Rungs declining for different reasons still serve a tiered request.

    The OpenAI-compatible rung declines parallel tool calls while the
    Anthropic rung declines the service tier, so no unanimous route-wide
    capability exists — yet dropping the disclosed tier lets the Anthropic
    rung serve instead of surfacing a rejection nobody can act on.
    """
    from exp.runtime.gateway.native_accounting import NativeAttemptAccounting

    tools_capable = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(
            supports_streaming=True,
            supports_parallel_tool_calls=True,
            supports_streaming_tool_arguments=True,
        )
    )
    no_parallel = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(
            supports_streaming=True,
            supports_streaming_tool_arguments=True,
        )
    )
    deployments = (
        _deployment("shim", gateway=no_parallel),
        _deployment("native", provider="anthropic", gateway=tools_capable),
    )
    route = _mixed_route("maximize_availability", deployments, GatewayApiSurface.CHAT_COMPLETIONS)
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="go"),),
        tools=(GatewayToolDefinition(name="lookup", parameters={"type": "object"}),),
        parallel_tool_calls=True,
        service_tier="flex",
    )

    class _CoercionCounter:
        """Count coercion recordings without a live ledger."""

        recovery_host = None

        recorded = 0

        def record_admission_coercions(self, count: int) -> None:
            """Record the number of changes made to this request."""
            self.recorded += count

    accounting = _CoercionCounter()
    # The shim rung is BYOK (tier-eligible), so the tier survives route
    # shaping and the mixed-rejection coercion path is what drops it; a
    # house-funded shim would instead strip the tier during route shaping
    # with the same disclosure and no coercion retry.
    client = cast(NativeWireClient, object())
    wires = (
        (
            GatewayWireProfile(
                dialect="openai_compatible",
                url="https://shim.test",
                billing_customer_managed=True,
            ),
            client,
        ),
        (GatewayWireProfile(dialect="anthropic_messages", url="https://anthropic.test"), client),
    )
    narrowed, _wires_out, public, provider, _placement = admitted_route_requests(
        route,
        wires,
        request,
        accounting=cast(NativeAttemptAccounting, accounting),
        authorization=route.snapshot.authorization,
    )

    assert tuple(item.deployment_id for item in narrowed.deployments) == ("native",)
    assert public.ignored_parameters == ("service_tier",)
    assert provider.service_tier is None
    assert accounting.recorded == 1
    # The rebuild after the capability coercion must not lose the affinity
    # key: it is attached to the request admission finally settled on.
    assert provider.provider_prompt_cache_key is not None
    assert public.provider_prompt_cache_key is None


def test_admission_attaches_a_tenant_namespaced_cache_affinity_key() -> None:
    """The provider request carries the derived key; the public request does not.

    The key is derived from the frozen authority plus the caller's
    ``prompt_cache_key`` (or the conversation stem), so it is stable across
    the turns of one session, never the caller's raw value, and never
    part of the public request or its serialized identity.
    """
    from exp.runtime.gateway.native_accounting import NativeAttemptAccounting

    streaming = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(
            supports_streaming=True,
            supports_streaming_tool_arguments=True,
        )
    )
    deployments = (_deployment("shim", gateway=streaming),)
    route = _mixed_route("maximize_availability", deployments, GatewayApiSurface.CHAT_COMPLETIONS)
    wires = (
        (
            GatewayWireProfile(dialect="openai_compatible", url="https://shim.test"),
            cast(NativeWireClient, object()),
        ),
    )

    class _CoercionCounter:
        """Count coercion recordings without a live ledger."""

        recovery_host = None

        recorded = 0

        def record_admission_coercions(self, count: int) -> None:
            """Accumulate one admission's coercion count."""
            self.recorded += count

    def admit(messages: tuple[GatewayMessage, ...], key: str | None) -> GatewayRequest:
        """Admit one request and return the provider-side request it dispatches."""
        request = GatewayRequest(
            surface=GatewayApiSurface.CHAT_COMPLETIONS,
            messages=messages,
            prompt_cache_key=key,
            stream=True,
            include_usage=True,
        )
        _narrowed, _wires_out, public, provider, _placement = admitted_route_requests(
            route,
            wires,
            request,
            accounting=cast(NativeAttemptAccounting, _CoercionCounter()),
            authorization=route.snapshot.authorization,
        )
        assert public.provider_prompt_cache_key is None
        assert public.prompt_cache_key == key
        return provider

    stem = (
        GatewayMessage(role="system", content="You are Terminus."),
        GatewayMessage(role="user", content="Task: list files."),
    )
    turn_1 = admit(stem, None)
    turn_2 = admit(
        (
            *stem,
            GatewayMessage(role="assistant", content='{"command": "ls"}'),
            GatewayMessage(role="user", content="Output: a.txt"),
        ),
        None,
    )
    assert turn_1.provider_prompt_cache_key is not None
    assert turn_1.provider_prompt_cache_key == turn_2.provider_prompt_cache_key
    keyed = admit(stem, "session-7")
    assert keyed.provider_prompt_cache_key is not None
    assert "session-7" not in keyed.provider_prompt_cache_key
    assert keyed.provider_prompt_cache_key != turn_1.provider_prompt_cache_key
    # The affinity key is dispatch state only: it never enters serialization.
    assert "provider_prompt_cache_key" not in keyed.model_dump(mode="json")


def test_disabled_thinking_keeps_the_opus_rung_that_honors_it() -> None:
    """A mixed route keeps explicit thinking-off on the native supporting rung."""
    from exp.runtime.gateway.native_accounting import NativeAttemptAccounting

    streaming = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(supports_streaming=True)
    )
    deployments = (
        _deployment("native", provider="anthropic", gateway=streaming),
        _deployment("shim", gateway=streaming),
    )
    route = _mixed_route("maximize_availability", deployments)
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="go"),),
        provider_thinking_config={"type": "disabled"},
        stream=True,
        include_usage=True,
    )

    class _CoercionCounter:
        """Count coercion recordings without a live ledger."""

        recovery_host = None

        recorded = 0

        def record_admission_coercions(self, count: int) -> None:
            """Accumulate substitutions reported by the admission probe."""
            self.recorded += count

    accounting = _CoercionCounter()
    client = cast(NativeWireClient, object())
    wires = (
        (
            GatewayWireProfile(
                dialect="anthropic_messages",
                url="https://anthropic.test",
                model_id="claude-opus-5",
                supports_reasoning=True,
                reasoning_wire_format="anthropic_adaptive",
            ),
            client,
        ),
        (
            GatewayWireProfile(
                dialect="openai_compatible",
                url="https://shim.test",
                model_id="anthropic/claude-opus-5",
            ),
            client,
        ),
    )
    narrowed, _wires_out, public, provider, _placement = admitted_route_requests(
        route,
        wires,
        request,
        accounting=cast(NativeAttemptAccounting, accounting),
        authorization=route.snapshot.authorization,
    )

    assert tuple(item.deployment_id for item in narrowed.deployments) == ("native",)
    assert public.ignored_parameters == ()
    assert provider.provider_thinking_config == {"type": "disabled"}
    assert accounting.recorded == 0


_TOOL_IMAGE_PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
    "+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)
"""One valid single-pixel PNG, base64 encoded (the owner-reported repro image)."""


def _tool_screenshot_route_request(*, stream: bool) -> GatewayRequest:
    """Decode the owner-reported wedged-session repro through the real surface.

    The exact wire body: a user text turn, an assistant ``tool_use``, and a
    user ``tool_result`` whose content is one base64 PNG image sub-block.
    """
    from exp.runtime.anthropic_protocol.requests import decode_messages

    body: JsonObject = {
        "model": "coding",
        "max_tokens": 128,
        "stream": stream,
        "messages": [
            {"role": "user", "content": "read the screenshot"},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "call-1", "name": "computer", "input": {}}],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call-1",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": _TOOL_IMAGE_PNG,
                                },
                            }
                        ],
                    }
                ],
            },
        ],
    }
    return decode_messages(body).request.model_copy(update={"include_usage": True})


class _AdmissionCoercionCounter:
    """Count coercion recordings without a live ledger."""

    recovery_host = None

    def __init__(self) -> None:
        """Start with no recorded admission substitutions."""
        self.recorded = 0

    def record_admission_coercions(self, count: int) -> None:
        """Add the reported substitutions to the admission total."""
        self.recorded += count


@pytest.mark.parametrize("stream", [True, False])
def test_tool_result_image_passes_through_on_a_vision_anthropic_route(stream: bool) -> None:
    """The repro serves verbatim on an image-capable Anthropic route."""
    from exp.runtime.gateway.native_accounting import NativeAttemptAccounting

    vision = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(
            supports_streaming=True,
            supports_streaming_tool_arguments=True,
            supports_image_input=True,
        )
    )
    deployments = (_deployment("claude", provider="anthropic", gateway=vision),)
    route = _mixed_route("maximize_availability", deployments, GatewayApiSurface.MESSAGES)
    client = cast(NativeWireClient, object())
    wires = (
        (GatewayWireProfile(dialect="anthropic_messages", url="https://anthropic.test"), client),
    )
    accounting = _AdmissionCoercionCounter()

    _narrowed, _wires_out, public, provider, _placement = admitted_route_requests(
        route,
        wires,
        _tool_screenshot_route_request(stream=stream),
        accounting=cast(NativeAttemptAccounting, accounting),
        authorization=route.snapshot.authorization,
    )

    tool_message = provider.messages[-1]
    assert tool_message.role == "tool"
    assert [part.kind for part in tool_message.content_parts] == ["image"]
    assert tool_message.images[0].data == _TOOL_IMAGE_PNG
    assert public.ignored_parameters == ()
    assert accounting.recorded == 0


@pytest.mark.parametrize("stream", [True, False])
def test_tool_result_image_degrades_with_disclosure_on_a_non_vision_route(stream: bool) -> None:
    """The repro serves with a disclosed placeholder instead of a 400.

    The image is baked into the caller's history, so a rejection wedges every
    later turn of the session; a fable-5.1-style non-vision route answers the
    degraded request while ``ignored_parameters`` tells the caller what was
    dropped.
    """
    from exp.runtime.gateway.native_accounting import NativeAttemptAccounting
    from exp.runtime.models.providers.streaming_requests import (
        TOOL_RESULT_IMAGE_DROP_DISCLOSURE,
        TOOL_RESULT_IMAGE_PLACEHOLDER,
    )

    text_only = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(
            supports_streaming=True,
            supports_streaming_tool_arguments=True,
        )
    )
    deployments = (_deployment("claude", provider="anthropic", gateway=text_only),)
    route = _mixed_route("maximize_availability", deployments, GatewayApiSurface.MESSAGES)
    client = cast(NativeWireClient, object())
    wires = (
        (GatewayWireProfile(dialect="anthropic_messages", url="https://anthropic.test"), client),
    )
    accounting = _AdmissionCoercionCounter()

    _narrowed, _wires_out, public, provider, _placement = admitted_route_requests(
        route,
        wires,
        _tool_screenshot_route_request(stream=stream),
        accounting=cast(NativeAttemptAccounting, accounting),
        authorization=route.snapshot.authorization,
    )

    tool_message = provider.messages[-1]
    assert tool_message.content_parts == ()
    assert tool_message.content == TOOL_RESULT_IMAGE_PLACEHOLDER
    assert TOOL_RESULT_IMAGE_DROP_DISCLOSURE in public.ignored_parameters
    assert accounting.recorded == 1


def _pasted_screenshot_request(surface: GatewayApiSurface) -> GatewayRequest:
    """Decode a coding-agent turn whose history carries a pasted user screenshot.

    One body per public surface: the image rides as a Chat ``image_url`` part,
    a Responses ``input_image`` part, or an Anthropic ``image`` block, in an
    earlier user turn that the agent resends on every later turn.
    """
    data_url = f"data:image/png;base64,{_TOOL_IMAGE_PNG}"
    match surface:
        case GatewayApiSurface.CHAT_COMPLETIONS:
            image: JsonObject = {"type": "image_url", "image_url": {"url": data_url}}
            text: JsonObject = {"type": "text", "text": "what is wrong here?"}
            decoded = decode_chat(
                {
                    "model": "coding",
                    "messages": [
                        {"role": "user", "content": [text, image]},
                        {"role": "assistant", "content": "I cannot tell yet."},
                        {"role": "user", "content": "try again"},
                    ],
                }
            )
        case GatewayApiSurface.RESPONSES:
            decoded = decode_responses(
                {
                    "model": "coding",
                    "input": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": "what is wrong here?"},
                                {"type": "input_image", "image_url": data_url},
                            ],
                        },
                        {"role": "assistant", "content": "I cannot tell yet."},
                        {"role": "user", "content": "try again"},
                    ],
                }
            )
        case _:
            decoded = decode_messages(
                {
                    "model": "coding",
                    "max_tokens": 128,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "what is wrong here?"},
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": _TOOL_IMAGE_PNG,
                                    },
                                },
                            ],
                        },
                        {"role": "assistant", "content": "I cannot tell yet."},
                        {"role": "user", "content": "try again"},
                    ],
                }
            )
    return decoded.request.model_copy(update={"include_usage": True})


@pytest.mark.parametrize(
    "surface",
    [
        GatewayApiSurface.CHAT_COMPLETIONS,
        GatewayApiSurface.RESPONSES,
        GatewayApiSurface.MESSAGES,
    ],
)
def test_user_image_degrades_with_disclosure_on_a_text_only_route(
    surface: GatewayApiSurface,
) -> None:
    """A pasted screenshot serves as placeholder text instead of a refusal.

    An agent that once sent an image to a text-only model would otherwise get
    every later turn refused, because the image stays in the history it
    resends. The text-only route answers with the image
    replaced in place and ``ignored_parameters`` naming the drop.
    """
    text_only = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(
            supports_streaming=True,
            supports_streaming_tool_arguments=True,
        )
    )
    deployments = (_deployment("vllm", gateway=text_only),)
    route = _mixed_route("maximize_availability", deployments, surface)
    client = cast(NativeWireClient, object())
    wires = ((GatewayWireProfile(dialect="openai_compatible", url="https://vllm.test"), client),)
    accounting = _AdmissionCoercionCounter()

    _narrowed, _wires_out, public, provider, _placement = admitted_route_requests(
        route,
        wires,
        _pasted_screenshot_request(surface),
        accounting=cast(NativeAttemptAccounting, accounting),
        authorization=route.snapshot.authorization,
    )

    first = provider.messages[0]
    assert first.content_parts == ()
    assert first.content == "what is wrong here?" + IMAGE_INPUT_PLACEHOLDER
    assert provider.images == ()
    assert IMAGE_INPUT_DROP_DISCLOSURE in public.ignored_parameters
    assert accounting.recorded == 1


def test_a_caller_image_and_a_tool_pdf_degrade_in_one_admission() -> None:
    """Clearing the image exposes the tool-result PDF; admission degrades that too.

    A text-only route rejects the caller's image first. Once it becomes
    placeholder text, the route rejects the PDF a tool returned, which has its
    own disclosed placeholder, so the request serves with both drops named.
    """
    text_only = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(
            supports_streaming=True, supports_streaming_tool_arguments=True
        )
    )
    route = _mixed_route(
        "maximize_availability",
        (_deployment("vllm", gateway=text_only),),
        GatewayApiSurface.CHAT_COMPLETIONS,
    )
    client = cast(NativeWireClient, object())
    wires = ((GatewayWireProfile(dialect="openai_compatible", url="https://vllm.test"), client),)
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(
            GatewayMessage(
                role="user",
                content="read it",
                content_parts=(
                    TextContentPart(text="read it"),
                    ImageContentPart(media_type="image/png", data=_TOOL_IMAGE_PNG),
                ),
            ),
            GatewayMessage(
                role="assistant", content="", tool_calls=(ToolCall(call_id="call-1", name="read"),)
            ),
            GatewayMessage(
                role="tool",
                tool_call_id="call-1",
                content="file:",
                content_parts=(
                    TextContentPart(text="file:"),
                    DocumentContentPart(media_type="application/pdf", data="JVBERi0xLjQK"),
                ),
            ),
            GatewayMessage(role="user", content="and now?"),
        ),
        stream=True,
    )
    _narrowed, _wires, public, provider, _placement = admitted_route_requests(
        route,
        wires,
        request,
        accounting=cast(NativeAttemptAccounting, _AdmissionCoercionCounter()),
        authorization=route.snapshot.authorization,
    )
    assert provider.images == ()
    assert all(not message.documents for message in provider.messages)
    assert IMAGE_INPUT_DROP_DISCLOSURE in public.ignored_parameters
    assert TOOL_RESULT_DOCUMENT_DROP_DISCLOSURE in public.ignored_parameters


def test_latest_turn_image_carries_the_hosts_per_model_notice() -> None:
    """The authorization's per-model copy reaches the latest-turn notice.

    The host looks the copy up per alias at authorize time and freezes it on
    the snapshot; admission quotes it into the placeholder so the model tells
    the user, while the thread keeps serving.
    """
    text_only = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(
            supports_streaming=True,
            supports_streaming_tool_arguments=True,
        )
    )
    route = _mixed_route(
        "maximize_availability",
        (_deployment("vllm", gateway=text_only),),
        GatewayApiSurface.MESSAGES,
    )
    copy = "We're rejecting images on this model for now."
    authorization = route.snapshot.authorization.model_copy(update={"image_input_notice": copy})
    client = cast(NativeWireClient, object())
    wires = ((GatewayWireProfile(dialect="openai_compatible", url="https://vllm.test"), client),)
    request = decode_messages(
        {
            "model": "coding",
            "max_tokens": 64,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "look"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": _TOOL_IMAGE_PNG,
                            },
                        },
                    ],
                }
            ],
        }
    ).request.model_copy(update={"include_usage": True})

    _narrowed, _wires_out, public, provider, _placement = admitted_route_requests(
        route,
        wires,
        request,
        accounting=cast(NativeAttemptAccounting, _AdmissionCoercionCounter()),
        authorization=authorization,
    )

    assert provider.messages[0].content == "look" + image_input_notice(copy)
    assert IMAGE_INPUT_DROP_DISCLOSURE in public.ignored_parameters


@pytest.mark.parametrize("stream", [True, False])
def test_tool_result_pdf_degrades_with_disclosure_on_a_pdf_incapable_route(stream: bool) -> None:
    """Claude Code's Read on a PDF serves on a route with no PDF input.

    The document is baked into the caller's history like a screenshot, so a
    ``pdf_input`` refusal would wedge every later turn; the route answers with a
    placeholder naming the document and discloses the drop.
    """
    from exp.runtime.anthropic_protocol.requests import decode_messages
    from exp.runtime.gateway.native_accounting import NativeAttemptAccounting
    from exp.runtime.models.providers.dialect_dispatch import (
        TOOL_RESULT_DOCUMENT_DROP_DISCLOSURE,
    )

    pdf: JsonObject = {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0xLjQK"},
        "title": "spec.pdf",
    }
    body: JsonObject = {
        "model": "coding",
        "max_tokens": 128,
        "stream": stream,
        "messages": [
            {"role": "user", "content": "read the spec"},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "call-1", "name": "Read", "input": {}}],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "call-1", "content": [pdf]}],
            },
        ],
    }
    request = decode_messages(body).request.model_copy(update={"include_usage": True})
    text_only = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(
            supports_streaming=True,
            supports_streaming_tool_arguments=True,
        )
    )
    deployments = (_deployment("claude", provider="anthropic", gateway=text_only),)
    route = _mixed_route("maximize_availability", deployments, GatewayApiSurface.MESSAGES)
    client = cast(NativeWireClient, object())
    wires = (
        (GatewayWireProfile(dialect="anthropic_messages", url="https://anthropic.test"), client),
    )
    accounting = _AdmissionCoercionCounter()

    _narrowed, _wires_out, public, provider, _placement = admitted_route_requests(
        route,
        wires,
        request,
        accounting=cast(NativeAttemptAccounting, accounting),
        authorization=route.snapshot.authorization,
    )

    tool_message = provider.messages[-1]
    assert tool_message.content_parts == ()
    assert tool_message.content == (
        "[document 'spec.pdf' omitted: this model route cannot carry documents]"
    )
    assert TOOL_RESULT_DOCUMENT_DROP_DISCLOSURE in public.ignored_parameters
    assert accounting.recorded == 1


@pytest.mark.parametrize("stream", [True, False])
def test_a_chat_tool_screenshot_is_admitted_and_folded_on_a_vision_chat_route(stream: bool) -> None:
    """Fold tool screenshots into a supported vision message.

    The Copilot/Codex repro (an ``image_url`` part inside a ``role: "tool"``
    message on /v1/chat/completions) decodes, admits on an image-capable Chat
    rung with the image intact, and the route discloses the user-turn fold
    the Chat payload applies; nothing is coerced.
    """
    from exp.runtime.models.providers.dialect_dispatch import (
        TOOL_RESULT_IMAGE_FOLD_DISCLOSURE,
    )
    from exp.runtime.openai_protocol.requests import decode_chat

    body: JsonObject = {
        "model": "coding",
        "stream": stream,
        "messages": [
            {"role": "user", "content": "take a screenshot"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "screenshot", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call-1",
                "content": [
                    {"type": "text", "text": "Screenshot taken:"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{_TOOL_IMAGE_PNG}"},
                    },
                ],
            },
        ],
    }
    request = decode_chat(body).request.model_copy(update={"include_usage": True})
    vision = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(
            supports_streaming=True,
            supports_streaming_tool_arguments=True,
            supports_image_input=True,
        )
    )
    deployments = (_deployment("luna", provider="azure_openai", gateway=vision),)
    route = _mixed_route("maximize_availability", deployments, GatewayApiSurface.CHAT_COMPLETIONS)
    client = cast(NativeWireClient, object())
    wires = ((GatewayWireProfile(dialect="openai_compatible", url="https://chat.test"), client),)
    accounting = _AdmissionCoercionCounter()

    _narrowed, _wires_out, public, provider, _placement = admitted_route_requests(
        route,
        wires,
        request,
        accounting=cast(NativeAttemptAccounting, accounting),
        authorization=route.snapshot.authorization,
    )

    tool_message = provider.messages[-1]
    assert tool_message.role == "tool"
    assert [part.kind for part in tool_message.content_parts] == ["text", "image"]
    assert tool_message.images[0].data == _TOOL_IMAGE_PNG
    assert TOOL_RESULT_IMAGE_FOLD_DISCLOSURE in public.ignored_parameters
    assert accounting.recorded == 0


def test_an_explicit_thinking_budget_snaps_onto_an_effort_dial_disclosed() -> None:
    """Disclose the translation from thinking tokens to an effort level.

    The full admit loop serves a budget an OpenAI effort dial cannot carry at the
    nearest tier, disclosed (owner decision 2026-10-19: refusing it ended sessions).
    """
    from exp.runtime.gateway.native_accounting import NativeAttemptAccounting

    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="go"),),
        provider_thinking_config={"type": "enabled", "budget_tokens": 8192},
        stream=True,
        include_usage=True,
    )
    accounting = _AdmissionCoercionCounter()
    client = cast(NativeWireClient, object())
    reasoning = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(supports_streaming=True)
    )
    route = _mixed_route(
        "maximize_availability",
        (_deployment("gpt", provider="openai", gateway=reasoning),),
        GatewayApiSurface.MESSAGES,
    )
    wires = (
        (
            GatewayWireProfile(
                dialect="openai_responses",
                url="https://api.openai.test/v1/responses",
                model_id="gpt-5.6-sol",
                supports_reasoning=True,
                reasoning_wire_format="openai_responses",
                supported_reasoning_efforts=("none", "low", "medium", "high"),
            ),
            client,
        ),
    )
    _route, _wires, public, provider, _placement = admitted_route_requests(
        route,
        wires,
        request,
        accounting=cast(NativeAttemptAccounting, accounting),
        authorization=route.snapshot.authorization,
    )
    assert provider.reasoning_effort == "high"
    assert provider.provider_thinking_config is None
    assert "thinking.budget_tokens->reasoning_effort:high(route_effort_ladder)" in (
        public.ignored_parameters
    )


def test_named_processing_tier_fails_closed_when_no_rung_offers_it() -> None:
    """Refuse processing tiers unavailable across the route.

    A flex request rejects fail-closed before reservation when no rung can
    honor it (a host lane without per-tier pass-through pricing and no BYOK
    rung); priority runs at standard with disclosure; auto/default never reject.
    """
    from exp.runtime.gateway.native_accounting import NativeAttemptAccounting

    route = _mixed_route(
        "maximize_availability",
        (
            _deployment(
                "house",
                provider="openai",
                gateway=GatewayDeploymentMetadata(
                    capabilities=GatewayDeploymentCapabilities(supports_streaming=True)
                ),
            ),
        ),
        GatewayApiSurface.CHAT_COMPLETIONS,
    )
    client = cast(NativeWireClient, object())
    # House rung: billing_customer_managed False and no tier pricing, so it does
    # not forward service_tier.
    wires = ((GatewayWireProfile(dialect="openai_compatible", url="https://house.test"), client),)
    accounting = cast(NativeAttemptAccounting, _CoercionCounter())

    # Flex asks for a cheaper tier; serving it at standard would bill more
    # than the caller chose, so it stays refused.
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="go"),),
        service_tier="flex",
    )
    with pytest.raises(ProviderCapabilityError) as exc:
        admitted_route_requests(
            route,
            wires,
            request,
            accounting=accounting,
            authorization=route.snapshot.authorization,
        )
    assert exc.value.capability == "service_tier"
    # Priority falls back to standard processing with disclosure: it never
    # costs the caller more (Codex Fast mode, 213 refusals a day).
    _route, _wires, public, provider, _placement = admitted_route_requests(
        route,
        wires,
        request.model_copy(update={"service_tier": "priority"}),
        accounting=accounting,
        authorization=route.snapshot.authorization,
    )
    assert provider.service_tier is None
    assert public.ignored_parameters == ("service_tier->default(priority_unavailable)",)

    # auto/default carry no price, and `scale` (a valid OpenAI tier we do not
    # price as opt-in) is stripped downstream, not rejected: only flex/priority
    # gate at admission.
    for tier in ("auto", "default", "scale"):
        request = GatewayRequest(
            surface=GatewayApiSurface.CHAT_COMPLETIONS,
            messages=(GatewayMessage(role="user", content="go"),),
            service_tier=tier,
        )
        admitted_route_requests(
            route,
            wires,
            request,
            accounting=accounting,
            authorization=route.snapshot.authorization,
        )


@pytest.mark.parametrize("mode", ["maximize_availability", "maximize_cache"])
def test_priority_house_card_excludes_standard_only_lead(mode: str) -> None:
    """Explicit Fast never silently executes on an unconfigured leading house rung."""
    gateway = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(supports_streaming=True)
    )
    route = _mixed_route(
        mode,
        (_deployment("standard", gateway=gateway), _deployment("priority", gateway=gateway)),
        GatewayApiSurface.CHAT_COMPLETIONS,
    )
    client = cast(NativeWireClient, object())
    wires = (
        (GatewayWireProfile(dialect="openai_compatible", url="https://standard.test"), client),
        (
            GatewayWireProfile(
                dialect="openai_compatible",
                url="https://priority.test",
                service_tier_pricing_enabled=True,
                service_tier_cards=frozenset({"priority"}),
            ),
            client,
        ),
    )
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="go"),),
        service_tier="priority",
    )
    narrowed, _, _, provider, _ = admitted_route_requests(
        route,
        wires,
        request,
        accounting=cast(NativeAttemptAccounting, _CoercionCounter()),
        authorization=route.snapshot.authorization,
    )
    assert tuple(deployment.deployment_id for deployment in narrowed.deployments) == ("priority",)
    assert provider.service_tier == "priority"


def test_fast_asks_for_the_priority_tier_and_never_falls_back_to_standard() -> None:
    """``:fast`` narrows to priority-carded rungs; with none it refuses (never billed standard)."""
    gateway = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(supports_streaming=True)
    )
    route = _mixed_route(
        "maximize_availability",
        (_deployment("standard", gateway=gateway), _deployment("priority", gateway=gateway)),
        GatewayApiSurface.CHAT_COMPLETIONS,
    )
    client = cast(NativeWireClient, object())
    standard = (
        GatewayWireProfile(dialect="openai_compatible", url="https://standard.test"),
        client,
    )
    priority = (
        GatewayWireProfile(
            dialect="openai_compatible",
            url="https://priority.test",
            service_tier_pricing_enabled=True,
            service_tier_cards=frozenset({"priority"}),
        ),
        client,
    )
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="go"),),
    )
    fast = route.snapshot.authorization.model_copy(update={"fast": True})
    narrowed, _, _, provider, _ = admitted_route_requests(
        route,
        (standard, priority),
        request,
        accounting=cast(NativeAttemptAccounting, _CoercionCounter()),
        authorization=fast,
    )
    assert tuple(deployment.deployment_id for deployment in narrowed.deployments) == ("priority",)
    assert provider.service_tier == "priority"
    standard_only = _mixed_route(
        "maximize_availability",
        (_deployment("standard", gateway=gateway),),
        GatewayApiSurface.CHAT_COMPLETIONS,
    )
    with pytest.raises(ProviderCapabilityError) as refused:
        admitted_route_requests(
            standard_only,
            (standard,),
            request,
            accounting=cast(NativeAttemptAccounting, _CoercionCounter()),
            authorization=standard_only.snapshot.authorization.model_copy(update={"fast": True}),
        )
    assert refused.value.capability == "service_tier"
    assert refused.value.detail is not None and "no fast path" in refused.value.detail
    # A customer's own rung forwards priority but is never our fast path: a
    # BYOK rung beside an uncarded house rung refuses rather than letting the
    # house rung serve :fast at the standard card.
    byok = (
        GatewayWireProfile(
            dialect="openai_compatible", url="https://byok.test", billing_customer_managed=True
        ),
        client,
    )
    mixed = _mixed_route(
        "maximize_availability",
        (_deployment("byok", gateway=gateway), _deployment("standard", gateway=gateway)),
        GatewayApiSurface.CHAT_COMPLETIONS,
    )
    with pytest.raises(ProviderCapabilityError):
        admitted_route_requests(
            mixed,
            (byok, standard),
            request,
            accounting=cast(NativeAttemptAccounting, _CoercionCounter()),
            authorization=mixed.snapshot.authorization.model_copy(update={"fast": True}),
        )
    # Without :fast the same request runs untiered, exactly as before.
    _, _, _, plain, _ = admitted_route_requests(
        standard_only,
        (standard,),
        request,
        accounting=cast(NativeAttemptAccounting, _CoercionCounter()),
        authorization=standard_only.snapshot.authorization,
    )
    assert plain.service_tier is None


def test_tier_priced_host_lane_admits_the_named_tier() -> None:
    """Admit the requested tier on a priced host deployment.

    A host rung whose model carries per-tier pricing forwards the tier, so a
    flex request is admitted (not rejected).
    """
    from exp.runtime.gateway.native_accounting import NativeAttemptAccounting

    route = _mixed_route(
        "maximize_availability",
        (
            _deployment(
                "house",
                provider="openai",
                gateway=GatewayDeploymentMetadata(
                    capabilities=GatewayDeploymentCapabilities(supports_streaming=True),
                    prices=GatewayTokenPrices(
                        input_nano_usd_per_million_tokens=1_000_000,
                        output_nano_usd_per_million_tokens=4_000_000,
                        flex=GatewayServiceTierPrices(
                            input_nano_usd_per_million_tokens=500_000,
                            output_nano_usd_per_million_tokens=2_000_000,
                        ),
                    ),
                ),
            ),
        ),
        GatewayApiSurface.CHAT_COMPLETIONS,
    )
    client = cast(NativeWireClient, object())
    wires = (
        (
            GatewayWireProfile(
                dialect="openai_compatible",
                url="https://house.test",
                service_tier_pricing_enabled=True,
                service_tier_cards=frozenset({"flex"}),
            ),
            client,
        ),
    )
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="go"),),
        service_tier="flex",
    )
    _narrowed, _wires_out, _public, provider, _placement = admitted_route_requests(
        route,
        wires,
        request,
        accounting=cast(NativeAttemptAccounting, _CoercionCounter()),
        authorization=route.snapshot.authorization,
    )
    # The tier survives to the provider request on the tier-priced house lane.
    assert provider.service_tier == "flex"


def test_tier_without_a_card_rejects_while_byok_forwards_any_tier() -> None:
    """Check tier prices for host-managed credentials.

    The reject keys on the SPECIFIC requested tier's card, not just the lane:
    a house model carded for flex only rejects a priority request (no card ->
    would underbill), while a BYOK rung forwards any tier with no platform card
    (the customer pays the provider directly).
    """
    from exp.runtime.gateway.native_accounting import NativeAttemptAccounting

    accounting = cast(NativeAttemptAccounting, _CoercionCounter())
    client = cast(NativeWireClient, object())
    streaming = GatewayDeploymentCapabilities(supports_streaming=True)

    # House model carries a FLEX card only.
    flex_only_route = _mixed_route(
        "maximize_availability",
        (
            _deployment(
                "house",
                provider="openai",
                gateway=GatewayDeploymentMetadata(
                    capabilities=streaming,
                    prices=GatewayTokenPrices(
                        input_nano_usd_per_million_tokens=1_000_000,
                        output_nano_usd_per_million_tokens=4_000_000,
                        flex=GatewayServiceTierPrices(
                            input_nano_usd_per_million_tokens=500_000,
                            output_nano_usd_per_million_tokens=2_000_000,
                        ),
                    ),
                ),
            ),
        ),
        GatewayApiSurface.CHAT_COMPLETIONS,
    )
    house_wires = (
        (
            GatewayWireProfile(
                dialect="openai_compatible",
                url="https://house.test",
                service_tier_pricing_enabled=True,
                service_tier_cards=frozenset({"flex"}),
            ),
            client,
        ),
    )
    priority_request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="go"),),
        service_tier="priority",
    )
    # Priority without its card dispatches at standard (billed at the base
    # schedule the provider then runs), disclosed; it is never forwarded.
    _route, _wires, public, provider, _placement = admitted_route_requests(
        flex_only_route,
        house_wires,
        priority_request,
        accounting=accounting,
        authorization=flex_only_route.snapshot.authorization,
    )
    assert provider.service_tier is None
    assert "service_tier->default(priority_unavailable)" in public.ignored_parameters

    # A BYOK rung (billing_customer_managed) forwards ANY tier with no card.
    byok_route = _mixed_route(
        "maximize_availability",
        (
            _deployment(
                "byok",
                provider="openai",
                gateway=GatewayDeploymentMetadata(capabilities=streaming),
            ),
        ),
        GatewayApiSurface.CHAT_COMPLETIONS,
    )
    byok_wires = (
        (
            GatewayWireProfile(
                dialect="openai_compatible",
                url="https://byok.test",
                billing_customer_managed=True,
            ),
            client,
        ),
    )
    _n, _w, _p, provider, _placement = admitted_route_requests(
        byok_route,
        byok_wires,
        priority_request,
        accounting=accounting,
        authorization=byok_route.snapshot.authorization,
    )
    assert provider.service_tier == "priority"


class _CoercionCounter:
    """Count coercion recordings without a live ledger."""

    recovery_host = None

    def __init__(self) -> None:
        """Start at zero recorded coercions."""
        self.recorded = 0

    def record_admission_coercions(self, count: int) -> None:
        """Accumulate one admission's disclosure count."""
        self.recorded += count


_TOOL_CAPABLE = GatewayDeploymentMetadata(
    capabilities=GatewayDeploymentCapabilities(
        supports_streaming=True,
        supports_strict_tools=True,
        supports_streaming_tool_arguments=True,
    )
)
"""One rung declaration that admits every tool control these tests send."""


def _fable_and_shim_wires(
    *, shim_model: str = "anthropic/claude-fable-5-1", native_model: str = "claude-fable-5-1"
) -> tuple[tuple[GatewayWireProfile, NativeWireClient], ...]:
    """Pair a native Messages rung with an OpenAI-compatible aggregator rung."""
    client = cast(NativeWireClient, object())
    return (
        (
            GatewayWireProfile(
                dialect="anthropic_messages",
                url="https://anthropic.test",
                model_id=native_model,
            ),
            client,
        ),
        (
            GatewayWireProfile(
                dialect="openai_compatible", url="https://shim.test", model_id=shim_model
            ),
            client,
        ),
    )


def _forced_choice_request(
    surface: GatewayApiSurface, choice: Literal["required"] | GatewayNamedToolChoice
) -> GatewayRequest:
    """Build one streaming request forcing the lookup tool on ``surface``."""
    return GatewayRequest(
        surface=surface,
        messages=(GatewayMessage(role="user", content="weather in Paris"),),
        tools=(GatewayToolDefinition(name="lookup", parameters={"type": "object"}),),
        tool_choice=choice,
        stream=True,
        include_usage=True,
    )


@pytest.mark.parametrize(
    ("surface", "choice"),
    (
        (GatewayApiSurface.CHAT_COMPLETIONS, "required"),
        (GatewayApiSurface.RESPONSES, GatewayNamedToolChoice(name="lookup")),
        (GatewayApiSurface.MESSAGES, "required"),
    ),
)
def test_a_forced_choice_narrows_to_the_rung_that_can_force_tools(
    surface: GatewayApiSurface, choice: Literal["required"] | GatewayNamedToolChoice
) -> None:
    """A known refusing release narrows out while an opaque shim preserves forced tools."""
    deployments = (
        _deployment("native", provider="anthropic", gateway=_TOOL_CAPABLE),
        _deployment("shim", gateway=_TOOL_CAPABLE),
    )
    route = _mixed_route("maximize_availability", deployments, surface)
    accounting = _CoercionCounter()
    narrowed, _wires_out, public, provider, _placement = admitted_route_requests(
        route,
        _fable_and_shim_wires(shim_model="provider-model-exact"),
        _forced_choice_request(surface, choice),
        accounting=cast(NativeAttemptAccounting, accounting),
        authorization=route.snapshot.authorization,
    )
    assert tuple(item.deployment_id for item in narrowed.deployments) == ("shim",)
    assert provider.tool_choice == choice
    assert public.ignored_parameters == ()
    assert accounting.recorded == 0


@pytest.mark.parametrize(
    ("surface", "choice"),
    (
        (GatewayApiSurface.CHAT_COMPLETIONS, GatewayNamedToolChoice(name="lookup")),
        (GatewayApiSurface.RESPONSES, "required"),
        (GatewayApiSurface.MESSAGES, GatewayNamedToolChoice(name="lookup")),
    ),
)
@pytest.mark.parametrize("model_id", ("claude-fable-5-1", "claude-opus-5-5", "claude-sonnet-5-5"))
def test_a_forced_choice_relaxes_to_auto_with_disclosure_when_no_rung_can_force(
    surface: GatewayApiSurface, choice: Literal["required"] | GatewayNamedToolChoice, model_id: str
) -> None:
    """A release rejecting forced tools uses the existing disclosed auto policy."""
    deployments = (_deployment("native", provider="anthropic", gateway=_TOOL_CAPABLE),)
    route = _mixed_route("maximize_availability", deployments, surface)
    accounting = _CoercionCounter()
    narrowed, _wires_out, public, provider, _placement = admitted_route_requests(
        route,
        _fable_and_shim_wires(native_model=model_id)[:1],
        _forced_choice_request(surface, choice),
        accounting=cast(NativeAttemptAccounting, accounting),
        authorization=route.snapshot.authorization,
    )
    assert tuple(item.deployment_id for item in narrowed.deployments) == ("native",)
    assert provider.tool_choice == "auto"
    assert public.tool_choice == "auto"
    assert public.ignored_parameters == ("tool_choice->auto",)
    assert accounting.recorded == 1


@pytest.mark.parametrize("choice", ("required", GatewayNamedToolChoice(name="lookup")))
@pytest.mark.parametrize("bedrock", (False, True))
def test_sonnet_55_forced_choice_is_disclosed_across_provider_wires(
    choice: Literal["required"] | GatewayNamedToolChoice, bedrock: bool
) -> None:
    """The model's forced-tool refusal applies to relays and Bedrock during admission."""
    client = cast(NativeWireClient, object())
    if bedrock:
        deployments = (_deployment("bedrock", provider="bedrock", gateway=_TOOL_CAPABLE),)
        wires = (
            (
                GatewayWireProfile(
                    dialect="bedrock_converse_stream",
                    url="https://bedrock.test",
                    model_id="anthropic.claude-sonnet-5-5-v1:0",
                ),
                client,
            ),
        )
    else:
        deployments = (
            _deployment("native", provider="anthropic", gateway=_TOOL_CAPABLE),
            _deployment("shim", gateway=_TOOL_CAPABLE),
        )
        wires = _fable_and_shim_wires(
            native_model="claude-sonnet-5-5", shim_model="anthropic/claude-sonnet-5.5"
        )
    route = _mixed_route("maximize_availability", deployments)
    accounting = _CoercionCounter()
    narrowed, wires_out, public, provider, _placement = admitted_route_requests(
        route,
        wires,
        _forced_choice_request(GatewayApiSurface.MESSAGES, choice).model_copy(
            update={"maximum_output_tokens": 256}
        ),
        accounting=cast(NativeAttemptAccounting, accounting),
        authorization=route.snapshot.authorization,
    )
    assert narrowed.deployments == deployments
    assert provider.tool_choice == "auto"
    assert public.ignored_parameters == ("tool_choice->auto",)
    assert accounting.recorded == 1
    for profile, _client in wires_out:
        payload = dialect_stream_payload(profile, provider)
        if bedrock:
            tool_config = payload["toolConfig"]
            assert isinstance(tool_config, dict)
            assert "toolChoice" not in tool_config
        elif profile.dialect == "anthropic_messages":
            assert payload["tool_choice"] == {"type": "auto"}
        else:
            assert payload["tool_choice"] == "auto"


_MAX_ITEMS_SCHEMA: JsonObject = {
    "type": "object",
    "properties": {"cities": {"type": "array", "items": {"type": "string"}, "maxItems": 3}},
    "required": ["cities"],
    "additionalProperties": False,
}


def _strict_tool_request(parameters: JsonObject) -> GatewayRequest:
    """Build one streaming Chat request carrying a single strict tool."""
    return GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="list cities"),),
        tools=(GatewayToolDefinition(name="list", parameters=parameters, strict=True),),
        stream=True,
        include_usage=True,
    )


def test_a_strict_schema_the_anthropic_validator_rejects_prefers_a_strict_capable_rung() -> None:
    """Prefer a provider that can preserve strict schema enforcement.

    ``maxItems`` under ``strict`` is a known Anthropic 400 (18 requests in
    6h in production), so the waterfall narrows to the OpenAI-compatible rung
    that honors strict verbatim and nothing is disclosed.
    """
    deployments = (
        _deployment("native", provider="anthropic", gateway=_TOOL_CAPABLE),
        _deployment("shim", gateway=_TOOL_CAPABLE),
    )
    route = _mixed_route("maximize_availability", deployments, GatewayApiSurface.CHAT_COMPLETIONS)
    accounting = _CoercionCounter()
    narrowed, _wires_out, public, provider, _placement = admitted_route_requests(
        route,
        _fable_and_shim_wires(),
        _strict_tool_request(_MAX_ITEMS_SCHEMA),
        accounting=cast(NativeAttemptAccounting, accounting),
        authorization=route.snapshot.authorization,
    )
    assert tuple(item.deployment_id for item in narrowed.deployments) == ("shim",)
    assert provider.tools[0].strict is True
    assert provider.tools[0].parameters == _MAX_ITEMS_SCHEMA
    assert public.ignored_parameters == ()
    assert accounting.recorded == 0


def test_a_strict_schema_no_rung_can_honor_drops_strict_and_keeps_the_schema() -> None:
    """Retain the schema when strict enforcement is unavailable.

    On an all-Anthropic route the disclosed degrade drops only ``strict``;
    the schema, ``maxItems`` included, still reaches the model as guidance.
    """
    deployments = (_deployment("native", provider="anthropic", gateway=_TOOL_CAPABLE),)
    route = _mixed_route("maximize_availability", deployments, GatewayApiSurface.CHAT_COMPLETIONS)
    accounting = _CoercionCounter()
    narrowed, _wires_out, public, provider, _placement = admitted_route_requests(
        route,
        _fable_and_shim_wires()[:1],
        _strict_tool_request(_MAX_ITEMS_SCHEMA),
        accounting=cast(NativeAttemptAccounting, accounting),
        authorization=route.snapshot.authorization,
    )
    assert tuple(item.deployment_id for item in narrowed.deployments) == ("native",)
    assert provider.tools[0].strict is False
    assert provider.tools[0].parameters == _MAX_ITEMS_SCHEMA
    assert public.ignored_parameters == ("tools.strict->false",)
    assert accounting.recorded == 1


def test_an_open_strict_schema_is_closed_for_the_anthropic_rung_with_disclosure() -> None:
    """Disclose object closure for strict Anthropic schemas.

    A strict tool whose objects leave ``additionalProperties`` open is a
    400 by name on Anthropic ("must be explicitly set to false"); admission
    closes the objects, keeps ``strict``, and discloses the tightening.
    """
    deployments = (_deployment("native", provider="anthropic", gateway=_TOOL_CAPABLE),)
    route = _mixed_route("maximize_availability", deployments, GatewayApiSurface.CHAT_COMPLETIONS)
    accounting = _CoercionCounter()
    open_schema: JsonObject = {"type": "object", "properties": {"city": {"type": "string"}}}
    _narrowed, _wires_out, public, provider, _placement = admitted_route_requests(
        route,
        _fable_and_shim_wires()[:1],
        _strict_tool_request(open_schema),
        accounting=cast(NativeAttemptAccounting, accounting),
        authorization=route.snapshot.authorization,
    )
    assert provider.tools[0].strict is True
    assert provider.tools[0].parameters == {**open_schema, "additionalProperties": False}
    assert public.ignored_parameters == ("tools.parameters.additionalProperties->false",)
    assert accounting.recorded == 1


def test_a_rung_whose_window_cannot_hold_prompt_plus_budget_is_skipped_with_its_wire() -> None:
    """Narrowing runs first and keeps route and wires aligned: the small rung is gone from both."""
    deployments = (
        _deployment("shim", gateway=_TOOL_CAPABLE).model_copy(
            update={"capabilities": ModelCapabilities(context_window_tokens=1_000)}
        ),
        _deployment("native", provider="anthropic", gateway=_TOOL_CAPABLE).model_copy(
            update={"capabilities": ModelCapabilities(context_window_tokens=2_000)}
        ),
    )
    route = _mixed_route("maximize_availability", deployments)
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="x" * (600 * MAXIMUM_BYTES_PER_TOKEN)),),
        maximum_output_tokens=500,
        maximum_output_tokens_parameter="max_tokens",
    )
    wires = _wires()
    narrowed, wires_out, _public, _provider, _placement = admitted_route_requests(
        route,
        wires,
        request,
        accounting=cast(NativeAttemptAccounting, _CoercionCounter()),
        authorization=route.snapshot.authorization,
    )
    assert narrowed.snapshot.deployment_ids == ("native",)
    assert narrowed.deployment.deployment_id == "native"
    assert wires_out == wires[1:]


def test_an_omitted_output_budget_never_copies_a_fallback_cap_across_the_route() -> None:
    """An optional rung keeps omission regardless of a required-cap sibling."""
    deployments = (
        _deployment("shim", gateway=_TOOL_CAPABLE).model_copy(
            update={"capabilities": ModelCapabilities(context_window_tokens=1_000)}
        ),
        _deployment("native", provider="anthropic", gateway=_TOOL_CAPABLE).model_copy(
            update={
                "capabilities": ModelCapabilities(
                    context_window_tokens=8_000, maximum_output_tokens=4_000
                )
            }
        ),
    )
    route = _mixed_route("maximize_availability", deployments)
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="x" * (600 * MAXIMUM_BYTES_PER_TOKEN)),),
    )
    wires = _wires()
    narrowed, wires_out, _public, provider, _placement = admitted_route_requests(
        route,
        wires,
        request,
        accounting=cast(NativeAttemptAccounting, _CoercionCounter()),
        authorization=route.snapshot.authorization,
    )
    assert provider.maximum_output_tokens is None
    assert narrowed.snapshot.deployment_ids == ("shim", "native")
    assert wires_out == wires


def test_an_output_ceiling_no_window_can_reserve_is_clamped_and_disclosed() -> None:
    """Production 2026-10-17: max_tokens=10,000,000 on a route with windows but no output max."""
    deployments = (
        _deployment("shim", gateway=_TOOL_CAPABLE).model_copy(
            update={"capabilities": ModelCapabilities(context_window_tokens=32_768)}
        ),
        _deployment("native", provider="anthropic", gateway=_TOOL_CAPABLE).model_copy(
            update={"capabilities": ModelCapabilities(context_window_tokens=131_072)}
        ),
    )
    route = _mixed_route("maximize_availability", deployments)
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="hi"),),
        maximum_output_tokens=10_000_000,
        maximum_output_tokens_parameter="max_tokens",
    )
    accounting = _CoercionCounter()
    narrowed, _wires_out, public, provider, _placement = admitted_route_requests(
        route,
        _wires(),
        request,
        accounting=cast(NativeAttemptAccounting, accounting),
        authorization=route.snapshot.authorization,
    )
    target = 131_072 - len(b"hi") - TEMPLATE_RESERVE_TOKENS
    assert provider.maximum_output_tokens == target
    assert narrowed.snapshot.deployment_ids == ("native",)
    assert f"max_tokens->{target}(context_window)" in public.ignored_parameters
    assert accounting.recorded == 1


def test_a_prompt_certain_to_overflow_the_route_is_refused_before_shaping() -> None:
    """The context-window refusal runs first: no rung shaping, no accounting, exact numbers."""
    deployments = (
        _deployment("shim").model_copy(
            update={"capabilities": ModelCapabilities(context_window_tokens=100)}
        ),
        _deployment("native").model_copy(
            update={"capabilities": ModelCapabilities(context_window_tokens=200)}
        ),
    )
    route = _mixed_route("maximize_availability", deployments)
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="x" * (201 * MAXIMUM_BYTES_PER_TOKEN)),),
    )

    with pytest.raises(ProviderParameterError) as caught:
        admitted_route_requests(
            route,
            _wires(),
            request,
            # Never reached: the refusal precedes every coercion or reservation.
            accounting=cast(NativeAttemptAccounting, _CoercionCounter()),
            authorization=route.snapshot.authorization,
        )

    assert caught.value.code == "context_length_exceeded"
    assert caught.value.param == "messages"
    assert "at least 201 tokens" in str(caught.value)
    assert "200 tokens" in str(caught.value)


def test_parallel_tool_calls_shape_per_rung_capability() -> None:
    """A rung with the control forwards it; one without drops `true` or serializes `false`."""
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="hi"),),
        parallel_tool_calls=False,
    )
    carried = GatewayDeploymentCapabilities(supports_parallel_tool_calls=True)
    missing = GatewayDeploymentCapabilities(supports_parallel_tool_calls=False)

    shaped, disclosure = shape_parallel_tool_calls(request, carried)
    assert shaped is request and disclosure is None

    shaped, disclosure = shape_parallel_tool_calls(request, missing)
    assert shaped.parallel_tool_calls is None and shaped.serialize_tool_calls is True
    assert disclosure == "parallel_tool_calls->emulated(serialized_by_gateway)"

    shaped, disclosure = shape_parallel_tool_calls(
        request.model_copy(update={"parallel_tool_calls": True}), missing
    )
    assert shaped.parallel_tool_calls is None and shaped.serialize_tool_calls is False
    assert disclosure == "parallel_tool_calls->dropped(provider_default)"

    untouched, disclosure = shape_parallel_tool_calls(
        request.model_copy(update={"parallel_tool_calls": None}), missing
    )
    assert untouched.parallel_tool_calls is None and disclosure is None


def _weighted_deployment(deployment_id: str, weight: float | None) -> ExactModelDeployment:
    """Build one rung carrying an authored affinity weight (or none)."""
    dispatch = None if weight is None else GatewayRungDispatchPolicy(affinity_weight=weight)
    return _deployment(deployment_id, gateway=GatewayDeploymentMetadata(dispatch=dispatch))


def _affinity_fixture(
    failover_mode: str = "maximize_cache_affinity",
) -> tuple[GatewayRoute, tuple[tuple[GatewayWireProfile, NativeWireClient], ...]]:
    """Build a three-rung affinity route over uniform openai-compatible wires."""
    deployments = (
        _weighted_deployment("dep-house", 10.0),
        _weighted_deployment("dep-fireworks", 3.0),
        _weighted_deployment("dep-openrouter", None),
    )
    route = _mixed_route(failover_mode, deployments, GatewayApiSurface.CHAT_COMPLETIONS)
    client = cast(NativeWireClient, object())
    wires = tuple(
        (
            GatewayWireProfile(
                dialect="openai_compatible", url=f"https://{item.deployment_id}.test"
            ),
            client,
        )
        for item in deployments
    )
    return route, wires


def _session_request(client_request_id: str) -> GatewayRequest:
    """Build one chat request carrying a session-scoped correlation id."""
    return GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="hi"),),
        client_request_id=client_request_id,
    )


def _order(route: GatewayRoute) -> tuple[str, ...]:
    """Name the route's dispatch order for readable assertions."""
    return tuple(item.deployment_id for item in route.deployments)


class _AffinityAccounting:
    """The local registries read by direct and staged affinity ordering."""

    recovery_host = None

    def __init__(self) -> None:
        """Compose fresh empty registries."""
        self.sticky = StickySpillRegistry()
        self.health = DeploymentHealthRegistry()
        self.recovery = SessionRecoveryRegistry()


def _affinity_accounting() -> NativeAttemptAccounting:
    """Build one registry-only accounting fake for affinity ordering."""
    return cast(NativeAttemptAccounting, _AffinityAccounting())


class TestAffinityOrderedRungs:
    """Rendezvous ordering under the affinity flag, and the flag-off gate."""

    def test_legacy_modes_keep_the_certified_order_object(self) -> None:
        """The two shipped modes return the identical route, byte for byte."""
        for mode in ("maximize_availability", "maximize_cache"):
            route, wires = _affinity_fixture(mode)
            ordered, ordered_wires, placement = _affinity_ordered_rungs(
                route,
                wires,
                _session_request("session-1"),
                accounting=_affinity_accounting(),
                authorization=route.snapshot.authorization,
                continuation=None,
            )
            assert ordered is route
            assert ordered_wires is wires
            assert placement.fingerprint is None

    def test_simulated_workers_order_one_session_identically(self) -> None:
        """Independent computations of one session agree on the full ladder."""
        orders = set()
        for _worker in range(6):
            route, wires = _affinity_fixture()
            ordered, _wires_out, _placement = _affinity_ordered_rungs(
                route,
                wires,
                _session_request("session-42"),
                accounting=_affinity_accounting(),
                authorization=route.snapshot.authorization,
                continuation=None,
            )
            orders.add(_order(ordered))
        assert len(orders) == 1

    def test_different_sessions_reach_different_first_rungs(self) -> None:
        """The rendezvous spreads distinct conversations across rungs."""
        first_rungs = set()
        for index in range(64):
            route, wires = _affinity_fixture()
            ordered, _wires_out, _placement = _affinity_ordered_rungs(
                route,
                wires,
                _session_request(f"session-{index}"),
                accounting=_affinity_accounting(),
                authorization=route.snapshot.authorization,
                continuation=None,
            )
            first_rungs.add(_order(ordered)[0])
        assert len(first_rungs) > 1

    def test_wires_stay_aligned_with_the_reordered_route(self) -> None:
        """Each reordered rung keeps its own resolved wire."""
        route, wires = _affinity_fixture()
        ordered, ordered_wires, _placement = _affinity_ordered_rungs(
            route,
            wires,
            _session_request("session-7"),
            accounting=_affinity_accounting(),
            authorization=route.snapshot.authorization,
            continuation=None,
        )
        for deployment, (profile, _client) in zip(ordered.deployments, ordered_wires, strict=True):
            assert profile.url == f"https://{deployment.deployment_id}.test"

    def test_continuation_keeps_the_original_turns_placement(self) -> None:
        """A continued conversation orders exactly like its originating session."""
        from exp.runtime.gateway.native_responses import ContinuationContext
        from exp.runtime.openai_protocol.state import ProtocolNamespace

        route, wires = _affinity_fixture()
        original, _wires_out, _placement = _affinity_ordered_rungs(
            route,
            wires,
            _session_request("session-original"),
            accounting=_affinity_accounting(),
            authorization=route.snapshot.authorization,
            continuation=None,
        )
        continuation = ContinuationContext(
            namespace=ProtocolNamespace(
                organization_id="organization-one",
                identity_id="identity-one",
                alias_revision_id="revision-one",
            ),
            episode_key="session-original",
            response_id="resp-1",
            messages=(),
        )
        continued_route, continued_wires = _affinity_fixture()
        continued, _wires_out, _placement = _affinity_ordered_rungs(
            continued_route,
            continued_wires,
            _session_request("a-fresh-per-turn-id"),
            accounting=_affinity_accounting(),
            authorization=continued_route.snapshot.authorization,
            continuation=continuation,
        )
        assert _order(continued) == _order(original)

    def test_marked_requests_keep_marker_honoring_rungs_first(self) -> None:
        """#717 composes: markers partition first, rendezvous orders within."""
        deployments = (
            _weighted_deployment("dep-shim", 10.0),
            _weighted_deployment("dep-native-a", 3.0),
            _weighted_deployment("dep-native-b", 1.0),
        )
        route = _mixed_route("maximize_cache_affinity", deployments, GatewayApiSurface.MESSAGES)
        client = cast(NativeWireClient, object())
        wires = (
            (GatewayWireProfile(dialect="openai_compatible", url="https://shim.test"), client),
            (GatewayWireProfile(dialect="anthropic_messages", url="https://a.test"), client),
            (GatewayWireProfile(dialect="anthropic_messages", url="https://b.test"), client),
        )
        marked = _marked_request().model_copy(update={"client_request_id": "session-1"})
        ordered, _wires_out, _placement = _affinity_ordered_rungs(
            route,
            wires,
            marked,
            accounting=_affinity_accounting(),
            authorization=route.snapshot.authorization,
            continuation=None,
        )
        assert set(_order(ordered)[:2]) == {"dep-native-a", "dep-native-b"}
        assert _order(ordered)[2] == "dep-shim"
        # The markerless order restricted to the native group matches the
        # within-group order of the marked request: one rendezvous, two views.
        plain_route, plain_wires = (
            _mixed_route("maximize_cache_affinity", deployments, GatewayApiSurface.MESSAGES),
            wires,
        )
        plain_ordered, _wires_out, _placement = _affinity_ordered_rungs(
            plain_route,
            plain_wires,
            _session_request("session-1"),
            accounting=_affinity_accounting(),
            authorization=plain_route.snapshot.authorization,
            continuation=None,
        )
        plain_native_order = tuple(name for name in _order(plain_ordered) if name != "dep-shim")
        assert _order(ordered)[:2] == plain_native_order

    def test_sticky_binding_is_honored_bypassed_and_expired(self) -> None:
        """A live binding leads the order; a suppressed or expired one does not.

        The binding is honored ahead of rendezvous, cleared (and rendezvous
        restored) when its rung is throttled, and ignored once its authored
        lifetime passes, so stickiness can never pin a conversation to a lane
        that cannot serve it or outlive the provider cache it protects.
        """
        route, wires = _affinity_fixture()
        accounting = _affinity_accounting()
        request = _session_request("session-sticky")
        rendezvous, _wires_out, rendezvous_placement = _affinity_ordered_rungs(
            route,
            wires,
            request,
            accounting=accounting,
            authorization=route.snapshot.authorization,
            continuation=None,
        )
        assert rendezvous_placement.fingerprint is not None
        assert rendezvous_placement.sticky_preferred is False
        assert rendezvous_placement.sticky_deployment_id is None
        # A binding to the rung rendezvous already ranks first moves nothing
        # and is not disclosed as sticky, but placement still names the bound
        # rung: the one registry read is what admission-time policy reuses.
        accounting.sticky.bind(
            rendezvous_placement.fingerprint, _order(rendezvous)[0], ttl_seconds=600.0
        )
        front, _wires_out, front_placement = _affinity_ordered_rungs(
            route,
            wires,
            request,
            accounting=accounting,
            authorization=route.snapshot.authorization,
            continuation=None,
        )
        assert _order(front) == _order(rendezvous)
        assert front_placement.sticky_preferred is False
        assert front_placement.sticky_deployment_id == _order(rendezvous)[0]
        # Bind the conversation to a rung rendezvous did NOT rank first (the
        # spill target a congested preferred rung shed it onto).
        spill_target = _order(rendezvous)[1]
        accounting.sticky.bind(rendezvous_placement.fingerprint, spill_target, ttl_seconds=600.0)
        sticky, _wires_out, sticky_placement = _affinity_ordered_rungs(
            route,
            wires,
            request,
            accounting=accounting,
            authorization=route.snapshot.authorization,
            continuation=None,
        )
        assert _order(sticky)[0] == spill_target
        assert sticky_placement.sticky_preferred is True
        assert sticky_placement.sticky_deployment_id == spill_target
        assert _order(sticky)[1:] == tuple(
            name for name in _order(rendezvous) if name != spill_target
        )
        # The bound rung throttles: the binding is bypassed AND cleared, so
        # rendezvous order stands again even after the throttle lifts.
        bound_deployment = next(
            item for item in route.deployments if item.deployment_id == spill_target
        )
        accounting.health.failed(
            deployment_health_key(route.snapshot.authorization, bound_deployment),
            GatewayFailure(
                failure_class=GatewayFailureClass.THROTTLED,
                safe_message="provider throttled the request",
            ),
        )
        bypassed, _wires_out, bypassed_placement = _affinity_ordered_rungs(
            route,
            wires,
            request,
            accounting=accounting,
            authorization=route.snapshot.authorization,
            continuation=None,
        )
        assert _order(bypassed) == _order(rendezvous)
        assert bypassed_placement.sticky_preferred is False
        assert bypassed_placement.sticky_deployment_id is None
        assert accounting.sticky.bound_deployment(rendezvous_placement.fingerprint) is None
        # An expired binding is ignored without needing a suppression event.
        clock = [0.0]
        expiring = StickySpillRegistry(clock=lambda: clock[0])
        expiring.bind(b"fingerprint", "dep-house", ttl_seconds=600.0)
        clock[0] = 601.0
        assert expiring.bound_deployment(b"fingerprint") is None


def test_an_image_refusal_is_never_blamed_on_the_thinking_field() -> None:
    """A modality refusal names ``messages`` even when ``thinking`` rides along.

    On a text-only reasoning route (hy4-preview's shape) an image block is
    refused at capability preflight. Claude Code sends a ``thinking`` field on
    every request, and route shaping rejects that field by name on a foreign
    wire before preflight ever runs, so with no correction the caller read
    "The parameter 'thinking' is not supported by this model route" for a
    pasted screenshot (25 such 400s on 2026-09-11; removing thinking still
    failed). The rejection the caller sees must be the one the coerced request
    hits: the image, on ``messages``. The turn is image-only: an image beside
    caller text degrades to a placeholder instead, so only a
    request with nothing but images still reaches the refusal.
    """
    from exp.runtime.anthropic_protocol.requests import decode_messages
    from exp.runtime.gateway.native_accounting import NativeAttemptAccounting

    text_only = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(
            supports_streaming=True,
            supports_streaming_tool_arguments=True,
        )
    )
    route = _mixed_route(
        "maximize_availability",
        (_deployment("hy4", provider="tencent", gateway=text_only),),
        GatewayApiSurface.MESSAGES,
    )
    client = cast(NativeWireClient, object())
    wires = (
        (
            GatewayWireProfile(
                dialect="openai_compatible",
                url="https://tokenhub.test/v1",
                model_id="hy4-preview",
                supports_reasoning=True,
                reasoning_wire_format="reasoning_effort",
                supported_reasoning_efforts=("none", "low", "medium", "high"),
                reasoning_effort="high",
            ),
            client,
        ),
    )
    image_turn: JsonObject = {
        "role": "user",
        "content": [
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": _TOOL_IMAGE_PNG},
            },
        ],
    }
    for thinking in ({"type": "disabled"}, {"type": "enabled"}, {"type": "adaptive"}):
        body: JsonObject = {
            "model": "hy4-preview",
            "max_tokens": 48,
            "thinking": thinking,
            "messages": [image_turn],
        }
        request = decode_messages(body).request.model_copy(update={"include_usage": True})
        with pytest.raises(ProviderCapabilityError) as refused:
            admitted_route_requests(
                route,
                wires,
                request,
                accounting=cast(NativeAttemptAccounting, _AdmissionCoercionCounter()),
                authorization=route.snapshot.authorization,
            )
        assert refused.value.capability == "image_input", thinking

    # The control: the same body without thinking is refused the same way.
    control = decode_messages(
        {"model": "hy4-preview", "max_tokens": 48, "messages": [image_turn]}
    ).request.model_copy(update={"include_usage": True})
    with pytest.raises(ProviderCapabilityError) as refused:
        admitted_route_requests(
            route,
            wires,
            control,
            accounting=cast(NativeAttemptAccounting, _AdmissionCoercionCounter()),
            authorization=route.snapshot.authorization,
        )
    assert refused.value.capability == "image_input"


def test_a_tiny_max_tokens_on_a_default_reasoning_lane_dispatches_without_thinking() -> None:
    """Disable default thinking when the response budget is too small.

    Through the admit loop: hy4's shape at ``max_tokens: 32`` with no
    reasoning signal dispatches at ``reasoning_effort: none`` with the headroom
    disclosure recorded and counted, so the caller gets text instead of a
    thinking block truncated at the ceiling.
    """
    reasoning = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(supports_streaming=True)
    )
    route = _mixed_route(
        "maximize_availability",
        (_deployment("hy4", provider="tencent", gateway=reasoning),),
        GatewayApiSurface.MESSAGES,
    )
    client = cast(NativeWireClient, object())
    wires = (
        (
            GatewayWireProfile(
                dialect="openai_compatible",
                url="https://tokenhub.test/v1",
                model_id="hy4-preview",
                supports_reasoning=True,
                reasoning_wire_format="reasoning_effort",
                supported_reasoning_efforts=("none", "low", "medium", "high"),
                reasoning_effort="high",
            ),
            client,
        ),
    )
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="go"),),
        maximum_output_tokens=32,
        maximum_output_tokens_parameter="max_tokens",
        stream=True,
        include_usage=True,
    )
    accounting = _AdmissionCoercionCounter()
    _narrowed, _wires_out, public, provider, _placement = admitted_route_requests(
        route,
        wires,
        request,
        accounting=cast(NativeAttemptAccounting, accounting),
        authorization=route.snapshot.authorization,
    )
    assert provider.reasoning_effort == "none"
    assert "reasoning_effort->none(max_tokens_headroom)" in public.ignored_parameters
    assert accounting.recorded == 1

    roomy = request.model_copy(update={"maximum_output_tokens": 4096})
    _narrowed, _wires_out, public, provider, _placement = admitted_route_requests(
        route,
        wires,
        roomy,
        accounting=cast(NativeAttemptAccounting, _AdmissionCoercionCounter()),
        authorization=route.snapshot.authorization,
    )
    assert provider.reasoning_effort is None
    assert public.ignored_parameters == ()


def test_the_headroom_rule_reads_the_rungs_that_survive_narrowing() -> None:
    """Check reasoning headroom after narrowing the route.

    A rung with no reasoning default that narrowing removes (its output
    ceiling is below the caller's ``max_tokens``) must not veto the headroom
    coercion for the default-on rung that actually serves; and a surviving
    rung without a default still does, because it already answers in text.
    """
    plain = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(supports_streaming=True)
    )
    route = _mixed_route(
        "maximize_availability",
        (
            _deployment("text-only", gateway=plain),
            _deployment("hy4", provider="tencent", gateway=plain),
        ),
        GatewayApiSurface.MESSAGES,
    )
    client = cast(NativeWireClient, object())
    hy4 = GatewayWireProfile(
        dialect="openai_compatible",
        url="https://tokenhub.test/v1",
        model_id="hy4-preview",
        supports_reasoning=True,
        reasoning_wire_format="reasoning_effort",
        supported_reasoning_efforts=("none", "low", "medium", "high"),
        reasoning_effort="high",
    )
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="go"),),
        maximum_output_tokens=32,
        maximum_output_tokens_parameter="max_tokens",
        stream=True,
        include_usage=True,
    )

    narrowed_out = GatewayWireProfile(
        dialect="openai_compatible", url="https://plain.test/v1", maximum_output_tokens=16
    )
    narrowed, _wires_out, public, provider, _placement = admitted_route_requests(
        route,
        ((narrowed_out, client), (hy4, client)),
        request,
        accounting=cast(NativeAttemptAccounting, _AdmissionCoercionCounter()),
        authorization=route.snapshot.authorization,
    )
    assert tuple(item.deployment_id for item in narrowed.deployments) == ("hy4",)
    assert provider.reasoning_effort == "none"
    assert "reasoning_effort->none(max_tokens_headroom)" in public.ignored_parameters

    surviving = GatewayWireProfile(dialect="openai_compatible", url="https://plain.test/v1")
    narrowed, _wires_out, public, provider, _placement = admitted_route_requests(
        route,
        ((surviving, client), (hy4, client)),
        request,
        accounting=cast(NativeAttemptAccounting, _AdmissionCoercionCounter()),
        authorization=route.snapshot.authorization,
    )
    assert len(narrowed.deployments) == 2
    assert provider.reasoning_effort is None
    assert public.ignored_parameters == ()


@pytest.mark.parametrize("mode", ["maximize_cache", "maximize_cache_affinity"])
@pytest.mark.parametrize("wire", ["anthropic_messages", "bedrock_converse_stream", "openrouter"])
@pytest.mark.parametrize(
    "media",
    [
        {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}},
        {
            "type": "file",
            "file": {"file_data": "data:application/pdf;base64,JVBERi0xLjcK", "filename": "a.pdf"},
        },
    ],
)
def test_media_cache_markers_order_and_disclose_routes(
    mode: str, wire: str, media: JsonObject
) -> None:
    """A message-level media hint reaches both routing policies and omission disclosure."""
    request = decode_chat(
        {
            "model": "coding",
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "prefix"}, media],
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        }
    ).request.model_copy(update={"client_request_id": "media-session"})
    route = _mixed_route(mode, surface=GatewayApiSurface.CHAT_COMPLETIONS)
    generic, client = _wires()[0]
    capable = GatewayWireProfile(
        dialect="openai_compatible" if wire == "openrouter" else wire,
        url="https://cache.test",
        forwards_cache_control=wire == "openrouter",
    )
    wires = ((generic, client), (capable, client))
    if mode == "maximize_cache":
        ordered, _ = _prefer_cache_capable_rungs(route, wires, request)
    else:
        ordered, _, _ = _affinity_ordered_rungs(
            route,
            wires,
            request,
            accounting=_affinity_accounting(),
            authorization=route.snapshot.authorization,
            continuation=None,
        )
    assert ordered.deployment.deployment_id == "native"
    public, _ = route_generation_parameter_requests((generic,), request)
    assert any(
        "messages.content.cache_control->not_forwarded" in value
        for value in public.ignored_parameters
    )


def test_chat_thinking_budget_selects_only_the_native_qwen_rung() -> None:
    """A mixed route retains the explicit cap and excludes rungs that would drop it."""
    request = decode_chat(
        {
            "model": "qwen3.8-max",
            "messages": [{"role": "user", "content": "hi"}],
            "thinking_budget": 4096,
        }
    ).request
    gateway = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(supports_streaming=True)
    )
    deployments = (
        _deployment("effort-only", gateway=gateway),
        _deployment("qwen", gateway=gateway),
    )
    route = _mixed_route("maximize_availability", deployments, GatewayApiSurface.CHAT_COMPLETIONS)
    client = cast(NativeWireClient, object())
    wires = (
        (GatewayWireProfile(dialect="openai_compatible", url="https://relay.test/v1"), client),
        (
            GatewayWireProfile(
                dialect="openai_compatible",
                url="https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1/chat/completions",
                model_id="qwen3.8-max",
                supports_reasoning=True,
                reasoning_wire_format="reasoning_effort",
                supported_reasoning_efforts=("low", "medium", "xhigh"),
            ),
            client,
        ),
    )
    from exp.runtime.gateway.native_accounting import NativeAttemptAccounting

    accounting = _AdmissionCoercionCounter()
    narrowed, retained, public, provider, _placement = admitted_route_requests(
        route,
        wires,
        request,
        accounting=cast(NativeAttemptAccounting, accounting),
        authorization=route.snapshot.authorization,
    )
    assert narrowed.deployment.deployment_id == "qwen"
    assert len(retained) == 1
    assert public.thinking_budget == provider.thinking_budget == 4096
    assert provider.reasoning_effort is None
    assert accounting.recorded == 0


@pytest.mark.parametrize("stream", (False, True))
def test_chat_nested_budget_narrows_to_budget_capable_anthropic_rung(stream: bool) -> None:
    """A mixed ladder preserves the numeric bound on its eligible Anthropic rung."""
    request = decode_chat(
        {
            "model": "coding",
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "enabled", "budget_tokens": 4096},
            "max_tokens": 8192,
            "stream": stream,
        }
    ).request
    gateway = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(supports_streaming=True)
    )
    deployments = tuple(
        _deployment(name, gateway=gateway) for name in ("effort", "adaptive", "budget")
    )
    route = _mixed_route("maximize_availability", deployments, GatewayApiSurface.CHAT_COMPLETIONS)
    client = cast(NativeWireClient, object())
    profiles = (
        GatewayWireProfile(dialect="openai_compatible", url="https://relay.test/v1"),
        GatewayWireProfile(
            dialect="anthropic_messages",
            url="https://api.anthropic.com/v1/messages",
            model_id="claude-sonnet-5",
            supports_reasoning=True,
            reasoning_wire_format="anthropic_adaptive",
        ),
        GatewayWireProfile(
            dialect="anthropic_messages",
            url="https://api.anthropic.com/v1/messages",
            model_id="claude-sonnet-4-6",
            supports_reasoning=True,
            reasoning_wire_format="anthropic_adaptive",
        ),
    )
    accounting = _AdmissionCoercionCounter()
    narrowed, retained, public, provider, _placement = admitted_route_requests(
        route,
        tuple((profile, client) for profile in profiles),
        request,
        accounting=cast(NativeAttemptAccounting, accounting),
        authorization=route.snapshot.authorization,
    )
    assert narrowed.deployment.deployment_id == "budget"
    assert len(retained) == 1
    assert (
        public.provider_thinking_config
        == provider.provider_thinking_config
        == {
            "type": "enabled",
            "budget_tokens": 4096,
        }
    )
    assert provider.reasoning_effort is None
    assert accounting.recorded == 0


@pytest.mark.parametrize(
    "dialect,model,reasoning",
    (
        ("openai_compatible", "kimi-k2-thinking", True),
        ("anthropic_messages", "claude-haiku-3-5", False),
    ),
)
def test_chat_nested_budget_refuses_routes_that_cannot_preserve_it(
    dialect: str, model: str, reasoning: bool
) -> None:
    """Numeric budgets never fall through to a lossy effort substitution."""
    request = decode_chat(
        {
            "model": "coding",
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "enabled", "budget_tokens": 4096},
            "max_tokens": 8192,
        }
    ).request
    route = _mixed_route(
        "maximize_availability", (_deployment("only"),), GatewayApiSurface.CHAT_COMPLETIONS
    )
    profile = GatewayWireProfile(
        dialect=dialect,
        url="https://provider.test/v1",
        model_id=model,
        supports_reasoning=reasoning,
        reasoning_wire_format="anthropic_adaptive"
        if dialect == "anthropic_messages"
        else "reasoning_effort",
    )
    accounting = _AdmissionCoercionCounter()
    with pytest.raises(ProviderParameterError) as error:
        admitted_route_requests(
            route,
            ((profile, cast(NativeWireClient, object())),),
            request,
            accounting=cast(NativeAttemptAccounting, accounting),
            authorization=route.snapshot.authorization,
        )
    assert error.value.param == "thinking.budget_tokens"
    assert accounting.recorded == 0


def test_allowed_tools_required_relaxes_to_auto_on_a_rung_that_cannot_force() -> None:
    """An allowed-tools ``required`` selector keeps its set and relaxes only the mode."""
    deployments = (_deployment("native", provider="anthropic", gateway=_TOOL_CAPABLE),)
    surface = GatewayApiSurface.CHAT_COMPLETIONS
    route = _mixed_route("maximize_availability", deployments, surface)
    accounting = _CoercionCounter()
    request = _forced_choice_request(surface, "required").model_copy(
        update={
            "tools": (
                GatewayToolDefinition(name="lookup", parameters={"type": "object"}),
                GatewayToolDefinition(name="clock", parameters={"type": "object"}),
            ),
            "tool_choice": GatewayAllowedToolsChoice(mode="required", names=("lookup",)),
        }
    )
    narrowed, _wires_out, public, provider, _placement = admitted_route_requests(
        route,
        _fable_and_shim_wires()[:1],
        request,
        accounting=cast(NativeAttemptAccounting, accounting),
        authorization=route.snapshot.authorization,
    )
    assert tuple(item.deployment_id for item in narrowed.deployments) == ("native",)
    assert provider.tool_choice == "auto"
    assert [tool.name for tool in provider.tools] == ["lookup"]
    assert public.tool_choice == GatewayAllowedToolsChoice(mode="auto", names=("lookup",))
    assert public.ignored_parameters == (ALLOWED_TOOLS_DISCLOSURE, "tool_choice->auto")


def test_reasoning_summary_serves_without_summaries_on_chat_wire_lanes() -> None:
    """gpt-5-nano's Azure Chat, Novita and OpenRouter lanes admit a summary request.

    None of the three wires carries Responses summary parts, so the summary is
    dropped with disclosure instead of the pre-dispatch 400 seen 2026-10-08.
    """
    deployments = tuple(
        _deployment(name, gateway=_TOOL_CAPABLE) for name in ("azure", "novita", "openrouter")
    )
    route = _mixed_route("maximize_availability", deployments, GatewayApiSurface.RESPONSES)
    client = cast(NativeWireClient, object())
    wires = tuple(
        (
            GatewayWireProfile(
                dialect="openai_compatible",
                url=f"https://{name}.test",
                model_id="gpt-5-nano",
                supports_reasoning=True,
                reasoning_wire_format="reasoning_effort",
            ),
            client,
        )
        for name in ("azure", "novita", "openrouter")
    )
    request = GatewayRequest(
        surface=GatewayApiSurface.RESPONSES,
        messages=(GatewayMessage(role="user", content="2+2?"),),
        reasoning_summary="auto",
        reasoning_summary_parameters=("reasoning.generate_summary",),
        stream=True,
        include_usage=True,
    )
    accounting = _CoercionCounter()
    narrowed, _wires_out, public, provider, _placement = admitted_route_requests(
        route,
        wires,
        request,
        accounting=cast(NativeAttemptAccounting, accounting),
        authorization=route.snapshot.authorization,
    )
    assert len(narrowed.deployments) == 3
    assert provider.reasoning_summary is None
    assert public.reasoning_summary == "auto"
    assert public.ignored_parameters == (
        "reasoning.generate_summary->dropped(unsupported_by_provider)",
    )


def test_fast_is_placed_by_conversation_like_any_request() -> None:
    """A :fast conversation keeps its affinity placement (its replica's prefix cache stays warm)."""
    route, wires = _affinity_fixture()
    fast = route.snapshot.authorization.model_copy(update={"fast": True})
    for session in ("session-1", "session-2", "session-3"):
        placed = [
            _affinity_ordered_rungs(
                route,
                wires,
                _session_request(session),
                accounting=_affinity_accounting(),
                authorization=authorization,
                continuation=None,
            )
            for authorization in (route.snapshot.authorization, fast)
        ]
        assert _order(placed[1][0]) == _order(placed[0][0])
        assert placed[1][2].fingerprint is not None


def test_prompt_caching_off_keeps_certified_order_and_adds_no_cache_state() -> None:
    """An organization with caching off gets no affinity placement, key or marker.

    The affinity pool would otherwise reorder each session by rendezvous and
    send the tenant cache key; with the switch off every session dispatches in
    the certified order, the provider request carries neither the key nor the
    caller's markers, and the public request names what was removed plus the
    best-effort note for rungs whose provider caches on its own.
    """
    route, wires = _affinity_fixture()
    authorization = route.snapshot.authorization.model_copy(
        update={"prompt_caching_disabled": True}
    )
    route = route.model_copy(
        update={"snapshot": route.snapshot.model_copy(update={"authorization": authorization})}
    )
    for session in ("session-1", "session-2", "session-3"):
        ordered, _wires_out, placement = _affinity_ordered_rungs(
            route,
            wires,
            _session_request(session),
            accounting=_affinity_accounting(),
            authorization=authorization,
            continuation=None,
        )
        assert _order(ordered) == ("dep-house", "dep-fireworks", "dep-openrouter")
        assert placement.fingerprint is None

    streaming = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(
            supports_streaming=True, supports_streaming_tool_arguments=True
        )
    )
    single = _mixed_route(
        "maximize_cache_affinity",
        (_deployment("shim", gateway=streaming),),
        GatewayApiSurface.CHAT_COMPLETIONS,
    )
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(
            GatewayMessage(role="system", content="You are Terminus."),
            GatewayMessage(
                role="assistant",
                tool_calls=(
                    ToolCall(call_id="call-1", name="ls", cache_control={"type": "ephemeral"}),
                ),
            ),
            GatewayMessage(role="tool", tool_call_id="call-1", content="a.txt"),
        ),
        prompt_cache_key="session-7",
        stream=True,
        include_usage=True,
    )
    _route, _wires, public, provider, placement = admitted_route_requests(
        single,
        wires[:1],
        request,
        accounting=_affinity_accounting(),
        authorization=authorization,
    )
    assert provider.provider_prompt_cache_key is None
    assert all(call.cache_control is None for m in provider.messages for call in m.tool_calls)
    assert placement.fingerprint is None
    assert public.ignored_parameters == (
        f"messages.tool_calls.cache_control{PROMPT_CACHING_OFF_SUFFIX}",
        f"prompt_cache_key{PROMPT_CACHING_OFF_SUFFIX}",
        PROMPT_CACHING_BEST_EFFORT,
    )


def _aggregator_fixture(
    *,
    billing_source: BillingSource,
    provider: str = "openrouter",
    url: str = "https://openrouter.ai/api/v1",
    others: tuple[str, ...] = ("dep-a", "dep-b"),
) -> tuple[GatewayRoute, tuple[tuple[GatewayWireProfile, NativeWireClient], ...]]:
    """Build an affinity route whose FIRST rung is an OpenRouter rung of overwhelming weight.

    The weight makes plain rendezvous rank the OpenRouter rung first for every
    fingerprint, so a test can tell the demotion from the rendezvous draw.
    """
    aggregator = _deployment(
        "dep-openrouter",
        provider=provider,
        gateway=GatewayDeploymentMetadata(dispatch=GatewayRungDispatchPolicy(affinity_weight=1e9)),
    ).model_copy(update={"billing_source": billing_source})
    deployments = (aggregator, *(_deployment(name) for name in others))
    route = _mixed_route("maximize_cache_affinity", deployments, GatewayApiSurface.CHAT_COMPLETIONS)
    client = cast(NativeWireClient, object())
    wires = (
        (GatewayWireProfile(dialect="openai_compatible", url=url), client),
        *(
            (GatewayWireProfile(dialect="openai_compatible", url=f"https://{name}.test"), client)
            for name in others
        ),
    )
    return route, wires


def _rendezvous_names(route: GatewayRoute, request: GatewayRequest) -> tuple[str, ...]:
    """The plain rendezvous order the route's rungs would take for ``request``."""
    authorization = route.snapshot.authorization
    fingerprint = affinity_fingerprint(
        organization_id=authorization.organization_id,
        identity_id=authorization.identity_id,
        material=affinity_seed_material(
            request, continuation_episode_key=None, request_id=authorization.request_id
        ),
    )
    order = rendezvous_order(fingerprint, affinity_weighted_rungs(route.deployments))
    return tuple(route.deployments[index].deployment_id for index in order)


class TestHouseOpenRouterNeverLeadsAnAffinityPool:
    """OpenRouter is never the first lane, whatever the rendezvous draw says."""

    @pytest.mark.parametrize(
        ("provider", "url"),
        (
            ("openrouter", "https://openrouter.ai/api/v1"),
            # The Responses-wire rung: an ``openai`` connection on OpenRouter's origin.
            ("openai", "https://openrouter.ai/api/v1"),
        ),
    )
    def test_house_openrouter_moves_behind_the_rendezvous_order(
        self, provider: str, url: str
    ) -> None:
        """[openrouter-house, a, b] with OpenRouter drawn first dispatches a/b first."""
        for index in range(16):
            route, wires = _aggregator_fixture(
                billing_source=BillingSource.HOST_MANAGED, provider=provider, url=url
            )
            request = _session_request(f"session-{index}")
            drawn = _rendezvous_names(route, request)
            assert drawn[0] == "dep-openrouter"
            ordered, ordered_wires, _placement = _affinity_ordered_rungs(
                route,
                wires,
                request,
                accounting=_affinity_accounting(),
                authorization=route.snapshot.authorization,
                continuation=None,
            )
            # The others keep their rendezvous order; OpenRouter goes last.
            assert _order(ordered) == (*drawn[1:], "dep-openrouter")
            assert ordered_wires[-1][0].url == url

    def test_customer_managed_openrouter_keeps_its_rendezvous_place(self) -> None:
        """A customer's own OpenRouter key may lead: their account, their choice."""
        route, wires = _aggregator_fixture(billing_source=BillingSource.CUSTOMER_MANAGED)
        request = _session_request("session-1")
        ordered, _wires_out, _placement = _affinity_ordered_rungs(
            route,
            wires,
            request,
            accounting=_affinity_accounting(),
            authorization=route.snapshot.authorization,
            continuation=None,
        )
        assert _order(ordered) == _rendezvous_names(route, request)
        assert _order(ordered)[0] == "dep-openrouter"

    def test_a_single_openrouter_rung_still_serves(self) -> None:
        """With nothing else on the pool the OpenRouter rung remains the route."""
        route, wires = _aggregator_fixture(billing_source=BillingSource.HOST_MANAGED, others=())
        ordered, ordered_wires, _placement = _affinity_ordered_rungs(
            route,
            wires,
            _session_request("session-1"),
            accounting=_affinity_accounting(),
            authorization=route.snapshot.authorization,
            continuation=None,
        )
        assert _order(ordered) == ("dep-openrouter",)
        assert len(ordered_wires) == 1


def test_plaintext_reasoning_history_leads_on_its_carrier_and_keeps_every_fallback() -> None:
    """A replayed-reasoning turn dispatches the carrying rung first, the others behind it.

    Admission used to narrow such a turn to the carrying rung ALONE, so a
    header timeout there had no successor: on 2026-10-20 coding-agent turns
    replaying reasoning on glm-5.3-flash died on Novita timeouts while the
    route's Fireworks rung served every turn without that history.
    """
    route = _mixed_route(
        "maximize_availability",
        tuple(_deployment(name, gateway=_TOOL_CAPABLE) for name in ("plain", "carrier", "later")),
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
    )
    client = cast(NativeWireClient, object())
    plain = GatewayWireProfile(dialect="openai_compatible", url="https://plain.test")
    carrier = GatewayWireProfile(
        dialect="openai_compatible", url="https://carrier.test", reasoning_output_exposed=True
    )
    wires = ((plain, client), (carrier, client), (plain, client))
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(
            GatewayMessage(role="user", content="run ls"),
            GatewayMessage(
                role="assistant",
                content="done",
                provider_reasoning=(ExposedReasoningContentBlock(content="list the files"),),
            ),
            GatewayMessage(role="user", content="again"),
        ),
        stream=True,
    )
    narrowed, wires_out, public, _provider, _placement = admitted_route_requests(
        route,
        wires,
        request,
        accounting=cast(NativeAttemptAccounting, _CoercionCounter()),
        authorization=route.snapshot.authorization,
    )
    assert narrowed.snapshot.deployment_ids == ("carrier", "plain", "later")
    assert wires_out == (wires[1], wires[0], wires[2])
    assert (
        "messages.reasoning_content->dropped(unsupported_by_fallback_provider)"
        in public.ignored_parameters
    )
    # Without replayed reasoning the authored order stands.
    plain_request = request.model_copy(
        update={"messages": (GatewayMessage(role="user", content="hi"),)}
    )
    narrowed, _wires, _public, _provider, _placement = admitted_route_requests(
        route,
        wires,
        plain_request,
        accounting=cast(NativeAttemptAccounting, _CoercionCounter()),
        authorization=route.snapshot.authorization,
    )
    assert narrowed.snapshot.deployment_ids == ("plain", "carrier", "later")


@pytest.mark.parametrize(
    ("pin", "expected"),
    [("plain", ("plain", "carrier", "later")), ("gone", ("carrier", "plain", "later"))],
)
def test_plaintext_reasoning_ordering_skips_only_a_live_pin(
    pin: str, expected: tuple[str, ...]
) -> None:
    """A live issuer keeps the lead; a pin whose issuer left the route is stale.

    A stale pin (its issuing rung narrowed out, for example by a content
    feature it cannot carry) dispatches every survivor without the sealed
    reasoning, so the plaintext-reasoning carrier leads exactly as on a route
    with no pin at all.
    """
    route = _mixed_route(
        "maximize_availability",
        tuple(_deployment(name, gateway=_TOOL_CAPABLE) for name in ("plain", "carrier", "later")),
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
    ).model_copy(update={"reasoning_pinned_deployment_id": pin})
    client = cast(NativeWireClient, object())
    plain = GatewayWireProfile(dialect="openai_compatible", url="https://plain.test")
    carrier = GatewayWireProfile(
        dialect="openai_compatible", url="https://carrier.test", reasoning_output_exposed=True
    )
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(
            GatewayMessage(role="user", content="run ls"),
            GatewayMessage(
                role="assistant",
                content="done",
                provider_reasoning=(ExposedReasoningContentBlock(content="list the files"),),
            ),
            GatewayMessage(role="user", content="again"),
        ),
        stream=True,
    )
    narrowed, _wires, _public, _provider, _placement = admitted_route_requests(
        route,
        ((plain, client), (carrier, client), (plain, client)),
        request,
        accounting=cast(NativeAttemptAccounting, _CoercionCounter()),
        authorization=route.snapshot.authorization,
    )
    assert narrowed.snapshot.deployment_ids == expected


def test_a_prompt_cap_moves_a_long_prompt_to_the_main_lane_but_never_refuses() -> None:
    """Applied after the tier filter: with no uncapped carded rung left, the capped one serves."""
    from exp.common.models.dispatch_policy import GatewayRungDispatchPolicy

    capped = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(supports_streaming=True),
        dispatch=GatewayRungDispatchPolicy(max_prompt_tokens=100),
    )
    plain = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(supports_streaming=True)
    )
    route = _mixed_route(
        "maximize_availability",
        (_deployment("fast", gateway=capped), _deployment("main", gateway=plain)),
        GatewayApiSurface.CHAT_COMPLETIONS,
    )
    client = cast(NativeWireClient, object())
    carded = GatewayWireProfile(
        dialect="openai_compatible",
        url="https://lane.test",
        service_tier_pricing_enabled=True,
        service_tier_cards=frozenset({"priority"}),
    )
    uncarded = GatewayWireProfile(dialect="openai_compatible", url="https://main.test")
    long_prompt = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="x" * 8_000),),
    )
    fast = route.snapshot.authorization.model_copy(update={"fast": True})
    # A carded main lane: the long :fast prompt leaves the capped replica.
    narrowed, _, _, provider, _ = admitted_route_requests(
        route,
        ((carded, client), (carded, client)),
        long_prompt,
        accounting=cast(NativeAttemptAccounting, _CoercionCounter()),
        authorization=fast,
    )
    assert tuple(d.deployment_id for d in narrowed.deployments) == ("main",)
    assert provider.service_tier == "priority"
    # An uncarded main lane: the tier filter leaves only the replica, which serves.
    narrowed, _, _, provider, _ = admitted_route_requests(
        route,
        ((carded, client), (uncarded, client)),
        long_prompt,
        accounting=cast(NativeAttemptAccounting, _CoercionCounter()),
        authorization=fast,
    )
    assert tuple(d.deployment_id for d in narrowed.deployments) == ("fast",)
    assert provider.service_tier == "priority"


def _house_openrouter(deployment_id: str = "house-openrouter") -> ExactModelDeployment:
    """A host-funded OpenRouter rung: the house aggregator of last resort."""
    return _deployment(deployment_id, provider="openrouter").model_copy(
        update={"billing_source": BillingSource.HOST_MANAGED}
    )


def test_marker_grouping_never_leads_with_the_house_openrouter_rung() -> None:
    """GLM-5.3-Flash-uncensored 2026-10-22: the marker grouping put house OpenRouter first.

    The house box drops cache markers and OpenRouter forwards them, so the
    ``maximize_cache`` grouping moved OpenRouter ahead of the box for every
    cache-marked request although the platform had ordered it last. The
    aggregator stays behind the box (owner rule: OpenRouter is never the first
    lane); a customer's own OpenRouter key keeps the grouping's order.
    """
    client = cast(NativeWireClient, object())
    box = (GatewayWireProfile(dialect="openai_compatible", url="https://box.test"), client)
    openrouter = (
        GatewayWireProfile(
            dialect="openai_compatible",
            url="https://openrouter.ai/api/v1",
            forwards_cache_control=True,
        ),
        client,
    )
    route = _mixed_route("maximize_cache", (_deployment("box"), _house_openrouter()))
    ordered, wires = _prefer_cache_capable_rungs(route, (box, openrouter), _marked_request())
    assert _order(ordered) == ("box", "house-openrouter")
    assert [profile.url for profile, _ in wires] == [
        "https://box.test",
        "https://openrouter.ai/api/v1",
    ]

    byok = _deployment("byok-openrouter", provider="openrouter")
    route = _mixed_route("maximize_cache", (_deployment("box"), byok))
    ordered, _ = _prefer_cache_capable_rungs(route, (box, openrouter), _marked_request())
    assert _order(ordered) == ("byok-openrouter", "box")


def test_an_authored_route_the_grouping_leaves_unmoved_stays_as_written() -> None:
    """quality-review !119: an org-authored [openrouter, X] route is never rewritten.

    The grouping already leads with the marker-forwarding OpenRouter rung, so
    it moves nothing, and the aggregator rule rides only an actual reorder
    (as on the stage path): the org's own order stands.
    """
    client = cast(NativeWireClient, object())
    openrouter = (
        GatewayWireProfile(
            dialect="openai_compatible",
            url="https://openrouter.ai/api/v1",
            forwards_cache_control=True,
        ),
        client,
    )
    box = (GatewayWireProfile(dialect="openai_compatible", url="https://box.test"), client)
    route = _mixed_route("maximize_cache", (_house_openrouter(), _deployment("box")))
    ordered, wires = _prefer_cache_capable_rungs(route, (openrouter, box), _marked_request())
    assert _order(ordered) == ("house-openrouter", "box")
    assert ordered is route
