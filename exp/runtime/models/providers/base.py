"""Shared construction, headers, and completion template for HTTP provider clients."""

from __future__ import annotations

import abc
import asyncio
import math
import time
from collections.abc import Coroutine, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, Literal
from uuid import uuid4

from exp.common.core.artifacts import JsonObject, sha256_json
from exp.common.models import (
    CachePointPosition,
    ChatMaxTokensField,
    ModelRequest,
    ModelResponse,
    ModelSnapshot,
    ReasoningEffort,
)
from exp.runtime.models.call_evidence import intent_idempotency_key
from exp.runtime.models.credentials import DispatchCredentialReceipt
from exp.runtime.models.providers.attempt_timeouts import (
    COMPLETION_SECONDS_PER_OUTPUT_TOKEN as COMPLETION_SECONDS_PER_OUTPUT_TOKEN,
)
from exp.runtime.models.providers.attempt_timeouts import (
    MAXIMUM_COMPLETION_TIMEOUT_SECONDS as MAXIMUM_COMPLETION_TIMEOUT_SECONDS,
)
from exp.runtime.models.providers.attempt_timeouts import (
    completion_deadline_seconds,
    request_timeout_seconds,
)
from exp.runtime.models.providers.attempt_timeouts import (
    completion_timeout_seconds as completion_timeout_seconds,
)
from exp.runtime.models.providers.code_assist_envelope import CodeAssistEnvelope
from exp.runtime.models.providers.errors import (
    ProviderCapabilityError,
    ProviderRetryableResponseError,
    ProviderTruncatedResponseError,
)
from exp.runtime.transport.contracts import (
    ProviderDeadlineExceeded,
    ProviderTransport,
    ProviderTransportError,
    RequestDeadline,
    public_error_code,
)
from exp.runtime.transport.factory import as_async_transport, run_then_close_pooled_client
from exp.runtime.transport.requests import post_json_async
from exp.runtime.transport.retry import (
    RetryClassification,
    RetryPolicy,
    classify_retry,
    classify_unrepeatable_retry,
    is_unbilled_attempt,
    propagate_request_attempt_evidence,
    run_with_retry_async,
)

if TYPE_CHECKING:
    from exp.runtime.gateway.json_object import JsonObjectFormat
    from exp.runtime.gateway.recovery import FrozenRecoveryBinding

DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_RETRY_POLICY = RetryPolicy()
DEFAULT_MAXIMUM_OUTPUT_TOKENS = 4096

ReasoningWireFormat = Literal[
    "none",
    "openai_responses",
    "reasoning_effort",
    "reasoning",
    "anthropic_adaptive",
    "gemini_thinking",
]
"""Provider-wire representation for one normalized reasoning-effort control."""

SERVICE_TIER_DIALECTS = frozenset({"openai_responses", "openai_compatible"})
"""Wire dialects with a request field that preserves the caller's service tier.

Canonical here (the lowest module both the wire dispatch and the profile share);
``dialect_dispatch`` re-exports it so existing import paths are unchanged. A tier
on any other dialect is stripped or declined, so ``forwards_tier`` gates on it to
keep FORWARD and BILL consistent by construction.
"""


@dataclass(frozen=True)
class GatewayWireProfile:
    """Everything a gateway data plane needs to dispatch one provider call.

    The native (Rust) data plane builds provider payloads and parses provider
    streams itself; this profile carries the connection-specific wire facts
    that only the resolved Python client knows.

    Attributes:
        credential_receipt: Optional worker-private source-credential receipt,
            excluded from diagnostics and never serialized onto the native wire.
            On Vertex this identifies the resolved service account, not a rotating
            OAuth bearer, and does not authorize static-auth recovery.
        recovery_binding: Optional private scope frozen from this exact profile
            before recovery selection, excluded from diagnostics.
        operational_region: Verified region or named global service scope for
            this exact endpoint, or None when its scope is unknown.
        supports_logprobs: Verified Chat probability support on this exact model.
        supports_responses_logprobs: Native Responses probability support, opt-in.
        logprobs_reasoning_efforts: Qualified efforts; empty means unknown support.
        speech_url: Full OpenAI-wire ``/audio/speech`` endpoint sharing ``headers``;
            None when the connection speaks no speech wire.
        transcriptions_url: Full OpenAI-wire ``/audio/transcriptions`` endpoint
            sharing ``headers``; None when the connection speaks no transcription wire.
        organization_tag_key: Private HMAC key for the opaque per-organization
            scheduling tag a self-hosted SystemOne origin receives
            (``exp.runtime.gateway.organization_tag``); None sends no tag. Excluded
            from diagnostics. The tag is only ever attached on a host-funded,
            non-tenant rung, whatever this field holds.
        serves_advisor_tool: Whether this endpoint offers Anthropic's advisor
            server tool (``advisor_20260301``); read only on ``anthropic_messages``
            rungs, default true. Anthropic offers the advisor on the Claude API,
            Claude Platform on AWS and Anthropic-managed Google Cloud; Claude on
            Vertex AI (Google managed) and on Azure AI Foundry speak the same
            Messages wire without it, so their clients set this false and the
            route drops or refuses the advisor instead of forwarding it.
        dialect: Wire dialect: openai_responses, anthropic_messages, openai_compatible,
            gemini_generate_content, or bedrock_converse_stream.
        url: Full endpoint URL, including provider-specific query parameters.
        headers: Authenticated request headers for every dispatch, excluded from diagnostics.
        inference_geo: Operator constraint applied after caller payload shaping on each Anthropic
            attempt.
        model_id: Exact provider model identifier.
        timeout_seconds: Per-attempt timeout floor; completion calls scale above it.
        supports_temperature: Whether the exact model accepts explicit sampling temperature.
        billing_customer_managed: True for caller-funded credentials. Host-funded requests
            (the default) need a matching tier price card to forward a service tier.
        tenant_origin: A customer-addressed origin: the data plane answers its failures opaquely
            and holds its socket to the tenant destination policy (ports and platform
            infrastructure).
        service_tier_pricing_enabled: Whether this HOST-funded rung may still forward
            ``service_tier``. Normally a host-funded rung strips the tier (the gateway bills
            catalog rates while a tier changes provider pricing). A model whose catalog carries
            per-tier PASS-THROUGH pricing sets this so the tier reaches the provider on the house
            lane too, and settlement bills the REQUESTED tier at that card's cost. BYOK rungs
            forward regardless (``billing_customer_managed``); this only widens the host-funded
            case for opted-in models.
        service_tier_cards: The named tiers this host-funded rung carries a pass-through card for.
            Forwarding is PER-TIER, not lane-level: a mixed route may pair a rung carded for
            ``flex`` with one that is not, and the tier is emitted only on the candidate that can
            also BILL it. Populated from the deployment's per-tier price cards; BYOK ignores it (it
            forwards every tier).
        forwards_prompt_cache_key: Whether this rung's provider routes by ``prompt_cache_key``.
            True where the field is documented (OpenAI) or verified live to pin a request to one
            prefix-cache node (Tencent TokenHub, 2026-09-05: shared-stem hit rate 4/10 without the
            key, 10/10 with it). Every other endpoint, BYOK included, stays untouched: an unknown
            top-level field is a 400 on a strict OpenAI-compatible server, and the wire profile is
            the only place that knows.
        forwards_prompt_cache_ttl: Whether this rung's wire carries OpenAI's
            ``prompt_cache_options.ttl``. True only on OpenAI's own Responses API. The catalog's
            ``supports_prompt_cache_ttl_12h`` says the lane's model honours the 12-hour lifetime;
            this says the wire can send it, so a ChatGPT plan rung or a relay inheriting the lane's
            capabilities declines instead of guessing.
        forwards_cache_control: Whether this Chat adapter accepts explicit Anthropic cache markers.
        forwards_prompt_cache_options: Whether this rung's wire carries OpenAI's explicit
            prompt-caching controls. ``prompt_cache_options.mode`` and the content-block
            ``prompt_cache_breakpoint`` markers
            (https://developers.openai.com/api/docs/guides/prompt-caching). True only on origins
            that document or relay them: OpenAI's own API, Azure OpenAI and OpenRouter
            (``prompt_cache_options.openai_prompt_cache_origin``). Every other OpenAI-shaped server
            keeps the fields off its wire: a strict one answers an unknown field with a 400.
        minimum_temperature: Smallest temperature value accepted by this provider wire.
        maximum_temperature: Largest temperature value accepted by this provider wire.
        supports_top_p: Whether the exact route accepts nucleus sampling; ``None`` follows
            temperature support.
        minimum_top_p: Smallest top-p value accepted by this provider wire.
        maximum_top_p: Largest top-p value accepted by this provider wire.
        supports_top_k: Whether the exact route accepts top-k sampling.
        minimum_top_k: Smallest top-k value accepted by this provider wire.
        maximum_top_k: Largest top-k value accepted by the provider wire, when known.
        supports_frequency_penalty: Whether this exact route accepts the ``frequency_penalty``
            sampling control. Defaults false so the control is dropped-with-disclosure until the
            catalog stamps the rungs that honor it (per-rung capability truth, catalog side).
        supports_presence_penalty: Whether this exact route accepts the ``presence_penalty``
            sampling control. Defaults false; see ``supports_frequency_penalty``.
        supports_reasoning: Whether this exact route accepts the reasoning parameter on its wire
            dialect.
        reasoning_wire_format: Exact provider field used to carry normalized reasoning effort.
        reasoning_effort: The rung's catalog default depth (``reasoning_default_effort``). Emitted
            when the wire requires an explicit effort, and the depth a budget-less caller
            ``thinking`` config translates to on this rung.
        supported_reasoning_efforts: Exact caller values declared by this deployment, in canonical
            order.
        reasoning_effort_required: Whether dispatch must put an explicit reasoning effort on this
            wire.
        sampling_requires_reasoning_none: Whether sampling controls require an exact ``none``
            reasoning effort.
        fireworks_reasoning_route_sha256: Exact Fireworks route identity that authorizes opaque
            reasoning replay.
        hunyuan_reasoning_route_sha256: Exact Hunyuan (Tencent) route identity that authorizes
            gateway-sealed preserved-thinking replay, mirroring
            ``fireworks_reasoning_route_sha256``: non-None marks this rung as a reasoning-carrier
            rung whose native ``reasoning_content`` round-trips through a gateway-issued opaque
            carrier.
        reasoning_output_exposed: Whether this rung's plaintext reasoning is exposed to the caller
            on output. Off by default so OpenAI-hidden reasoning (o-series: only opaque/summary
            events exist) never leaks. Turned on per rung for the exposable-plaintext category
            (Tencent/DeepSeek/Anthropic) so the caller sees the model's thinking it is already
            billed for; the round-trip token stays the sealed carrier.
        deepseek_reasoning_history: Whether this rung is DeepSeek's own API, whose thinking mode
            enforces ``reasoning_content`` on every assistant tool-call turn in the history.
            Origin-derived (``is_deepseek_base_url``), never a catalog stamp: the Chat wire builder
            replays caller plaintext ``reasoning_content`` verbatim on this rung and backfills an
            empty string on every assistant message that lacks it, the provider requires the field
            on each assistant message of the current turn, text-only ones included, and accepts an
            empty one anywhere (DeepSeek validates presence, not content; verified live
            2026-09-10). Independent of ``reasoning_output_exposed``, which still decides alone
            whether the caller SEES the reasoning deltas on output.
        system_messages_leading_only: Whether this rung's chat template accepts a system message
            ONLY as the very first message. The official Qwen3.6+ ``chat_template.jinja`` raises
            ``System message must be at the beginning.`` for any system turn that is not
            ``loop.first`` (a second leading system turn included), so a vLLM origin serving it
            400s the whole request; coding agents put instruction turns mid-conversation on every
            tool loop. A catalog stamp (``ModelCapabilities .system_messages_leading_only``), never
            a hostname rule: the Chat wire builder folds every instruction turn past the first into
            user text on a declared rung and leaves every other rung's messages untouched.
        refuses_forced_tool_choice: Whether this rung answers a ``required`` or named
            ``tool_choice`` with an error. A catalog stamp
            (``ModelCapabilities.supports_forced_tool_choice = False``) on an OpenAI-compatible
            rung, never a hostname rule: the rung declines a forced choice as
            ``forced_tool_choice`` before dispatch, so admission prefers a rung that can force the
            tool and otherwise discloses the relaxation to ``auto``.
        json_object_format: How this Chat Completions rung carries a caller's JSON-object request
            (``exp.runtime.gateway.json_object.JsonObjectFormat``). A catalog stamp
            (``ModelCapabilities.supports_json_object = False``) selects a permissive
            ``json_schema`` or the JSON-only instruction alone on a rung that refuses
            ``response_format: json_object``; every other rung sends ``json_object``.
        cache_point_positions: Where this Bedrock rung accepts a Converse ``cachePoint`` block. A
            catalog stamp (``ModelCapabilities.cache_point_positions``). ``None`` keeps every
            checkpoint; a declared set makes the Converse builder drop a checkpoint at any other
            position before dispatch, disclosed on the route.
        token_limit_key: Wire field carrying the output-token ceiling on Chat Completions.
        maximum_output_tokens: Largest caller output-token ceiling accepted by this exact model.
        minimum_output_tokens: Smallest output-token ceiling this rung's provider accepts, when
            declared. Catalog-declared (``GatewayDeploymentCapabilities.minimum_output_tokens``). A
            smaller explicit caller ceiling is refused before dispatch, never raised. Route
            selection may keep another rung that accepts the caller's ceiling.
        signs_request_body: Whether dispatch headers are computed per request over the exact
            serialized body bytes (SigV4). When true the admission response carries a
            pre-serialized body the data plane must send verbatim, and the resolved client exposes
            ``sign_gateway_dispatch``.
        omits_output_token_limit: Whether this rung's payload must carry no output-token ceiling.
            The ChatGPT plan backend rejects ``max_output_tokens`` outright (400 "Unsupported
            parameter"). A ceiling is caller authority, so a request that carries one narrows the
            plan rung out at admission (the route keeps any API-key rung that honors it) and the
            payload never carries the field.
        prepends_claude_code_billing_header: Whether this ``anthropic_messages`` rung's payload
            must lead its system prompt with Claude Code's billing-header block
            (``claude_plan_billing``). Set only by a Claude plan connection: Anthropic answers a
            plan bearer 429 unless the first system block is that header, whatever the caller's
            prompt. API-key and host rungs never set it, so their payloads are untouched.
        code_assist_envelope: Set only by an Antigravity plan connection: this
            ``gemini_generate_content`` rung's Gemini body is nested in the Cloud Code Assist
            envelope carrying this project and plan model id (``code_assist_envelope``), and its
            streamed answers arrive nested under ``response``. Requires ``signs_request_body``: the
            per-dispatch bearer rides the frozen envelope.
        embeddings_url: Full OpenAI-wire ``/embeddings`` endpoint for this connection, sharing
            ``headers``; ``None`` when the connection speaks no embeddings wire, so the embeddings
            surface excludes the rung instead of dispatching a chat URL.
        decisions_url: Full TypeSafe SystemOne endpoint, absent on non-decision connections.
        openai_decisions_url: Full OpenAI Decisions API ``/decisions`` endpoint, present only on
            direct OpenAI connections and sharing ``headers``; ``None`` keeps the OpenAI-shaped
            decisions surface off every other wire.
        google_decisions_url: Full Google Decisions API ``/decisions`` endpoint, present only on
            Gemini connections and sharing ``headers``. The OpenAI-shaped decisions surface
            translates its body to this wire; ``None`` keeps the surface off it.
        images_url: Full image-generation endpoint for this connection, sharing ``headers``: the
            OpenAI-wire ``/images/generations`` URL, or a Bedrock Stability model's InvokeModel
            URL; ``None`` when the connection speaks no images wire.
        images_wire: The body and answer shape ``images_url`` speaks: the OpenAI Images API, or
            Stability AI's Bedrock InvokeModel body (one image per call, signed per dispatch like
            every Bedrock body).
        videos_url: Full video-job creation endpoint for this connection, sharing ``headers``:
            Veo's ``models/{model}:predictLongRunning`` on a Gemini connection, xAI's
            ``/videos/generations`` on an xAI-origin OpenAI-compatible connection, and ``None`` on
            every other connection, so the video surface excludes the rung.
        anthropic_vertex_version: Set ONLY on an ``anthropic_messages`` rung served through Vertex
            AI (Claude on Vertex). When present, the dispatch body builder drops the top-level
            ``model`` field (the model is in the ``:rawPredict`` URL) and sets
            ``anthropic_version`` to this value, which is how Vertex carries the version that
            direct Anthropic sends in the ``anthropic-version`` HEADER. ``None`` on direct
            Anthropic / Bedrock / Azure-Foundry Claude, whose bodies name the model and omit
            ``anthropic_version``.
    """

    dialect: str

    url: str

    headers: Mapping[str, str] = field(default_factory=dict, repr=False)

    credential_receipt: DispatchCredentialReceipt | None = field(default=None, repr=False)
    recovery_binding: FrozenRecoveryBinding | None = field(default=None, repr=False)
    operational_region: str | None = None

    inference_geo: Literal["us"] | None = field(default=None, kw_only=True)

    model_id: str = ""

    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS

    supports_temperature: bool = True

    billing_customer_managed: bool = False
    tenant_origin: bool = False
    service_tier_pricing_enabled: bool = False
    service_tier_cards: frozenset[str] = frozenset()
    forwards_prompt_cache_key: bool = False
    forwards_prompt_cache_ttl: bool = False

    forwards_cache_control: bool = False

    @property
    def preserves_cache_control(self) -> bool:
        """Whether this adapter can carry or translate explicit cache checkpoints."""
        return self.dialect in {"anthropic_messages", "bedrock_converse_stream"} or (
            self.dialect == "openai_compatible" and self.forwards_cache_control
        )

    forwards_prompt_cache_options: bool = False

    def honors_cache_markers(self, *, openai_breakpoints: bool) -> bool:
        """Whether this rung caches at the caller's explicit cache markers.

        Args:
            openai_breakpoints: Whether the caller marked blocks with OpenAI's
                ``prompt_cache_breakpoint`` (``GatewayRequest.prompt_cache_breakpoints``),
                which OpenAI-wire rungs carrying the field re-emit as such.

        Returns:
            True when the markers reach the provider in a form it caches at.
        """
        return self.preserves_cache_control or (
            openai_breakpoints and self.forwards_prompt_cache_options
        )

    minimum_temperature: float = 0.0

    maximum_temperature: float = 2.0

    supports_top_p: bool | None = None

    minimum_top_p: float = 0.0

    maximum_top_p: float = 1.0

    supports_top_k: bool = False

    minimum_top_k: int = 1

    maximum_top_k: int | None = None

    supports_logprobs: bool = False

    supports_responses_logprobs: bool = False

    logprobs_reasoning_efforts: tuple[ReasoningEffort, ...] = ()

    supports_frequency_penalty: bool = False

    supports_presence_penalty: bool = False

    supports_reasoning: bool = False

    reasoning_wire_format: ReasoningWireFormat = "none"

    reasoning_effort: str | None = None

    supported_reasoning_efforts: tuple[ReasoningEffort, ...] = ()

    reasoning_effort_required: bool = False

    sampling_requires_reasoning_none: bool = False

    fireworks_reasoning_route_sha256: str | None = None

    hunyuan_reasoning_route_sha256: str | None = None

    reasoning_output_exposed: bool = False

    deepseek_reasoning_history: bool = False

    system_messages_leading_only: bool = False

    refuses_forced_tool_choice: bool = False

    json_object_format: JsonObjectFormat = "json_object"

    cache_point_positions: frozenset[CachePointPosition] | None = None

    token_limit_key: ChatMaxTokensField = "max_tokens"

    maximum_output_tokens: int | None = None

    minimum_output_tokens: int | None = None

    signs_request_body: bool = False

    omits_output_token_limit: bool = False

    prepends_claude_code_billing_header: bool = False

    code_assist_envelope: CodeAssistEnvelope | None = None

    embeddings_url: str | None = None

    decisions_url: str | None = None

    organization_tag_key: bytes | None = field(default=None, repr=False)

    openai_decisions_url: str | None = None

    google_decisions_url: str | None = None

    images_url: str | None = None

    images_wire: Literal["openai", "bedrock_stability"] = "openai"

    speech_url: str | None = None
    transcriptions_url: str | None = None

    videos_url: str | None = None

    serves_advisor_tool: bool = True

    anthropic_vertex_version: str | None = None

    @property
    def replays_plaintext_reasoning(self) -> bool:
        """Whether this rung forwards caller plaintext ``reasoning_content`` verbatim.

        True on an exposure-stamped rung (the caller replays what that rung
        itself returned) and on DeepSeek's origin, which REQUIRES the field on
        tool-call history regardless of whether its output is exposed. Route
        narrowing and the disclosure gate read this, never the two flags apart.
        """
        return self.reasoning_output_exposed or self.deepseek_reasoning_history

    def __post_init__(self) -> None:
        """Reject malformed operator wire contracts before admission."""
        if self.dialect not in {
            "openai_responses",
            "anthropic_messages",
            "openai_compatible",
            "gemini_generate_content",
            "bedrock_converse_stream",
            "typesafe_systemone",
            # ElevenLabs' and Deepgram's audio wires: admitted only on the
            # audio surfaces.
            "elevenlabs_audio",
            "deepgram_audio",
        }:
            raise ValueError("gateway wire dialect is not implemented")
        if self.reasoning_wire_format not in {
            "none",
            "openai_responses",
            "reasoning_effort",
            "reasoning",
            "anthropic_adaptive",
            "gemini_thinking",
        }:
            raise ValueError("gateway reasoning wire format is not implemented")
        if self.code_assist_envelope is not None and (
            self.dialect != "gemini_generate_content" or not self.signs_request_body
        ):
            raise ValueError("a Code Assist envelope needs a body-signing Gemini wire")
        if self.supports_reasoning and self.reasoning_wire_format == "none":
            raise ValueError("reasoning support requires a concrete wire format")
        if self.reasoning_effort is not None and not self.supports_reasoning:
            raise ValueError("a configured reasoning effort requires reasoning support")
        if self.supported_reasoning_efforts and not self.supports_reasoning:
            raise ValueError("supported reasoning efforts require reasoning support")
        effort_order = ("none", "minimal", "low", "medium", "high", "xhigh", "ultra", "max")
        effort_indexes = tuple(
            effort_order.index(effort) for effort in self.supported_reasoning_efforts
        )
        if len(set(self.supported_reasoning_efforts)) != len(self.supported_reasoning_efforts):
            raise ValueError("supported reasoning efforts cannot repeat values")
        if effort_indexes != tuple(sorted(effort_indexes)):
            raise ValueError("supported reasoning efforts must use canonical order")
        if (
            self.reasoning_effort is not None
            and self.supported_reasoning_efforts
            and self.reasoning_effort not in self.supported_reasoning_efforts
        ):
            raise ValueError("the configured reasoning effort is not supported by this route")
        if self.reasoning_effort_required and self.reasoning_effort is None:
            raise ValueError("a required reasoning effort needs a configured provider default")
        if self.reasoning_effort_required and not self.supports_reasoning:
            raise ValueError("a required reasoning effort needs reasoning support")
        if self.sampling_requires_reasoning_none and not self.supports_reasoning:
            raise ValueError("conditional sampling requires reasoning support")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("gateway wire timeout_seconds must be finite and positive")
        if self.token_limit_key not in {"max_tokens", "max_completion_tokens"}:
            raise ValueError("gateway wire token_limit_key is not a supported Chat token field")
        ranges = (
            ("temperature", self.minimum_temperature, self.maximum_temperature, 2.0, False),
            ("top_p", self.minimum_top_p, self.maximum_top_p, 1.0, False),
            ("top_k", self.minimum_top_k, self.maximum_top_k, None, True),
        )
        for name, minimum, maximum, public_maximum, integral in ranges:
            values = (minimum,) if maximum is None else (minimum, maximum)
            if any(
                isinstance(value, bool) or not isinstance(value, (int, float)) for value in values
            ):
                raise ValueError(f"gateway wire {name} range must be numeric")
            if not math.isfinite(minimum) or (maximum is not None and not math.isfinite(maximum)):
                raise ValueError(f"gateway wire {name} range must be finite")
            if minimum < 0 or (maximum is not None and maximum < 0):
                raise ValueError(f"gateway wire {name} range must be nonnegative")
            if public_maximum is not None and maximum is not None and maximum > public_maximum:
                raise ValueError(f"gateway wire maximum_{name} exceeds the public request surface")
            if integral and (
                not isinstance(minimum, int)
                or isinstance(minimum, bool)
                or (
                    maximum is not None
                    and (not isinstance(maximum, int) or isinstance(maximum, bool))
                )
            ):
                raise ValueError(f"gateway wire {name} range must use integers")
            if maximum is not None and minimum > maximum:
                raise ValueError(f"gateway wire minimum_{name} cannot exceed maximum_{name}")
        if self.maximum_output_tokens is not None and (
            not isinstance(self.maximum_output_tokens, int)
            or isinstance(self.maximum_output_tokens, bool)
            or self.maximum_output_tokens <= 0
        ):
            raise ValueError("gateway wire maximum_output_tokens must be a positive integer")

    @property
    def forwards_service_tier(self) -> bool:
        """Whether this rung emits ``service_tier`` to the provider.

        True on BYOK rungs (the caller pays the provider directly) and on
        host-funded rungs whose model carries per-tier pass-through pricing.
        """
        return self.billing_customer_managed or self.service_tier_pricing_enabled

    def forwards_tier(self, tier: str | None) -> bool:
        """Whether this rung emits and can BILL the SPECIFIC requested ``tier``.

        The single source of truth for FORWARD == BILL: forwarding is per-tier
        AND requires a tier-capable wire dialect, so the accounting reprice and
        the payload emission can never diverge. No tier -> False; a dialect with
        no ``service_tier`` wire field -> False (it would strip or decline);
        BYOK -> True (the caller pays the provider directly); otherwise the
        host-funded rung must carry a pass-through card for THAT tier (else it
        strips the tier and runs the provider default at the base rate —
        billing-safe and disclosed).
        """
        if tier is None or self.dialect not in SERVICE_TIER_DIALECTS:
            return False
        if self.billing_customer_managed:
            return True
        return self.service_tier_pricing_enabled and tier in self.service_tier_cards


class ProviderHttpClient(abc.ABC):
    """One explicit provider connection sharing validation, headers, and the completion flow.

    The client's catalog-pinned reasoning effort, passed as ``reasoning_effort``, is the effort
    a request sends when it names none. The same effective effort scales each completion
    attempt's timeout, so a subclass never derives timeouts from a separately kept effort.
    """

    default_headers: ClassVar[Mapping[str, str]] = {}
    # Whether this wire defines ``Idempotency-Key``. True only on the OpenAI-family wire
    # (OpenAI, Azure, OpenAI-compatible, OpenRouter), where the header is the protocol's
    # convention and Experiential's own gateway replays by it: a request made under a recorded
    # canonical intent there carries a key derived from that intent, so a resend after an
    # ambiguous failure reuses it. The Anthropic Messages and Gemini protocols define no
    # idempotency header; their per-call key is a fresh identity no endpoint deduplicates, and
    # an ambiguous outcome there is resolved only by never redrawing it.
    supports_idempotency_key: ClassVar[bool] = False

    def __init__(
        self,
        *,
        model: ModelSnapshot,
        api_key: str,
        base_url: str,
        transport: ProviderTransport | None = None,
        retry_policy: RetryPolicy = DEFAULT_RETRY_POLICY,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> None:
        """Create a client with a single explicit endpoint and credential.

        Args:
            model: Resolved configured model identity.
            api_key: Credential already read from the named environment variable.
            base_url: Endpoint root that exposes the provider's HTTP routes.
            transport: Optional deterministic transport used by tests.
            retry_policy: Bounded same-endpoint retry policy.
            timeout_seconds: Per-attempt timeout floor. Completion calls scale above it from the
                request's size, output budget and reasoning effort, while non-completion routes
                use it exactly.
            reasoning_effort: Catalog-pinned effort sent when a request names none, or ``None``
                to leave the provider default.
        """
        if not api_key:
            raise ValueError(f"{type(self).__name__} requires a non-empty API key")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._model = model
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._transport = as_async_transport(transport)
        self._retry_policy = retry_policy
        self._timeout_seconds = timeout_seconds
        self._reasoning_effort = reasoning_effort

    def _completion_timeout_seconds(self, request: ModelRequest) -> float:
        """Per-attempt completion timeout for ``request`` under this client's effective effort."""
        return request_timeout_seconds(
            self._timeout_seconds, request, default_reasoning_effort=self._reasoning_effort
        )

    def _completion_deadline_seconds(self, request: ModelRequest) -> float:
        """Request-wide deadline that leaves every allowed attempt its whole completion timeout.

        Args:
            request: The complete typed request whose size, output budget and effort apply.

        Returns:
            The bounded deadline in seconds, retries and their waits included.
        """
        return completion_deadline_seconds(
            self._completion_timeout_seconds(request), self._retry_policy
        )

    def complete(self, request: ModelRequest) -> ModelResponse:
        """Complete one non-streaming request through the provider's completion route.

        A completed response that decodes to no usable output, such as a reasoning model
        spending its whole output budget without visible text, is dispatched again under the
        client's bounded retry policy before the last error surfaces to the caller. The request's
        size, output budget and reasoning effort scale each transport-attempt ceiling, and the
        default request deadline leaves every allowed attempt that whole ceiling.

        Args:
            request: Visible messages, tool schemas, and sampling controls to send.

        Returns:
            The typed non-streaming model response with observed request economics.
        """
        return _run_sync(
            self.complete_async(request),
            timeout_seconds=self._completion_deadline_seconds(request),
        )

    async def complete_async(
        self,
        request: ModelRequest,
        *,
        deadline: RequestDeadline | None = None,
        idempotency_key: str | None = None,
    ) -> ModelResponse:
        """Complete one request through one deadline-aware async attempt loop.

        Transport failures and completed empty-output responses share one retry policy instead of
        multiplying nested retry counts. The same idempotency identity is sent on every safe retry.
        Without an injected deadline, every attempt the retry policy allows gets its whole
        request-derived timeout instead of the remainder of a single attempt's allowance.

        Args:
            request: Visible messages, tool schemas, and sampling controls to send.
            deadline: Optional request-wide deadline supplied by gateway execution.
            idempotency_key: Optional stable caller or gateway attempt identity.

        Returns:
            The typed completed response with observed request economics.
        """
        completion_timeout = self._completion_timeout_seconds(request)
        request_deadline = deadline or RequestDeadline.after(
            completion_deadline_seconds(completion_timeout, self._retry_policy)
        )
        payload = self._build_request(request)
        path = self._request_path(self._completion_path())
        url = f"{self._base_url}/{path}"
        request_headers = {
            name: value
            for name, value in self._headers().items()
            if name.lower() != "idempotency-key"
        }
        request_headers["Idempotency-Key"] = (
            idempotency_key or self._intent_idempotency_key(url, payload) or f"exp-{uuid4().hex}"
        )

        attempts = 0
        unbilled_attempts = 0

        async def attempt(timeout_seconds: float) -> ModelResponse:
            """Send and parse one provider attempt under its remaining time bound."""
            nonlocal attempts, unbilled_attempts
            attempts += 1
            started_at = time.monotonic()
            try:
                response = await self._transport.post(
                    url,
                    headers=request_headers,
                    payload=payload,
                    timeout_seconds=timeout_seconds,
                )
            except ProviderTransportError as error:
                unbilled_attempts += int(is_unbilled_attempt(error))
                raise
            if not 200 <= response.status_code < 300:
                unbilled_attempts += int(response.known_unbilled)
                raise ProviderTransportError(
                    f"provider returned HTTP {response.status_code}",
                    status_code=response.status_code,
                    retry_after_seconds=response.retry_after_seconds,
                    known_unbilled=response.known_unbilled,
                    error_code=public_error_code(response.body),
                    request_sha256=sha256_json(payload),
                )
            try:
                return self._parse_response(
                    response.body,
                    latency_seconds=time.monotonic() - started_at,
                )
            except ProviderTruncatedResponseError as error:
                # A typed response cannot represent unfinished tool JSON. Preserve the
                # paid body for the owning durable wrapper before it rejects this action.
                raise ProviderTruncatedResponseError(
                    str(error), response_body=deepcopy(response.body)
                ) from error
            except ProviderRetryableResponseError as error:
                if error.hit_length_limit:
                    # A definite allowance stop is one returned model outcome, not QoS.
                    # Keep its body for durable rejection without inventing an assistant action.
                    error.response_body = deepcopy(response.body)
                elif idempotency_key is None:
                    # Replaying a cached, completed empty response cannot produce usable output.
                    request_headers["Idempotency-Key"] = f"exp-{uuid4().hex}"
                raise

        result = await run_with_retry_async(
            attempt,
            policy=self._retry_policy,
            deadline=request_deadline,
            attempt_timeout_seconds=completion_timeout,
            classify=_classify_complete_retry
            if self.supports_idempotency_key
            else _classify_unrepeatable_complete_retry,
        )
        return result.model_copy(
            update={
                "economics": result.economics.model_copy(
                    update={"provider_attempts": attempts, "unbilled_attempts": unbilled_attempts}
                )
            }
        )

    def gateway_wire_profile(self) -> GatewayWireProfile:
        """Return the native data plane's wire profile for this connection.

        Returns:
            The dialect, endpoint, headers, and timing facts for one dispatch.

        Raises:
            ProviderCapabilityError: This provider has no native-dialect
                implementation, so the gateway cannot serve its routes.
        """
        raise ProviderCapabilityError(capability="native_data_plane")

    def _intent_idempotency_key(self, url: str, payload: JsonObject) -> str | None:
        """Return the current intent's stable key on a wire that defines the header, else None."""
        return intent_idempotency_key(url, payload) if self.supports_idempotency_key else None

    def _headers(self) -> dict[str, str]:
        """Build the authenticated JSON headers sent with every request."""
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            **self.default_headers,
        }

    def _post(self, path: str, payload: JsonObject) -> JsonObject:
        """Post one JSON payload through the bounded sync compatibility path."""
        return _run_sync(
            self._post_async(path, payload),
            timeout_seconds=self._timeout_seconds,
        )

    async def _post_async(
        self,
        path: str,
        payload: JsonObject,
        *,
        deadline: RequestDeadline | None = None,
        idempotency_key: str | None = None,
    ) -> JsonObject:
        """Post one JSON payload through the shared async transport.

        Args:
            path: Provider route below the configured base URL.
            payload: Complete JSON request object.
            deadline: Optional request-wide deadline.
            idempotency_key: Optional stable identity for same-endpoint retries.

        Returns:
            The first successful decoded provider body.
        """
        request_deadline = deadline or RequestDeadline.after(self._timeout_seconds)
        url = f"{self._base_url}/{self._request_path(path)}"
        return await post_json_async(
            self._transport,
            url,
            headers=self._headers(),
            payload=payload,
            deadline=request_deadline,
            retry_policy=self._retry_policy,
            idempotency_key=idempotency_key or self._intent_idempotency_key(url, payload),
            attempt_timeout_seconds=self._timeout_seconds,
            classify=classify_retry
            if self.supports_idempotency_key
            else classify_unrepeatable_retry,
        )

    def _request_path(self, path: str) -> str:
        """Return the provider-specific wire path for one logical route.

        Args:
            path: Logical route below the configured base URL.

        Returns:
            Wire path including any provider-specific query parameters.
        """
        return path

    @abc.abstractmethod
    def _completion_path(self) -> str:
        """Return the completion route below the configured base URL."""

    @abc.abstractmethod
    def _build_request(self, request: ModelRequest) -> JsonObject:
        """Convert one typed request into the provider's wire payload."""

    @abc.abstractmethod
    def _parse_response(self, payload: JsonObject, *, latency_seconds: float) -> ModelResponse:
        """Convert one decoded provider payload into the shared response contract."""


def _classify_complete_retry(exception: Exception) -> RetryClassification:
    """Classify transport and empty-output failures in one shared attempt loop.

    Args:
        exception: Error raised by one post-and-parse attempt.

    Returns:
        A stable retry decision and concise reason.
    """
    if isinstance(exception, ProviderRetryableResponseError):
        if exception.hit_length_limit:
            return RetryClassification(retryable=False, reason="output_budget_exhausted")
        return RetryClassification(retryable=True, reason="empty_completed_output")
    return classify_retry(exception)


def _classify_unrepeatable_complete_retry(exception: Exception) -> RetryClassification:
    """Classify failures on a wire without an idempotency contract.

    An empty output without a length stop may be retried. A known output-allowance stop is
    terminal; any unproven transport or HTTP failure may have executed and is never resent
    (see `classify_unrepeatable_retry`).

    Args:
        exception: Error raised by one post-and-parse attempt.

    Returns:
        A stable retry decision and concise reason.
    """
    if isinstance(exception, ProviderRetryableResponseError):
        if exception.hit_length_limit:
            return RetryClassification(retryable=False, reason="output_budget_exhausted")
        return RetryClassification(retryable=True, reason="empty_completed_output")
    return classify_unrepeatable_retry(exception)


def _run_sync[ResultT](
    operation: Coroutine[object, object, ResultT],
    *,
    timeout_seconds: float,
) -> ResultT:
    """Run one async provider operation for a non-event-loop compatibility caller.

    Args:
        operation: Async transport operation to execute.
        timeout_seconds: Total caller-side bound including cancellation cleanup.

    Returns:
        The completed operation result.

    Raises:
        RuntimeError: Called from an event-loop thread, where the async method is required.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(
            run_then_close_pooled_client(_wait_for(operation, timeout_seconds=timeout_seconds))
        )
    operation.close()
    raise RuntimeError("sync provider compatibility cannot run on an event loop; use async APIs")


async def _wait_for[ResultT](
    operation: Coroutine[object, object, ResultT],
    *,
    timeout_seconds: float,
) -> ResultT:
    """Bound one compatibility coroutine by the configured total timeout.

    Args:
        operation: Provider coroutine to await.
        timeout_seconds: Positive total wait bound.

    Returns:
        The provider result before timeout.
    """
    timeout = asyncio.timeout(timeout_seconds)
    try:
        async with timeout:
            return await operation
    except TimeoutError as error:
        if not timeout.expired():
            raise
        failure = ProviderDeadlineExceeded("provider request deadline exceeded")
        if isinstance(error.__cause__, asyncio.CancelledError):
            propagate_request_attempt_evidence(error.__cause__, failure)
        raise failure from error
