"""Immutable gateway request, target, event, failure, and compatibility contracts."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, StrictBool, StrictInt, field_validator, model_validator

from exp.common.core.artifacts import ArtifactId, ContractModel, JsonObject, Sha256
from exp.common.models.content import (
    AudioContentPart,
    DocumentContentPart,
    ImageContentPart,
    MediaHandle,
    MessageContentPart,
    VideoContentPart,
)
from exp.common.models.gateway_catalog import ExactModelId, ExactModelPoolId
from exp.common.models.model import MAXIMUM_TOOL_CALL_ID_CHARACTERS, ReasoningEffort, ToolCall
from exp.common.routing.policy import SwitchOutcome
from exp.runtime.gateway.client_apps import ClientAttribution
from exp.runtime.gateway.message_validation import require_message_coherence
from exp.runtime.gateway.model_chain_authority import ModelChainAuthority
from exp.runtime.gateway.reasoning_blocks import EncryptedReasoningBlock as EncryptedReasoningBlock
from exp.runtime.gateway.reasoning_blocks import (
    ExposedReasoningContentBlock as ExposedReasoningContentBlock,
)
from exp.runtime.gateway.reasoning_blocks import (
    OpaqueReasoningContentBlock as OpaqueReasoningContentBlock,
)
from exp.runtime.gateway.reasoning_blocks import (
    ProviderReasoningBlock as ProviderReasoningBlock,
)
from exp.runtime.gateway.reasoning_blocks import RedactedThinkingBlock as RedactedThinkingBlock
from exp.runtime.gateway.reasoning_blocks import (
    SealedReasoningContentBlock as SealedReasoningContentBlock,
)
from exp.runtime.gateway.reasoning_blocks import ThinkingBlock as ThinkingBlock
from exp.runtime.gateway.request_policy import GatewayRequestPolicy, RequestedRouteId
from exp.runtime.gateway.request_surface_fields import (
    require_request_coherence,
)
from exp.runtime.gateway.sampling_extras import SamplingExtras
from exp.runtime.gateway.service_tiers import (
    GatewayServiceTierAdmission as GatewayServiceTierAdmission,
)
from exp.runtime.gateway.service_tiers import (
    GatewayServiceTierSettlement as GatewayServiceTierSettlement,
)
from exp.runtime.gateway.stream_contracts import (
    ChoiceLogprobs as ChoiceLogprobs,
)
from exp.runtime.gateway.stream_contracts import (
    ChoiceLogprobsDelta as ChoiceLogprobsDelta,
)
from exp.runtime.gateway.stream_contracts import (
    GatewayEvent as GatewayEvent,
)
from exp.runtime.gateway.stream_contracts import (
    GatewayEventKind as GatewayEventKind,
)
from exp.runtime.gateway.stream_contracts import (
    GatewayFailure as GatewayFailure,
)
from exp.runtime.gateway.stream_contracts import (
    GatewayFailureClass as GatewayFailureClass,
)
from exp.runtime.gateway.stream_contracts import (
    GatewayHeaderTimeout as GatewayHeaderTimeout,
)
from exp.runtime.gateway.stream_contracts import (
    GatewayRefusalReason as GatewayRefusalReason,
)
from exp.runtime.gateway.stream_contracts import (
    GatewayUsage as GatewayUsage,
)
from exp.runtime.gateway.stream_contracts import (
    LogprobCandidate as LogprobCandidate,
)
from exp.runtime.gateway.stream_contracts import (
    TokenLogprob as TokenLogprob,
)
from exp.runtime.gateway.surfaces import GatewayApiSurface as GatewayApiSurface
from exp.runtime.gateway.surfaces import (
    OutputLimitParameter,
    ReasoningEffortParameter,
    StructuredTextParameter,
)
from exp.runtime.gateway.tool_contracts import (
    GatewayNamedToolChoice as GatewayNamedToolChoice,
)
from exp.runtime.gateway.tool_contracts import (
    GatewayProviderNativeTool as GatewayProviderNativeTool,
)
from exp.runtime.gateway.tool_contracts import GatewayToolChoice
from exp.runtime.gateway.tool_contracts import (
    GatewayToolDefinition as GatewayToolDefinition,
)
from exp.runtime.gateway.tool_search.contracts import GatewayToolSearch
from exp.runtime.gateway.web_search.contracts import GatewayWebSearch

GatewayAliasName = ArtifactId
OrganizationId = ArtifactId
IdentityId = ArtifactId
VirtualKeyId = ArtifactId
GatewayAliasRevisionId = ArtifactId
ProjectRef = ArtifactId
ActivationRef = ArtifactId
RequestId = ArtifactId
AttemptId = ArtifactId


class GatewayProtocolError(ValueError):
    """A public gateway error that callers can handle independently of the wire format."""

    def __init__(self, *, status_code: int, code: str, message: str) -> None:
        """Carry only the HTTP status, stable code and caller-safe message."""
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class DirectTarget(ContractModel):
    """An alias target that resolves directly to one exact-model pool.

    Attributes:
        kind: Fixed discriminator 'direct'.
        pool_id: Identifier of the exact-model pool.
    """

    kind: Literal["direct"] = "direct"
    pool_id: ExactModelPoolId


class ProjectTarget(ContractModel):
    """An alias target that selects through one immutable EXP router activation.

    Attributes:
        kind: Fixed discriminator 'project'.
        project_ref: Local project bound to the target.
        activation_ref: Immutable activation selected for the project.
        catalog_sha256: Digest of the catalog used to resolve this revision.
    """

    kind: Literal["project"] = "project"
    project_ref: ProjectRef
    activation_ref: ActivationRef
    catalog_sha256: Sha256


GatewayTarget = Annotated[DirectTarget | ProjectTarget, Field(discriminator="kind")]


class StructuredTextFormat(ContractModel):
    """A strict structured-text output schema requested by the caller.

    Attributes:
        name: Name of the requested output format. Minimum length 1, maximum length 256.
        description: Explanation of the expected structured result. Maximum length 65536.
        json_schema: JSON Schema against which the output is constrained.
        strict: Whether the model must enforce the supplied schema. Defaults to True.
    """

    name: str = Field(min_length=1, max_length=256)
    description: str | None = Field(default=None, max_length=65_536)
    json_schema: JsonObject
    strict: bool = True


class GatewayMessage(ContractModel):
    """One canonical gateway message preserving developer and tool-call identity.

    Attributes:
        model_system_prompt_default: Serving-only instructions excluded from
            retained Responses conversation history and serialized projections.
        responses_instructions: A request's top-level Responses instructions, distinct
            from a developer input item retained for subsequent turns.
        capture_only_reasoning: Caller-visible copies accompanying sealed replay.
            Empty by default; excluded from serialization, provider dispatch and
            replay authority. Only content capture consumes this evidence.
        tool_references: Deferred tools loaded by this tool result, in caller order.
            Valid only on tool messages. Anthropic re-emits ``tool_reference``
            blocks after the result content; other wires emit text and keep the
            full definitions in dispatched tools (provider ``tool_references.py``).
            Excluded from serialization to preserve reference-free digests.
            Present references change callable tools and join replay identity
            through :func:`canonical_request_sha256`.
        role: Participant that contributed this message.
        content: Text content of the message.
        tool_call_id: Identifier joining a tool call to its result. Minimum length 1.
        tool_calls: Tool invocations in assistant order. Empty by default.
        tool_is_error: Whether this tool result reports a failed invocation; retained outside
            serialization.
        provider_specific_fields: LiteLLM's echoed per-message ``provider_specific_fields``:
            accepted so verbatim replays keep working, dropped on every wire with a disclosure,
            excluded from serialization like the other carried-but-never-forwarded message fields.
        provider_reasoning: Ordered opaque provider-reasoning blocks carried on assistant turns.
            Thinking blocks exist only on the Anthropic wire and encrypted reasoning items only on
            OpenAI Responses, so route admission requires every rung to speak the one dialect that
            can replay them (mirroring ``tool_is_error``). Excluded from serialization; a present
            carrier joins replay identity, so a reused operation key with different reasoning is a
            conflict, never a replay.
        provider_item_id: Upstream item ID for reconstructing provider history. Minimum length 1,
            maximum length 256.
        provider_output_index: Original position in the provider output sequence. At least 0.
        provider_status: Lifecycle state carried by the provider item.
        provider_phase: OpenAI Responses assistant-message phase retained for exact replay.
        provider_tool_name: Upstream tool name needed to replay this result. Minimum length 1,
            maximum length 256.
        provider_tool_namespace: Tool-result attribution replayed on a Responses
            ``function_call_output``. Codex serializes an optional ``name`` and ``namespace`` on
            the outputs of namespaced tool calls; both re-emit verbatim on the rebuilt item
            (mirroring ``ToolCall.provider_namespace`` on the call side) and are excluded from
            serialization like the other replay carriers, joining replay identity explicitly
            through :func:`canonical_request_sha256`. ``provider_tool_name`` also carries the Chat
            surface's legacy ``role: "tool"`` ``name`` (the old ``role: "function"`` attribution
            many agent frameworks still send; the provider serves it, probed live 2026-09-05),
            re-emitted on both OpenAI wires and dropped with disclosure elsewhere.
        provider_tool_caller: Opaque SDK 3.0 ``caller`` attribution on a ``function_call_output``.
            Programmatic tool calling attributes the result to the program that invoked the call;
            the object's internal shape is an evolving provider surface, so it is validated only as
            an object and re-emitted verbatim on the rebuilt item (mirroring
            ``ToolCall.provider_caller`` on the call side). Excluded from serialization like the
            other replay carriers, joining replay identity explicitly through
            :func:`canonical_request_sha256`.
        provider_native_item: One verbatim OpenAI Responses input item the gateway carries
            opaquely. Codex ships tool definitions and freeform tool history as native input items
            (``additional_tools``, ``custom_tool_call``, ``custom_tool_call_output``), and
            hosted-tool turns echo their provider-executed items (``web_search_call``,
            ``mcp_call``, ``code_interpreter_call``, their outputs, ...); every such shape exists
            on no other wire, so the item is validated shallowly at decode and re-emitted
            byte-for-byte at its position on native Responses rungs only. A message carrying it
            carries nothing else. Excluded from serialization like the other carriers so item-free
            digests are unperturbed; a present item joins replay identity through
            :func:`canonical_request_sha256`.
        provider_anthropic_blocks: The caller's assistant content blocks in their ORIGINAL order,
            when a thinking block is among them. The flattened fields (``content``, ``tool_calls``,
            ``provider_reasoning``) lose the order of blocks within one assistant turn; the
            Anthropic wire re-emits them as thinking, then text, then tool_use. With interleaved
            thinking a turn is [thinking, tool_use, thinking, text, tool_use ...], and Anthropic
            verifies the LATEST assistant message byte-for-byte against the signatures it issued: a
            reordered turn is refused as "thinking or redacted_thinking blocks in the latest
            assistant message cannot be modified" (134 requests / 48h on one Messages-surface
            client, 2026-09-07). The Anthropic wire replays these verbatim when they are present
            and the flattened reasoning was not narrowed; every other wire keeps reading the
            flattened fields. Excluded from serialization like the other carriers.
        provider_anthropic_block: One verbatim Anthropic content block the gateway carries
            opaquely. Server tools return ``server_tool_use`` and ``web_search_tool_result``
            blocks, plus citation-bearing ``text`` blocks (citations exist only as server-tool
            output), whose shapes exist on no other wire; a caller echoing them in history gets
            each carried shallowly at its position and re-emitted byte-for-byte on native Anthropic
            rungs only (route admission mirrors ``provider_native_item``). Decode splits the
            assistant turn at block boundaries so re-emission preserves the exact block order. A
            message carrying it carries nothing else. Excluded from serialization like the other
            carriers so block-free digests are unperturbed; a present block joins replay identity
            through :func:`canonical_request_sha256`.
        provider_text_blocks: This message's verbatim Anthropic text blocks when one carries a
            prompt-cache marker. Claude Code marks system blocks and the last text block of recent
            user turns (captured live 2026-09-01); flattening them to one plain string strips every
            marker, so nothing the caller sends is ever cacheable and long sessions bill full input
            each turn (measured ~10x). When present, the blocks' concatenated text equals
            ``content`` exactly and Anthropic rungs re-emit them verbatim; other wires keep the
            flattened string and disclose the dropped markers. A cache hint changes cost, not
            semantics, so like the other cache carriers this joins neither serialization nor replay
            identity.
        content_parts: Ordered caller content parts for a message that carries attachments. Empty
            on every text-only message, so a text-only request serializes and digests exactly as
            before attachments existed. When present, the text parts concatenate to ``content``
            byte-for-byte and at least one attachment (image, video, audio, or document) is
            included, so a route that cannot carry it is rejected at admission instead of silently
            serving the text alone. Attachments change what the model sees, so the field is
            serialized and joins request identity.
        cache_control: Validated caller prompt-caching marker on this tool-result message. Claude
            Code marks the last block of recent user turns, which in an agent loop is usually a
            ``tool_result``; the split tool message carries the marker onto the re-emitted block on
            Anthropic rungs. Cost, not semantics: never in digests or replay identity.
    """

    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | None = None
    model_system_prompt_default: bool = Field(default=False, exclude=True)
    responses_instructions: bool = Field(default=False, exclude=True)
    tool_call_id: str | None = Field(
        default=None, min_length=1, max_length=MAXIMUM_TOOL_CALL_ID_CHARACTERS
    )
    tool_calls: tuple[ToolCall, ...] = ()
    capture_only_reasoning: tuple[ExposedReasoningContentBlock, ...] = Field(
        default=(), exclude=True
    )
    tool_is_error: bool = Field(default=False, exclude=True)
    tool_references: tuple[Annotated[str, Field(min_length=1, max_length=256)], ...] = Field(
        default=(), exclude=True
    )
    provider_specific_fields: JsonObject | None = Field(default=None, exclude=True)
    provider_reasoning: tuple[ProviderReasoningBlock, ...] = Field(default=(), exclude=True)
    provider_item_id: str | None = Field(default=None, min_length=1, max_length=256, exclude=True)
    provider_output_index: int | None = Field(default=None, ge=0, exclude=True)
    provider_status: Literal["in_progress", "completed", "incomplete"] | None = Field(
        default=None,
        exclude=True,
    )
    provider_phase: Literal["commentary", "final_answer"] | None = Field(
        default=None,
        exclude=True,
    )
    provider_tool_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=256,
        exclude=True,
    )
    provider_tool_namespace: str | None = Field(
        default=None,
        min_length=1,
        max_length=256,
        exclude=True,
    )
    provider_tool_caller: JsonObject | None = Field(default=None, exclude=True)
    provider_native_item: JsonObject | None = Field(default=None, exclude=True)
    provider_anthropic_blocks: tuple[JsonObject, ...] | None = Field(default=None, exclude=True)
    provider_anthropic_block: JsonObject | None = Field(default=None, exclude=True)
    provider_text_blocks: tuple[JsonObject, ...] = Field(default=(), exclude=True)
    content_parts: tuple[MessageContentPart, ...] = ()
    cache_control: JsonObject | None = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def _require_role_coherence(self) -> GatewayMessage:
        """Reject payload fields that do not belong to the selected message role.

        Returns:
            The validated canonical message.

        Raises:
            ValueError: Content, tool linkage, or assistant calls are incoherent.
        """
        require_message_coherence(self)
        return self

    @property
    def images(self) -> tuple[ImageContentPart, ...]:
        """Return this message's retained image parts in caller order."""
        return tuple(part for part in self.content_parts if part.kind == "image")

    @property
    def videos(self) -> tuple[VideoContentPart, ...]:
        """Return this message's retained video parts in caller order."""
        return tuple(part for part in self.content_parts if part.kind == "video")

    @property
    def documents(self) -> tuple[DocumentContentPart, ...]:
        """Return this message's retained document parts in caller order."""
        return tuple(part for part in self.content_parts if part.kind == "document")

    def folded_tool_error_content(self) -> str:
        """Return this tool result's text with ``tool_is_error`` folded in.

        Only the Anthropic wire has a native ``tool_result.is_error`` field;
        every other wire re-states the flag in the one channel it has (the
        result text, prefixed with :data:`TOOL_ERROR_TEXT_PREFIX`) so the
        model still learns the invocation failed. The fold derives from the
        canonical flag on each request, never from previously folded text, so
        a replayed history can never accumulate prefixes.
        """
        content = self.content or ""
        if self.tool_is_error:
            return f"{TOOL_ERROR_TEXT_PREFIX}{content}"
        return content


TOOL_ERROR_TEXT_PREFIX = "[tool error] "
"""Prefix folding Anthropic's ``tool_result.is_error`` into plain result text
on wires without a native error flag (see
:meth:`GatewayMessage.folded_tool_error_content`)."""


class GatewayRequest(ContractModel):
    """Lossless canonical request shared by protocol and provider implementations.

    Attributes:
        include_output_text_logprobs: Responses probability selector (default false).
        include_web_search_sources: Responses web search sources selector (default false).
        top_logprobs: Optional strict integer from zero through twenty for alternative tokens.
        thinking_budget: Optional strict numeric Chat control, at least -1; provider validation
            defines zero and -1 semantics. Excluded from serialization, retained in replay identity.
        reasoning_effort_parameter: Optional exact caller spelling of the effort control;
            omission uses the surface default when reporting unsupported parameters.
        structured_text_parameter: Optional exact caller spelling of the structured-output
            schema field (default None, excluded from serialization); errors and routing
            disclosures name it, else the surface default.
        gateway: Optional request routing/retry policy; excluded from provider serialization.
        zdr_requested: ``provider: {"zdr": true}`` (default false), tightening only: the host
            applies its require_zdr filter, 403 when no rung qualifies. Part of identity.
        max_tool_calls: The caller's Responses built-in tool-call budget (0 allows none);
            excluded, joins replay identity when present, reflected on the response.
        gateway_tool_calls: Built-in calls the gateway itself already ran against that budget.
        surface: Public API surface on which the operation was submitted.
        messages: Conversation turns in request order. Minimum length 1.
        tools: Definitions of tools available to the assistant. Empty by default.
        tool_choice: Constraint on the tool the model may invoke.
        parallel_tool_calls: Whether the model may issue multiple calls together.
        structured_text: Requested structured output format.
        json_object_output: Native JSON mode or disclosed instruction; enabled mode joins replay
            identity.
        maximum_output_tokens: Upper bound on generated tokens. Above 0.
        maximum_output_tokens_parameter: Exact caller field normalized into
            ``maximum_output_tokens``.
        stop: Sequences that end generation. Empty by default.
        temperature: Sampling temperature requested by the caller. At least 0, at most 2.
        top_p: Probability mass retained for nucleus sampling. At least 0, at most 1.
        top_k: Number of candidates retained before sampling. At least 0.
        frequency_penalty: Adjustment based on how often tokens have occurred. At least -2, at most
            2.
        presence_penalty: Adjustment for tokens already present in the output. At least -2, at most
            2.
        sampling_extras: OpenRouter's ``repetition_penalty`` / ``min_p`` / ``top_a``, forwarded per
            rung. Excluded from serialization so extra-free digests are unchanged; a present value
            joins replay identity through ``canonical_request_sha256``.
        logprobs: Whether to return token log probabilities.
        reasoning_effort: Requested reasoning level when explicitly selected.
        thinking_default_enable: Whether thinking was enabled without an explicit level. Defaults
            to False.
        include_thoughts: Whether the caller requested visible reasoning. Defaults to False.
        reasoning_summary: Requested level of detail for the reasoning summary.
        reasoning_summary_parameters: Exact caller selector paths normalized into
            ``reasoning_summary``.
        provider_thinking_config: Verbatim caller ``thinking`` configuration from Messages or
            budgeted Chat. Validated at decode and route admission; numeric values survive
            translation to qualified native wires, other fields need verbatim support. Excluded
            from serialization; joins :func:`canonical_request_sha256`.
        context_management: Verbatim caller ``context_management`` from the Messages surface.
            Anthropic's native context-editing configuration (Claude Code sends it by default). The
            object is deliberately validated only as an object and forwarded byte-for-byte with the
            required beta header on Anthropic rungs: the shape is an evolving provider beta, and a
            closed model here would recreate the reject-what-real-clients-send incident class.
            Excluded from serialization like the other Anthropic-only carriers so config-free
            digests are unperturbed; a present value joins replay identity through
            :func:`canonical_request_sha256`.
        diagnostics: Verbatim caller ``diagnostics`` from the Messages surface. Anthropic's
            diagnostics-correlation object (Claude Code sends ``{"previous_message_id": ...}``
            conditionally), validated only as an object (an evolving provider beta) and forwarded
            byte-for-byte with its beta header on Anthropic rungs, dropped with disclosure
            elsewhere. Excluded from serialization; a present value joins replay identity.
        safeguards: Verbatim Claude Code auto-mode ``safeguards`` (Messages only): sent on
            Anthropic rungs, silently omitted elsewhere; joins replay identity.
        speed: Verbatim caller ``speed`` selector from the Messages surface. Anthropic's fast-mode
            selector (Claude Code sends ``"fast"``; accepted live behind its beta header,
            2026-08-30), bounded but not enumerated (an evolving provider surface). Forwarded with
            its beta header on Anthropic rungs, dropped with disclosure elsewhere. Fast-mode output
            is priced at a premium, so a present value joins replay identity.
        provider_cache_control: Verbatim caller top-level ``cache_control`` from the Messages
            surface. Anthropic's automatic prompt-caching marker for the last cacheable block
            (accepted bare, verified live 2026-08-30). Forwarded byte-for-byte on Anthropic rungs
            and dropped with disclosure elsewhere. Like the tool-call cache hint, it changes cost,
            not semantics, so it deliberately joins NEITHER serialization NOR replay identity: two
            requests differing only here are the same request.
        inference_geo: Verbatim caller ``inference_geo`` selector from the Messages surface.
            Anthropic's inference-region selector (accepted bare, verified live 2026-08-30),
            bounded but not enumerated (an evolving provider surface). Forwarded verbatim on
            Anthropic rungs, dropped with disclosure elsewhere. Where inference runs is a
            caller-visible processing commitment, so a present value joins replay identity
            (:func:`canonical_request_sha256`).
        provider_beta_tokens: Allowlisted caller ``anthropic-beta`` tokens from the Messages
            surface. Only tokens on the decoder's explicit forward allowlist appear here (a caller
            header is operator-trust surface and is never blind-forwarded); the rest are dropped at
            decode with an ``anthropic-beta.<token>`` disclosure. Forwarded tokens merge with the
            gateway's own per-field injections on Anthropic rungs and are dropped with disclosure
            elsewhere. Tokens change provider behavior and pricing (the 1M context window rides
            one), so present tokens join replay identity through :func:`canonical_request_sha256`.
        response_store: Caller ``store`` selector from the Responses surface. ``False`` skips
            gateway-side continuation retention for the produced response; ``True`` and absent keep
            the default retention behavior.
        include_encrypted_reasoning: Whether the caller asked for
            ``include=["reasoning.encrypted_content"]``.
        reasoning_context: Caller ``reasoning.context`` selector from the Responses surface,
            forwarded verbatim to native Responses rungs. Excluded from serialization so
            context-free digests stay byte-identical to pre-field traffic; a present value joins
            replay identity.
        text_verbosity: Caller output-length hint: Responses ``text.verbosity`` or Chat
            ``verbosity``. One canonical carrier for both spellings; the surface decides which
            public path a drop disclosure names.
        client_metadata: Verbatim caller ``client_metadata`` from the Responses surface. Opaque
            client telemetry (Codex sends it by default), forwarded verbatim on native Responses
            rungs and dropped with disclosure elsewhere. It is semantically inert, so unlike the
            other carriers it deliberately joins NEITHER serialization nor replay identity: two
            requests differing only here are the same request.
        provider_output_config: Verbatim caller ``output_config`` from the Messages surface.
            Anthropic's native output configuration (Claude Code sends ``{"effort": ...}``); a
            canonical ``effort`` also maps into ``reasoning_effort``. The raw object forwards
            byte-for-byte on Anthropic rungs, caller keys winning. Excluded from serialization like
            the other Anthropic-only carriers; a present value joins replay identity through
            :func:`canonical_request_sha256`.
        provider_native_tools: Verbatim non-function OpenAI Responses tool declarations (see
            :class:`GatewayProviderNativeTool`); excluded, join replay identity when present.
        native_tool_translation: Provider-only reverse map for translated Codex native tools; not
            in replay identity.
        provider_server_tools: Verbatim Anthropic server-tool entries from the Messages ``tools``
            array. Typed entries with no ``input_schema`` execute at the provider; validated
            shallowly at decode, re-emitted byte-for-byte AFTER the converted custom tools on
            native Anthropic rungs only (other rungs reject by name). Excluded from serialization;
            present entries join replay identity (``canonical_request_sha256``).
        web_search: The caller's normalized pre-answer web-search request (any spelling); excluded
            from serialization, joins replay identity when present. See ``web_search.plan``.
        tool_search: The caller's normalized tool-search declaration (any spelling); excluded from
            serialization, joins replay identity when present. See ``tool_search.plan``.
        provider_preferences: Routing preferences supplied for upstream selection.
        stream: Whether to deliver incremental output. Defaults to False.
        include_usage: Whether a stream includes usage information. Defaults to False.
        previous_response_id: Provider response to continue from. Minimum length 1, maximum length
            256.
        metadata: Caller metadata associated with the request. Empty by default.
        safety_identifier: Opaque caller identifier for provider safety attribution. Maximum length
            1024.
        user: End-user identifier supplied by the caller. Maximum length 1024.
        prompt_cache_key: Key supplied to group provider prompt-cache entries. Maximum length 1024.
        provider_prompt_cache_key: Tenant-namespaced cache-affinity key dispatched to rungs that
            route by it. Derived at admission (``prompt_cache_affinity.provider_prompt_cache_key``)
            from the caller's ``prompt_cache_key`` or, absent one, from the conversation stem (the
            leading system/developer messages, else the first user turn), so every request sharing
            a cacheable prefix lands on the provider cache node that holds it while the caller's
            raw key never leaves the gateway. Excluded from serialization: it is routing state,
            never request identity.
        provider_input_cache_key: Optional tenant affinity for input before trailing instructions.
        provider_session_id: Tenant-namespaced per-conversation id for providers that pin by
            session. Derived at admission (``prompt_cache_affinity.provider_session_id``) from the
            caller's ``prompt_cache_key`` or the conversation's opening, and sent only as Novita's
            ``x-session-id``. Routing state, never request identity.
        thought_signature_issuer: Rung that minted the newest replayed Gemini thought signature
            (``signature_affinity``).
        prompt_cache_ttl: OpenAI's 12-hour minimum prompt-cache lifetime (Responses
            ``prompt_cache_options.ttl``). Routed only to rungs declaring
            ``supports_prompt_cache_ttl_12h`` and refused when none does. Like
            ``provider_cache_control`` it changes cache-write cost, never semantics, so it joins
            neither serialization nor replay identity.
        prompt_cache_mode: OpenAI's ``prompt_cache_options.mode: "explicit"`` (both OpenAI
            surfaces). Turns the provider's implicit breakpoint off so only content blocks marked
            with ``prompt_cache_breakpoint`` are cached (none marked: nothing is written). Sent
            only on rungs whose wire carries OpenAI's prompt-cache options; the Anthropic and
            Bedrock wires already cache only at markers, every other wire drops it with disclosure.
            ``"implicit"`` is the provider default and is never carried. Cost, not semantics: it
            joins neither serialization nor replay identity.
        prompt_cache_breakpoints: Whether the caller marked content blocks with OpenAI's
            ``prompt_cache_breakpoint``. Each marker rides the canonical cache carriers as an
            ephemeral ``cache_control``, so Anthropic and Bedrock rungs cache at the same boundary
            (their default lifetime). This flag tells OpenAI-wire rungs that carry the field to
            re-emit those boundaries as ``prompt_cache_breakpoint`` (``{"mode": "explicit"}``,
            inheriting the request lifetime) and keeps every disclosure in the caller's spelling.
            Never identity.
        service_tier: Caller provider processing tier, forwarded only on BYOK OpenAI-family rungs
            (routing and billing rules live at streaming_requests and capability_policy). Excluded
            from serialization so tier-free digests are unperturbed; a present value joins replay
            identity through :func:`canonical_request_sha256`: the same body at a different tier is
            a different provider price and schedule.
        ignored_parameters: The caller sent ``parallel_tool_calls: false`` and at least one
            admitted rung has no such wire control: the data plane serializes those rungs' tool
            calls to one per turn instead. Disclosed through ``ignored_parameters``.
        serialize_tool_calls: Disclosed compatibility decisions applied to this request. A plain
            field path names a control accepted but intentionally omitted from provider dispatch; a
            ``path->effective`` entry (for example ``reasoning_effort->high`` or
            ``tools.strict->false``) names a disclosed coercion the route applied when no
            deployment preserved the caller's exact value. Coercions are never silent: each entry
            here also logs and counts in the admission metrics.
        idempotency_key: Caller key for deduplicating one logical operation. Minimum length 1,
            maximum length 512.
        client_request_id: Correlation ID for client diagnostics. Minimum length 1, maximum length
            512.
    """

    surface: GatewayApiSurface
    messages: tuple[GatewayMessage, ...] = Field(min_length=1)
    tools: tuple[GatewayToolDefinition, ...] = ()
    tool_choice: GatewayToolChoice = None
    parallel_tool_calls: bool | None = None
    structured_text: StructuredTextFormat | None = None
    structured_text_parameter: StructuredTextParameter | None = Field(default=None, exclude=True)
    json_object_output: bool = Field(default=False, exclude=True)
    maximum_output_tokens: int | None = Field(default=None, gt=0)
    maximum_output_tokens_parameter: OutputLimitParameter | None = Field(default=None, exclude=True)
    stop: tuple[str, ...] = ()
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    top_k: int | None = Field(default=None, ge=0)
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    sampling_extras: SamplingExtras | None = Field(default=None, exclude=True)
    logprobs: StrictBool | None = None
    top_logprobs: StrictInt | None = Field(default=None, ge=0, le=20)
    include_output_text_logprobs: bool = Field(default=False, exclude=True)
    include_web_search_sources: bool = Field(default=False, exclude=True)
    reasoning_effort: ReasoningEffort | None = None
    reasoning_effort_parameter: ReasoningEffortParameter | None = Field(default=None, exclude=True)
    thinking_budget: int | None = Field(default=None, ge=-1, strict=True, exclude=True)
    thinking_default_enable: bool = False  # Level-less enable; the route seam picks the effort.
    include_thoughts: bool = Field(default=False, exclude=True)  # Google includeThoughts
    reasoning_summary: Literal["auto", "concise", "detailed"] | None = None
    reasoning_summary_parameters: tuple[
        Literal["reasoning.generate_summary", "reasoning.summary"], ...
    ] = Field(default=(), exclude=True)
    provider_thinking_config: JsonObject | None = Field(default=None, exclude=True)
    context_management: JsonObject | None = Field(default=None, exclude=True)
    diagnostics: JsonObject | None = Field(default=None, exclude=True)
    safeguards: tuple[JsonObject, ...] | None = Field(default=None, exclude=True)
    speed: str | None = Field(default=None, max_length=64, exclude=True)
    provider_cache_control: JsonObject | None = Field(default=None, exclude=True)
    inference_geo: str | None = Field(default=None, max_length=64, exclude=True)
    provider_beta_tokens: tuple[str, ...] = Field(default=(), exclude=True)
    response_store: bool | None = None
    include_encrypted_reasoning: bool = False
    reasoning_context: Literal["auto", "current_turn", "all_turns"] | None = Field(
        default=None, exclude=True
    )
    text_verbosity: Literal["low", "medium", "high"] | None = None
    max_tool_calls: int | None = Field(default=None, ge=0, le=2_147_483_647, exclude=True)
    gateway_tool_calls: int = Field(default=0, ge=0, exclude=True)
    client_metadata: JsonObject | None = Field(default=None, exclude=True)
    provider_output_config: JsonObject | None = Field(default=None, exclude=True)
    provider_native_tools: tuple[GatewayProviderNativeTool, ...] = Field(default=(), exclude=True)
    native_tool_translation: dict[str, tuple[str, str | None, bool]] | None = Field(
        default=None, exclude=True
    )
    provider_server_tools: tuple[JsonObject, ...] = Field(default=(), exclude=True)
    web_search: GatewayWebSearch | None = Field(default=None, exclude=True)
    tool_search: GatewayToolSearch | None = Field(default=None, exclude=True)
    zdr_requested: bool = False
    # Verbatim caller `provider`: forwarded to OpenRouter rungs (tightened when constrained).
    provider_preferences: JsonObject | None = Field(default=None, exclude=True)
    gateway: GatewayRequestPolicy | None = Field(default=None, exclude=True)
    stream: bool = False
    include_usage: bool = False
    previous_response_id: str | None = Field(default=None, min_length=1, max_length=256)
    metadata: JsonObject = Field(default_factory=dict)
    # Direct OpenAI receives safety_identifier. The legacy user field labels local attribution.
    safety_identifier: str | None = Field(default=None, max_length=1024)
    user: str | None = Field(default=None, max_length=1024)
    prompt_cache_key: str | None = Field(default=None, max_length=1024)
    provider_prompt_cache_key: str | None = Field(default=None, max_length=128, exclude=True)
    provider_input_cache_key: str | None = Field(default=None, max_length=128, exclude=True)
    provider_session_id: str | None = Field(default=None, max_length=128, exclude=True)
    thought_signature_issuer: str | None = Field(default=None, max_length=256, exclude=True)
    prompt_cache_ttl: Literal["12h"] | None = Field(default=None, exclude=True)
    prompt_cache_mode: Literal["explicit"] | None = Field(default=None, exclude=True)
    prompt_cache_breakpoints: bool = Field(default=False, exclude=True)
    service_tier: str | None = Field(default=None, max_length=64, exclude=True)
    ignored_parameters: tuple[str, ...] = Field(default=(), exclude=True)
    serialize_tool_calls: bool = Field(default=False, exclude=True)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=512)
    client_request_id: str | None = Field(default=None, min_length=1, max_length=512)

    @property
    def attribution_label(self) -> str | None:
        """The end-user attribution label for this request, per the OpenAI spec.

        Prefers the current `safety_identifier`; falls back to the deprecated
        `user` field for older clients. `prompt_cache_key` is deliberately never
        used here — it is a cache-routing hint, not an end-user identity.

        Returns:
            The attribution label, or None when the caller sent neither field.
        """
        return self.safety_identifier or self.user

    @property
    def images(self) -> tuple[ImageContentPart, ...]:
        """Return every image this request carries, in message and part order."""
        return tuple(image for message in self.messages for image in message.images)

    @property
    def videos(self) -> tuple[VideoContentPart, ...]:
        """Return every video this request carries, in message and part order."""
        return tuple(video for message in self.messages for video in message.videos)

    @property
    def audios(self) -> tuple[AudioContentPart, ...]:
        """Return every audio clip this request carries, in message and part order."""
        parts = (part for message in self.messages for part in message.content_parts)
        return tuple(part for part in parts if part.kind == "audio")

    @property
    def documents(self) -> tuple[DocumentContentPart, ...]:
        """Return every document this request carries, in message and part order."""
        return tuple(part for message in self.messages for part in message.documents)

    @property
    def media_handles(self) -> tuple[MediaHandle, ...]:
        """Return every provider media handle this request carries, in caller order."""
        return tuple(
            part.handle
            for message in self.messages
            for part in message.content_parts
            if isinstance(part, (ImageContentPart, VideoContentPart, DocumentContentPart))
            and part.handle is not None
        )

    @field_validator("stop")
    @classmethod
    def _require_unique_stop_sequences(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        """Reject empty or repeated stop sequences while preserving caller order.

        Args:
            value: Requested stop strings.

        Returns:
            The unchanged validated stop sequence.

        Raises:
            ValueError: A stop is empty or repeated.
        """
        if any(not item for item in value):
            raise ValueError("stop sequences must not be empty")
        if len(set(value)) != len(value):
            raise ValueError("stop sequences must not repeat")
        return value

    @property
    def caller_effort_parameter(self) -> ReasoningEffortParameter:
        """The public field an unservable effort is rejected under.

        The recorded caller field when the decoder knows it; otherwise the surface's one
        effort field. The name matters: Claude Code carries its effort as Messages
        ``output_config.effort`` and auto-recovers only when the 400 names that channel.
        """
        if self.reasoning_effort_parameter is not None:
            return self.reasoning_effort_parameter
        match self.surface:
            case GatewayApiSurface.RESPONSES:
                return "reasoning.effort"
            case GatewayApiSurface.MESSAGES:
                return "output_config.effort"
            case GatewayApiSurface.GENERATE_CONTENT:
                return "generationConfig.thinkingConfig.thinkingLevel"
            case _:
                return "reasoning_effort"

    @model_validator(mode="after")
    def _require_coherent_tools(self) -> GatewayRequest:
        """Check tool choices, attachment limits and API-specific request fields.

        Returns:
            The validated canonical request.

        Raises:
            ValueError: The selected surface cannot represent the supplied combination.
        """
        require_request_coherence(self)
        return self


class ProjectSelection(ContractModel):
    """One frozen project selection resolved before provider execution.

    Attributes:
        exact_model_id: Exact logical model the selected candidate serves.
        selected_alias: Policy candidate alias the selector chose.
        activation_ref: Project activation that made the selection.
        fallback_reason: Why the selector fell back from its first choice, or None.
        route_reason: ``learned_router`` for a learned policy, ``tag_router`` for tag rules.
    """

    exact_model_id: ExactModelId
    selected_alias: ArtifactId
    activation_ref: ActivationRef
    fallback_reason: str | None = Field(default=None, max_length=512)
    switch_outcome: SwitchOutcome | None = None
    route_reason: Literal["learned_router", "tag_router"] = "learned_router"


class AuthorizationSnapshot(ClientAttribution):
    """Immutable authority and alias target frozen before learned model selection.

    Attributes:
        model_chain_authority: Optional backend binding, revalidated at acceptance and reservation.
        fair_share_weight: Organization weight in [1, 1,000,000], default 1.
        priority_admission: Host-vouched 0 free, 1 paying, 2 Pro (lane_saturation caps).
        priority_class: Host-vouched request class 0..8, higher first (class_throttles.py).
        output_tokens_per_second: Class stream pace on self-hosted rungs; None never paces.
        output_pace_saturation: Pace only at or above this rung load fraction; None = always.
        self_hosted_class_concurrency: Per-worker in-flight cap for the class on a self-hosted rung.
        fast: The ``:fast`` spelling: priority tier, above every class (class_throttles.py).
        descendant_start_authorized: Child starts require host funding and policy approval.
        zdr_requested: Caller demand for stricter ZDR filtering, default False.
        prompt_caching_disabled: The org turned prompt caching off (prompt_caching.py).
        openai_safety_identifier: Optional trusted override for direct OpenAI attempts.
        anthropic_safety_identifier: Optional opaque host override for direct Messages.
        gemini_safety_identifier: Optional pseudonymous host label for direct Gemini generation.
        requested_route_id: Optional public selector, excluded from durable serialization.
        image_input_notice: In-process host notice for a degraded image on a text-only route.
        request_id: Gateway identifier for this logical request.
        organization_id: Organization owning the resource.
        identity_id: Identity granted access to the gateway.
        virtual_key_id: Virtual key authorizing the request.
        alias: Public name used to select the configured model.
        alias_revision_id: Revision that pins the serving target for this alias.
        target: Frozen destination for requests on this revision.
        surface: Public API surface on which the operation was submitted.
        catalog_sha256: Digest of the catalog used to resolve this revision.
        canonical_request_sha256: Digest of the canonical request including replay-sensitive
            fields.
        caller_operation_sha256: Digest identifying a keyed operation within its authority.
        refusal_failover: Whether an eligible refusal may advance to another provider. Defaults to
            False.
        deadline_monotonic: Absolute deadline on the monotonic clock. Above 0.
        app_referer: Caller-supplied ``HTTP-Referer`` app identity, content-free and never a
            credential.
        app_title: Caller-supplied ``X-Title`` app label used only for content-free app
            attribution.
        attribution_label: End-user attribution from the OpenAI ``safety_identifier`` (or
            deprecated ``user``) request field: content-free and never a credential.
        client_ip: Caller IP from the TRUSTED proxy hop (``X-Real-IP``, else the RIGHTMOST
            ``X-Forwarded-For`` entry; never the leftmost, which is client-forgeable), for per-key
            IP allow/deny enforcement by the hosted authority. Content-free and never a credential;
            ``None`` when no trusted hop yields an address (an allowlist then fails closed, a
            denylist open). 45 chars fits any IPv6 form.
    """

    request_id: RequestId
    organization_id: OrganizationId
    identity_id: IdentityId
    virtual_key_id: VirtualKeyId
    openai_safety_identifier: str | None = Field(
        default=None, min_length=1, max_length=128, exclude=True, repr=False
    )
    anthropic_safety_identifier: str | None = Field(
        default=None, pattern=r"^[a-f0-9]{63}$", exclude=True, repr=False
    )
    gemini_safety_identifier: str | None = Field(
        default=None, pattern=r"^[a-z0-9_-]{1,63}$", exclude=True, repr=False
    )
    alias: GatewayAliasName
    alias_revision_id: GatewayAliasRevisionId
    target: GatewayTarget
    surface: GatewayApiSurface
    catalog_sha256: Sha256
    canonical_request_sha256: Sha256
    caller_operation_sha256: Sha256 | None = None
    model_chain_authority: ModelChainAuthority | None = None
    requested_route_id: RequestedRouteId | None = Field(default=None, exclude=True)
    refusal_failover: bool = False
    deadline_monotonic: float = Field(gt=0)
    app_referer: str | None = Field(default=None, max_length=2_048)
    app_title: str | None = Field(default=None, max_length=256)
    attribution_label: str | None = Field(default=None, max_length=1024)
    client_ip: str | None = Field(default=None, max_length=45)
    fair_share_weight: int = Field(default=1, ge=1, le=1_000_000)
    priority_admission: int = Field(default=0, ge=0, le=2)
    priority_class: int | None = Field(default=None, ge=0, le=8)
    output_tokens_per_second: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    output_pace_saturation: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    self_hosted_class_concurrency: int | None = Field(default=None, ge=1)
    fast: bool = False
    descendant_start_authorized: bool = False
    zdr_requested: bool = False
    prompt_caching_disabled: bool = False
    image_input_notice: str | None = Field(default=None, max_length=1_024, exclude=True)
