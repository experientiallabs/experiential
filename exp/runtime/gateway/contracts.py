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
    require_attachment_ceilings,
)
from exp.common.models.gateway_catalog import ExactModelId, ExactModelPoolId
from exp.common.models.model import MAXIMUM_TOOL_CALL_ID_CHARACTERS, ReasoningEffort, ToolCall
from exp.runtime.gateway.client_apps import ClientAttribution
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
from exp.runtime.gateway.request_surface_fields import require_no_responses_only_fields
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
from exp.runtime.gateway.surfaces import (
    JSON_OBJECT_OUTPUT_SURFACES,
    OutputLimitParameter,
    ReasoningEffortParameter,
    StructuredTextParameter,
)
from exp.runtime.gateway.surfaces import GatewayApiSurface as GatewayApiSurface
from exp.runtime.gateway.tool_contracts import (
    GatewayNamedToolChoice as GatewayNamedToolChoice,
)
from exp.runtime.gateway.tool_contracts import (
    GatewayProviderNativeTool as GatewayProviderNativeTool,
)
from exp.runtime.gateway.tool_contracts import GatewayToolChoice, tool_choice_names
from exp.runtime.gateway.tool_contracts import (
    GatewayToolDefinition as GatewayToolDefinition,
)
from exp.runtime.gateway.tool_search.contracts import GatewayToolSearch, gateway_tool_search_name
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


class DirectTarget(ContractModel):
    """An alias target that resolves directly to one exact-model pool."""

    kind: Literal["direct"] = "direct"
    pool_id: ExactModelPoolId


class ProjectTarget(ContractModel):
    """An alias target that selects through one immutable EXP router activation."""

    kind: Literal["project"] = "project"
    project_ref: ProjectRef
    activation_ref: ActivationRef
    catalog_sha256: Sha256


GatewayTarget = Annotated[DirectTarget | ProjectTarget, Field(discriminator="kind")]


class StructuredTextFormat(ContractModel):
    """A strict structured-text output schema requested by the caller."""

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
    """Whether this tool result reports a failed invocation; retained outside serialization."""
    tool_references: tuple[Annotated[str, Field(min_length=1, max_length=256)], ...] = Field(
        default=(), exclude=True
    )
    provider_specific_fields: JsonObject | None = Field(default=None, exclude=True)
    """LiteLLM's echoed per-message ``provider_specific_fields``: accepted so verbatim
    replays keep working, dropped on every wire with a disclosure, excluded from
    serialization like the other carried-but-never-forwarded message fields."""
    provider_reasoning: tuple[ProviderReasoningBlock, ...] = Field(default=(), exclude=True)
    """Ordered opaque provider-reasoning blocks carried on assistant turns.

    Thinking blocks exist only on the Anthropic wire and encrypted reasoning
    items only on OpenAI Responses, so route admission requires every rung to
    speak the one dialect that can replay them (mirroring ``tool_is_error``).
    Excluded from serialization; a present carrier joins replay identity, so a
    reused operation key with different reasoning is a conflict, never a replay.
    """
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
    """OpenAI Responses assistant-message phase retained for exact replay."""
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
    """Tool-result attribution replayed on a Responses ``function_call_output``.

    Codex serializes an optional ``name`` and ``namespace`` on the outputs of
    namespaced tool calls; both re-emit verbatim on the rebuilt item
    (mirroring ``ToolCall.provider_namespace`` on the call side) and are
    excluded from serialization like the other replay carriers, joining
    replay identity explicitly through :func:`canonical_request_sha256`.
    ``provider_tool_name`` also carries the Chat surface's legacy
    ``role: "tool"`` ``name`` (the old ``role: "function"`` attribution many
    agent frameworks still send; the provider serves it, probed live
    2026-09-05), re-emitted on both OpenAI wires and dropped with disclosure
    elsewhere.
    """
    provider_tool_caller: JsonObject | None = Field(default=None, exclude=True)
    """Opaque SDK 3.0 ``caller`` attribution on a ``function_call_output``.

    Programmatic tool calling attributes the result to the program that
    invoked the call; the object's internal shape is an evolving provider
    surface, so it is validated only as an object and re-emitted verbatim on
    the rebuilt item (mirroring ``ToolCall.provider_caller`` on the call
    side). Excluded from serialization like the other replay carriers,
    joining replay identity explicitly through
    :func:`canonical_request_sha256`.
    """
    provider_native_item: JsonObject | None = Field(default=None, exclude=True)
    """One verbatim OpenAI Responses input item the gateway carries opaquely.

    Codex ships tool definitions and freeform tool history as native input
    items (``additional_tools``, ``custom_tool_call``,
    ``custom_tool_call_output``), and hosted-tool turns echo their
    provider-executed items (``web_search_call``, ``mcp_call``,
    ``code_interpreter_call``, their outputs, ...); every such shape exists
    on no other wire, so the item is validated shallowly at decode and
    re-emitted byte-for-byte at its position on native Responses rungs only.
    A message carrying it carries nothing else. Excluded from serialization
    like the other carriers so item-free digests are unperturbed; a present
    item joins replay identity through :func:`canonical_request_sha256`.
    """
    provider_anthropic_blocks: tuple[JsonObject, ...] | None = Field(default=None, exclude=True)
    """The caller's assistant content blocks in their ORIGINAL order, when a
    thinking block is among them.

    The flattened fields (``content``, ``tool_calls``, ``provider_reasoning``)
    lose the order of blocks within one assistant turn; the Anthropic wire
    re-emits them as thinking, then text, then tool_use. With interleaved
    thinking a turn is [thinking, tool_use, thinking, text, tool_use ...], and
    Anthropic verifies the LATEST assistant message byte-for-byte against the
    signatures it issued: a reordered turn is refused as "thinking or
    redacted_thinking blocks in the latest assistant message cannot be
    modified" (134 requests / 48h on one Messages-surface client,
    2026-09-07). The Anthropic wire replays these verbatim when they are
    present and the flattened reasoning was not narrowed; every other wire
    keeps reading the flattened fields. Excluded from serialization like the
    other carriers.
    """
    provider_anthropic_block: JsonObject | None = Field(default=None, exclude=True)
    """One verbatim Anthropic content block the gateway carries opaquely.

    Server tools return ``server_tool_use`` and ``web_search_tool_result``
    blocks, plus citation-bearing ``text`` blocks (citations exist only as
    server-tool output), whose shapes exist on no other wire; a caller
    echoing them in history gets each carried shallowly at its position and
    re-emitted byte-for-byte on native Anthropic rungs only (route admission
    mirrors ``provider_native_item``). Decode splits the assistant turn at
    block boundaries so re-emission preserves the exact block order. A
    message carrying it carries nothing else. Excluded from serialization
    like the other carriers so block-free digests are unperturbed; a present
    block joins replay identity through :func:`canonical_request_sha256`.
    """
    provider_text_blocks: tuple[JsonObject, ...] = Field(default=(), exclude=True)
    """This message's verbatim Anthropic text blocks when one carries a
    prompt-cache marker.

    Claude Code marks system blocks and the last text block of recent user
    turns (captured live 2026-09-01); flattening them to one plain string
    strips every marker, so nothing the caller sends is ever cacheable and
    long sessions bill full input each turn (measured ~10x). When present,
    the blocks' concatenated text equals ``content`` exactly and Anthropic
    rungs re-emit them verbatim; other wires keep the flattened string and
    disclose the dropped markers. A cache hint changes cost, not semantics,
    so like the other cache carriers this joins neither serialization nor replay identity.
    """
    content_parts: tuple[MessageContentPart, ...] = ()
    """Ordered caller content parts for a message that carries attachments.

    Empty on every text-only message, so a text-only request serializes and
    digests exactly as before attachments existed. When present, the text parts
    concatenate to ``content`` byte-for-byte and at least one attachment (image,
    video, audio, or document) is included, so a route that cannot carry it is
    rejected at admission instead of silently serving the text alone. Attachments
    change what the model sees, so the field is serialized and joins request identity.
    """
    cache_control: JsonObject | None = Field(default=None, exclude=True)
    """Validated caller prompt-caching marker on this tool-result message.

    Claude Code marks the last block of recent user turns, which in an agent
    loop is usually a ``tool_result``; the split tool message carries the
    marker onto the re-emitted block on Anthropic rungs. Cost, not
    semantics: never in digests or replay identity.
    """

    @model_validator(mode="after")
    def _require_role_coherence(self) -> GatewayMessage:
        """Reject content or tool linkage incompatible with the selected message role."""
        if self.responses_instructions and (self.role != "developer" or self.content is None):
            raise ValueError("Responses instructions require a developer message with text")
        if self.provider_native_item is not None:
            if (
                self.content is not None
                or self.tool_calls
                or self.provider_reasoning
                or self.provider_item_id is not None
                or self.tool_call_id is not None
                or self.tool_is_error
            ):
                raise ValueError("a native provider item carries the whole message")
            return self
        if self.provider_anthropic_block is not None:
            if (
                self.content is not None
                or self.tool_calls
                or self.provider_reasoning
                or self.provider_item_id is not None
                or self.tool_call_id is not None
                or self.tool_is_error
            ):
                raise ValueError("a native Anthropic block carries the whole message")
            return self
        if (
            self.content is None
            and not self.tool_calls
            and not self.provider_reasoning
            and self.provider_item_id is None
        ):
            raise ValueError("gateway messages need content, tool calls, or reasoning blocks")
        if self.role != "assistant" and self.tool_calls:
            raise ValueError("tool_calls are valid only for assistant messages")
        if self.role != "assistant" and (self.provider_reasoning or self.capture_only_reasoning):
            raise ValueError("provider reasoning blocks are valid only for assistant messages")
        if self.role != "assistant" and (
            self.provider_item_id is not None
            or self.provider_output_index is not None
            or self.provider_status is not None
            or self.provider_phase is not None
        ):
            raise ValueError("provider output identity is valid only for assistant messages")
        if (self.provider_item_id is None) != (self.provider_output_index is None):
            raise ValueError("provider item ID and output index must be retained together")
        if self.provider_status is not None and self.provider_item_id is None:
            raise ValueError("provider output status requires retained item identity")
        if self.provider_phase is not None and self.provider_item_id is None:
            raise ValueError("provider output phase requires retained item identity")
        call_ids = tuple(call.call_id for call in self.tool_calls)
        if len(call_ids) != len(set(call_ids)):
            raise ValueError("assistant tool call IDs must be unique")
        if self.role == "tool" and self.tool_call_id is None:
            raise ValueError("tool messages require tool_call_id")
        if self.role != "tool" and self.tool_call_id is not None:
            raise ValueError("tool_call_id is valid only for tool messages")
        if self.role != "tool" and (
            self.provider_tool_name is not None
            or self.provider_tool_namespace is not None
            or self.provider_tool_caller is not None
        ):
            raise ValueError("tool-result attribution is valid only for tool messages")
        if self.role != "tool" and self.tool_is_error:
            raise ValueError("tool_is_error is valid only for tool messages")
        if self.role != "tool" and self.tool_references:
            raise ValueError("tool_references are valid only for tool messages")
        if self.cache_control is not None and self.role != "tool":
            raise ValueError("message cache_control is valid only for tool messages")
        if self.provider_text_blocks:
            if self.role == "tool":
                raise ValueError("text blocks are not valid for tool messages")
            # The carrier never changes semantics: its text must flatten to this
            # content (runs join adjacent parts; system blocks join with a blank line).
            texts = [str(block.get("text", "")) for block in self.provider_text_blocks]
            if (self.content or "") not in ("".join(texts), "\n\n".join(texts)):
                raise ValueError("provider text blocks must flatten to the message content")
        if self.content_parts:
            # Retain tool screenshots and generated assistant images as caller-owned history.
            if self.role not in ("user", "tool", "assistant"):
                raise ValueError(
                    "content parts are valid only for user, tool, and assistant messages"
                )
            if all(part.kind == "text" for part in self.content_parts):
                raise ValueError("content parts are retained only for multimodal messages")
            if self.role == "tool" and any(
                part.kind not in ("text", "image", "document") for part in self.content_parts
            ):
                raise ValueError("tool messages carry only text, image, and document parts")
            if self.role == "assistant" and any(
                part.kind not in ("text", "image") for part in self.content_parts
            ):
                raise ValueError("assistant messages carry only text and image parts")
            texts = [part.text for part in self.content_parts if part.kind == "text"]
            if (self.content or "") != "".join(texts):
                raise ValueError("content parts must flatten to the message content")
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
        provider_input_cache_key: Optional tenant affinity for input before trailing instructions.
    """

    surface: GatewayApiSurface
    messages: tuple[GatewayMessage, ...] = Field(min_length=1)
    tools: tuple[GatewayToolDefinition, ...] = ()
    tool_choice: GatewayToolChoice = None
    parallel_tool_calls: bool | None = None
    structured_text: StructuredTextFormat | None = None
    structured_text_parameter: StructuredTextParameter | None = Field(default=None, exclude=True)
    json_object_output: bool = Field(default=False, exclude=True)
    """Native JSON mode or disclosed instruction; enabled mode joins replay identity."""
    maximum_output_tokens: int | None = Field(default=None, gt=0)
    maximum_output_tokens_parameter: OutputLimitParameter | None = Field(default=None, exclude=True)
    """Exact caller field normalized into ``maximum_output_tokens``."""
    stop: tuple[str, ...] = ()
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    top_k: int | None = Field(default=None, ge=0)
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    sampling_extras: SamplingExtras | None = Field(default=None, exclude=True)
    """OpenRouter's ``repetition_penalty`` / ``min_p`` / ``top_a``, forwarded per rung.

    Excluded from serialization so extra-free digests are unchanged; a present
    value joins replay identity through ``canonical_request_sha256``."""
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
    """Exact caller selector paths normalized into ``reasoning_summary``."""
    provider_thinking_config: JsonObject | None = Field(default=None, exclude=True)
    """Verbatim caller ``thinking`` configuration from Messages or budgeted Chat.

    Validated at decode and route admission; numeric values survive translation to
    qualified native wires, other fields need verbatim support. Excluded from
    serialization; joins :func:`canonical_request_sha256`."""
    context_management: JsonObject | None = Field(default=None, exclude=True)
    """Verbatim caller ``context_management`` from the Messages surface.

    Anthropic's native context-editing configuration (Claude Code sends it
    by default). The object is deliberately validated only as an object and
    forwarded byte-for-byte with the required beta header on Anthropic
    rungs: the shape is an evolving provider beta, and a closed model here
    would recreate the reject-what-real-clients-send incident class.
    Excluded from serialization like the other Anthropic-only carriers so
    config-free digests are unperturbed; a present value joins replay
    identity through :func:`canonical_request_sha256`.
    """
    diagnostics: JsonObject | None = Field(default=None, exclude=True)
    """Verbatim caller ``diagnostics`` from the Messages surface.

    Anthropic's diagnostics-correlation object (Claude Code sends ``{"previous_message_id":
    ...}`` conditionally), validated only as an object (an evolving provider beta) and
    forwarded byte-for-byte with its beta header on Anthropic rungs, dropped with disclosure
    elsewhere. Excluded from serialization; a present value joins replay identity.
    """
    safeguards: tuple[JsonObject, ...] | None = Field(default=None, exclude=True)
    """Verbatim Claude Code auto-mode ``safeguards`` (Messages only): sent on
    Anthropic rungs, silently omitted elsewhere; joins replay identity."""
    speed: str | None = Field(default=None, max_length=64, exclude=True)
    """Verbatim caller ``speed`` selector from the Messages surface.

    Anthropic's fast-mode selector (Claude Code sends ``"fast"``; accepted live behind its
    beta header, 2026-08-30), bounded but not enumerated (an evolving provider surface).
    Forwarded with its beta header on Anthropic rungs, dropped with disclosure elsewhere.
    Fast-mode output is priced at a premium, so a present value joins replay identity.
    """
    provider_cache_control: JsonObject | None = Field(default=None, exclude=True)
    """Verbatim caller top-level ``cache_control`` from the Messages surface.

    Anthropic's automatic prompt-caching marker for the last cacheable
    block (accepted bare, verified live 2026-08-30). Forwarded byte-for-byte
    on Anthropic rungs and dropped with disclosure elsewhere. Like the
    tool-call cache hint, it changes cost, not semantics, so it deliberately
    joins NEITHER serialization NOR replay identity: two requests differing
    only here are the same request.
    """
    inference_geo: str | None = Field(default=None, max_length=64, exclude=True)
    """Verbatim caller ``inference_geo`` selector from the Messages surface.

    Anthropic's inference-region selector (accepted bare, verified live 2026-08-30), bounded
    but not enumerated (an evolving provider surface). Forwarded verbatim on Anthropic rungs,
    dropped with disclosure elsewhere. Where inference runs is a caller-visible processing
    commitment, so a present value joins replay identity (:func:`canonical_request_sha256`).
    """
    provider_beta_tokens: tuple[str, ...] = Field(default=(), exclude=True)
    """Allowlisted caller ``anthropic-beta`` tokens from the Messages surface.

    Only tokens on the decoder's explicit forward allowlist appear here (a
    caller header is operator-trust surface and is never blind-forwarded);
    the rest are dropped at decode with an ``anthropic-beta.<token>``
    disclosure. Forwarded tokens merge with the gateway's own per-field
    injections on Anthropic rungs and are dropped with disclosure
    elsewhere. Tokens change provider behavior and pricing (the 1M context
    window rides one), so present tokens join replay identity through
    :func:`canonical_request_sha256`.
    """
    response_store: bool | None = None
    """Caller ``store`` selector from the Responses surface.

    ``False`` skips gateway-side continuation retention for the produced
    response; ``True`` and absent keep the default retention behavior.
    """
    include_encrypted_reasoning: bool = False
    """Whether the caller asked for ``include=["reasoning.encrypted_content"]``."""
    reasoning_context: Literal["auto", "current_turn", "all_turns"] | None = Field(
        default=None, exclude=True
    )
    """Caller ``reasoning.context`` selector from the Responses surface, forwarded verbatim
    to native Responses rungs. Excluded from serialization so context-free digests stay
    byte-identical to pre-field traffic; a present value joins replay identity."""
    text_verbosity: Literal["low", "medium", "high"] | None = None
    """Caller output-length hint: Responses ``text.verbosity`` or Chat ``verbosity``.

    One canonical carrier for both spellings; the surface decides which public
    path a drop disclosure names.
    """
    max_tool_calls: int | None = Field(default=None, ge=0, le=2_147_483_647, exclude=True)
    gateway_tool_calls: int = Field(default=0, ge=0, exclude=True)
    client_metadata: JsonObject | None = Field(default=None, exclude=True)
    """Verbatim caller ``client_metadata`` from the Responses surface.

    Opaque client telemetry (Codex sends it by default), forwarded verbatim
    on native Responses rungs and dropped with disclosure elsewhere. It is
    semantically inert, so unlike the other carriers it deliberately joins
    NEITHER serialization nor replay identity: two requests differing only
    here are the same request.
    """
    provider_output_config: JsonObject | None = Field(default=None, exclude=True)
    """Verbatim caller ``output_config`` from the Messages surface.

    Anthropic's native output configuration (Claude Code sends ``{"effort":
    ...}``); a canonical ``effort`` also maps into ``reasoning_effort``. The
    raw object forwards byte-for-byte on Anthropic rungs, caller keys winning.
    Excluded from serialization like the other Anthropic-only carriers; a
    present value joins replay identity through :func:`canonical_request_sha256`.
    """
    provider_native_tools: tuple[GatewayProviderNativeTool, ...] = Field(default=(), exclude=True)
    """Verbatim non-function OpenAI Responses tool declarations (see
    :class:`GatewayProviderNativeTool`); excluded, join replay identity when present."""
    native_tool_translation: dict[str, tuple[str, str | None, bool]] | None = Field(
        default=None, exclude=True
    )
    """Provider-only reverse map for translated Codex native tools; not in replay identity."""
    provider_server_tools: tuple[JsonObject, ...] = Field(default=(), exclude=True)
    """Verbatim Anthropic server-tool entries from the Messages ``tools`` array.

    Typed entries with no ``input_schema`` execute at the provider; validated
    shallowly at decode, re-emitted byte-for-byte AFTER the converted custom tools
    on native Anthropic rungs only (other rungs reject by name). Excluded from
    serialization; present entries join replay identity (``canonical_request_sha256``).
    """
    web_search: GatewayWebSearch | None = Field(default=None, exclude=True)
    """The caller's normalized pre-answer web-search request (any spelling); excluded
    from serialization, joins replay identity when present. See ``web_search.plan``."""
    tool_search: GatewayToolSearch | None = Field(default=None, exclude=True)
    """The caller's normalized tool-search declaration (any spelling); excluded from
    serialization, joins replay identity when present. See ``tool_search.plan``."""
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
    """Tenant-namespaced cache-affinity key dispatched to rungs that route by it.

    Derived at admission (``prompt_cache_affinity.provider_prompt_cache_key``)
    from the caller's ``prompt_cache_key`` or, absent one, from the
    conversation stem (the leading system/developer messages, else the first
    user turn), so every request sharing a cacheable prefix lands on the
    provider cache node that holds it while the caller's raw key never leaves
    the gateway. Excluded from serialization: it is routing state, never request identity.
    """
    provider_input_cache_key: str | None = Field(default=None, max_length=128, exclude=True)
    provider_session_id: str | None = Field(default=None, max_length=128, exclude=True)
    """Tenant-namespaced per-conversation id for providers that pin by session.

    Derived at admission (``prompt_cache_affinity.provider_session_id``) from the caller's
    ``prompt_cache_key`` or the conversation's opening, and sent only as Novita's
    ``x-session-id``. Routing state, never request identity."""
    thought_signature_issuer: str | None = Field(default=None, max_length=256, exclude=True)
    """Rung that minted the newest replayed Gemini thought signature (``signature_affinity``)."""
    prompt_cache_ttl: Literal["12h"] | None = Field(default=None, exclude=True)
    """OpenAI's 12-hour minimum prompt-cache lifetime (Responses ``prompt_cache_options.ttl``).
    Routed only to rungs declaring ``supports_prompt_cache_ttl_12h`` and refused when none
    does. Like ``provider_cache_control`` it changes cache-write cost, never semantics, so
    it joins neither serialization nor replay identity."""
    prompt_cache_mode: Literal["explicit"] | None = Field(default=None, exclude=True)
    """OpenAI's ``prompt_cache_options.mode: "explicit"`` (both OpenAI surfaces).

    Turns the provider's implicit breakpoint off so only content blocks marked with
    ``prompt_cache_breakpoint`` are cached (none marked: nothing is written). Sent only on
    rungs whose wire carries OpenAI's prompt-cache options; the Anthropic and Bedrock wires
    already cache only at markers, every other wire drops it with disclosure. ``"implicit"``
    is the provider default and is never carried. Cost, not semantics: it joins neither
    serialization nor replay identity."""
    prompt_cache_breakpoints: bool = Field(default=False, exclude=True)
    """Whether the caller marked content blocks with OpenAI's ``prompt_cache_breakpoint``.

    Each marker rides the canonical cache carriers as an ephemeral ``cache_control``,
    so Anthropic and Bedrock rungs cache at the same boundary (their default lifetime).
    This flag tells OpenAI-wire rungs that carry the field to re-emit those boundaries
    as ``prompt_cache_breakpoint`` (``{"mode": "explicit"}``, inheriting the request
    lifetime) and keeps every disclosure in the caller's spelling. Never identity."""
    service_tier: str | None = Field(default=None, max_length=64, exclude=True)
    """Caller provider processing tier, forwarded only on BYOK OpenAI-family
    rungs (routing and billing rules live at streaming_requests and
    capability_policy). Excluded from serialization so tier-free digests are
    unperturbed; a present value joins replay identity through
    :func:`canonical_request_sha256`: the same body at a different tier is a
    different provider price and schedule."""
    ignored_parameters: tuple[str, ...] = Field(default=(), exclude=True)
    """The caller sent ``parallel_tool_calls: false`` and at least one admitted
    rung has no such wire control: the data plane serializes those rungs' tool
    calls to one per turn instead. Disclosed through ``ignored_parameters``."""
    serialize_tool_calls: bool = Field(default=False, exclude=True)
    """Disclosed compatibility decisions applied to this request.

    A plain field path names a control accepted but intentionally omitted
    from provider dispatch; a ``path->effective`` entry (for example
    ``reasoning_effort->high`` or ``tools.strict->false``) names a disclosed
    coercion the route applied when no deployment preserved the caller's
    exact value. Coercions are never silent: each entry here also logs and
    counts in the admission metrics.
    """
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
        """Require named and required tool choices to reference available tools.

        Returns:
            The validated canonical request.

        Raises:
            ValueError: Tool definitions or tool choice are incoherent.
        """
        names = tuple(tool.name for tool in self.tools)
        if len(set(names)) != len(names):
            raise ValueError("gateway tool names must not repeat")
        # Server tools are addressable by tool_choice too; the provider owns
        # cross-set name rules for the verbatim entries.
        server_names = tuple(
            str(entry["name"]) for entry in self.provider_server_tools if "name" in entry
        )
        if self.tool_search is not None and any(tool.defer_loading for tool in self.tools):
            server_names = (*server_names, gateway_tool_search_name(names))
        choice_names = tool_choice_names(self.tool_choice)
        if any(name not in names and name not in server_names for name in choice_names):
            raise ValueError("named gateway tool choice must name a request tool")
        if len(set(choice_names)) != len(choice_names):
            raise ValueError("allowed gateway tool names must not repeat")
        has_tools = bool(self.tools or self.provider_server_tools or self.provider_native_tools)
        if self.tool_choice == "required" and not has_tools:
            raise ValueError("required gateway tool choice needs at least one tool")
        if self.include_usage and not self.stream:
            raise ValueError("include_usage is valid only for streaming requests")
        if self.json_object_output and self.structured_text is not None:
            raise ValueError("json_object_output and structured_text are mutually exclusive")
        if self.json_object_output and self.surface not in JSON_OBJECT_OUTPUT_SURFACES:
            raise ValueError(
                "json_object_output is valid only for Chat, Responses or generateContent"
            )
        parts = (part for message in self.messages for part in message.content_parts)
        require_attachment_ceilings(parts)
        if len({handle.provider for handle in self.media_handles}) > 1:
            raise ValueError(
                "media handles in one request must all name the same provider; "
                "no single route can resolve handles from two providers"
            )
        if self.surface != GatewayApiSurface.RESPONSES:
            require_no_responses_only_fields(self)
        if self.provider_thinking_config is not None and self.surface not in {
            GatewayApiSurface.MESSAGES,
            GatewayApiSurface.CHAT_COMPLETIONS,
        }:
            raise ValueError("provider_thinking_config is valid only for Messages or Chat requests")
        if self.provider_output_config is not None and self.surface != GatewayApiSurface.MESSAGES:
            raise ValueError("provider_output_config is valid only for Messages requests")
        if self.text_verbosity is not None and self.surface not in {
            GatewayApiSurface.RESPONSES,
            GatewayApiSurface.CHAT_COMPLETIONS,
        }:
            raise ValueError("text_verbosity is valid only for Responses and Chat requests")
        if self.client_metadata is not None and self.surface != GatewayApiSurface.RESPONSES:
            raise ValueError("client_metadata is valid only for Responses requests")
        if self.context_management is not None and self.surface != GatewayApiSurface.MESSAGES:
            raise ValueError("context_management is valid only for Messages requests")
        if self.diagnostics is not None and self.surface != GatewayApiSurface.MESSAGES:
            raise ValueError("diagnostics is valid only for Messages requests")
        if self.speed is not None and self.surface != GatewayApiSurface.MESSAGES:
            raise ValueError("speed is valid only for Messages requests")
        if self.safeguards is not None and self.surface != GatewayApiSurface.MESSAGES:
            raise ValueError("safeguards is valid only for Messages requests")
        if self.provider_cache_control is not None and self.surface != GatewayApiSurface.MESSAGES:
            raise ValueError("provider_cache_control is valid only for Messages requests")
        if self.inference_geo is not None and self.surface != GatewayApiSurface.MESSAGES:
            raise ValueError("inference_geo is valid only for Messages requests")
        if (
            # defer_loading is shared with OpenAI and OpenRouter; the rest are Anthropic-only.
            any(
                tool.eager_input_streaming is not None
                or tool.allowed_callers is not None
                or tool.input_examples is not None
                for tool in self.tools
            )
            or any(
                call.provider_anthropic_caller is not None
                for message in self.messages
                for call in message.tool_calls
            )
        ) and self.surface != GatewayApiSurface.MESSAGES:
            raise ValueError("Anthropic tool carriers are valid only for Messages requests")
        if self.provider_beta_tokens and self.surface != GatewayApiSurface.MESSAGES:
            raise ValueError("provider_beta_tokens are valid only for Messages requests")
        if self.service_tier is not None and self.surface == GatewayApiSurface.MESSAGES:
            raise ValueError("service_tier is not valid for Messages requests")
        if self.provider_server_tools and self.surface != GatewayApiSurface.MESSAGES:
            raise ValueError("provider_server_tools are valid only for Messages requests")
        if self.provider_native_tools and self.surface not in {
            GatewayApiSurface.RESPONSES,
            GatewayApiSurface.CHAT_COMPLETIONS,
        }:
            raise ValueError("provider_native_tools are valid only for Responses and Chat requests")
        if self.provider_native_tools:
            # Positions must tile one tools array with the converted function
            # tools exactly, so native re-emission is total by construction.
            positions = tuple(entry.index for entry in self.provider_native_tools)
            declaration_count = len(self.tools) + len(positions)
            if len(set(positions)) != len(positions) or any(
                position >= declaration_count for position in positions
            ):
                raise ValueError(
                    "provider_native_tools positions must be distinct indexes "
                    "into the caller's tools array"
                )
        if self.maximum_output_tokens_parameter is not None and self.maximum_output_tokens is None:
            raise ValueError("maximum output parameter requires a maximum output value")
        if self.reasoning_summary_parameters and self.reasoning_summary is None:
            raise ValueError("reasoning summary parameter paths require a summary selector")
        if len(set(self.reasoning_summary_parameters)) != len(self.reasoning_summary_parameters):
            raise ValueError("reasoning summary parameter paths must not repeat")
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
        descendant_start_authorized: False unless the host proves root funding
            and policy gates before allowing a request to start at a child.
        zdr_requested: Caller demand for stricter ZDR filtering, default False.
        prompt_caching_disabled: The org turned prompt caching off (prompt_caching.py).
        openai_safety_identifier: Optional trusted override for direct OpenAI attempts.
        anthropic_safety_identifier: Optional opaque host override for direct Messages.
        gemini_safety_identifier: Optional pseudonymous host label for direct Gemini generation.
        requested_route_id: Optional public selector, excluded from durable serialization.
        image_input_notice: In-process host notice for a degraded image on a text-only route.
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
    """Caller-supplied ``HTTP-Referer`` app identity, content-free and never a credential."""
    app_title: str | None = Field(default=None, max_length=256)
    """Caller-supplied ``X-Title`` app label used only for content-free app attribution."""
    attribution_label: str | None = Field(default=None, max_length=1024)
    """Local end-user attribution from the caller's safety_identifier or user field."""
    client_ip: str | None = Field(default=None, max_length=45)
    """Caller IP from the TRUSTED proxy hop (``X-Real-IP``, else the RIGHTMOST
    ``X-Forwarded-For`` entry; never the leftmost, which is client-forgeable),
    for per-key IP allow/deny enforcement by the hosted authority. Content-free
    and never a credential; ``None`` when no trusted hop yields an address (an
    allowlist then fails closed, a denylist open). 45 chars fits any IPv6 form."""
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
