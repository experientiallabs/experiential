"""Responses tools, replay items, output controls and request validation."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, StrictInt, field_validator, model_validator
from pydantic.types import JsonValue

from exp.common.core.artifacts import JsonObject
from exp.common.core.decoded_json import DecodedJsonObject
from exp.common.models.model import MAXIMUM_TOOL_CALL_ID_CHARACTERS, ReasoningEffort
from exp.runtime.gateway.request_policy import GatewayRequestPolicy
from exp.runtime.gateway.service_tiers import ServiceTier
from exp.runtime.models.providers.openrouter_routing import ProviderRoutingPreferences
from exp.runtime.openai_protocol import responses_input_items as _extra_items
from exp.runtime.openai_protocol.custom_tool_wire import CustomToolCallItem as _CustomToolCall
from exp.runtime.openai_protocol.custom_tool_wire import (
    CustomToolCallOutputItem as _CustomToolCallOutput,
)
from exp.runtime.openai_protocol.custom_tool_wire import EchoedItemStatus as _EchoedItemStatus
from exp.runtime.openai_protocol.native_tools import NativeResponseTool
from exp.runtime.openai_protocol.prompt_cache_controls import ResponsesPromptCacheOptions
from exp.runtime.openai_protocol.tool_call_extra_content import ToolCallExtraContent
from exp.runtime.openai_protocol.wire_models import (
    _MAXIMUM_FORMAT_DESCRIPTION_CHARACTERS,
    _ContentPart,
    _ResponseMessage,
    _WireModel,
)


class _ResponseTool(_WireModel):
    """Responses API function tool declaration.

    Attributes:
        type: Function discriminator, default function.
        name: Required nonempty name, at most 256 characters.
        description: Optional verbatim instructions within the aggregate request limit.
        parameters: Input JSON Schema, empty by default.
        strict: Optional strict-schema selector, preserving caller omission.
        defer_loading: Optional marker making the function available through tool search.
    """

    type: Literal["function"] = "function"
    name: str = Field(min_length=1, max_length=256)
    description: str | None = None
    parameters: DecodedJsonObject = Field(default_factory=dict)
    strict: bool | None = None
    defer_loading: bool | None = None


class _ResponseFunctionCall(_WireModel):
    """Completed Responses function call included as assistant history.

    Attributes:
        type: Required function-call discriminator.
        id: Optional nonempty echoed output-item identity, at most 256 characters.
        call_id: Required bounded linkage to the corresponding tool result.
        name: Required nonempty tool name, at most 256 characters.
        namespace: Optional nonempty tool-tree owner, preserved verbatim for provider replay.
        caller: Optional opaque programmatic-call attribution, preserved verbatim.
        arguments: Required JSON argument text, at most four million characters.
        status: Optional echoed lifecycle marker retained for exact replay.
        extra_content: Optional echoed vendor block carrying Gemini's thought
            signature, replayed with the call on Gemini wires.
    """

    type: Literal["function_call"]
    id: str | None = Field(default=None, min_length=1, max_length=256)
    call_id: str = Field(min_length=1, max_length=MAXIMUM_TOOL_CALL_ID_CHARACTERS)
    name: str = Field(min_length=1, max_length=256)
    namespace: str | None = Field(default=None, min_length=1, max_length=256)
    caller: JsonObject | None = None
    arguments: str = Field(max_length=4_000_000)
    status: _EchoedItemStatus | None = None
    extra_content: ToolCallExtraContent | None = None


class _ResponseFunctionOutput(_WireModel):
    """Text function result included as Responses tool history.

    Attributes:
        type: Required function-result discriminator.
        call_id: Bounded linkage to the assistant call; absent on an unpaired output.
        name: Optional nonempty tool name, at most 256 characters and preserved verbatim.
        namespace: Optional nonempty tool-tree owner, at most 256 characters and retained on replay.
        caller: Optional opaque programmatic-call attribution, preserved verbatim.
        output: Required text or ordered text/image parts; unsupported part kinds are rejected.
        id: Optional nonempty echoed item identity, at most 256 characters, accepted and dropped.
        status: Optional echoed lifecycle marker, accepted and dropped.
    """

    type: Literal["function_call_output"]
    call_id: str | None = Field(
        default=None, min_length=1, max_length=MAXIMUM_TOOL_CALL_ID_CHARACTERS
    )
    name: str | None = Field(default=None, min_length=1, max_length=256)
    namespace: str | None = Field(default=None, min_length=1, max_length=256)
    caller: JsonObject | None = None
    output: str | tuple[_ContentPart, ...]
    id: str | None = Field(default=None, min_length=1, max_length=256)
    status: _EchoedItemStatus | None = None


class _ReasoningSummaryPart(_WireModel):
    """One display-only summary part replayed inside a reasoning input item.

    Attributes:
        type: Fixed discriminator 'summary_text'.
        text: Text carried by this part.
    """

    type: Literal["summary_text"]
    text: str


class _ReasoningTextPart(_WireModel):
    """One display-only reasoning text part replayed inside a reasoning item.

    Attributes:
        type: Fixed discriminator 'reasoning_text'.
        text: Text carried by this part.
    """

    type: Literal["reasoning_text"]
    text: str


class _ResponseReasoningItem(_WireModel):
    """One opaque reasoning item a stateless caller replays with its input.

    Attributes:
        type: Required reasoning-item discriminator.
        id: Optional nonempty provider item handle, at most 256 characters. The encrypted
            payload can be replayed without it.
        encrypted_content: Optional nonempty opaque payload; native routes may resolve the id alone.
        summary: Display-only summary parts, empty by default and dropped from provider history.
        content: Optional display-only reasoning parts; explicit null is accepted and dropped.
        status: Optional echoed lifecycle marker, validated and dropped.
    """

    type: Literal["reasoning"]
    id: str | None = Field(default=None, min_length=1, max_length=256)
    encrypted_content: str | None = Field(default=None, min_length=1)
    summary: tuple[_ReasoningSummaryPart, ...] = ()
    content: tuple[_ReasoningTextPart, ...] | None = None
    status: _EchoedItemStatus | None = None


class _ResponseFormat(_WireModel):
    """Supported Responses text format.

    ``json_object`` is the schema-free JSON mode, carried like the Chat
    ``response_format`` spelling; it takes no name or schema.

    Attributes:
        type: Required text, JSON-object, or JSON-schema discriminator.
        name: Optional nonempty name, required for structured output and at most 256 characters.
        description: Optional format instructions, at most 65,536 characters.
        schema_: Optional public schema object, required for structured output.
        strict: Whether strict output validation is requested, true by default.
    """

    type: Literal["text", "json_object", "json_schema"]
    name: str | None = Field(default=None, min_length=1, max_length=256)
    description: str | None = Field(default=None, max_length=_MAXIMUM_FORMAT_DESCRIPTION_CHARACTERS)
    schema_: JsonObject | None = Field(default=None, alias="schema")
    strict: bool = True

    @model_validator(mode="after")
    def _require_schema(self) -> _ResponseFormat:
        """Require named schema details only for structured output."""
        structured = self.type == "json_schema"
        if structured != (self.name is not None and self.schema_ is not None):
            raise ValueError("name and schema must match text.format.type")
        return self


class _ResponseText(_WireModel):
    """Responses text-output configuration.

    Attributes:
        format: Requested format for generated text.
        verbosity: Requested level of detail in generated text.
    """

    format: _ResponseFormat | None = None
    verbosity: Literal["low", "medium", "high"] | None = None


class _ResponseReasoning(_WireModel):
    """Responses reasoning controls accepted at the public boundary.

    The deprecated ``generate_summary`` alias is normalized to the current
    ``summary`` field before route capability shaping.

    Attributes:
        effort: Reasoning effort selected by the caller.
        context: Context attached to this replay.
        generate_summary: Alternate spelling for reasoning summary generation.
        summary: Summary detail requested for the reasoning item.
    """

    effort: ReasoningEffort | None = None
    context: Literal["auto", "current_turn", "all_turns"] | None = None
    generate_summary: Literal["auto", "concise", "detailed"] | None = None
    summary: Literal["auto", "concise", "detailed"] | None = None

    @model_validator(mode="after")
    def _require_matching_summary_aliases(self) -> _ResponseReasoning:
        """Reject two aliases that request different summary behavior."""
        if (
            self.generate_summary is not None
            and self.summary is not None
            and self.generate_summary != self.summary
        ):
            raise ValueError("reasoning summary and generate_summary must match")
        return self


class _AdditionalToolsItem(_WireModel):
    """Codex-native input item shipping tool definitions in the input stream.

    The nested tool tree (namespaces containing custom and function tools)
    has no cross-wire representation, so validation is deliberately shallow
    and the raw item forwards byte-for-byte on native Responses rungs only
    (captured live from Codex 0.151.0 and accepted by the provider with a
    plain API key, 2026-08-29). ``tools`` may be EMPTY: Codex's Apps
    integration ships the item with ``tools: []`` when the connected app
    exposes no tools (observed 2026-09-07 after an app reconnect), and the
    provider accepts that shape; requiring one entry turned every such turn
    into a 400 that no other wire produces.

    Attributes:
        type: Fixed discriminator 'additional_tools'.
        id: Identifier carried on the provider item. Minimum length 1, maximum length 256.
        role: Participant that contributed this message. Maximum length 64.
        tools: Definitions of tools available to the assistant.
    """

    type: Literal["additional_tools"]
    id: str | None = Field(default=None, min_length=1, max_length=256)
    role: str | None = Field(default=None, max_length=64)
    tools: tuple[JsonValue, ...]


_ResponsesOutputItem = Annotated[
    _ResponseFunctionCall
    | _ResponseFunctionOutput
    | _ResponseReasoningItem
    | _AdditionalToolsItem
    | _CustomToolCall
    | _CustomToolCallOutput
    | _extra_items.HostedToolItemEcho
    | _extra_items.AgentMessageItem
    | _extra_items.CompactionTriggerItem
    | _extra_items.ContextCompactionItem
    | _extra_items.ConfigurationUpdateItem
    | _extra_items.ItemReferenceItem,
    Field(discriminator="type"),
]
_ResponsesInputItem = _ResponseMessage | _ResponsesOutputItem


class _ResponsesRequest(_WireModel):
    """Closed gateway Responses request profile.

    Attributes:
        top_logprobs: Optional strict integer from zero through twenty for alternative tokens.
        truncation: Optional context policy, accepted only as disabled; no input is dropped.
        max_tool_calls: Optional strict non-negative integer bounding built-in (provider- or
            gateway-run) tool calls per response (0 allows none, at most 2**31 - 1); null is absent.
        model: Public model alias supplied by the caller, 1 to 256 characters.
        input: Prompt text or ordered conversation items.
        instructions: Instructions applied before the supplied input.
        previous_response_id: Provider response to continue from. Minimum length 1, maximum length
            256.
        store: Whether to retain this response for continuation.
        include: Additional output fields requested by the client.
        tools: Definitions of tools available to the assistant. Empty by default.
        tool_choice: Constraint on the tool the model may invoke.
        parallel_tool_calls: Whether the model may issue multiple calls together.
        max_output_tokens: Upper bound on generated tokens. Above 0.
        temperature: Sampling temperature requested by the caller. At least 0, at most 2.
        top_p: Probability mass retained for nucleus sampling. At least 0, at most 1.
        top_k: Number of candidates retained before sampling. At least 0.
        reasoning: Reasoning data or generation controls for this request.
        text: Output format and verbosity controls.
        prompt_cache_options: Options governing prompt cache usage.
        stream: Whether to deliver incremental output. Defaults to False.
        client_metadata: Client metadata retained on the native wire.
        metadata: Request metadata supplied by the caller. Empty by default.
        safety_identifier: Opaque caller identifier for provider safety attribution. Maximum length
            1024.
        user: End-user identifier supplied by the caller. Maximum length 1024.
        prompt_cache_key: Key supplied to group provider prompt-cache entries. Maximum length 1024.
        service_tier: Requested processing and billing tier.
        provider: Caller preferences for upstream routing.
        gateway: Provider processing tier, forwarded only on BYOK OpenAI-family rungs.
    """

    model: str = Field(min_length=1, max_length=256)
    input: str | tuple[_ResponsesInputItem, ...]
    instructions: str | None = None
    previous_response_id: str | None = Field(default=None, min_length=1, max_length=256)
    store: bool | None = None
    include: tuple[str, ...] | None = None
    tools: tuple[_ResponseTool | NativeResponseTool, ...] = ()
    tool_choice: JsonValue = None
    parallel_tool_calls: bool | None = None
    max_tool_calls: StrictInt | None = Field(default=None, ge=0, le=2_147_483_647)
    max_output_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    top_k: int | None = Field(default=None, ge=0)
    top_logprobs: StrictInt | None = Field(default=None, ge=0, le=20)
    reasoning: _ResponseReasoning | None = None
    text: _ResponseText | None = None
    truncation: str | None = Field(default=None, max_length=64)

    @field_validator("truncation")
    @classmethod
    def _require_no_truncation(cls, value: str | None) -> str | None:
        """Accept the truncation selector only as already satisfied."""
        if value is not None and value != "disabled":
            raise ValueError("supported only as 'disabled': this gateway never truncates context")
        return value

    prompt_cache_options: ResponsesPromptCacheOptions | None = None
    stream: bool = False
    client_metadata: JsonObject | None = None
    metadata: JsonObject = Field(default_factory=dict)
    # Direct OpenAI attempts can forward the explicit safety identifier.
    safety_identifier: str | None = Field(default=None, max_length=1024)
    user: str | None = Field(default=None, max_length=1024)
    prompt_cache_key: str | None = Field(default=None, max_length=1024)
    service_tier: ServiceTier | None = None
    provider: ProviderRoutingPreferences | None = None
    gateway: GatewayRequestPolicy | None = None
