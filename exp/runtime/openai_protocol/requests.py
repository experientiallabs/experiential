"""Decode Chat Completions and Responses into canonical serving requests."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, cast

from pydantic import Field, JsonValue, ValidationError, field_validator

from exp.common.core.artifacts import ContractModel, JsonObject
from exp.common.models.model import ToolCall
from exp.runtime.gateway.contracts import (
    EncryptedReasoningBlock,
    ExposedReasoningContentBlock,
    GatewayApiSurface,
    GatewayMessage,
    GatewayProviderNativeTool,
    GatewayRequest,
    GatewayToolDefinition,
    SealedReasoningContentBlock,
)
from exp.runtime.gateway.embeddings_contracts import (
    EmbeddingInputs,
    EmbeddingsRequest,
    EmbeddingTokenIds,
)
from exp.runtime.gateway.reasoning_carrier import (
    parse_reasoning_content_carrier,
    scheme_for_carrier,
)
from exp.runtime.gateway.sampling_extras import SAMPLING_EXTRA_FIELDS, sampling_extras_of
from exp.runtime.models.providers.openrouter_routing import ProviderRoutingPreferences
from exp.runtime.openai_protocol.cache_control import (
    drop_opencode_cache_control,
    restore_chat_cache_control,
    restore_chat_tool_cache_control,
)
from exp.runtime.openai_protocol.client_field_repairs import (
    chat_output_cap,
    repair_chat,
    repair_responses,
)
from exp.runtime.openai_protocol.custom_tool_wire import (
    ChatCustomToolCall,
)
from exp.runtime.openai_protocol.custom_tools import (
    chat_custom_call_messages,
    chat_custom_declaration,
    chat_custom_output_message,
    custom_turn_cache_disclosures,
    expand_chat_custom_calls,
)
from exp.runtime.openai_protocol.enable_thinking import (
    CHAT_TEMPLATE_PRESERVE_THINKING_IGNORED,
    translate_enable_thinking,
)
from exp.runtime.openai_protocol.errors import (
    invalid_field,
    unsupported_field,
    validated_operation_headers,
)
from exp.runtime.openai_protocol.history_documents import trim_history_documents
from exp.runtime.openai_protocol.history_media import degrade_chat_media, degrade_responses_media
from exp.runtime.openai_protocol.litellm_carriers import litellm_carrier_disclosures
from exp.runtime.openai_protocol.manifest import (
    CHAT_MANIFEST,
    EMBEDDINGS_MANIFEST,
    RESPONSES_MANIFEST,
    responses_include_options,
    validate_manifest,
)
from exp.runtime.openai_protocol.media_parts import message_content
from exp.runtime.openai_protocol.nullable_params import (
    CHAT_NULL_AS_ABSENT,
    RESPONSES_NULL_AS_ABSENT,
    drop_null_defaults,
)
from exp.runtime.openai_protocol.official_schema import (
    CHAT_OFFICIAL,
    EMBEDDINGS_OFFICIAL,
    RESPONSES_OFFICIAL,
    stream_requested,
    streaming_branch,
    validate_official,
    validate_wire,
)
from exp.runtime.openai_protocol.prompt_cache_controls import (
    extract_prompt_cache_breakpoints,
    prompt_cache_fields,
    restore_responses_breakpoints,
)
from exp.runtime.openai_protocol.prompt_cache_key_alias import fold_prompt_cache_key_alias
from exp.runtime.openai_protocol.reasoning_replay import (
    ReplayedReasoningTooLong,
    fold_replayed_reasoning,
    replayed_reasoning_disclosures,
)
from exp.runtime.openai_protocol.responses_input import (
    NATIVE_INPUT_ITEMS,
    ReplayedFunctionCall,
    ReplayedFunctionOutput,
    ReplayedInput,
    ReplayedMessage,
    ReplayedNativeItem,
    ReplayedReasoning,
    dropped_native_breakpoints,
    native_input_role,
    responses_input_messages,
)
from exp.runtime.openai_protocol.responses_probe import (
    official_responses_probe,
    require_responses_input,
    require_responses_text_spelling,
)
from exp.runtime.openai_protocol.responses_thinking import translate_responses_thinking
from exp.runtime.openai_protocol.structured_text import (
    chat_json_object_output,
    chat_structured_text,
    responses_json_object_output,
    responses_structured_text,
)
from exp.runtime.openai_protocol.tool_argument_repairs import replayed_tool_arguments
from exp.runtime.openai_protocol.tool_call_extra_content import thought_signature
from exp.runtime.openai_protocol.tool_choice import chat_tool_choice, responses_tool_choice
from exp.runtime.openai_protocol.tool_search import chat_tool_search, responses_tool_search
from exp.runtime.openai_protocol.validation_errors import validation_protocol_error
from exp.runtime.openai_protocol.vendor_private_fields import drop_vendor_private_fields
from exp.runtime.openai_protocol.web_search import (
    chat_web_search,
    responses_web_search,
    split_online_suffix,
)
from exp.runtime.openai_protocol.wire_models import (
    _AssistantToolCall,
    _ChatRequest,
    _ChatTool,
    _FunctionCall,
    _Message,
    _ResponseFunctionCall,
    _ResponseMessage,
    _ResponseReasoningItem,
    _ResponsesInputItem,
    _ResponsesRequest,
    _ResponseTool,
    _WireModel,
)


class _EmbeddingsRequest(_WireModel):
    """Closed OpenAI embeddings profile with text and pre-tokenized inputs.

    Attributes:
        model: Public model alias requested by the caller.
        input: One text/token input or a homogeneous batch of either form.
        dimensions: Optional positive vector width requested from the provider.
        encoding_format: Optional float or base64 response encoding.
        user: Optional gateway-only attribution, at most 1,024 characters.
        stream: Literal false convenience, validated and omitted upstream.
    """

    model: str = Field(min_length=1, max_length=256)
    input: str | EmbeddingTokenIds | EmbeddingInputs
    dimensions: int | None = Field(default=None, gt=0)
    encoding_format: Literal["float", "base64"] | None = None
    user: str | None = Field(default=None, max_length=1024)
    stream: Literal[False] = False

    @field_validator("stream", mode="before")
    @classmethod
    def _require_nonstreaming(cls, value: JsonValue) -> Literal[False]:
        """Accept only literal false, without coercing zero or string values."""
        if value is not False:
            raise ValueError("embeddings do not stream; omit stream or set it to false")
        return False

    @field_validator("input")
    @classmethod
    def _require_nonempty_input(
        cls, value: str | EmbeddingTokenIds | EmbeddingInputs
    ) -> str | EmbeddingTokenIds | EmbeddingInputs:
        """Reject empty texts or batches without treating token ID zero as empty."""
        if isinstance(value, str):
            if not value:
                raise ValueError("input must not be an empty string")
            return value
        if not value:
            raise ValueError("input must not be an empty array")
        if any(not item for item in value if not isinstance(item, int)):
            raise ValueError("input array must not contain empty inputs")
        return value

    def batch_inputs(self) -> EmbeddingInputs:
        """Normalize one string or flat token sequence to one logical batch item."""
        if isinstance(self.input, str):
            return (self.input,)
        if isinstance(self.input[0], int):
            # The validated union is homogeneous; a flat sequence contains only token IDs.
            return (cast(EmbeddingTokenIds, self.input),)
        return cast(EmbeddingInputs, self.input)


_TEXT_PART_TYPES = frozenset({"text", "input_text", "output_text"})


class DecodedGatewayRequest(ContractModel):
    """Public alias plus its canonical provider-neutral request."""

    alias: str = Field(min_length=1, max_length=256)
    request: GatewayRequest
    developer_messages_param: str | None = None


class DecodedEmbeddingsRequest(ContractModel):
    """Public alias plus its canonical embeddings request.

    Distinct from :class:`DecodedGatewayRequest` because the embeddings surface
    carries its own message-less, non-streaming request contract.
    """

    alias: str = Field(min_length=1, max_length=256)
    request: EmbeddingsRequest


_CHAT_MESSAGE_EXTENSION_KEYS = frozenset(
    {
        "reasoning_content",
        "reasoning",
        "reasoning_details",
        "provider_specific_fields",
        "thinking_blocks",
        "reasoning_items",
        "images",
    }
)
"""Message keys the strict wire model owns; hidden from official validation.

``reasoning_content`` is the authenticated Chat extension and ``reasoning`` /
``reasoning_details`` are OpenRouter's replayed-reasoning fields (folded by
``reasoning_replay``); the other four are LiteLLM's message-dump keys, which
``_Message`` validates and drops (``provider_specific_fields``,
``thinking_blocks`` and ``reasoning_items``, each disclosed when populated) or
admits only empty (``images``).
"""


def _without_chat_message_extensions(payload: JsonObject) -> JsonObject:
    """Hide the wire-model-owned message keys from official OpenAI validation."""
    raw_messages = payload.get("messages")
    if not isinstance(raw_messages, list):
        return payload
    changed = False
    messages: list[JsonValue] = []
    for raw_message in raw_messages:
        if isinstance(raw_message, dict) and _CHAT_MESSAGE_EXTENSION_KEYS & raw_message.keys():
            messages.append(
                {
                    key: value
                    for key, value in raw_message.items()
                    if key not in _CHAT_MESSAGE_EXTENSION_KEYS
                }
            )
            changed = True
        else:
            messages.append(raw_message)
    return {**payload, "messages": messages} if changed else payload


def decode_chat(
    payload: JsonObject,
    *,
    idempotency_key: str | None = None,
    client_request_id: str | None = None,
) -> DecodedGatewayRequest:
    """Decode one Chat Completions body without silently dropping fields.

    OpenCode may attach ``cache_control`` to Chat messages, text parts and function definitions.
    Supported ephemeral forms are validated outside official OpenAI
    validation and retained on canonical cache carriers for adapters that support them. Unknown
    keys on messages, their tool calls and content parts are dropped with disclosure
    (:mod:`exp.runtime.openai_protocol.unknown_message_fields`); every other unknown nested
    field stays rejected. The Vercel AI SDK's camelCase ``promptCacheKey`` is folded onto
    ``prompt_cache_key`` first, so it decodes as the documented wire field.
    Underscore-prefixed top-level fields are private to an intermediate hop
    rather than gateway controls, so they are dropped with disclosure instead
    of rejected.

    Args:
        payload: Parsed JSON request body.
        idempotency_key: Optional standard caller operation identity.
        client_request_id: Optional gateway client request identity.

    Returns:
        Public alias and lossless canonical gateway request.

    Raises:
        OpenAIProtocolError: The body is invalid, unknown, or unsupported.
    """
    payload, alias_disclosures = fold_prompt_cache_key_alias(
        drop_null_defaults(payload, CHAT_NULL_AS_ABSENT)
    )
    payload, vendor_private_disclosures = drop_vendor_private_fields(payload)
    payload, alias_disclosures = repair_chat(payload, alias_disclosures)
    payload, media_disclosures = degrade_chat_media(payload)
    breakpoints = extract_prompt_cache_breakpoints(payload, container="messages")
    payload = cache_payload = breakpoints.marked  # Breakpoints ride the cache_control path.
    payload = drop_opencode_cache_control(payload)
    validate_manifest(payload, CHAT_MANIFEST)
    # The installed SDK's effort literal lags the newest provider tier
    # ("ultra"), so the strict wire model owns reasoning validation.
    validate_official(
        streaming_branch(CHAT_OFFICIAL, payload),
        _without_chat_message_extensions(payload),
        extension_fields={
            "top_k",
            *SAMPLING_EXTRA_FIELDS,
            "reasoning_effort",
            "enable_thinking",
            "thinking_budget",
            "max_output_tokens",
            "provider",
            "gateway",
            "plugins",
        },
    )
    request = validate_wire(_ChatRequest, payload)
    cache = prompt_cache_fields(breakpoints, request.prompt_cache_options)
    alias, online_suffix = split_online_suffix(request.model)
    idempotency_key, client_request_id = validated_operation_headers(
        idempotency_key, client_request_id
    )
    maximum, maximum_parameter, cap_disclosures = chat_output_cap(
        request.max_completion_tokens, request.max_tokens, request.max_output_tokens
    )
    stop = (
        ()
        if request.stop is None
        else (request.stop,)
        if isinstance(request.stop, str)
        else request.stop
    )
    thinking = translate_enable_thinking(request, alias_disclosures)
    raw_chat_tools = payload.get("tools")
    chat_native_tools = tuple(
        GatewayProviderNativeTool(
            index=index,
            tool=chat_custom_declaration(tool.custom)
            if tool.custom is not None
            else cast("JsonObject", raw_chat_tools[index]),
        )
        for index, tool in enumerate(request.tools)
        if tool.type != "function" and isinstance(raw_chat_tools, list)
    )
    messages, cache_disclosures = restore_chat_cache_control(
        _messages(request.messages, "messages"), cache_payload
    )
    messages = expand_chat_custom_calls(request.messages, messages)
    messages, document_disclosures = trim_history_documents(messages)
    try:
        canonical = GatewayRequest(
            surface=GatewayApiSurface.CHAT_COMPLETIONS,
            messages=messages,
            tools=restore_chat_tool_cache_control(
                tuple(_chat_tool(tool) for tool in request.tools if tool.type == "function"),
                cache_payload,
            ),
            provider_native_tools=chat_native_tools,
            tool_search=chat_tool_search(chat_native_tools),
            tool_choice=chat_tool_choice(request.tool_choice, native_tools=chat_native_tools),
            parallel_tool_calls=request.parallel_tool_calls,
            structured_text=chat_structured_text(request.response_format),
            json_object_output=chat_json_object_output(request.response_format),
            ignored_parameters=(
                *alias_disclosures,
                *media_disclosures,
                *document_disclosures,
                *cap_disclosures,
                *breakpoints.disclosures,
                *vendor_private_disclosures,
                *cache_disclosures,
                *custom_turn_cache_disclosures(cache_payload.get("messages")),
                *thinking.disclosures,
                *(
                    (CHAT_TEMPLATE_PRESERVE_THINKING_IGNORED,)
                    if request.chat_template_kwargs is not None
                    and request.chat_template_kwargs.preserve_thinking is not None
                    else ()
                ),
                *replayed_reasoning_disclosures(request.messages),
                *litellm_carrier_disclosures(request.messages, "messages"),
            ),
            zdr_requested=request.provider is not None and request.provider.demands_zdr,
            provider_preferences=_provider_preferences(payload, request.provider),
            gateway=request.gateway,
            web_search=chat_web_search(
                options=request.web_search_options,
                plugins=request.plugins,
                online_suffix=online_suffix,
            ),
            maximum_output_tokens=maximum,
            maximum_output_tokens_parameter=maximum_parameter,
            thinking_budget=request.thinking_budget,
            provider_thinking_config=thinking.thinking_config,
            stop=stop,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            frequency_penalty=request.frequency_penalty,
            presence_penalty=request.presence_penalty,
            sampling_extras=sampling_extras_of(request),
            logprobs=request.logprobs,
            top_logprobs=request.top_logprobs,
            reasoning_effort=thinking.reasoning_effort,
            reasoning_effort_parameter=thinking.effort_parameter,
            thinking_default_enable=thinking.thinking_default_enable,
            stream=request.stream,
            include_usage=(
                request.stream_options is not None and request.stream_options.include_usage
            ),
            metadata=request.metadata,
            safety_identifier=request.safety_identifier,
            user=request.user,
            prompt_cache_key=request.prompt_cache_key,
            prompt_cache_mode=cache.mode,
            prompt_cache_breakpoints=cache.breakpoints,
            service_tier=request.service_tier,
            text_verbosity=request.verbosity,
            idempotency_key=idempotency_key,
            client_request_id=client_request_id,
        )
    except ValidationError as exc:
        raise validation_protocol_error(exc) from exc
    return DecodedGatewayRequest(alias=alias, request=canonical)


def decode_embeddings(payload: JsonObject) -> DecodedEmbeddingsRequest:
    """Decode one Embeddings body into the canonical embeddings surface.

    The embeddings surface has no idempotency protocol yet: keyed replay is a
    future add, so an inbound ``Idempotency-Key`` header is ignored upstream
    rather than keying this decode (which therefore takes no header arguments).

    Args:
        payload: Parsed JSON request body.

    Returns:
        Public alias and canonical embeddings request.

    Raises:
        OpenAIProtocolError: The body is invalid, unknown, or unsupported.
    """
    validate_manifest(payload, EMBEDDINGS_MANIFEST)
    if stream_requested(payload):
        raise unsupported_field("stream")
    validate_official(EMBEDDINGS_OFFICIAL, payload, extension_fields={"stream"})
    request = validate_wire(_EmbeddingsRequest, payload)
    try:
        canonical = EmbeddingsRequest(
            inputs=request.batch_inputs(),
            dimensions=request.dimensions,
            encoding_format=request.encoding_format,
            user=request.user,
        )
    except ValidationError as exc:
        raise validation_protocol_error(exc) from exc
    return DecodedEmbeddingsRequest(alias=request.model, request=canonical)


def decode_responses(
    payload: JsonObject,
    *,
    idempotency_key: str | None = None,
    client_request_id: str | None = None,
) -> DecodedGatewayRequest:
    """Decode one Responses body into the distinct canonical surface.

    Args:
        payload: Parsed JSON request body.
        idempotency_key: Optional standard caller operation identity.
        client_request_id: Optional gateway client request identity.

    Returns:
        Public alias and lossless canonical gateway request.

    Raises:
        OpenAIProtocolError: The body is invalid, unknown, or unsupported.
    """
    payload, alias_disclosures = repair_responses(
        *fold_prompt_cache_key_alias(drop_null_defaults(payload, RESPONSES_NULL_AS_ABSENT))
    )
    payload, thinking_disclosures, thinking_default_enable = translate_responses_thinking(payload)
    payload, media_disclosures = degrade_responses_media(payload)
    breakpoints = extract_prompt_cache_breakpoints(payload, container="input")
    payload = breakpoints.payload
    validate_manifest(payload, RESPONSES_MANIFEST)
    # The installed SDK's effort literal lags the newest provider tier
    # ("ultra"), so the strict wire model owns reasoning validation.
    request = validate_wire(_ResponsesRequest, payload)
    cache = prompt_cache_fields(breakpoints, request.prompt_cache_options)
    alias, online_suffix = split_online_suffix(request.model)
    require_responses_input(request)
    if not isinstance(request.input, str):
        for item_index, item in enumerate(request.input):
            if isinstance(item, _ResponseMessage):
                require_responses_text_spelling(item_index, item)
    official_probe = official_responses_probe(payload)
    validate_official(
        streaming_branch(RESPONSES_OFFICIAL, official_probe),
        official_probe,
        extension_fields={"top_k", "reasoning", "client_metadata", "provider", "gateway"},
    )
    (
        include_encrypted_reasoning,
        include_output_text_logprobs,
        include_web_search_sources,
    ) = responses_include_options(request.include)
    idempotency_key, client_request_id = validated_operation_headers(
        idempotency_key, client_request_id
    )
    raw_input = payload.get("input")
    raw_tools = payload.get("tools")
    function_tools: list[GatewayToolDefinition] = []
    native_tools: list[GatewayProviderNativeTool] = []
    for tool_index, declared in enumerate(request.tools):
        if isinstance(declared, _ResponseTool):
            function_tools.append(_response_tool(declared))
        else:
            # The raw caller declaration, not the re-serialized wire model,
            # so the native rung receives it byte-for-byte at its position.
            assert isinstance(raw_tools, list)
            native_tools.append(
                GatewayProviderNativeTool(
                    index=tool_index,
                    tool=cast("JsonObject", raw_tools[tool_index]),
                )
            )
    replayed_items = cast("list[JsonObject]", raw_input) if isinstance(raw_input, list) else ()
    marked = breakpoints.marked.get("input") if breakpoints.present else None
    cache_disclosures: list[str] = []
    try:
        messages = list(
            _response_input_messages(
                request.input,
                raw_items=replayed_items,
                marked_items=cast("list[JsonObject]", marked) if isinstance(marked, list) else (),
                cache_disclosures=cache_disclosures,
            )
        )
    except ValidationError as exc:
        # History reconstruction can expose errors across input items, such
        # as duplicate call_ids in one assistant segment. Return a caller error.
        detail = exc.errors(include_url=False)[0]
        raise invalid_field(
            "input",
            "Invalid value for 'input': " + detail["msg"].removeprefix("Value error, ") + ".",
        ) from exc
    if request.instructions is not None:
        guidance = GatewayMessage(
            role="developer", content=request.instructions, responses_instructions=True
        )
        messages.insert(0, guidance)
    trimmed, document_disclosures = trim_history_documents(tuple(messages))
    response_messages = (
        ()
        if isinstance(request.input, str)
        else tuple(item for item in request.input if isinstance(item, _ResponseMessage))
    )
    try:
        canonical = GatewayRequest(
            surface=GatewayApiSurface.RESPONSES,
            messages=trimmed,
            tools=tuple(function_tools),
            provider_native_tools=tuple(native_tools),
            web_search=responses_web_search(native_tools, online_suffix=online_suffix),
            tool_search=responses_tool_search(native_tools),
            tool_choice=responses_tool_choice(request.tool_choice, native_tools=native_tools),
            parallel_tool_calls=request.parallel_tool_calls,
            max_tool_calls=request.max_tool_calls,
            structured_text=responses_structured_text(request.text),
            json_object_output=responses_json_object_output(request.text),
            ignored_parameters=(
                *alias_disclosures,
                *thinking_disclosures,
                *media_disclosures,
                *document_disclosures,
                *breakpoints.disclosures,
                *cache_disclosures,
                *replayed_reasoning_disclosures(response_messages),
                *litellm_carrier_disclosures(response_messages, "input"),
            ),
            zdr_requested=request.provider is not None and request.provider.demands_zdr,
            provider_preferences=_provider_preferences(payload, request.provider),
            gateway=request.gateway,
            maximum_output_tokens=request.max_output_tokens,
            maximum_output_tokens_parameter=(
                "max_output_tokens" if request.max_output_tokens is not None else None
            ),
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            logprobs=None,
            top_logprobs=request.top_logprobs,
            include_output_text_logprobs=include_output_text_logprobs,
            include_web_search_sources=include_web_search_sources,
            reasoning_effort=(request.reasoning.effort if request.reasoning is not None else None),
            thinking_default_enable=thinking_default_enable,
            reasoning_context=(
                request.reasoning.context if request.reasoning is not None else None
            ),
            reasoning_summary=(
                request.reasoning.summary or request.reasoning.generate_summary
                if request.reasoning is not None
                else None
            ),
            reasoning_summary_parameters=(
                tuple(
                    path
                    for path, value in (
                        ("reasoning.generate_summary", request.reasoning.generate_summary),
                        ("reasoning.summary", request.reasoning.summary),
                    )
                    if value is not None
                )
                if request.reasoning is not None
                else ()
            ),
            text_verbosity=(request.text.verbosity if request.text is not None else None),
            client_metadata=request.client_metadata,
            response_store=request.store,
            include_encrypted_reasoning=include_encrypted_reasoning,
            stream=request.stream,
            previous_response_id=request.previous_response_id,
            metadata=request.metadata,
            safety_identifier=request.safety_identifier,
            user=request.user,
            prompt_cache_key=request.prompt_cache_key,
            # The provider defaults ("implicit", "30m") are already satisfied.
            prompt_cache_ttl=cache.ttl,
            prompt_cache_mode=cache.mode,
            prompt_cache_breakpoints=cache.breakpoints,
            service_tier=request.service_tier,
            idempotency_key=idempotency_key,
            client_request_id=client_request_id,
        )
    except ValidationError as exc:
        error = validation_protocol_error(exc)
        if error.detail.param == "messages":
            # The canonical transcript is empty: every input item was
            # consumed without a turn (``input: []`` beside a
            # previous_response_id). Name the field the caller sent.
            raise invalid_field(
                "input",
                "Invalid value for 'input': a continuation needs at least one new input "
                "item; resend the turn you want answered.",
            ) from exc
        raise error from exc
    developer_messages_param = None
    if request.instructions is not None:
        developer_messages_param = "instructions"
    elif not isinstance(request.input, str):
        developer_index = next(
            (
                index
                for index, item in enumerate(request.input)
                if isinstance(item, _ResponseMessage) and item.role == "developer"
            ),
            None,
        )
        if developer_index is not None:
            developer_messages_param = f"input.{developer_index}.role"
    return DecodedGatewayRequest(
        alias=alias, request=canonical, developer_messages_param=developer_messages_param
    )


def _provider_preferences(
    payload: JsonObject, preferences: ProviderRoutingPreferences | None
) -> JsonObject | None:
    """The caller's validated ``provider`` object as sent, or None when absent."""
    if preferences is None:
        return None
    raw = payload.get("provider")
    return dict(raw) if isinstance(raw, dict) else None


def _messages(messages: tuple[_Message, ...], prefix: str) -> tuple[GatewayMessage, ...]:
    """Convert ordered wire messages while retaining raw assistant arguments."""
    converted: list[GatewayMessage] = []
    custom_call_ids: set[str] = set()
    for message_index, message in enumerate(messages):
        calls = tuple(
            _tool_call(call)
            for call in message.history_tool_calls
            if not isinstance(call, ChatCustomToolCall)
        )
        custom_calls = tuple(
            call for call in message.history_tool_calls if isinstance(call, ChatCustomToolCall)
        )
        custom_call_ids.update(call.id for call in custom_calls)
        provider_reasoning: tuple[
            SealedReasoningContentBlock | ExposedReasoningContentBlock, ...
        ] = ()
        try:
            folded = fold_replayed_reasoning(
                reasoning_content=message.reasoning_content,
                reasoning=message.reasoning,
                reasoning_details=message.reasoning_details,
            )
        except ReplayedReasoningTooLong as exc:
            param = f"{prefix}.{message_index}.reasoning_details"
            raise invalid_field(
                param,
                f"'{param}' plaintext reasoning exceeds 8,388,608 characters. "
                "Shorten the replayed reasoning_details and retry.",
            ) from exc
        if folded.plaintext is not None:
            param = f"{prefix}.{message_index}.{folded.source_field}"
            # The scheme is fixed by the carrier's own opaque prefix. A known
            # prefix MUST parse as that provider's carrier. Text under no known
            # prefix is the plaintext an exposure-gated rung itself returned on
            # an assistant turn (Tencent/DeepSeek), or the plaintext OpenRouter
            # handed the caller: it decodes as caller-owned history and route
            # admission decides which rungs may carry it.
            scheme = scheme_for_carrier(folded.plaintext)
            if scheme is None:
                # Plaintext reasoning is caller-owned history on ANY assistant
                # turn, tool-call turns included: AI-SDK clients re-serialize a
                # reasoning part onto the same assistant message as its tool
                # calls, and exposure-gated providers themselves emit
                # reasoning_content on tool turns. The field is baked into the
                # transcript, so rejecting it wedges every session that ever
                # touched a reasoning-exposed model (the sealed-carrier bond
                # applies only to text presented AS a gateway-issued carrier,
                # which keeps its strict path below).
                try:
                    provider_reasoning = (ExposedReasoningContentBlock(content=folded.plaintext),)
                except ValidationError as exc:
                    raise invalid_field(
                        param,
                        f"'{param}' plaintext reasoning exceeds 8,388,608 characters. "
                        f"Shorten the replayed {folded.source_field} and retry.",
                    ) from exc
            else:
                try:
                    provider_reasoning = (
                        parse_reasoning_content_carrier(folded.plaintext, scheme=scheme),
                    )
                except ValueError as exc:
                    raise invalid_field(
                        param, f"'{param}' must be a gateway-issued carrier."
                    ) from exc
        content, content_parts = message_content(
            message.content, f"{prefix}.{message_index}.content"
        )
        if custom_calls and content is None and not calls and not provider_reasoning:
            # A turn of custom calls alone starts with its first native history
            # item; ``expand_chat_custom_calls`` appends the rest after cache
            # restoration, which maps wire messages one to one.
            converted.append(chat_custom_call_messages(custom_calls[:1])[0])
            continue
        if content is None and not calls and not provider_reasoning:
            # A null or omitted ``content`` (Go clients drop an empty tool
            # result under ``omitempty``) leaves the message empty. Name the
            # field here: the canonical message refuses it in its own
            # validator, which escaped decode as an unclassified 500.
            param = f"{prefix}.{message_index}.content"
            raise invalid_field(
                param,
                f"Invalid value for '{param}': a {message.role} message needs content. "
                "Send a string (it may be empty) or an array of content parts.",
            )
        converted.append(
            GatewayMessage(
                role=message.role,
                content=content,
                content_parts=content_parts,
                tool_call_id=message.tool_call_id,
                tool_calls=calls,
                provider_tool_name=message.name,
                provider_reasoning=provider_reasoning,
                # An empty object is the common LiteLLM stamp and carries
                # nothing to disclose; only a populated one is a dropped field.
                provider_specific_fields=message.provider_specific_fields or None,
            )
        )
        if message.role == "tool" and message.tool_call_id in custom_call_ids:
            converted[-1] = chat_custom_output_message(
                converted[-1], f"{prefix}.{message_index}.content"
            )
    return tuple(converted)


def _tool_call(call: _AssistantToolCall) -> ToolCall:
    """Parse one replayed call, keeping its exact text; text naming no object gets a stand-in.

    Each rung's wire then takes the raw text or the stand-in (``history_tool_arguments``)."""
    # Some SDK stacks echo a zero-argument call as an empty string; the
    # canonical empty object mirrors the streaming completion seed, since no
    # provider wire accepts empty argument bytes.
    raw_arguments = call.function.arguments if call.function.arguments.strip() else "{}"
    arguments, treatment = replayed_tool_arguments(raw_arguments)
    return ToolCall(
        call_id=call.id,
        name=call.function.name,
        arguments=arguments,
        raw_arguments=raw_arguments,
        arguments_treatment=treatment,
        cache_control=(
            call.cache_control.model_dump(mode="json", exclude_none=True)
            if call.cache_control is not None
            else None
        ),
        provider_thought_signature=thought_signature(call.extra_content, call.thought_signature),
    )


def _chat_tool(tool: _ChatTool) -> GatewayToolDefinition:
    """Convert one Chat function tool without weakening strictness."""
    assert tool.function is not None  # the wire validator pairs type and body
    return GatewayToolDefinition.from_checked_parameters(
        name=tool.function.name,
        description=tool.function.description,
        parameters=tool.function.parameters,
        strict=tool.function.strict,
        defer_loading=tool.defer_loading,
    )


def _response_tool(tool: _ResponseTool) -> GatewayToolDefinition:
    """Convert one Responses function tool without weakening strictness."""
    return GatewayToolDefinition.from_checked_parameters(
        name=tool.name,
        description=tool.description,
        parameters=tool.parameters,
        strict=bool(tool.strict),
        defer_loading=tool.defer_loading,
    )


def _response_input_messages(
    value: str | tuple[_ResponsesInputItem, ...],
    *,
    raw_items: Sequence[JsonObject] = (),
    marked_items: Sequence[JsonObject] = (),
    cache_disclosures: list[str],
) -> tuple[GatewayMessage, ...]:
    """Validate replay details and reconstruct OpenAI or Fireworks history.

    ``marked_items`` carry text-block breakpoints as ``cache_control`` (see
    ``prompt_cache_controls``); restore disclosures land in ``cache_disclosures``.
    """
    if isinstance(value, str):
        return responses_input_messages(value)
    replayed: list[ReplayedInput] = []
    for index, item in enumerate(value):
        if isinstance(item, NATIVE_INPUT_ITEMS):
            if item.type == "compaction_trigger" and index != len(value) - 1:
                raise invalid_field(
                    f"input.{index}.type", "A 'compaction_trigger' must be the final input item."
                )
            # The raw caller item, not the re-serialized wire model, so the
            # native rung receives the item byte-for-byte.
            cache_disclosures.extend(
                dropped_native_breakpoints(index, raw_items[index], marked_items)
            )
            replayed.append(
                ReplayedNativeItem(index=index, role=native_input_role(item), item=raw_items[index])
            )
        elif isinstance(item, _ResponseReasoningItem):
            if item.encrypted_content is None:
                if item.id is None:
                    raise invalid_field(
                        f"input.{index}.id",
                        "A reasoning input item requires an id or encrypted_content.",
                    )
                # A store=true flow replays reasoning by item id alone (the
                # SDK marks encrypted_content optional); only the issuing
                # native Responses wire can resolve the id, so the item is
                # carried verbatim like a hosted-tool item and the provider
                # judges resolvability, rather than rejecting SDK-legal
                # input the provider itself may serve.
                replayed.append(
                    ReplayedNativeItem(index=index, role="assistant", item=raw_items[index])
                )
                continue
            # The carrier's own prefix names the scheme it was sealed under
            # (Fireworks or Hunyuan, the latter including every declared
            # ``reasoning_content_native`` origin); any other value is a native
            # provider's encrypted reasoning.
            scheme = scheme_for_carrier(item.encrypted_content)
            if scheme is not None:
                try:
                    block: EncryptedReasoningBlock | SealedReasoningContentBlock = (
                        parse_reasoning_content_carrier(item.encrypted_content, scheme=scheme)
                    )
                except ValueError as exc:
                    raise invalid_field(
                        f"input.{index}.encrypted_content",
                        "Responses encrypted_content must be a gateway-issued carrier.",
                    ) from exc
            else:
                block = EncryptedReasoningBlock(
                    id=item.id,
                    encrypted_content=item.encrypted_content,
                    output_index=index,
                    status=item.status,
                )
            try:
                visible = (
                    tuple(
                        ExposedReasoningContentBlock(content=part.text)
                        for part in item.summary
                        if part.text
                    )
                    if scheme is not None
                    else ()
                )
            except ValidationError as exc:
                raise invalid_field(
                    f"input.{index}.summary",
                    "Replayed reasoning summary exceeds 8,388,608 characters.",
                ) from exc
            replayed.append(ReplayedReasoning(index=index, block=block, visible=visible))
        elif isinstance(item, _ResponseMessage):
            converted = restore_responses_breakpoints(
                _messages((item,), f"input.{index}"), marked_items, index, cache_disclosures
            )
            if converted and item.role == "assistant":
                converted = (
                    converted[0].model_copy(
                        update={
                            "provider_item_id": item.id,
                            "provider_output_index": index if item.id is not None else None,
                            "provider_status": item.status,
                            "provider_phase": item.phase,
                        }
                    ),
                    *converted[1:],
                )
            replayed.append(ReplayedMessage(index=index, message=converted[0]))
        elif isinstance(item, _ResponseFunctionCall):
            wire_call = _AssistantToolCall(
                id=item.call_id,
                function=_FunctionCall(name=item.name, arguments=item.arguments),
                extra_content=item.extra_content,
            )
            replayed.append(
                ReplayedFunctionCall(
                    index=index,
                    call=_tool_call(wire_call).model_copy(
                        update={
                            "provider_item_id": item.id,
                            "provider_output_index": index,
                            "provider_status": item.status,
                            "provider_namespace": item.namespace,
                            "provider_caller": item.caller,
                        }
                    ),
                )
            )
        elif item.call_id is None:
            # A named output that answers no call (SDK 3.37 makes call_id
            # optional; Codex delivers thread messages and notifications
            # this way) has no canonical tool message, so it is carried
            # verbatim like the other provider-owned items.
            if item.name is None:
                raise invalid_field(
                    f"input.{index}.call_id",
                    "A function_call_output needs a call_id, or a name when it answers no call.",
                )
            replayed.append(ReplayedNativeItem(index=index, role="user", item=raw_items[index]))
        else:
            if isinstance(item.output, str):
                output_text, output_parts = item.output, ()
            else:
                # The SDK list form: text and image parts map onto the
                # canonical tool message (the tool-message contract carries
                # exactly those two kinds); any other kind is a named 400
                # because a tool result has no canonical carrier for it and
                # dropping it would misstate what the tool returned.
                output_text, output_parts = message_content(item.output, f"input.{index}.output")
                unsupported = next(
                    (part for part in output_parts if part.kind not in ("text", "image")),
                    None,
                )
                if unsupported is not None:
                    raise unsupported_field(
                        f"input.{index}.output",
                        message=(
                            "function_call_output.output supports text and image parts "
                            f"only; this list carries a {unsupported.kind!r} part."
                        ),
                    )
                output_text = output_text or ""
            replayed.append(
                ReplayedFunctionOutput(
                    index=index,
                    call_id=item.call_id,
                    output=output_text,
                    name=item.name,
                    namespace=item.namespace,
                    caller=item.caller,
                    content_parts=output_parts,
                )
            )
    return responses_input_messages(tuple(replayed))
