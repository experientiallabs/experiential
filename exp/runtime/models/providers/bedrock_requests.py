"""Native Bedrock Converse payload construction shared by both engines.

The blocking provider client (`bedrock.py`) and the gateway dialect builders
(`streaming_requests.py`) build the identical Converse request from this one
module, so the two callers cannot drift at the Bedrock wire boundary. This
module stays free of streaming imports on purpose: the shared dialect
builders import it without creating a cycle through the streaming stack.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Sequence
from typing import TYPE_CHECKING, cast

from exp.common.core.artifacts import JsonObject, JsonValue
from exp.common.models import CachePointPosition, ModelMessage, ModelRequest, ToolChoice
from exp.runtime.gateway.contracts import (
    TOOL_ERROR_TEXT_PREFIX,
    GatewayMessage,
    GatewayNamedToolChoice,
    GatewayRequest,
    GatewayToolDefinition,
)
from exp.runtime.gateway.json_object import JSON_OBJECT_SYSTEM_INSTRUCTION
from exp.runtime.gateway.surfaces import prompt_parameter
from exp.runtime.gateway.tool_contracts import GatewayAllowedToolsChoice, GatewayCustomToolChoice
from exp.runtime.models.providers.anthropic_tool_compat import anthropic_input_schema
from exp.runtime.models.providers.audios import reject_audio_part
from exp.runtime.models.providers.documents import bedrock_document_block
from exp.runtime.models.providers.errors import ProviderCapabilityError, ProviderParameterError
from exp.runtime.models.providers.images import bedrock_image_block
from exp.runtime.models.providers.instruction_turns import (
    fold_instruction_turns_after_the_leading_run,
)
from exp.runtime.models.providers.prompt_cache_options import cache_marker_spelling
from exp.runtime.models.providers.videos import bedrock_video_block
from exp.runtime.models.providers.wire_messages import (
    fold_tool_result_attachments,
    retained_cache_marked_blocks,
)

if TYPE_CHECKING:
    from exp.runtime.models.providers.base import GatewayWireProfile

BEDROCK_MAXIMUM_INLINE_MEDIA_BYTES = 25_000_000
"""Converse accepts inline media only while the whole request payload stays
under 25 MB. Per-file gateway ceilings do not bound the sum, so a request that
carries inline media is measured as the complete serialized body: media, text,
system prompts, tools, and output configuration together."""


def converse_request(
    model_id: str,
    request: ModelRequest | GatewayRequest,
    *,
    supports_temperature: bool = True,
    supports_top_p: bool = True,
    supports_top_k: bool = False,
    supports_logprobs: bool = False,
    stop_sequences: Sequence[str] = (),
    structured_output_name: str | None = None,
    structured_output_description: str | None = None,
    structured_output_schema: JsonObject | None = None,
    strict_tool_names: Collection[str] = (),
    json_object_instruction: str | None = None,
    cache_point_positions: Collection[CachePointPosition] | None = None,
) -> JsonObject:
    """Translate one EXP request into boto Converse keyword arguments.

    Args:
        model_id: Exact foundation-model or inference-profile ID sent as the
            boto ``modelId`` routing key.
        request: Typed EXP request.
        supports_temperature: Whether this exact deployment accepts temperature.
        supports_top_p: Whether this exact deployment accepts top-p sampling.
        supports_top_k: Whether this exact deployment accepts top-k sampling.
        supports_logprobs: Reserved response-projection capability flag.
        stop_sequences: Exact stop strings admitted for the selected route.
        structured_output_name: Optional name for a strict JSON output contract.
        structured_output_description: Optional description for that output contract.
        structured_output_schema: Strict JSON schema admitted for structured output.
        strict_tool_names: Tool definitions whose schemas Bedrock must enforce.
        json_object_instruction: Optional trailing system text requesting
            schema-free JSON output (Converse has no native JSON mode).
        cache_point_positions: Positions where this deployment accepts a
            ``cachePoint`` block; ``None`` keeps every checkpoint.

    Returns:
        Keyword arguments accepted by ``bedrock-runtime`` Converse.

    Raises:
        ValueError: A message cannot be represented without dropping tool context.
    """
    return {
        "modelId": model_id,
        **converse_body(
            request,
            supports_temperature=supports_temperature,
            supports_top_p=supports_top_p,
            supports_top_k=supports_top_k,
            supports_logprobs=supports_logprobs,
            stop_sequences=stop_sequences,
            structured_output_name=structured_output_name,
            structured_output_description=structured_output_description,
            structured_output_schema=structured_output_schema,
            strict_tool_names=strict_tool_names,
            json_object_instruction=json_object_instruction,
            cache_point_positions=cache_point_positions,
        ),
    }


def converse_body(
    request: ModelRequest | GatewayRequest,
    *,
    supports_temperature: bool = True,
    supports_top_p: bool = True,
    supports_top_k: bool = False,
    supports_logprobs: bool = False,
    stop_sequences: Sequence[str] = (),
    structured_output_name: str | None = None,
    structured_output_description: str | None = None,
    structured_output_schema: JsonObject | None = None,
    strict_tool_names: Collection[str] = (),
    json_object_instruction: str | None = None,
    cache_point_positions: Collection[CachePointPosition] | None = None,
) -> JsonObject:
    """Translate one EXP request into the Converse wire document.

    The body carries no routing key: boto callers splice ``modelId`` beside it
    and the ConverseStream REST route carries the model in the URL path.

    Args:
        request: Typed EXP request.
        supports_temperature: Whether this exact deployment accepts temperature.
        supports_top_p: Whether this exact deployment accepts top-p sampling.
        supports_top_k: Whether this exact deployment accepts top-k sampling.
        supports_logprobs: Reserved response-projection capability flag.
        stop_sequences: Exact stop strings admitted for the selected route.
        structured_output_name: Optional name for a strict JSON output contract.
        structured_output_description: Optional description for that output contract.
        structured_output_schema: Strict JSON schema admitted for structured output.
        strict_tool_names: Tool definitions whose schemas Bedrock must enforce.
        json_object_instruction: Optional trailing system text requesting
            schema-free JSON output (Converse has no native JSON mode).
        cache_point_positions: Positions where this deployment accepts a
            ``cachePoint`` block; a checkpoint anywhere else is dropped.
            ``None`` keeps every checkpoint.

    Returns:
        The native Converse request document.

    Raises:
        ValueError: A message cannot be represented without dropping tool context.
        ProviderParameterError: The request carries inline media and its
            complete serialized body exceeds the Converse payload ceiling.
    """
    # Converse has no provider-neutral logprobs field. Keep the flag in the
    # shared signature so all provider lanes use one capability contract, but
    # omit the request until response projection exists.
    del supports_logprobs
    if request.json_object_output and json_object_instruction is None:
        json_object_instruction = JSON_OBJECT_SYSTEM_INSTRUCTION
    system: list[JsonObject] = []
    messages: list[JsonObject] = []

    def push(role: str, content: list[JsonObject]) -> None:
        """Append or merge one Converse message while preserving adjacent same-role blocks."""
        if messages and messages[-1]["role"] == role:
            existing = cast("list[JsonObject]", messages[-1]["content"])
            existing.extend(content)
            return
        messages.append({"role": role, "content": content})

    # Converse's top-level ``system`` has no position inside messages, so an
    # instruction after conversation start rides as user text where the
    # caller put it (``push`` merges it into an adjacent user turn); only the
    # leading run is hoisted.
    for message in fold_instruction_turns_after_the_leading_run(request.messages):
        if message.role in {"system", "developer"}:
            if message.content is None:
                raise ValueError("system messages need text content")
            system.extend(_text_blocks(message))
            continue
        if message.role == "tool":
            blocks: list[JsonObject] = [
                {
                    "toolResult": {
                        "toolUseId": message.tool_call_id or "",
                        "content": _tool_result_blocks(message),
                    }
                }
            ]
            if isinstance(message, GatewayMessage):
                _append_cache_point(blocks, message.cache_control)
            push("user", blocks)
            continue
        push(
            "assistant" if message.role == "assistant" else "user",
            _message_blocks(message),
        )

    if json_object_instruction is not None:
        system.append({"text": json_object_instruction})
    payload: JsonObject = {"messages": messages}
    inference = _inference_config(
        request,
        supports_temperature=supports_temperature,
        supports_top_p=supports_top_p,
        stop_sequences=stop_sequences,
    )
    if inference:
        payload["inferenceConfig"] = inference
    if request.top_k is not None and supports_top_k:
        # Converse exposes model-specific controls at the request root, not
        # inside inferenceConfig. The route flag is explicit because support
        # varies by foundation model.
        payload["additionalModelRequestFields"] = {"top_k": request.top_k}
    if system:
        payload["system"] = system
    if structured_output_schema is not None:
        json_schema: JsonObject = {
            "schema": json.dumps(
                structured_output_schema,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
        }
        if structured_output_name is not None:
            json_schema["name"] = structured_output_name
        if structured_output_description is not None:
            json_schema["description"] = structured_output_description
        payload["outputConfig"] = {
            "textFormat": {
                "type": "json_schema",
                "structure": {"jsonSchema": json_schema},
            }
        }
    tool_config = _tool_config(request, strict_tool_names=strict_tool_names)
    if tool_config is not None:
        if isinstance(request, GatewayRequest):
            tools = cast(list[JsonObject], tool_config["tools"])
            marked_tools: list[JsonObject] = []
            for tool, block in zip(request.tools, tools, strict=True):
                marked_tools.append(block)
                _append_cache_point(marked_tools, tool.cache_control)
            tool_config["tools"] = marked_tools
        payload["toolConfig"] = tool_config
    else:
        _render_tool_history_as_text(messages)
    if isinstance(request, GatewayRequest) and request.provider_cache_control is not None:
        # Automatic caching's moving breakpoint follows the last message.
        if messages:
            last_content = cast(list[JsonObject], messages[-1]["content"])
            if "cachePoint" not in last_content[-1]:
                _append_cache_point(last_content, request.provider_cache_control)
    if cache_point_positions is not None:
        payload = without_unaccepted_cache_points(payload, frozenset(cache_point_positions))
    _require_inline_media_within_payload(request, payload)
    return payload


CACHE_POINT_DROPPED_DISCLOSURE = "{marker}->dropped({position};unsupported_by_provider)"
"""Disclosure for cache markers a declared Bedrock rung cannot place as checkpoints.

``{marker}`` is the caller's own marker name and ``{position}`` the
``CachePointPosition`` the rung refuses. Caching changes cost, never the
answer, so the checkpoint is dropped rather than the request refused."""

_MEDIA_BLOCK_KEYS = frozenset({"image", "document", "video"})


def _checkpoint_position(role: str, preceding: JsonObject | None) -> CachePointPosition | None:
    """Return the position a message checkpoint occupies, or ``None`` with nothing before it.

    Args:
        role: The Converse message role.
        preceding: The block the checkpoint follows, if any.

    Returns:
        The checkpoint's position, or ``None`` when it would cache nothing.
    """
    if preceding is None or "cachePoint" in preceding:
        return None
    if role == "assistant":
        return "assistant"
    if "toolResult" in preceding:
        return "tool_result"
    if _MEDIA_BLOCK_KEYS & preceding.keys():
        return "user_media"
    return "user_text"


def _kept_checkpoints(
    blocks: list[JsonObject],
    accepted: frozenset[CachePointPosition],
    position_of: Callable[[JsonObject | None], CachePointPosition | None],
) -> list[JsonObject]:
    """Return ``blocks`` without the checkpoints whose position is not accepted.

    Args:
        blocks: One ordered Converse block list.
        accepted: Positions the rung accepts.
        position_of: Maps the block a checkpoint follows to its position.

    Returns:
        The blocks in order, each refused checkpoint removed.
    """
    kept: list[JsonObject] = []
    for block in blocks:
        if "cachePoint" in block:
            position = position_of(kept[-1] if kept else None)
            if position is None or position not in accepted:
                continue
        kept.append(block)
    return kept


def without_unaccepted_cache_points(
    payload: JsonObject, accepted: frozenset[CachePointPosition]
) -> JsonObject:
    """Return ``payload`` without any ``cachePoint`` block outside the rung's accepted positions.

    A checkpoint with nothing to cache before it is dropped on any declared rung.
    The input is never mutated: the containers that hold checkpoints (the top
    level, ``system``, ``toolConfig`` and every message) are copied, and every
    other value is shared, so a payload several rungs share stays intact.

    Args:
        payload: The assembled Converse body.
        accepted: Positions the rung accepts.

    Returns:
        The body with only accepted checkpoints.
    """

    def leading(
        position: CachePointPosition,
    ) -> Callable[[JsonObject | None], CachePointPosition | None]:
        """Position a checkpoint in a block list that is not a message."""
        return lambda preceding: (
            position if preceding is not None and "cachePoint" not in preceding else None
        )

    kept: JsonObject = dict(payload)
    system = payload.get("system")
    if isinstance(system, list):
        kept["system"] = _kept_checkpoints(
            cast("list[JsonObject]", system), accepted, leading("system")
        )
    tool_config = payload.get("toolConfig")
    if isinstance(tool_config, dict):
        tools = cast("list[JsonObject]", tool_config["tools"])
        kept["toolConfig"] = {
            **tool_config,
            "tools": _kept_checkpoints(tools, accepted, leading("tools")),
        }
    messages: list[JsonValue] = []
    for message in cast("list[JsonObject]", payload["messages"]):
        role = cast(str, message["role"])
        messages.append(
            {
                **message,
                "content": _kept_checkpoints(
                    cast("list[JsonObject]", message["content"]),
                    accepted,
                    lambda preceding, role=role: _checkpoint_position(role, preceding),
                ),
            }
        )
    kept["messages"] = messages
    return kept


def payload_cache_point_positions(payload: JsonObject) -> frozenset[CachePointPosition]:
    """Return the position of every ``cachePoint`` block in one assembled Converse body.

    Args:
        payload: A Converse body.

    Returns:
        The positions its checkpoints occupy, classified exactly as the drop pass does.
    """
    positions: set[CachePointPosition] = set()

    def record(
        blocks: object, position_of: Callable[[JsonObject | None], CachePointPosition | None]
    ) -> None:
        """Classify every checkpoint in one block list."""
        if not isinstance(blocks, list):
            return
        typed = cast("list[JsonObject]", blocks)
        for index, block in enumerate(typed):
            if "cachePoint" in block:
                position = position_of(typed[index - 1] if index else None)
                if position is not None:
                    positions.add(position)

    def after(
        position: CachePointPosition,
    ) -> Callable[[JsonObject | None], CachePointPosition | None]:
        """Position a checkpoint in a block list that is not a message."""
        return lambda preceding: (
            position if preceding is not None and "cachePoint" not in preceding else None
        )

    record(payload.get("system"), after("system"))
    tool_config = payload.get("toolConfig")
    if isinstance(tool_config, dict):
        record(tool_config.get("tools"), after("tools"))
    for message in cast("list[JsonObject]", payload.get("messages") or []):
        role = cast(str, message["role"])
        record(
            message["content"], lambda preceding, role=role: _checkpoint_position(role, preceding)
        )
    return frozenset(positions)


def request_cache_point_positions(request: GatewayRequest) -> frozenset[CachePointPosition]:
    """Return the checkpoint positions this request's cache markers produce on Converse.

    Builds the undeclared Converse body the streaming builder would send (tool
    documents folded into the following user turn, tool history rendered as
    text without ``toolConfig``, the moving breakpoint appended) and reads its
    checkpoints, so the disclosure and cache-aware ordering name exactly the
    positions the drop pass would see. A request the builder refuses yields no
    positions; the payload build reports that refusal itself.

    Args:
        request: The canonical gateway request.

    Returns:
        Every position at which the builder places a checkpoint.
    """
    folded = request.model_copy(
        update={"messages": fold_tool_result_attachments(request.messages, kinds=("document",))}
    )
    try:
        payload = converse_body(
            folded,
            stop_sequences=request.stop,
            strict_tool_names=tuple(tool.name for tool in request.tools if tool.strict),
        )
    except (ValueError, ProviderParameterError, ProviderCapabilityError):
        return frozenset()
    return payload_cache_point_positions(payload)


def _render_tool_history_as_text(messages: list[JsonObject]) -> None:
    """Rewrite replayed tool blocks as text when the request sends no ``toolConfig``.

    Converse refuses ``toolUse`` and ``toolResult`` blocks unless the request
    declares ``toolConfig``, and it has no tool choice that forbids a call.
    A request that sends no tools, or chose ``none``, therefore keeps its
    earlier tool exchange as plain transcript text: the model still reads
    every call and result, and it is never offered a tool to call. Result
    images stay image blocks beside their text, which a user turn accepts;
    an empty result text is dropped, since Converse refuses empty text.

    Args:
        messages: Converse messages, rewritten in place.
    """
    for message in messages:
        content = cast("list[JsonObject]", message["content"])
        if not any("toolUse" in block or "toolResult" in block for block in content):
            continue
        rewritten: list[JsonObject] = []
        for block in content:
            tool_use = block.get("toolUse")
            tool_result = block.get("toolResult")
            if isinstance(tool_use, dict):
                arguments = json.dumps(
                    tool_use.get("input"), sort_keys=True, separators=(",", ":"), ensure_ascii=False
                )
                rewritten.append(
                    {
                        "text": f"[tool call {tool_use.get('name')} "
                        f"id={tool_use.get('toolUseId')}] {arguments}"
                    }
                )
            elif isinstance(tool_result, dict):
                rewritten.append({"text": f"[tool result id={tool_result.get('toolUseId')}]"})
                rewritten.extend(
                    part
                    for part in cast("list[JsonObject]", tool_result.get("content") or [])
                    if part.get("text") != ""
                )
            else:
                rewritten.append(block)
        message["content"] = rewritten


def _carries_inline_media(request: ModelRequest | GatewayRequest) -> bool:
    """Return whether any message carries an inline image, video, or document."""
    return any(
        part.kind != "text" and part.data is not None
        for message in request.messages
        for part in message.content_parts
    )


def _require_inline_media_within_payload(
    request: ModelRequest | GatewayRequest, payload: JsonObject
) -> None:
    """Reject an inline-media request whose complete body exceeds the Converse payload cap.

    Text-only requests are not measured here: the ceiling is documented for
    inline media, and text limits are enforced by the model's token budget.

    Args:
        request: Typed EXP request whose user messages may carry inline media.
        payload: The fully assembled Converse body about to be dispatched.

    Raises:
        ProviderParameterError: The serialized body exceeds
            ``BEDROCK_MAXIMUM_INLINE_MEDIA_BYTES``.
    """
    if not _carries_inline_media(request):
        return
    encoded = len(json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode())
    if encoded > BEDROCK_MAXIMUM_INLINE_MEDIA_BYTES:
        raise ProviderParameterError(
            message=(
                "This model route accepts requests of at most 25 MB including inline "
                "image and video data. Send fewer or smaller files or less text."
            ),
            param=(
                prompt_parameter(request.surface)
                if isinstance(request, GatewayRequest)
                else "messages"
            ),
            code="invalid_parameter",
        )


def _tool_result_blocks(message: ModelMessage | GatewayMessage) -> list[JsonObject]:
    """Emit one tool result's Converse content blocks in caller order.

    A tool screenshot re-emits as a ``ToolResultContentBlock.image`` beside
    its text (the union Converse documents for tool results; the model
    contract restricts tool messages to text and image parts). Empty text
    parts drop because Converse rejects an empty text block; a text-only
    result keeps its single text block.
    """
    if not message.content_parts:
        return [
            {
                "text": message.folded_tool_error_content()
                if isinstance(message, GatewayMessage)
                else message.content or ""
            }
        ]
    blocks: list[JsonObject] = []
    for part in message.content_parts:
        if part.kind == "image":
            blocks.append(bedrock_image_block(part))
        elif part.kind == "text" and part.text:
            blocks.append({"text": part.text})
    if isinstance(message, GatewayMessage) and message.tool_is_error:
        blocks.insert(0, {"text": TOOL_ERROR_TEXT_PREFIX})
    return blocks or [{"text": message.content or ""}]


def _multimodal_blocks(message: ModelMessage | GatewayMessage) -> list[JsonObject]:
    """Emit one multimodal user turn in caller order.

    Documents are named by their one-based position within the turn when the
    caller sent no filename, since Converse requires a name on every block.
    Empty text parts drop because Converse rejects an empty text block.
    """
    blocks: list[JsonObject] = []
    document_ordinal = 0
    marked = iter(
        retained_cache_marked_blocks(message.provider_text_blocks)
        if isinstance(message, GatewayMessage)
        else ()
    )
    for part in message.content_parts:
        if part.kind == "image":
            blocks.append(bedrock_image_block(part))
            _append_cache_point(blocks, part.cache_control)
        elif part.kind == "document":
            document_ordinal += 1
            blocks.append(bedrock_document_block(part, document_ordinal))
            _append_cache_point(blocks, part.cache_control)
        elif part.kind == "video":
            blocks.append(bedrock_video_block(part))
        elif part.kind == "audio":
            blocks.append(reject_audio_part(part))
        elif part.text:
            blocks.append({"text": part.text})
            text_block = next(marked, {})
            marker = text_block.get("cache_control")
            _append_cache_point(blocks, marker if isinstance(marker, dict) else part.cache_control)
    return blocks


def _message_blocks(message: ModelMessage | GatewayMessage) -> list[JsonObject]:
    """Convert one user or assistant message into Converse content blocks.

    Args:
        message: One visible user or assistant history message.

    Returns:
        Ordered native content blocks.

    Raises:
        ValueError: The message cannot be represented without dropping context.
    """
    action = message.assistant_action if isinstance(message, ModelMessage) else None
    if message.role == "user" and action is not None:
        raise ValueError("user messages cannot carry assistant actions")
    if message.role == "user" and message.content is None:
        raise ValueError("user messages need text content")
    if message.content_parts:
        return _multimodal_blocks(message)
    blocks: list[JsonObject] = []
    text = message.content if message.content is not None else action.content if action else None
    if text:
        blocks.extend(_text_blocks(message))
    calls = (
        message.tool_calls
        if isinstance(message, GatewayMessage)
        else action.tool_calls
        if action
        else ()
    )
    if calls:
        for call in calls:
            blocks.append(
                {
                    "toolUse": {
                        "toolUseId": call.call_id,
                        "name": call.name,
                        "input": dict(call.arguments),
                    }
                }
            )
            _append_cache_point(blocks, call.cache_control)
    if not blocks:
        raise ValueError(f"{message.role} messages need text or a tool call")
    return blocks


def _append_cache_point(blocks: list[JsonObject], marker: JsonObject | None) -> None:
    """Translate an explicit ephemeral breakpoint into a Converse checkpoint."""
    if marker is None:
        return
    point: JsonObject = {"type": "default"}
    if marker.get("ttl") is not None:
        point["ttl"] = marker["ttl"]
    blocks.append({"cachePoint": point})


def _text_blocks(message: ModelMessage | GatewayMessage) -> list[JsonObject]:
    """Keep text boundaries and their cache checkpoints in provider order."""
    if isinstance(message, GatewayMessage) and message.provider_text_blocks:
        blocks: list[JsonObject] = []
        for block in retained_cache_marked_blocks(message.provider_text_blocks):
            if block.get("text"):
                blocks.append({"text": block["text"]})
            marker = block.get("cache_control")
            if isinstance(marker, dict) and blocks:
                _append_cache_point(blocks, marker)
        return blocks
    action = message.assistant_action if isinstance(message, ModelMessage) else None
    return [{"text": message.content or (action.content if action else "") or ""}]


def _inference_config(
    request: ModelRequest | GatewayRequest,
    *,
    supports_temperature: bool,
    supports_top_p: bool,
    stop_sequences: Sequence[str] = (),
) -> JsonObject:
    """Return Converse inference controls without inventing omitted sampling fields."""
    inference: JsonObject = {}
    if request.maximum_output_tokens is not None:
        inference["maxTokens"] = request.maximum_output_tokens
    if request.temperature is not None and supports_temperature:
        inference["temperature"] = request.temperature
    if request.top_p is not None and supports_top_p:
        inference["topP"] = request.top_p
    if stop_sequences:
        inference["stopSequences"] = list(stop_sequences)
    return inference


def _tool_config(
    request: ModelRequest | GatewayRequest,
    *,
    strict_tool_names: Collection[str] = (),
) -> JsonObject | None:
    """Return Converse tool configuration, or omit it when tools are disabled."""
    if request.tool_choice == "none" or not request.tools:
        return None
    known_tool_names = {tool.name for tool in request.tools}
    unknown_strict_tools = set(strict_tool_names) - known_tool_names
    if unknown_strict_tools:
        raise ValueError("strict Bedrock tools must name request tool definitions")
    tools: list[JsonObject] = []
    for tool in request.tools:
        tool_spec: JsonObject = {
            "name": tool.name,
            "description": tool.description or tool.name,
            # Converse relays Anthropic's input_schema rules (root object,
            # no root combinator), so the same reshaping applies here.
            "inputSchema": {
                "json": anthropic_input_schema(
                    tool.parameters
                    if isinstance(tool, GatewayToolDefinition)
                    else tool.input_schema
                )
            },
        }
        if tool.name in strict_tool_names:
            tool_spec["strict"] = True
        tools.append({"toolSpec": tool_spec})
    config: JsonObject = {"tools": tools}
    if isinstance(request.tool_choice, (GatewayAllowedToolsChoice, GatewayCustomToolChoice)):
        # Route shaping restricts the tools (or names the translated custom
        # tool's function) before any Converse payload.
        raise ValueError(
            "allowed-tools and custom-tool selectors must be translated before Converse encoding"
        )
    if request.tool_choice == "required":
        config["toolChoice"] = {"any": {}}
    elif isinstance(request.tool_choice, (ToolChoice, GatewayNamedToolChoice)):
        config["toolChoice"] = {"tool": {"name": request.tool_choice.name}}
    return config


def disclose_cache_point_drops(
    profiles: Sequence[GatewayWireProfile], request: GatewayRequest, ignored: list[str]
) -> None:
    """Disclose, once per position, the cache markers a declared Bedrock rung drops.

    The markers stay on the shared request (another rung may honor them); a
    rung declaring ``cache_point_positions`` drops a checkpoint at any other
    position when it builds its payload. A checkpoint changes cost, not the
    answer, so the drop is disclosed, never rejected.

    Args:
        profiles: Ordered wire profiles of the route.
        request: The canonical gateway request.
        ignored: The route's disclosure list, appended in place.
    """
    declared = [
        profile.cache_point_positions
        for profile in profiles
        if profile.dialect == "bedrock_converse_stream"
        and profile.cache_point_positions is not None
    ]
    if not declared:
        return
    marker = cache_marker_spelling(request)
    for position in sorted(request_cache_point_positions(request)):
        if any(position not in accepted for accepted in declared):
            dropped = CACHE_POINT_DROPPED_DISCLOSURE.format(marker=marker, position=position)
            if dropped not in ignored:
                ignored.append(dropped)
