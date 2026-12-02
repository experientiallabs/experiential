"""Native Bedrock Converse payload construction shared by both engines.

The blocking provider client (`bedrock.py`) and the gateway dialect builders
(`streaming_requests.py`) build the identical Converse request from this one
module, so the two callers cannot drift at the Bedrock wire boundary. This
module stays free of streaming imports on purpose: the shared dialect
builders import it without creating a cycle through the streaming stack.
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Sequence
from typing import cast

from exp.common.core.artifacts import JsonObject
from exp.common.models import ModelMessage, ModelRequest, ToolChoice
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
from exp.runtime.models.providers.errors import ProviderParameterError
from exp.runtime.models.providers.images import bedrock_image_block
from exp.runtime.models.providers.instruction_turns import (
    fold_instruction_turns_after_the_leading_run,
)
from exp.runtime.models.providers.videos import bedrock_video_block
from exp.runtime.models.providers.wire_messages import retained_cache_marked_blocks

BEDROCK_MAXIMUM_INLINE_MEDIA_BYTES = 25_000_000
"""Converse accepts inline media only while the whole request payload stays
under 25 MB. Per-file gateway ceilings do not bound the sum, so a request that
carries inline media is measured as the complete serialized body: media, text,
system prompts, tools, and output configuration together."""


_AMAZON_ERGO_MODEL = re.compile(r"(?:^|[.:/])amazon\.ergo-")
"""Bedrock model ids (bare, inference profile, or ARN) of the Amazon Ergo family."""

ERGO_MINIMUM_OUTPUT_TOKENS = 16
"""Ergo refuses ``maxTokens`` below 16 with a bare "The provided request is not
valid" (probed 2026-12-02 on ``us.`` and ``global.amazon.ergo-1.0``: 15 fails,
16 serves)."""

_ERGO_CACHE_POINT_BLOCKERS = frozenset({"toolResult", "toolUse", "reasoningContent"})
"""Blocks Ergo refuses a following ``cachePoint`` after ("Cache point cannot be
inserted after the preceding content block for this model"); text, image and
document blocks accept one."""


def apply_bedrock_model_limits(model_id: str, body: JsonObject) -> JsonObject:
    """Fit one built Converse body to the request limits of its foundation model.

    The shared builder emits Anthropic-compatible cache points and the caller's
    output bound. Amazon Ergo accepts a narrower shape, and each refusal is a
    terminal ValidationException the waterfall cannot route around, so the
    body is adjusted here instead (probed 2026-12-02):

    * no ``cachePoint`` on an assistant message ("This model doesn't support
      the cachePoint field for assistant messages");
    * no ``cachePoint`` right after a tool use, tool result or reasoning block;
    * ``maxTokens`` at least :data:`ERGO_MINIMUM_OUTPUT_TOKENS`.

    Dropping a cache point only forgoes an explicit breakpoint; the prompt is
    unchanged. Raising a tiny output bound lets the request serve instead of
    failing; billing follows the tokens actually produced.

    Args:
        model_id: Exact Bedrock model or inference-profile identifier.
        body: The Converse document, adjusted in place.

    Returns:
        The same ``body``, for chaining.
    """
    if not _AMAZON_ERGO_MODEL.search(model_id):
        return body
    for message in cast("list[JsonObject]", body.get("messages") or []):
        content = cast("list[JsonObject]", message.get("content") or [])
        kept: list[JsonObject] = []
        for block in content:
            if "cachePoint" in block and (
                message.get("role") == "assistant"
                or not kept
                or "cachePoint" in kept[-1]
                or _ERGO_CACHE_POINT_BLOCKERS.intersection(kept[-1])
            ):
                continue
            kept.append(block)
        message["content"] = kept
    inference = body.get("inferenceConfig")
    if isinstance(inference, dict):
        bound = inference.get("maxTokens")
        if isinstance(bound, int) and bound < ERGO_MINIMUM_OUTPUT_TOKENS:
            inference["maxTokens"] = ERGO_MINIMUM_OUTPUT_TOKENS
    return body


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

    Returns:
        Keyword arguments accepted by ``bedrock-runtime`` Converse.

    Raises:
        ValueError: A message cannot be represented without dropping tool context.
    """
    return {
        "modelId": model_id,
        **apply_bedrock_model_limits(
            model_id,
            converse_body(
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
            ),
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
    _require_inline_media_within_payload(request, payload)
    return payload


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
