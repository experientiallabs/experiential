"""Role and payload validation for canonical gateway messages."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from exp.runtime.gateway.contracts import GatewayMessage


def require_message_coherence(message: GatewayMessage) -> None:
    """Check the role, payload, replay carriers and tool linkage of one message.

    Args:
        message: Canonical message being validated.

    Raises:
        ValueError: One or more fields conflict with the message contract.
    """
    if message.responses_instructions and (message.role != "developer" or message.content is None):
        raise ValueError("Responses instructions require a developer message with text")
    if message.provider_native_item is not None:
        if (
            message.content is not None
            or message.tool_calls
            or message.provider_reasoning
            or message.provider_item_id is not None
            or message.tool_call_id is not None
            or message.tool_is_error
        ):
            raise ValueError("a native provider item carries the whole message")
        return
    if message.provider_anthropic_block is not None:
        if (
            message.content is not None
            or message.tool_calls
            or message.provider_reasoning
            or message.provider_item_id is not None
            or message.tool_call_id is not None
            or message.tool_is_error
        ):
            raise ValueError("a native Anthropic block carries the whole message")
        return
    if (
        message.content is None
        and not message.tool_calls
        and not message.provider_reasoning
        and message.provider_item_id is None
    ):
        raise ValueError("gateway messages need content, tool calls, or reasoning blocks")
    if message.role != "assistant" and message.tool_calls:
        raise ValueError("tool_calls are valid only for assistant messages")
    if message.role != "assistant" and (
        message.provider_reasoning or message.capture_only_reasoning
    ):
        raise ValueError("provider reasoning blocks are valid only for assistant messages")
    if message.role != "assistant" and (
        message.provider_item_id is not None
        or message.provider_output_index is not None
        or message.provider_status is not None
        or message.provider_phase is not None
    ):
        raise ValueError("provider output identity is valid only for assistant messages")
    if (message.provider_item_id is None) != (message.provider_output_index is None):
        raise ValueError("provider item ID and output index must be retained together")
    if message.provider_status is not None and message.provider_item_id is None:
        raise ValueError("provider output status requires retained item identity")
    if message.provider_phase is not None and message.provider_item_id is None:
        raise ValueError("provider output phase requires retained item identity")
    call_ids = tuple(call.call_id for call in message.tool_calls)
    if len(call_ids) != len(set(call_ids)):
        raise ValueError("assistant tool call IDs must be unique")
    if message.role == "tool" and message.tool_call_id is None:
        raise ValueError("tool messages require tool_call_id")
    if message.role != "tool" and message.tool_call_id is not None:
        raise ValueError("tool_call_id is valid only for tool messages")
    if message.role != "tool" and (
        message.provider_tool_name is not None
        or message.provider_tool_namespace is not None
        or message.provider_tool_caller is not None
    ):
        raise ValueError("tool-result attribution is valid only for tool messages")
    if message.role != "tool" and message.tool_is_error:
        raise ValueError("tool_is_error is valid only for tool messages")
    if message.role != "tool" and message.tool_references:
        raise ValueError("tool_references are valid only for tool messages")
    if message.cache_control is not None and message.role != "tool":
        raise ValueError("message cache_control is valid only for tool messages")
    if message.provider_text_blocks:
        if message.role == "tool":
            raise ValueError("text blocks are not valid for tool messages")
        # The carrier never changes semantics: its text must flatten to this
        # content (runs join adjacent parts; system blocks join with a blank line).
        texts = [str(block.get("text", "")) for block in message.provider_text_blocks]
        if (message.content or "") not in ("".join(texts), "\n\n".join(texts)):
            raise ValueError("provider text blocks must flatten to the message content")
    if message.content_parts:
        # Retain tool screenshots and generated assistant images as caller-owned history.
        if message.role not in ("user", "tool", "assistant"):
            raise ValueError("content parts are valid only for user, tool, and assistant messages")
        if all(part.kind == "text" for part in message.content_parts):
            raise ValueError("content parts are retained only for multimodal messages")
        if message.role == "tool" and any(
            part.kind not in ("text", "image", "document") for part in message.content_parts
        ):
            raise ValueError("tool messages carry only text, image, and document parts")
        if message.role == "assistant" and any(
            part.kind not in ("text", "image") for part in message.content_parts
        ):
            raise ValueError("assistant messages carry only text and image parts")
        texts = [part.text for part in message.content_parts if part.kind == "text"]
        if (message.content or "") != "".join(texts):
            raise ValueError("content parts must flatten to the message content")
