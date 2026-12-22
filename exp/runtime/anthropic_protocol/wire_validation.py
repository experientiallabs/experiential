"""Wire validation and public error rendering for the Anthropic Messages decoder.

The strict wire models live beside the decoder in ``requests.py``; this module
turns their Pydantic rejections into the stable, field-specific public errors
the HTTP layer renders in the Anthropic envelope, and recognizes the
known-but-unsupported content blocks (video and audio, at the top level or
inside a ``tool_result``) whose union miss would otherwise misdirect the caller.
"""

from __future__ import annotations

from typing import cast

from pydantic import BaseModel, ValidationError
from pydantic_core import ErrorDetails

from exp.common.core.artifacts import JsonObject
from exp.runtime.openai_protocol.errors import OpenAIProtocolError, invalid_field
from exp.runtime.openai_protocol.validation_errors import validation_protocol_error

_REJECTED_BLOCK_HINTS = {
    kind: (
        f"{kind} blocks are not supported: the Anthropic Messages wire defines no "
        f"{kind} content, so send {kind} on the Chat Completions surface"
    )
    for kind in ("video", "audio")
}
# Anthropic's MCP connector (``mcp_servers``) runs remote MCP tools on
# Anthropic's side and echoes them as ``mcp_tool_use`` / ``mcp_tool_result``
# blocks; no route here runs that connector, so the history cannot replay them
# (Claude Code sessions that used a claude.ai connector, 2026-11-18).
_REJECTED_BLOCK_HINTS.update(
    {
        kind: (
            f"{kind} blocks are not supported: they come from Anthropic's MCP connector "
            "(mcp_servers), which this gateway does not run. Remove the mcp_tool_use and "
            "mcp_tool_result blocks from the conversation (or start a new one), and expose "
            "the MCP server's tools to the model as client tools instead"
        )
        for kind in ("mcp_tool_use", "mcp_tool_result")
    }
)
_MESSAGE_BLOCK_TYPES = frozenset(
    {
        "text",
        "image",
        "document",
        "thinking",
        "redacted_thinking",
        "tool_use",
        "tool_result",
        "server_tool_use",
        "web_search_tool_result",
        "tool_search_tool_result",
        "advisor_tool_result",
        "tool_reference",
        "tool_addition",
        "tool_removal",
    }
)
"""Every message content block type the decoder's block union admits.

A block outside it misses every union arm at the same depth, and the deepest
error would name the first arm (``Input should be 'text'``) instead of the
block the caller actually sent."""


def validate_wire[WireModelT: BaseModel](
    payload: JsonObject,
    wire: type[WireModelT],
    *,
    tagged: type[WireModelT] | None = None,
) -> WireModelT:
    """Validate ``payload`` against the strict wire model ``wire``.

    Args:
        payload: Parsed JSON request body.
        wire: The closed Messages wire model to validate against (the
            generation request, or the ``count_tokens`` variant).
        tagged: Optional subclass of ``wire`` that accepts exactly the same
            bodies with its content blocks dispatched on ``type``. It is tried
            first; a rejection re-validates against ``wire`` so the public
            error is the one ``wire`` reports.

    Returns:
        The validated wire model.

    Raises:
        OpenAIProtocolError: The body fails validation; the error names the
            exact offending field (a known-but-unsupported block first, else
            the deepest Pydantic location) and states what was expected.
    """
    if tagged is not None:
        try:
            return tagged.model_validate(payload)
        except ValidationError:
            pass  # Re-validate below: only ``wire`` words the public error.
    try:
        return wire.model_validate(payload)
    except ValidationError as exc:
        hint = rejected_block_hint(payload)
        if hint is not None:
            param, message = hint
            raise invalid_field(param, message) from exc
        # A union miss reports one error PER ARM, and the first arm is the
        # scalar one: naming it ("content.str: Input should be a valid
        # string") misdirects a caller whose list merely held an unsupported
        # block. The deepest location is the arm that actually matched the
        # payload's shape, so its error names the offending element.
        errors = exc.errors(include_url=False)
        if any(error["loc"] and error["loc"][0] == "gateway" for error in errors):
            raise validation_protocol_error(exc) from exc
        first = max(_matching_arm_errors(errors), key=lambda error: len(error["loc"]))
        raise validation_error(first) from exc


def _is_arm_label(part: str | int) -> bool:
    """Return whether one Pydantic location part is a union arm label, not a field.

    Arm labels are wire model class names (private or public), scalar type
    names, and constrained-type spellings; real wire fields are snake_case.
    """
    if not isinstance(part, str):
        return False
    return (
        part.startswith("_")
        or "[" in part
        or part[:1].isupper()
        or part in ("str", "int", "float", "bool", "none", "list", "dict")
    )


def _matching_arm_errors(errors: list[ErrorDetails]) -> list[ErrorDetails]:
    """Drop the errors of union arms whose ``type`` discriminator did not match.

    A block that misses its own arm also misses every sibling arm, and a
    sibling can fail deeper than the real problem: an image block too large
    for the image arm also fails the document arm's narrower ``source.data``
    bound, and that error is no answer for an image. An arm that rejected the
    block's ``type`` literal is not the block's arm, so its errors are set
    aside whenever another arm's remain.

    Args:
        errors: Every Pydantic error of one failed validation.

    Returns:
        The errors raised inside arms the block's ``type`` matched, or all of
        them when no such arm remains.
    """
    mismatched = {
        error["loc"][:-1]
        for error in errors
        if error["type"] == "literal_error"
        and len(error["loc"]) >= 2
        and error["loc"][-1] == "type"
        and _is_arm_label(error["loc"][-2])
    }
    kept = [
        error
        for error in errors
        if not any(error["loc"][: len(prefix)] == prefix for prefix in mismatched)
    ]
    return kept or errors


def validation_error(first: ErrorDetails) -> OpenAIProtocolError:
    """Convert one Pydantic error location into a stable dotted field error.

    The public message keeps the expected-vs-got shape: it names the field
    and states what the decoder expected there (Pydantic's own expectation
    text, which never echoes the caller's value), so a rejected request says
    what to fix instead of only where it failed.
    """
    location = first["loc"]
    cleaned: list[str] = []
    for part in location:
        # Union arm labels in pydantic locations are noise for callers.
        if _is_arm_label(part):
            continue
        cleaned.append(str(part))
    param = ".".join(cleaned) or "body"
    if first["type"] == "extra_forbidden":
        return invalid_field(
            param,
            f"Unknown parameter '{param}'. Remove the field and resend the request.",
        )
    if param == "body" and first["type"] == "value_error":
        # A whole-request rule (such as the attachment count ceiling) has no
        # field of its own, so its own wording is the only useful message.
        return invalid_field(param, first["msg"].removeprefix("Value error, ") + ".")
    return invalid_field(param, f"Invalid value for '{param}': {first['msg']}.")


def rejected_block_hint(payload: JsonObject) -> tuple[str, str] | None:
    """Return the field path and message for a known-but-unsupported block.

    The path names the exact offending block (and, for a ``tool_result``, the
    offending sub-block), so the caller is never sent to the union's string
    arm for a list-shaped problem.
    """
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return None
    for message_index, message in enumerate(messages):
        if not isinstance(message, dict) or not isinstance(message.get("content"), list):
            continue
        for block_index, block in enumerate(cast(list[object], message["content"])):
            if not isinstance(block, dict):
                continue
            block_object = cast(JsonObject, block)
            param = f"messages.{message_index}.content.{block_index}"
            block_type = str(block_object.get("type"))
            hint = _REJECTED_BLOCK_HINTS.get(block_type)
            if hint is not None:
                return param, hint
            if block_type not in _MESSAGE_BLOCK_TYPES:
                return f"{param}.type", (
                    f"unsupported content block type '{block_type[:64]}'; message content "
                    "supports text, image, document, thinking, redacted_thinking, "
                    "tool_use, tool_result, tool_addition, tool_removal, and echoed "
                    "server tool blocks."
                )
            if block_type in ("tool_addition", "tool_removal"):
                change_hint = _tool_change_hint(block_object, param)
                if change_hint is not None:
                    return change_hint
            if block_object.get("type") == "tool_result" and isinstance(
                block_object.get("content"), list
            ):
                for inner_index, inner in enumerate(cast(list[object], block_object["content"])):
                    if not isinstance(inner, dict):
                        continue
                    inner_type = str(cast(JsonObject, inner).get("type"))
                    inner_param = f"{param}.content.{inner_index}"
                    hint = _REJECTED_BLOCK_HINTS.get(inner_type)
                    if hint is not None:
                        return inner_param, hint
                    if inner_type not in ("text", "image", "document", "tool_reference"):
                        return inner_param, (
                            f"unsupported block type '{inner_type[:64]}' inside tool_result "
                            "content; only text, image, document, and tool_reference "
                            "sub-blocks are supported."
                        )
    return None


def _tool_change_hint(block: JsonObject, param: str) -> tuple[str, str] | None:
    """Name a tool change the gateway cannot serve before its union miss misdirects.

    MCP references and toolsets need Anthropic's MCP connector, which the
    gateway does not serve; a by-value definition must be a custom tool
    (server tools are declared in ``tools`` and added by reference).
    """
    tool = block.get("tool")
    if not isinstance(tool, dict):
        return None
    tool_object = cast(JsonObject, tool)
    tool_type = str(tool_object.get("type"))
    if tool_type in ("mcp_tool_reference", "mcp_toolset_reference"):
        return f"{param}.tool.type", (
            f"{tool_type} is not supported: the gateway serves no MCP connector. Declare "
            "the tool in tools and add it with a tool_reference."
        )
    definition = tool_object.get("definition")
    if tool_type != "tool_definition" or not isinstance(definition, dict):
        return None
    definition_type = cast(JsonObject, definition).get("type")
    if definition_type in (None, "custom"):
        return None
    return f"{param}.tool.definition.type", (
        f"tool_addition defines a '{str(definition_type)[:64]}' tool; only custom tool "
        "definitions (name, description, input_schema) can be defined in a message. Declare "
        "other tools in tools and add them with a tool_reference."
    )
