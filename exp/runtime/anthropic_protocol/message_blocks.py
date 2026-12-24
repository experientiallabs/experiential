"""Anthropic Messages content-block wire models and their tagged fast path.

``Message`` admits eleven block types. Validated as a plain union, every block
is tried against the arms in turn, which dominated decode time on long
conversations. Every arm carries a distinct ``type`` literal, so
:class:`TaggedMessage` validates the same blocks dispatched on ``type`` and
accepts exactly the bodies ``Message`` accepts, yielding the same block
models. Its errors differ in shape, so the decoder validates with the tagged
form first and re-runs the plain form only to report a rejection (see
:func:`exp.runtime.anthropic_protocol.wire_validation.validate_wire`).
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from exp.common.core.artifacts import JsonObject
from exp.runtime.anthropic_protocol.media_blocks import (
    AnthropicWireModel,
    CacheControl,
    DocumentBlock,
    ImageBlock,
    ToolReferenceBlock,
)
from exp.runtime.anthropic_protocol.tool_changes import ToolAdditionBlock, ToolRemovalBlock
from exp.runtime.anthropic_protocol.tool_use_caller import ToolUseCaller


class _TextBlock(AnthropicWireModel):
    """One plain text content block.

    ``citations`` exists only as server-tool output echoed back in assistant
    history (Claude Code resends the cited answer verbatim, and the SDK
    accumulator materializes the key as null for uncited blocks); each
    citation is an evolving provider shape with a provider-issued encrypted
    index, so validation is deliberately shallow.

    Attributes:
        type: Fixed discriminator 'text'.
        text: Text carried by this part.
        cache_control: Cache directive attached to the associated content.
        citations: Citations supplied with this content block.
    """

    type: Literal["text"]
    text: str
    cache_control: CacheControl | None = None
    citations: tuple[JsonObject, ...] | None = None


class _ThinkingBlock(AnthropicWireModel):
    """Extended-thinking assistant history block, carried verbatim.

    Attributes:
        type: Fixed discriminator 'thinking'.
        thinking: Thinking text retained for a later turn. Empty by default.
        signature: Opaque provider signature preserved for replay.
    """

    type: Literal["thinking"]
    thinking: str = ""
    signature: str | None = None


class _RedactedThinkingBlock(AnthropicWireModel):
    """Redacted-thinking assistant history block, carried verbatim.

    Attributes:
        type: Fixed discriminator 'redacted_thinking'.
        data: Opaque redacted thinking payload for replay. Empty by default.
    """

    type: Literal["redacted_thinking"]
    data: str = ""


class _ToolUseBlock(AnthropicWireModel):
    """One assistant tool invocation retained in request history.

    Attributes:
        caller: Optional programmatic tool-calling attribution. It rides the canonical
            tool call (``ToolCall.provider_anthropic_caller``) and re-emits verbatim on
            Anthropic rungs; other wires have no slot for it and drop it with disclosure,
            since the call itself is unchanged.
        type: Fixed discriminator 'tool_use'.
        id: Identifier carried on the provider item. Minimum length 1, maximum length 256.
        name: Tool name as declared on the request. Minimum length 1, maximum length 256.
        input: Input passed to the tool.
        cache_control: Cache directive attached to the associated content.
    """

    type: Literal["tool_use"]
    id: str = Field(min_length=1, max_length=256)
    name: str = Field(min_length=1, max_length=256)
    input: JsonObject
    cache_control: CacheControl | None = None
    caller: ToolUseCaller | None = None


class _ToolResultBlock(AnthropicWireModel):
    """One tool result the caller returns for a prior assistant tool call.

    ``is_error`` rides the canonical tool message (``GatewayMessage.tool_is_error``)
    so Anthropic rungs round-trip it losslessly; OpenAI-family wires have no
    tool-error flag, so there the error state travels in the result text.

    Attributes:
        type: Fixed discriminator 'tool_result'.
        tool_use_id: Identifier of the tool use that produced this result. Minimum length 1,
            maximum length 256.
        content: Result text or ordered text, media and tool reference blocks.
        is_error: Whether the tool reported failure. Defaults to False.
        cache_control: Cache directive attached to the associated content.
    """

    type: Literal["tool_result"]
    tool_use_id: str = Field(min_length=1, max_length=256)
    # Image and PDF document sub-blocks are real Anthropic wire (tool
    # screenshots and tool-returned files: Claude Code's Read tool emits both
    # routinely), and so are tool_reference sub-blocks (Claude Code's
    # client-side ToolSearch loads deferred tools with them); rejecting any of
    # them wedges the caller's session because the block is baked into history.
    content: (
        str | tuple[_TextBlock | ImageBlock | DocumentBlock | ToolReferenceBlock, ...] | None
    ) = None
    is_error: bool = False
    cache_control: CacheControl | None = None


class ServerToolUseBlock(BaseModel):
    """One server-tool invocation echoed in history, carried shallowly.

    Server-tool block shapes are an evolving provider surface; a closed model
    here would recreate the reject-what-real-clients-send incident class, so only
    the discriminator is validated and the raw block forwards byte-for-byte.

    Attributes:
        type: Fixed discriminator 'server_tool_use'.
    """

    model_config = ConfigDict(extra="allow")

    type: Literal["server_tool_use"]


class _WebSearchToolResultBlock(BaseModel):
    """One server-tool result echoed in history, carried shallowly.

    ``advisor_tool_result`` is the advisor server tool's result (beta
    ``advisor-tool-2026-03-01``): Anthropic tells callers to round-trip it
    verbatim, its ``content`` possibly an encrypted ``advisor_redacted_result``
    the provider decrypts on the next turn, and it stays valid in history after
    the tool leaves ``tools``. Claude Code resends it on every later turn of a
    session that consulted the advisor.

    Attributes:
        type: Wire discriminator selecting the payload variant.
    """

    model_config = ConfigDict(extra="allow")

    type: Literal[
        "web_search_tool_result",
        "tool_search_tool_result",
        "advisor_tool_result",
        "tool_reference",
    ]


_ContentBlock = (
    _TextBlock
    | ImageBlock
    | DocumentBlock
    | _ThinkingBlock
    | _RedactedThinkingBlock
    | _ToolUseBlock
    | _ToolResultBlock
    | ServerToolUseBlock
    | _WebSearchToolResultBlock
    | ToolAdditionBlock
    | ToolRemovalBlock
)


class _Message(AnthropicWireModel):
    """One Anthropic conversation turn.

    ``system`` is a first-class mid-conversation role on the live API (the
    provider itself enforces its placement rules); Claude Code appends one
    system turn by default.

    Attributes:
        role: Participant that contributed this message.
        content: Text or ordered content blocks sent by the participant.
        cache_control: Cache directive attached to the associated content.
    """

    role: Literal["user", "assistant", "system"]
    content: str | tuple[_ContentBlock, ...]
    cache_control: CacheControl | None = None


_MESSAGE_KEYS = frozenset(_Message.model_fields)
"""Keys an Anthropic turn object may carry."""


class TaggedMessage(_Message):
    """``_Message`` with its content blocks dispatched on their ``type`` field.

    Attributes:
        content: Text or content blocks selected by their type tags.
    """

    content: str | tuple[Annotated[_ContentBlock, Field(discriminator="type")], ...]
