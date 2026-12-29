"""Reconstruct ordered canonical history from replayed Responses output items."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypeGuard

from exp.common.core.artifacts import JsonObject
from exp.common.models import ToolCall
from exp.common.models.content import MessageContentPart
from exp.runtime.gateway.contracts import (
    EncryptedReasoningBlock,
    ExposedReasoningContentBlock,
    GatewayMessage,
    SealedReasoningContentBlock,
)
from exp.runtime.openai_protocol.custom_tool_wire import (
    CustomToolCallItem,
    CustomToolCallOutputItem,
)
from exp.runtime.openai_protocol.errors import invalid_field
from exp.runtime.openai_protocol.responses_input_items import (
    HOSTED_TOOL_ITEM_TYPES_TOOL,
    AgentMessageItem,
    CompactionTriggerItem,
    ConfigurationUpdateItem,
    ContextCompactionItem,
    HostedToolItemEcho,
    ItemReferenceItem,
)
from exp.runtime.openai_protocol.responses_wire import _AdditionalToolsItem

NativeInputRole = Literal["developer", "user", "assistant", "tool"]
"""The canonical role a verbatim-carried input item holds its place under."""

NATIVE_INPUT_ITEMS = (
    _AdditionalToolsItem,
    CustomToolCallItem,
    CustomToolCallOutputItem,
    HostedToolItemEcho,
    AgentMessageItem,
    CompactionTriggerItem,
    ContextCompactionItem,
    ConfigurationUpdateItem,
    ItemReferenceItem,
)
"""Input item models the decoder carries byte-for-byte as ``ReplayedNativeItem``.

None of them has a canonical message form: a native Responses rung receives
the raw caller item, and a foreign wire translates or drops it with
disclosure (``codex_tools.convert_native_history``)."""


def native_input_role(
    item: _AdditionalToolsItem
    | CustomToolCallItem
    | CustomToolCallOutputItem
    | HostedToolItemEcho
    | AgentMessageItem
    | CompactionTriggerItem
    | ContextCompactionItem
    | ConfigurationUpdateItem
    | ItemReferenceItem,
) -> NativeInputRole:
    """Return the role one verbatim-carried item holds its place under.

    Provider-authored output (calls, compacted history, stored references)
    is assistant history; results answering a call are tool history; an
    agent message and a compaction request are input the model answers, so a
    foreign wire never reads them as assistant prefill; tool definitions and
    the positional configuration update are harness instructions.

    Args:
        item: One validated item of a ``NATIVE_INPUT_ITEMS`` model.

    Returns:
        The canonical role the carried item holds its place under.
    """
    match item:
        case HostedToolItemEcho():
            return "tool" if item.type in HOSTED_TOOL_ITEM_TYPES_TOOL else "assistant"
        case CustomToolCallItem() | ContextCompactionItem() | ItemReferenceItem():
            return "assistant"
        case CustomToolCallOutputItem():
            return "tool"
        case AgentMessageItem() | CompactionTriggerItem():
            return "user"
        case _AdditionalToolsItem() | ConfigurationUpdateItem():
            return "developer"


def dropped_native_breakpoints(
    index: int, raw: JsonObject, marked_items: Sequence[JsonObject]
) -> tuple[str, ...]:
    """Name each prompt cache breakpoint a verbatim-carried item cannot keep.

    The breakpoint extraction marks a text part of any item with a ``content``
    list, but a verbatim item reaches the provider as the caller's stripped
    bytes, so a breakpoint on an ``agent_message`` part has no carrier and is
    disclosed as dropped rather than lost silently.

    Args:
        index: The item's position in ``input``.
        raw: The item as carried (breakpoints already stripped).
        marked_items: The marker-carrying input items, or empty when the
            request has no breakpoint.

    Returns:
        One disclosure per dropped breakpoint, in part order.
    """
    if not marked_items:
        return ()
    parts = marked_items[index].get("content")
    raw_parts = raw.get("content")
    if not isinstance(parts, list) or not isinstance(raw_parts, list):
        return ()
    return tuple(
        f"input.{index}.content.{part_index}.prompt_cache_breakpoint->dropped(unsupported_item)"
        for part_index, (part, raw_part) in enumerate(zip(parts, raw_parts, strict=False))
        if part != raw_part
    )


@dataclass(frozen=True)
class ReplayedReasoning:
    """One validated provider reasoning item and its public input index.

    Attributes:
        index: The item's position in the caller's ``input`` array.
        block: The provider-opaque encrypted reasoning or the gateway-sealed carrier.
        visible: The caller-visible summary parts replayed beside a gateway
            carrier, one block per part. Trace capture keeps them; provider
            replay never sees them, since the carrier holds the authenticated text.
    """

    index: int
    block: EncryptedReasoningBlock | SealedReasoningContentBlock
    visible: tuple[ExposedReasoningContentBlock, ...] = ()


@dataclass(frozen=True)
class ReplayedMessage:
    """One validated canonical Responses message item.

    Attributes:
        index: Position of this entry in the ordered sequence.
        message: Canonical message reconstructed from the input.
    """

    index: int
    message: GatewayMessage


@dataclass(frozen=True)
class ReplayedFunctionCall:
    """One validated assistant function call.

    Attributes:
        index: Position of this entry in the ordered sequence.
        call: Invocation replayed at this position.
    """

    index: int
    call: ToolCall


@dataclass(frozen=True)
class ReplayedNativeItem:
    """One input item carried byte-for-byte (see ``NATIVE_INPUT_ITEMS``).

    Attributes:
        index: Position of this entry in the ordered sequence.
        role: Participant that contributed this message.
        item: Original native item retained for replay.
    """

    index: int
    role: NativeInputRole
    item: JsonObject


@dataclass(frozen=True)
class ReplayedFunctionOutput:
    """One validated function result.

    ``name`` and ``namespace`` are the optional tool attribution Codex
    serializes on outputs of namespaced calls, re-emitted verbatim; ``caller``
    is SDK 3.0's opaque programmatic tool-calling attribution, re-emitted the
    same way.

    Attributes:
        index: Position of this entry in the ordered sequence.
        call_id: Identifier linking the invocation to its result.
        output: Result returned for the matching tool invocation.
        name: Tool name as declared on the request.
        namespace: Namespace qualifying the tool name.
        caller: Provider attribution for the tool caller.
        content_parts: Ordered canonical parts when the SDK list form carried an image beside text;
            empty for the plain-text form, whose message shape is unchanged.
    """

    index: int
    call_id: str
    output: str
    name: str | None = None
    namespace: str | None = None
    caller: JsonObject | None = None
    content_parts: tuple[MessageContentPart, ...] = ()


ReplayedInput = (
    ReplayedReasoning
    | ReplayedMessage
    | ReplayedFunctionCall
    | ReplayedFunctionOutput
    | ReplayedNativeItem
)


def responses_input_messages(value: str | tuple[ReplayedInput, ...]) -> tuple[GatewayMessage, ...]:
    """Convert replay items while keeping one Fireworks assistant segment indivisible.

    Native Responses output indexes reflect the first observed provider delta, so a
    Fireworks text item may appear before its reasoning carrier. The carrier authenticates
    the complete assistant text and calls, therefore all contiguous assistant output items
    are collected before reconstructing that turn instead of assuming reasoning is first.
    """
    if isinstance(value, str):
        return (GatewayMessage(role="user", content=value),)
    messages: list[GatewayMessage] = []
    segment: list[ReplayedReasoning | ReplayedMessage | ReplayedFunctionCall] = []

    def flush_segment() -> None:
        """Emit one contiguous assistant segment without regrouping ordinary OpenAI items."""
        if not segment:
            return
        reasoning = [item.block for item in segment if isinstance(item, ReplayedReasoning)]
        if any(block.kind == "sealed_reasoning_content" for block in reasoning):
            assistant_items = [item for item in segment if isinstance(item, ReplayedMessage)]
            if len(assistant_items) > 1:
                raise invalid_field(
                    f"input.{assistant_items[1].index}",
                    "A gateway reasoning-carrier continuation may contain only one "
                    "assistant message item.",
                )
            content = assistant_items[0].message.content if assistant_items else None
            calls = tuple(item.call for item in segment if isinstance(item, ReplayedFunctionCall))
            messages.append(
                GatewayMessage(
                    role="assistant",
                    content=content,
                    tool_calls=calls,
                    provider_reasoning=tuple(reasoning),
                    capture_only_reasoning=tuple(
                        visible
                        for item in segment
                        if isinstance(item, ReplayedReasoning)
                        for visible in item.visible
                    ),
                )
            )
            segment.clear()
            return

        pending: list[EncryptedReasoningBlock | SealedReasoningContentBlock] = []
        pending_calls: list[ToolCall] = []

        def flush_calls() -> None:
            """Emit contiguous provider calls as one assistant turn."""
            if not pending_calls:
                return
            messages.append(
                GatewayMessage(
                    role="assistant",
                    tool_calls=tuple(pending_calls),
                    provider_reasoning=tuple(pending),
                )
            )
            pending.clear()
            pending_calls.clear()

        for item in segment:
            if isinstance(item, ReplayedReasoning):
                flush_calls()
                pending.append(item.block)
            elif isinstance(item, ReplayedMessage):
                flush_calls()
                messages.append(
                    item.message.model_copy(update={"provider_reasoning": tuple(pending)})
                )
                pending.clear()
            else:
                pending_calls.append(item.call)
        flush_calls()
        if pending:
            messages.append(GatewayMessage(role="assistant", provider_reasoning=tuple(pending)))
        segment.clear()

    # Assistant output items of the current run, with any developer or system
    # instructions a client recorded between them (see ``flush_run``).
    run: list[ReplayedReasoning | ReplayedMessage | ReplayedFunctionCall] = []

    def flush_run() -> None:
        """Emit one assistant output run, keeping a carrier with its own tool turn.

        Codex records items as they stream and can append a developer reminder
        after a function call it is already executing but before that turn's
        reasoning item lands, so a gateway carrier arrives separated from its
        calls by an instruction. A response that issued a function call cannot be
        followed by another response before the call's output, so in a run that
        holds a carrier, an instruction recorded after a function call or a
        carrier belongs inside that tool turn: the turn is rebuilt whole and the
        instruction follows it, ahead of the tool outputs. An instruction before
        either still delimits two responses, and a run without a carrier keeps
        every item in its original position.
        """
        carried = any(
            isinstance(item, ReplayedReasoning) and item.block.kind == "sealed_reasoning_content"
            for item in run
        )
        trailing: list[GatewayMessage] = []
        # Tracked, not rescanned, so a long run stays linear. A carrier is only
        # ever sealed on a tool turn, so one seen before an instruction marks an
        # unfinished tool turn exactly as a call does.
        in_tool_turn = False
        for item in run:
            if not _is_instruction(item):
                segment.append(item)
                in_tool_turn = (
                    in_tool_turn
                    or isinstance(item, ReplayedFunctionCall)
                    or (
                        isinstance(item, ReplayedReasoning)
                        and item.block.kind == "sealed_reasoning_content"
                    )
                )
            elif carried and in_tool_turn:
                trailing.append(item.message)
            else:
                flush_segment()
                messages.append(item.message)
        flush_segment()
        messages.extend(trailing)
        run.clear()

    for item in value:
        if isinstance(item, ReplayedNativeItem):
            # Native items break the assistant segment and keep their exact
            # position; the payload builder re-emits them verbatim.
            flush_run()
            messages.append(GatewayMessage(role=item.role, provider_native_item=item.item))
        elif isinstance(item, ReplayedMessage) and _is_instruction(item) and run:
            run.append(item)
        elif isinstance(item, ReplayedMessage) and item.message.role != "assistant":
            flush_run()
            messages.append(item.message)
        elif isinstance(item, ReplayedFunctionOutput):
            flush_run()
            messages.append(
                GatewayMessage(
                    role="tool",
                    content=item.output,
                    content_parts=item.content_parts,
                    tool_call_id=item.call_id,
                    provider_tool_name=item.name,
                    provider_tool_namespace=item.namespace,
                    provider_tool_caller=item.caller,
                )
            )
        else:
            run.append(item)
    flush_run()
    return tuple(messages)


def _is_instruction(
    item: ReplayedReasoning | ReplayedMessage | ReplayedFunctionCall,
) -> TypeGuard[ReplayedMessage]:
    """Return whether a replayed item is a developer or system instruction message."""
    return isinstance(item, ReplayedMessage) and item.message.role in {"developer", "system"}
