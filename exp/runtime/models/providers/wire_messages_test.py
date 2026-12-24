"""Tests for translating gateway messages to provider wires.

Wire-message translation is covered through the payload builders in
:mod:`exp.runtime.models.providers.streaming_requests_test`; the Anthropic
empty-block conversion contract is pinned here beside its module.
"""

from exp.common.models.content import ImageContentPart, TextContentPart
from exp.runtime.gateway.contracts import GatewayMessage, GatewayRequest
from exp.runtime.models.providers.wire_messages import anthropic_blocks


def test_empty_text_blocks_drop_loss_free_on_the_anthropic_wire() -> None:
    """Drop empty Messages text blocks without losing content.

    The wire rejects empty text content blocks post-dispatch ("text content
    blocks must be non-empty"; 2026-09-05, six orgs on claude-fable routes), and
    an empty block carries nothing, so conversion drops it wherever other
    content keeps the array non-empty.
    """
    multimodal = GatewayMessage(
        role="user",
        content="look",
        content_parts=(
            TextContentPart(text=""),
            ImageContentPart(media_type="image/png", data="aGk="),
            TextContentPart(text="look"),
        ),
    )
    _role, blocks = anthropic_blocks(multimodal)
    assert [block["type"] for block in blocks] == ["image", "text"]
    assert blocks[1]["text"] == "look"

    marked = GatewayMessage(
        role="user",
        content="real",
        provider_text_blocks=(
            {"type": "text", "text": ""},
            {"type": "text", "text": "real", "cache_control": {"type": "ephemeral"}},
        ),
    )
    _role, blocks = anthropic_blocks(marked)
    assert blocks == [{"type": "text", "text": "real", "cache_control": {"type": "ephemeral"}}]

    # A breakpoint on a dropped TRAILING empty block migrates to the retained
    # neighbor: an empty block adds no bytes, so the cache boundary is
    # byte-identical and the prefix keeps billing cached (the block-cache
    # incident class).
    trailing_marker = GatewayMessage(
        role="user",
        content="real",
        provider_text_blocks=(
            {"type": "text", "text": "real"},
            {"type": "text", "text": "", "cache_control": {"type": "ephemeral"}},
        ),
    )
    _role, blocks = anthropic_blocks(trailing_marker)
    assert blocks == [{"type": "text", "text": "real", "cache_control": {"type": "ephemeral"}}]

    # A marker on a dropped LEADING empty block lands on the first retained
    # block (a wider, still valid breakpoint), and never overwrites one the
    # retained block already carries.
    leading_marker = GatewayMessage(
        role="user",
        content="real",
        provider_text_blocks=(
            {"type": "text", "text": "", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "real"},
        ),
    )
    _role, blocks = anthropic_blocks(leading_marker)
    assert blocks == [{"type": "text", "text": "real", "cache_control": {"type": "ephemeral"}}]

    # The same migration applies on the multimodal path, where Claude Code's
    # turn-final marker can land on an empty trailing block.
    multimodal_marker = GatewayMessage(
        role="user",
        content="look",
        content_parts=(
            TextContentPart(text="look"),
            ImageContentPart(media_type="image/png", data="aGk="),
            TextContentPart(text=""),
        ),
        provider_text_blocks=(
            {"type": "text", "text": "look"},
            {"type": "text", "text": "", "cache_control": {"type": "ephemeral"}},
        ),
    )
    _role, blocks = anthropic_blocks(multimodal_marker)
    assert blocks[0] == {"type": "text", "text": "look", "cache_control": {"type": "ephemeral"}}
    assert [block["type"] for block in blocks] == ["text", "image"]

    # An all-empty marked run can only exist on an all-empty turn (the model
    # requires the blocks to flatten to the content); it falls back to the
    # flattened string, and route admission refuses the whole-empty user turn
    # by name before an Anthropic dispatch.
    hollow = GatewayMessage(
        role="user",
        content="",
        provider_text_blocks=({"type": "text", "text": ""},),
    )
    _role, blocks = anthropic_blocks(hollow)
    assert blocks == [{"type": "text", "text": ""}]

    tool = GatewayMessage(
        role="tool",
        content="",
        tool_call_id="call-1",
        content_parts=(
            TextContentPart(text=""),
            ImageContentPart(media_type="image/png", data="aGk="),
        ),
    )
    _role, blocks = anthropic_blocks(tool)
    run = blocks[0]["content"]
    assert isinstance(run, list)
    assert [block["type"] for block in run if isinstance(block, dict)] == ["image"]


def test_assistant_turns_with_no_readable_text_dispatch_as_an_empty_array() -> None:
    """Use an empty content array for unreadable assistant turns.

    The wire rejects an empty text block anywhere and an all-whitespace
    assistant turn, yet accepts an empty assistant content array in any
    position and whitespace text beside another block (verified live
    2026-09-05 on fable-5-1 and sonnet-4-6). Production kept hitting
    "text content blocks must be non-empty" about once a minute on
    chat_completions after the tool-call-only shape was fixed; these are the
    remaining Chat shapes.
    """
    from exp.runtime.gateway.contracts import ThinkingBlock, ToolCall

    call = ToolCall(call_id="call-1", name="lookup", arguments={}, raw_arguments="{}")
    # An empty assistant turn alone (a replayed cut-off or refused turn).
    _role, blocks = anthropic_blocks(GatewayMessage(role="assistant", content=""))
    assert blocks == []
    # A whitespace-only assistant turn alone.
    _role, blocks = anthropic_blocks(GatewayMessage(role="assistant", content=" \n"))
    assert blocks == []
    # Whitespace beside a tool call is accepted by the wire and kept verbatim
    # (the bytes a caller echoes back from the model's own output).
    _role, blocks = anthropic_blocks(
        GatewayMessage(role="assistant", content="\n\n", tool_calls=(call,))
    )
    assert [block["type"] for block in blocks] == ["text", "tool_use"]
    assert blocks[0]["text"] == "\n\n"
    # An empty string beside a tool call still drops (empty is rejected anywhere).
    _role, blocks = anthropic_blocks(
        GatewayMessage(role="assistant", content="", tool_calls=(call,))
    )
    assert [block["type"] for block in blocks] == ["tool_use"]
    # A thinking block is readable content, so the turn is not empty.
    _role, blocks = anthropic_blocks(
        GatewayMessage(
            role="assistant",
            content="",
            provider_reasoning=(ThinkingBlock(text="hmm", signature="sig"),),
        )
    )
    assert [block["type"] for block in blocks] == ["thinking"]
    # Cache-marked assistant runs drop their empty blocks with the breakpoint
    # migrated, exactly like user runs.
    _role, blocks = anthropic_blocks(
        GatewayMessage(
            role="assistant",
            content="real",
            provider_text_blocks=(
                {"type": "text", "text": "real"},
                {"type": "text", "text": "", "cache_control": {"type": "ephemeral"}},
            ),
        )
    )
    assert blocks == [{"type": "text", "text": "real", "cache_control": {"type": "ephemeral"}}]


def _native_tools_request(function_names: list[str], native_indexes: list[int]) -> GatewayRequest:
    """Build a request with native tools at caller-selected positions."""
    from exp.runtime.gateway.contracts import (
        GatewayApiSurface,
        GatewayProviderNativeTool,
        GatewayToolDefinition,
    )

    return GatewayRequest(
        surface=GatewayApiSurface.RESPONSES,
        messages=(GatewayMessage(role="user", content="hi"),),
        tools=tuple(
            GatewayToolDefinition(name=name, parameters={"type": "object"})
            for name in function_names
        ),
        provider_native_tools=tuple(
            GatewayProviderNativeTool(index=index, tool={"type": "web_search", "n": index})
            for index in native_indexes
        ),
    )


def _tool_labels(payload: dict) -> list[str]:
    """Read function names and native tool types in emitted order."""
    return [
        tool["name"] if tool["type"] == "function" else f"native{tool['n']}"
        for tool in payload["tools"]
    ]


def test_native_tools_keep_caller_positions_when_indexes_are_contiguous() -> None:
    """Preserve contiguous native tool positions."""
    from exp.runtime.models.providers.wire_messages import add_openai_tools

    payload: dict = {}
    add_openai_tools(payload, _native_tools_request(["a", "b"], [0, 2]), responses=True)
    assert _tool_labels(payload) == ["native0", "a", "native2", "b"]


def test_native_tools_survive_a_shrunken_function_list() -> None:
    """Tool search can drop functions after decode; the merge must not raise."""
    from exp.runtime.models.providers.wire_messages import add_openai_tools

    decoded = _native_tools_request(["a", "b", "c"], [1, 4])
    # model_copy skips validation, exactly as tool_search/plan.py rewrites tools.
    planned = decoded.model_copy(update={"tools": decoded.tools[:1]})
    payload: dict = {}
    add_openai_tools(payload, planned, responses=True)
    assert _tool_labels(payload) == ["a", "native1", "native4"]


def test_native_tools_with_extra_functions_append_the_rest() -> None:
    """Append additional function tools after restoring native positions."""
    from exp.runtime.models.providers.wire_messages import add_openai_tools

    payload: dict = {}
    add_openai_tools(payload, _native_tools_request(["a", "b", "c", "d"], [1]), responses=True)
    assert _tool_labels(payload) == ["a", "native1", "b", "c", "d"]
