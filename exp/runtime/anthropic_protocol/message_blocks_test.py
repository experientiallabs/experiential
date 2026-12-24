"""Tests for replaying Anthropic Messages content blocks and citations."""

from __future__ import annotations

import pytest

from exp.common.core.artifacts import JsonObject
from exp.runtime.anthropic_protocol.requests import (
    decode_messages,
)
from exp.runtime.anthropic_protocol.requests_test import _body
from exp.runtime.models.providers.wire_messages import (
    ANTHROPIC_ADVISOR_TOOL_BETA,
    anthropic_request_headers,
)
from exp.runtime.openai_protocol.errors import OpenAIProtocolError


def _echoed_web_search_turn() -> list[JsonObject]:
    """The assistant blocks a served WebSearch turn echoes back (live shape)."""
    return [
        {
            "type": "server_tool_use",
            "id": "srvtoolu_fixture",
            "name": "web_search",
            "input": {"query": "current stable Python"},
        },
        {
            "type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_fixture",
            "content": [
                {
                    "type": "web_search_result",
                    "title": "Python versions",
                    "url": "https://www.python.org/doc/versions/",
                    "encrypted_content": "Et8QCioIExgC",
                    "page_age": "March 12, 2026",
                }
            ],
            "caller": {"type": "direct"},
        },
        {
            "citations": [
                {
                    "type": "web_search_result_location",
                    "cited_text": "Python 3.14.7, released on 5 August 2026",
                    "url": "https://www.python.org/doc/versions/",
                    "title": "Python versions",
                    "encrypted_index": "Eo8BCioIExgC",
                }
            ],
            "type": "text",
            "text": "The current stable Python version is 3.14.7.",
        },
    ]


def test_echoed_server_tool_turn_rides_the_verbatim_block_carrier() -> None:
    """A turn-2 echo decodes into ordered verbatim per-block messages.

    The echoed turn (server_tool_use, web_search_tool_result, cited text)
    must round-trip byte-faithfully: every block, extras and provider-issued
    encrypted payloads included, becomes one whole-message carrier at its
    position.
    """
    blocks = _echoed_web_search_turn()
    decoded = decode_messages(
        _body(
            messages=[
                {"role": "user", "content": "search please"},
                {"role": "assistant", "content": blocks},
                {"role": "user", "content": "thanks, just the version"},
            ],
            tools=[{"type": "web_search_20250305", "name": "web_search", "max_uses": 2}],
        )
    )
    messages = decoded.request.messages
    assert [message.role for message in messages] == [
        "user",
        "assistant",
        "assistant",
        "assistant",
        "user",
    ]
    carried = [
        message.provider_anthropic_block
        for message in messages
        if message.provider_anthropic_block is not None
    ]
    assert carried == blocks
    assert messages[-1].content == "thanks, just the version"


def _echoed_advisor_turn(result_content: JsonObject) -> list[JsonObject]:
    """The assistant blocks an advisor consult echoes back (documented shape)."""
    return [
        {"type": "text", "text": "Let me consult the advisor on this."},
        {"type": "server_tool_use", "id": "srvtoolu_adv", "name": "advisor", "input": {}},
        {"type": "advisor_tool_result", "tool_use_id": "srvtoolu_adv", "content": result_content},
        {"type": "text", "text": "Here is the implementation."},
    ]


_ADVISOR_RESULT_VARIANTS: tuple[JsonObject, ...] = (
    {"type": "advisor_result", "text": "Close the input channel first.", "stop_reason": "end_turn"},
    {"type": "advisor_redacted_result", "encrypted_content": "EqQBCkYIBRgCIiQ5ZjE0"},
    {"type": "advisor_tool_result_error", "error_code": "overloaded"},
)


@pytest.mark.parametrize("result_content", _ADVISOR_RESULT_VARIANTS)
def test_echoed_advisor_turn_rides_the_verbatim_block_carrier(result_content: JsonObject) -> None:
    """Advisor history decodes like any echoed server-tool turn, every result variant.

    A client that consulted the advisor resends its ``advisor_tool_result``
    on every later turn. Anthropic keeps the block valid after the tool
    leaves ``tools`` (the case here: no ``advisor_20260301`` tool is
    declared) and tells callers to round-trip it verbatim, encrypted
    variant included.
    """
    blocks = _echoed_advisor_turn(result_content)
    decoded = decode_messages(
        _body(
            messages=[
                {"role": "user", "content": "build a worker pool"},
                {"role": "assistant", "content": blocks},
                {"role": "user", "content": "now add tests"},
            ]
        ),
        anthropic_beta=f"claude-code-20250219,{ANTHROPIC_ADVISOR_TOOL_BETA}",
    ).request
    messages = decoded.messages
    assert [message.role for message in messages] == [
        "user",
        "assistant",
        "assistant",
        "assistant",
        "assistant",
        "user",
    ]
    assert messages[1].content == "Let me consult the advisor on this."
    assert [message.provider_anthropic_block for message in messages[2:4]] == blocks[1:3]
    assert messages[4].content == "Here is the implementation."
    # The caller's token is field-bound: neither relayed as sent nor disclosed
    # as dropped, and the dispatch adds it beside the history that needs it.
    assert ANTHROPIC_ADVISOR_TOOL_BETA not in decoded.provider_beta_tokens
    assert f"anthropic-beta.{ANTHROPIC_ADVISOR_TOOL_BETA}" not in decoded.ignored_parameters
    headers = anthropic_request_headers({"x-api-key": "k"}, decoded)
    assert headers["anthropic-beta"] == ANTHROPIC_ADVISOR_TOOL_BETA

    # A caller that omits the token still gets it on the dispatch.
    bare = decode_messages(
        _body(
            messages=[
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": blocks[1:3]},
                {"role": "user", "content": "next"},
            ]
        )
    ).request
    assert anthropic_request_headers({"x-api-key": "k"}, bare)["anthropic-beta"] == (
        ANTHROPIC_ADVISOR_TOOL_BETA
    )


def test_advisor_token_without_advisor_history_is_a_no_op() -> None:
    """Echoed web search alone, or the bare token, never adds the advisor beta."""
    bare = decode_messages(_body(), anthropic_beta=ANTHROPIC_ADVISOR_TOOL_BETA).request
    assert bare.provider_beta_tokens == ()
    assert bare.ignored_parameters == ()
    assert "anthropic-beta" not in anthropic_request_headers({"x-api-key": "k"}, bare)
    search = decode_messages(
        _body(
            messages=[
                {"role": "user", "content": "search please"},
                {"role": "assistant", "content": _echoed_web_search_turn()},
                {"role": "user", "content": "thanks"},
            ],
            tools=[{"type": "web_search_20250305", "name": "web_search"}],
        )
    ).request
    assert "anthropic-beta" not in anthropic_request_headers({"x-api-key": "k"}, search)


def test_cited_text_splits_around_plain_assistant_text_in_order() -> None:
    """Plain text merges as content while cited text carries verbatim."""
    decoded = decode_messages(
        _body(
            messages=[
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Let me check."},
                        {
                            "type": "text",
                            "text": "It is 3.14.7.",
                            "citations": [{"type": "web_search_result_location"}],
                        },
                        {"type": "text", "text": "Anything else?"},
                    ],
                },
                {"role": "user", "content": "no"},
            ]
        )
    )
    assistant = decoded.request.messages[1:4]
    assert assistant[0].content == "Let me check."
    assert assistant[1].provider_anthropic_block == {
        "type": "text",
        "text": "It is 3.14.7.",
        "citations": [{"type": "web_search_result_location"}],
    }
    assert assistant[2].content == "Anything else?"


def test_uncited_citation_shapes_stay_on_the_plain_text_path() -> None:
    """The SDK accumulator's null and empty citations decode as plain text."""
    for citations in (None, []):
        decoded = decode_messages(
            _body(
                messages=[
                    {"role": "user", "content": "hi"},
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "ok", "citations": citations}],
                    },
                    {"role": "user", "content": "next"},
                ]
            )
        )
        assistant = decoded.request.messages[1]
        assert assistant.content == "ok"
        assert assistant.provider_anthropic_block is None


def test_server_tool_blocks_and_citations_are_assistant_only() -> None:
    """Server-tool output shapes in a user turn are rejected with the field."""
    for content in (
        [{"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}}],
        [{"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []}],
        [{"type": "advisor_tool_result", "tool_use_id": "srvtoolu_1", "content": {}}],
        [{"type": "text", "text": "hi", "citations": [{"type": "char_location"}]}],
    ):
        with pytest.raises(OpenAIProtocolError) as error:
            decode_messages(_body(messages=[{"role": "user", "content": content}]))
        assert error.value.status_code == 400
        assert "assistant" in error.value.detail.message


def test_tool_search_result_blocks_in_history_are_accepted() -> None:
    """Accept a prior search result alongside the matching server tool use."""
    decoded = decode_messages(
        _body(
            messages=[
                {"role": "user", "content": "find a weather tool"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "server_tool_use",
                            "id": "srvtoolu_1",
                            "name": "tool_search_tool_bm25",
                            "input": {"query": "weather"},
                        },
                        {
                            "type": "tool_search_tool_result",
                            "tool_use_id": "srvtoolu_1",
                            "content": {
                                "type": "tool_search_tool_search_result",
                                "tool_references": [
                                    {"type": "tool_reference", "tool_name": "get_weather"}
                                ],
                            },
                        },
                        {"type": "text", "text": "Found it."},
                    ],
                },
                {"role": "user", "content": "Use it."},
            ]
        )
    )
    assert len(decoded.request.messages) >= 3
