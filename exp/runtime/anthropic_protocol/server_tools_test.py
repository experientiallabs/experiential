"""Tests for Anthropic server tool declarations and request normalization."""

from __future__ import annotations

import pytest

from exp.common.core.artifacts import JsonObject
from exp.runtime.anthropic_protocol.requests import (
    decode_messages,
)
from exp.runtime.anthropic_protocol.requests_test import _body, _tool
from exp.runtime.models.providers.wire_messages import (
    ANTHROPIC_ADVISOR_TOOL_BETA,
    anthropic_request_headers,
)
from exp.runtime.openai_protocol.errors import OpenAIProtocolError


def test_the_prod_failing_web_search_tool_shape_decodes() -> None:
    """The exact Claude Code WebSearch entry decodes and carries verbatim.

    Production incident (2026-08-31 class): the strict custom-tool model
    400d every session with WebSearch enabled because the server tool entry
    carries no input_schema.
    """
    server_entry: JsonObject = {
        "type": "web_search_20250305",
        "name": "web_search",
        "max_uses": 8,
    }
    decoded = decode_messages(
        _body(
            tools=[
                {"name": "Bash", "description": "run", "input_schema": {"type": "object"}},
                server_entry,
            ],
            tool_choice={"type": "auto"},
        )
    )
    request = decoded.request
    assert tuple(tool.name for tool in request.tools) == ("Bash",)
    # The carried entry equals the raw payload object byte-for-byte.
    assert request.provider_server_tools == (server_entry,)


def test_every_verified_web_search_version_decodes() -> None:
    """All live-verified web_search versions pass the accept table."""
    for tool_type in ("web_search_20250305", "web_search_20260209", "web_search_20260318"):
        decoded = decode_messages(_body(tools=[{"type": tool_type, "name": "web_search"}]))
        entries = decoded.request.provider_server_tools
        assert len(entries) == 1 and entries[0]["type"] == tool_type


def test_unserved_server_tool_types_are_rejected_by_name() -> None:
    """A classified-but-unserved or unknown server tool type 400s loudly."""
    for tool_type in ("web_fetch_20250910", "code_execution_20250522", "someday_20990101"):
        with pytest.raises(OpenAIProtocolError) as error:
            decode_messages(_body(tools=[{"type": tool_type, "name": "t"}]))
        assert error.value.status_code == 400
        assert tool_type in error.value.detail.message
        assert "web_search_20250305" in error.value.detail.message


def test_malformed_server_tool_entries_are_rejected() -> None:
    """A non-pattern type or a nameless server entry stays a validation error."""
    for entry in (
        {"type": "Web Search!", "name": "web_search"},
        {"type": "web_search_20250305"},
    ):
        with pytest.raises(OpenAIProtocolError) as error:
            decode_messages(_body(tools=[entry]))
        assert error.value.status_code == 400


def test_the_advisor_tool_declaration_decodes_and_forwards_with_its_beta() -> None:
    """Claude Code's advisor declaration decodes, carries verbatim, and gets its token.

    Claude Code declares ``advisor_20260301`` on every request once a user
    enables the advisor. The entry rides the verbatim server-tool carrier
    like web_search, and the dispatch adds ``advisor-tool-2026-03-01``
    whether or not the caller sent it.
    """
    advisor: JsonObject = {
        "type": "advisor_20260301",
        "name": "advisor",
        "model": "claude-opus-5-5",
        "max_uses": 3,
        "max_tokens": 2048,
        "caching": {"type": "ephemeral", "ttl": "5m"},
    }
    for beta in (ANTHROPIC_ADVISOR_TOOL_BETA, None):
        decoded = decode_messages(
            _body(
                tools=[
                    {"name": "Bash", "description": "run", "input_schema": {"type": "object"}},
                    advisor,
                ]
            ),
            anthropic_beta=beta,
        ).request
        assert tuple(tool.name for tool in decoded.tools) == ("Bash",)
        assert decoded.provider_server_tools == (advisor,)
        assert decoded.ignored_parameters == ()
        headers = anthropic_request_headers({"x-api-key": "k"}, decoded)
        assert headers["anthropic-beta"] == ANTHROPIC_ADVISOR_TOOL_BETA


def test_a_minimal_advisor_declaration_with_unknown_fields_forwards_verbatim() -> None:
    """Only ``type``, ``name`` and ``model`` are required; extra provider fields ride along."""
    advisor: JsonObject = {
        "type": "advisor_20260301",
        "name": "advisor",
        "model": "claude-opus-5-5",
        "cache_control": {"type": "ephemeral"},
        "defer_loading": False,
        "some_future_field": {"x": 1},
    }
    decoded = decode_messages(_body(tools=[advisor])).request
    assert decoded.provider_server_tools == (advisor,)


@pytest.mark.parametrize(
    ("entry", "param"),
    [
        ({"type": "advisor_20260301", "name": "advisor"}, "tools.0.model"),
        ({"type": "advisor_20260301", "name": "advisor", "model": ""}, "tools.0.model"),
        ({"type": "advisor_20260301", "name": "advisor", "model": 5}, "tools.0.model"),
        ({"type": "advisor_20260301", "name": "consult", "model": "m"}, "tools.0.name"),
        (
            {"type": "advisor_20260301", "name": "advisor", "model": "m", "max_uses": 0},
            "tools.0.max_uses",
        ),
        (
            {"type": "advisor_20260301", "name": "advisor", "model": "m", "max_uses": "2"},
            "tools.0.max_uses",
        ),
        (
            {"type": "advisor_20260301", "name": "advisor", "model": "m", "max_tokens": 512},
            "tools.0.max_tokens",
        ),
        (
            {
                "type": "advisor_20260301",
                "name": "advisor",
                "model": "m",
                "caching": {"type": "ephemeral", "ttl": "10m"},
            },
            "tools.0.caching.ttl",
        ),
        (
            {"type": "advisor_20260301", "name": "advisor", "model": "m", "caching": "on"},
            "tools.0.caching",
        ),
    ],
)
def test_a_malformed_advisor_declaration_is_rejected_by_field(
    entry: JsonObject, param: str
) -> None:
    """A malformed advisor entry is a named 400 here, never a provider error."""
    with pytest.raises(OpenAIProtocolError) as error:
        decode_messages(_body(tools=[entry]))
    assert error.value.status_code == 400
    assert error.value.detail.param == param


def test_web_search_server_tool_also_normalizes_into_a_gateway_search() -> None:
    """The verbatim carrier stays for Anthropic rungs; other routes get the gateway search."""
    decoded = decode_messages(
        _body(
            tools=[
                {
                    "type": "web_search_20250305",
                    "name": "web_search",
                    "max_uses": 3,
                    "blocked_domains": ["spam.example"],
                    "user_location": {"type": "approximate", "city": "Bern"},
                }
            ]
        )
    )
    search = decoded.request.web_search
    assert search is not None
    assert search.declared_as == "messages_server_tool"
    assert search.max_uses == 3
    assert search.blocked_domains == ("spam.example",)
    assert search.user_location == {"type": "approximate", "city": "Bern"}
    assert decoded.request.provider_server_tools[0]["type"] == "web_search_20250305"
    plain = decode_messages(_body())
    assert plain.request.web_search is None
    with pytest.raises(OpenAIProtocolError) as error:
        decode_messages(
            _body(
                tools=[
                    {
                        "type": "web_search_20250305",
                        "name": "web_search",
                        "allowed_domains": ["a.com"],
                        "blocked_domains": ["b.com"],
                    }
                ]
            )
        )
    assert error.value.detail.param == "tools.0"


def test_tool_search_server_tools_are_accepted_and_normalized() -> None:
    """Anthropic's tool-search declarations are served (natively or by the gateway)."""
    decoded = decode_messages(
        _body(
            tools=[
                {"name": "deferred", "input_schema": {"type": "object"}, "defer_loading": True},
                {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"},
            ]
        )
    )
    search = decoded.request.tool_search
    assert search is not None
    assert search.declared_as == "messages_server_tool"
    assert search.mode == "regex"
    assert search.tool_type == "tool_search_tool_regex_20251119"
    assert search.tool_name == "tool_search_tool_regex"
    assert decoded.request.tools[0].defer_loading is True
    assert decoded.request.provider_server_tools[0]["type"] == "tool_search_tool_regex_20251119"
    bm25 = decode_messages(
        _body(tools=[{"type": "tool_search_tool_bm25", "name": "tool_search_tool_bm25"}])
    )
    assert bm25.request.tool_search is not None and bm25.request.tool_search.mode == "bm25"


def test_a_tool_definition_reusing_a_server_tool_name_is_refused() -> None:
    """A definition may not take a server tool's name (``tool_name_conflict``)."""
    with pytest.raises(OpenAIProtocolError) as excinfo:
        decode_messages(
            _body(
                tools=[{"type": "web_search_20250305", "name": "web_search"}],
                messages=[
                    {"role": "user", "content": "hi"},
                    {
                        "role": "system",
                        "content": [
                            {
                                "type": "tool_addition",
                                "tool": {
                                    "type": "tool_definition",
                                    "definition": _tool("web_search"),
                                },
                            }
                        ],
                    },
                ],
            )
        )
    assert excinfo.value.detail.param == "messages.1.content.0.tool.definition.name"
    assert "is already used by a server tool" in excinfo.value.detail.message
