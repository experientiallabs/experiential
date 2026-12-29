"""Gemini field spellings and count request validation."""

from __future__ import annotations

import pytest

from exp.runtime.google_protocol.requests import (
    decode_generate_content,
    decode_generate_content_count_tokens,
)
from exp.runtime.google_protocol.requests_test import _body, _error
from exp.runtime.openai_protocol.errors import OpenAIProtocolError


def test_snake_case_spellings_and_schema_enums_decode() -> None:
    """Google's protobuf JSON mapping accepts both spellings and upper-case Schema types."""
    decoded = decode_generate_content(
        {
            "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
            "system_instruction": {"parts": [{"text": "a"}, {"text": "b"}]},
            "generation_config": {
                "max_output_tokens": 8,
                "response_mime_type": "application/json",
                "response_schema": {
                    "type": "OBJECT",
                    "properties": {"n": {"type": "INTEGER", "nullable": True, "enum": [1]}},
                    "additional_properties": {"type": "STRING", "nullable": True},
                },
            },
            "tool_config": {"function_calling_config": {"mode": "NONE"}},
        },
        model="m",
        stream=False,
    )
    request = decoded.request
    assert request.messages[0].content == "a\n\nb"
    assert request.maximum_output_tokens == 8
    assert request.tool_choice == "none"
    assert request.structured_text is not None
    # Google's OpenAPI ``nullable`` becomes a null alternative to the whole node.
    assert request.structured_text.json_schema == {
        "type": "object",
        "properties": {"n": {"anyOf": [{"type": "integer", "enum": [1]}, {"type": "null"}]}},
        "additionalProperties": {"anyOf": [{"type": "string"}, {"type": "null"}]},
    }
    assert request.structured_text_parameter == "generationConfig.responseSchema"


def test_count_tokens_accepts_contents_or_a_wrapped_request() -> None:
    """Both of Google's count shapes decode; a count never streams and may lack a ceiling."""
    bare = decode_generate_content_count_tokens(
        {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}, model="m"
    )
    assert bare.request.maximum_output_tokens is None and bare.request.stream is False
    wrapped = decode_generate_content_count_tokens(
        {
            "generateContentRequest": {
                "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
                "generationConfig": {"maxOutputTokens": 5},
            }
        },
        model="m",
    )
    assert wrapped.request.maximum_output_tokens == 5
    with pytest.raises(OpenAIProtocolError) as caught:
        decode_generate_content_count_tokens({}, model="m")
    assert caught.value.detail.param == "contents"


def test_a_malformed_nullable_in_a_declaration_names_the_tools_field() -> None:
    """A schema rejection names the field the caller sent it in, never responseSchema."""
    error = _error(
        _body(
            tools=[
                {
                    "functionDeclarations": [
                        {"name": "f", "parameters": {"type": "OBJECT", "nullable": "yes"}}
                    ]
                }
            ]
        )
    )
    assert error.detail.param == "tools.0.functionDeclarations"
