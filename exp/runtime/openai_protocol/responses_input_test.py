"""Tests for replaying Responses messages, hosted items and function outputs."""

from __future__ import annotations

from typing import cast

import pytest

from exp.common.core.artifacts import JsonObject
from exp.common.models.content import (
    ImageContentPart,
)
from exp.runtime.models.providers.streaming_requests import (
    openai_responses_stream_payload,
)
from exp.runtime.openai_protocol.errors import OpenAIProtocolError
from exp.runtime.openai_protocol.requests import (
    decode_responses,
)


def test_responses_decoder_replays_output_message_in_provider_order() -> None:
    """A stateless output transcript keeps reasoning, message, and call order."""
    decoded = decode_responses(
        {
            "model": "coding",
            "input": [
                {
                    "type": "reasoning",
                    "id": "rs_0",
                    "status": "completed",
                    "summary": [],
                    "encrypted_content": "opaque",
                },
                {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "I will look that up.",
                            "annotations": [],
                            "logprobs": [],
                        }
                    ],
                },
                {
                    "type": "function_call",
                    "id": "fc_2",
                    "call_id": "call-2",
                    "name": "lookup",
                    "arguments": '{ "q" : "x" }',
                    "status": "completed",
                },
                {"type": "function_call_output", "call_id": "call-2", "output": "found"},
            ],
        }
    )
    payload = openai_responses_stream_payload(
        "gpt-fixture",
        decoded.request,
        supports_temperature=False,
        supports_reasoning=True,
    )
    payload_input = cast(list[JsonObject], payload["input"])
    assert [(item["type"], item.get("id")) for item in payload_input[:3]] == [
        ("reasoning", None),
        ("message", "msg_1"),
        ("function_call", "fc_2"),
    ]
    message_content = cast(list[JsonObject], payload_input[1]["content"])
    assert message_content[0]["text"] == "I will look that up."
    # A replayed reasoning item never carries status (the provider rejects
    # it: "Unknown parameter", verified live 2026-08-29); other item types
    # keep it.
    assert "status" not in payload_input[0]
    assert payload_input[2]["arguments"] == '{ "q" : "x" }'
    assert payload_input[2]["status"] == "completed"


def test_hosted_tool_item_echoes_decode_as_verbatim_native_items() -> None:
    """Keep hosted items in order with roles assigned by the source of each item."""
    web_search = {
        "type": "web_search_call",
        "id": "ws_1",
        "status": "completed",
        "action": {"type": "search", "query": "current stable Python"},
    }
    mcp_call = {
        "type": "mcp_call",
        "id": "mcp_1",
        "server_label": "deepwiki",
        "name": "ask_question",
        "arguments": '{"q": "pi"}',
        "output": "3.14159",
        "status": "completed",
    }
    computer_output = {
        "type": "computer_call_output",
        "call_id": "call_c1",
        "output": {"type": "computer_screenshot", "image_url": "https://example.com/shot.png"},
    }
    decoded = decode_responses(
        {
            "model": "gpt-5.6-sol",
            "input": [
                {"role": "user", "content": "search then act"},
                web_search,
                mcp_call,
                computer_output,
                {"role": "user", "content": "continue"},
            ],
        }
    )
    messages = decoded.request.messages
    assert [message.role for message in messages] == [
        "user",
        "assistant",
        "assistant",
        "tool",
        "user",
    ]
    natives = [
        message.provider_native_item
        for message in messages
        if message.provider_native_item is not None
    ]
    assert natives == [web_search, mcp_call, computer_output]

    payload = openai_responses_stream_payload(
        "gpt-5.6-sol", decoded.request, supports_temperature=False
    )
    assert payload["input"] == [
        {"role": "user", "content": "search then act"},
        web_search,
        mcp_call,
        computer_output,
        {"role": "user", "content": "continue"},
    ]


def test_annotation_bearing_assistant_echoes_decode_and_drop_on_replay() -> None:
    """Validate echoed citations and omit display-only annotations during replay."""
    decoded = decode_responses(
        {
            "model": "gpt-5.6-sol",
            "input": [
                {"role": "user", "content": "search"},
                {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "Python 3.14.7.",
                            "annotations": [
                                {
                                    "type": "url_citation",
                                    "url": "https://www.python.org/doc/versions/",
                                    "title": "Python versions",
                                    "start_index": 0,
                                    "end_index": 14,
                                }
                            ],
                            "logprobs": [],
                        }
                    ],
                },
            ],
        }
    )
    echo = decoded.request.messages[1]
    assert echo.role == "assistant"
    assert echo.content == "Python 3.14.7."
    payload = openai_responses_stream_payload(
        "gpt-5.6-sol", decoded.request, supports_temperature=False
    )
    replayed = cast("list[JsonObject]", payload["input"])[1]
    content = cast("list[JsonObject]", replayed["content"])
    assert content[0]["annotations"] == []


def test_hosted_tool_echo_annotations_require_a_typed_object() -> None:
    """Malformed annotation echoes stay a named 400, never a silent accept."""
    with pytest.raises(OpenAIProtocolError) as rejected:
        decode_responses(
            {
                "model": "gpt-5.6-sol",
                "input": [
                    {
                        "type": "message",
                        "id": "msg_1",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "x",
                                "annotations": [{"url": "https://example.com"}],
                            }
                        ],
                    },
                ],
            }
        )
    assert rejected.value.status_code == 400


def test_a_list_valued_function_output_maps_onto_canonical_tool_parts() -> None:
    """A tool that returns an image beside text serves instead of a 400.

    The SDK types ``function_call_output.output`` as a union of plain text
    and a content-part list; the list form decodes onto the canonical tool
    message (text and image parts) and re-emits as the typed list, so the
    history round-trips on the native Responses wire.
    """
    image_url = "data:image/png;base64,aGk="
    decoded = decode_responses(
        {
            "model": "coding",
            "input": [
                {"type": "function_call", "call_id": "call_s", "name": "shot", "arguments": "{}"},
                {
                    "type": "function_call_output",
                    "call_id": "call_s",
                    "output": [
                        {"type": "input_text", "text": "screenshot:"},
                        {"type": "input_image", "image_url": image_url},
                    ],
                },
            ],
        }
    )
    tool_message = decoded.request.messages[-1]
    assert tool_message.content == "screenshot:"
    assert [part.kind for part in tool_message.content_parts] == ["text", "image"]

    payload = openai_responses_stream_payload(
        "gpt-fixture", decoded.request, supports_temperature=False
    )
    payload_input = cast(list[JsonObject], payload["input"])
    assert payload_input[-1]["type"] == "function_call_output"
    output_value = cast(list[JsonObject], payload_input[-1]["output"])
    assert output_value[0] == {"type": "input_text", "text": "screenshot:"}
    assert output_value[1]["type"] == "input_image"
    assert output_value[1]["image_url"] == image_url


def test_an_image_only_function_output_keeps_its_detail_and_list_shape() -> None:
    """One image tool result stays a typed list, including its detail hint.

    Codex serializes a single text tool result as a string and every other
    body, including one ``input_image``, as an array. Detail ``high`` is the
    level Codex sends when the model cannot request ``original``. The list
    decodes onto the canonical tool message and re-emits with the same part
    and detail, beside an ordinary string result from an earlier shell call.
    """
    image_url = "data:image/png;base64,aGk="
    decoded = decode_responses(
        {
            "model": "gpt-6-astra",
            "stream": True,
            "store": False,
            "tool_choice": "auto",
            "include": ["reasoning.encrypted_content"],
            "reasoning": {"effort": "xhigh"},
            "instructions": "You are a coding agent.",
            "input": [
                {"role": "user", "content": "Inspect the screenshot."},
                {
                    "type": "function_call",
                    "call_id": "call_shell",
                    "name": "exec_command",
                    "arguments": "{}",
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_shell",
                    "output": "exit 0",
                },
                {
                    "type": "function_call",
                    "call_id": "call_image",
                    "name": "view_image",
                    "arguments": '{"path":"shot.png"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_image",
                    "output": [
                        {"type": "input_image", "image_url": image_url, "detail": "high"},
                    ],
                },
            ],
        }
    )
    image_message = decoded.request.messages[-1]
    assert image_message.content == ""
    image_part = image_message.content_parts[0]
    assert isinstance(image_part, ImageContentPart)
    assert image_part.detail == "high"
    assert image_part.data_url() == image_url
    assert decoded.request.reasoning_effort == "xhigh"

    payload = openai_responses_stream_payload(
        "gpt-6-astra", decoded.request, supports_temperature=False
    )
    payload_input = cast(list[JsonObject], payload["input"])
    outputs = [
        item["output"] for item in payload_input if item.get("type") == "function_call_output"
    ]
    assert outputs[0] == "exit 0"
    assert outputs[1] == [
        {"type": "input_image", "image_url": image_url, "detail": "high"},
    ]


def test_an_all_text_list_function_output_flattens_to_the_plain_string_form() -> None:
    """A text-only part list keeps the exact pre-list message and wire shape."""
    decoded = decode_responses(
        {
            "model": "coding",
            "input": [
                {"type": "function_call", "call_id": "call_t", "name": "f", "arguments": "{}"},
                {
                    "type": "function_call_output",
                    "call_id": "call_t",
                    "output": [
                        {"type": "input_text", "text": "part one "},
                        {"type": "input_text", "text": "part two"},
                    ],
                },
            ],
        }
    )
    tool_message = decoded.request.messages[-1]
    assert tool_message.content == "part one part two"
    assert tool_message.content_parts == ()
    payload = openai_responses_stream_payload(
        "gpt-fixture", decoded.request, supports_temperature=False
    )
    payload_input = cast(list[JsonObject], payload["input"])
    assert payload_input[-1]["output"] == "part one part two"


def test_a_file_part_inside_a_function_output_is_rejected_by_name() -> None:
    """The canonical tool message carries text and image parts only."""
    with pytest.raises(OpenAIProtocolError) as error:
        decode_responses(
            {
                "model": "coding",
                "input": [
                    {"type": "function_call", "call_id": "call_f", "name": "f", "arguments": "{}"},
                    {
                        "type": "function_call_output",
                        "call_id": "call_f",
                        "output": [
                            {
                                "type": "input_file",
                                "file_data": "data:application/pdf;base64,aGk=",
                            }
                        ],
                    },
                ],
            }
        )
    assert error.value.status_code == 400
    assert error.value.detail.param == "input.1.output"


def test_a_custom_tool_call_output_list_carries_verbatim() -> None:
    """The freeform result item is opaque: a list output rides the raw item."""
    output_value = [{"type": "input_text", "text": "raw"}]
    decoded = decode_responses(
        {
            "model": "coding",
            "input": [
                {
                    "type": "custom_tool_call_output",
                    "call_id": "call_free",
                    "output": output_value,
                }
            ],
        }
    )
    native = decoded.request.messages[-1].provider_native_item
    assert native is not None and native["output"] == output_value
