"""Tests for the shared native Bedrock Converse payload builders."""

import base64
import json
from typing import cast

import pytest

from exp.common.core.artifacts import JsonObject
from exp.common.models import AssistantAction, ModelMessage, ModelRequest, ToolCall, ToolChoice
from exp.common.models.content import (
    DocumentContentPart,
    ImageContentPart,
    TextContentPart,
    VideoContentPart,
)
from exp.common.tasks import ToolSchema
from exp.runtime.gateway.contracts import GatewayRequest
from exp.runtime.models.providers.bedrock_requests import converse_request
from exp.runtime.models.providers.errors import ProviderParameterError


def _tool_transcript_request() -> ModelRequest:
    """Build a visible transcript containing an earlier tool call and result."""
    return ModelRequest(
        messages=(
            ModelMessage(role="system", content="You are precise."),
            ModelMessage(role="user", content="Create a ticket."),
            ModelMessage(
                role="assistant",
                assistant_action=AssistantAction(
                    tool_calls=(
                        ToolCall(
                            call_id="call-old",
                            name="create_ticket",
                            arguments={"priority": "normal"},
                        ),
                    )
                ),
            ),
            ModelMessage(role="tool", content="created", tool_call_id="call-old"),
        ),
        tools=(
            ToolSchema(
                name="create_ticket",
                description="Create one support ticket.",
                input_schema={"type": "object"},
            ),
        ),
        tool_choice=ToolChoice(name="create_ticket"),
        temperature=0.1,
        maximum_output_tokens=256,
    )


def test_converse_request_preserves_tool_ids_and_named_choice() -> None:
    """Converse keeps exact tool-use IDs and forwards named tool choice."""
    payload = converse_request("us.anthropic.claude-sonnet-4-5", _tool_transcript_request())

    assert payload["modelId"] == "us.anthropic.claude-sonnet-4-5"
    assert payload["system"] == [{"text": "You are precise."}]
    assert payload["inferenceConfig"] == {"maxTokens": 256, "temperature": 0.1}
    tool_config = payload["toolConfig"]
    assert isinstance(tool_config, dict)
    assert tool_config["toolChoice"] == {"tool": {"name": "create_ticket"}}
    messages = payload["messages"]
    assert isinstance(messages, list)
    assistant = messages[1]
    tool_result = messages[2]
    assert isinstance(assistant, dict)
    assert isinstance(tool_result, dict)
    assistant_content = assistant["content"]
    result_content = tool_result["content"]
    assert isinstance(assistant_content, list)
    assert isinstance(result_content, list)
    tool_use = assistant_content[0]
    result_block = result_content[0]
    assert isinstance(tool_use, dict)
    assert isinstance(result_block, dict)
    tool_use_block = tool_use["toolUse"]
    result_payload = result_block["toolResult"]
    assert isinstance(tool_use_block, dict)
    assert isinstance(result_payload, dict)
    assert tool_use_block["toolUseId"] == "call-old"
    assert tool_result["role"] == "user"
    assert result_payload["toolUseId"] == "call-old"


def test_converse_request_carries_a_tool_result_image_inside_the_tool_result() -> None:
    """A tool screenshot re-emits as a ``ToolResultContentBlock.image`` beside its text."""
    request = _tool_transcript_request()
    screenshot = ModelMessage(
        role="tool",
        tool_call_id="call-old",
        content="created",
        content_parts=(
            TextContentPart(text="created"),
            ImageContentPart(media_type="image/png", data="aGk="),
        ),
    )
    request = request.model_copy(update={"messages": request.messages[:-1] + (screenshot,)})

    payload = converse_request("us.anthropic.claude-sonnet-4-5", request)

    messages = cast("list[JsonObject]", payload["messages"])
    result = cast("JsonObject", cast("list[JsonObject]", messages[2]["content"])[0]["toolResult"])
    assert result["toolUseId"] == "call-old"
    assert result["content"] == [
        {"text": "created"},
        {"image": {"format": "png", "source": {"bytes": "aGk="}}},
    ]


def test_converse_request_gates_top_p_and_model_specific_top_k() -> None:
    """Bedrock keeps top-p standard and puts certified top-k in the model extension map."""
    request = _tool_transcript_request().model_copy(update={"top_p": 0.8, "top_k": 20})
    payload = converse_request(
        "us.anthropic.claude-sonnet-4-5",
        request,
        supports_top_k=True,
    )
    inference_config = cast("dict[str, object]", payload["inferenceConfig"])
    assert inference_config["topP"] == 0.8
    assert payload["additionalModelRequestFields"] == {"top_k": 20}


def test_converse_request_omits_tools_when_choice_is_none() -> None:
    """A ``none`` tool choice drops the tool configuration entirely."""
    request = ModelRequest(
        messages=(ModelMessage(role="user", content="hi"),),
        tools=(
            ToolSchema(
                name="lookup",
                description="find",
                input_schema={"type": "object"},
            ),
        ),
        tool_choice="none",
    )
    payload = converse_request("model", request)
    assert "toolConfig" not in payload


def test_converse_request_adds_stop_schema_and_strict_tool_fields() -> None:
    """Shared Converse builders use AWS's exact structured generation fields."""
    schema: JsonObject = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
    }

    payload = converse_request(
        "model",
        _tool_transcript_request(),
        stop_sequences=("DONE",),
        structured_output_name="answer",
        structured_output_description="Return one answer.",
        structured_output_schema=schema,
        strict_tool_names=("create_ticket",),
    )

    inference_config = cast("dict[str, object]", payload["inferenceConfig"])
    assert inference_config["stopSequences"] == ["DONE"]
    tool_config = cast("dict[str, object]", payload["toolConfig"])
    tools = cast("list[dict[str, object]]", tool_config["tools"])
    tool_spec = cast("dict[str, object]", tools[0]["toolSpec"])
    assert tool_spec["strict"] is True
    assert payload["outputConfig"] == {
        "textFormat": {
            "type": "json_schema",
            "structure": {
                "jsonSchema": {
                    "schema": '{"properties":{"answer":{"type":"string"}},"type":"object"}',
                    "name": "answer",
                    "description": "Return one answer.",
                }
            },
        }
    }


def _inline_media_request(
    *parts: ImageContentPart | VideoContentPart, system: str | None = None
) -> ModelRequest:
    """Build one user message carrying the given inline media parts and a caption."""
    messages: list[ModelMessage] = []
    if system is not None:
        messages.append(ModelMessage(role="system", content=system))
    messages.append(
        ModelMessage(
            role="user",
            content="describe",
            content_parts=(*parts, TextContentPart(text="describe")),
        )
    )
    return ModelRequest(messages=tuple(messages), maximum_output_tokens=32)


def test_converse_request_rejects_inline_media_over_the_payload_ceiling() -> None:
    """Inline media that individually fits but jointly exceeds 25 MB is refused pre-dispatch."""
    chunk = base64.b64encode(b"\0" * (6 * 1024 * 1024)).decode()
    videos = tuple(VideoContentPart(media_type="video/mp4", data=chunk) for _ in range(3))
    with pytest.raises(ProviderParameterError, match="at most 25 MB including inline") as info:
        converse_request("amazon.nova-lite-v1:0", _inline_media_request(*videos))
    assert info.value.param == "messages"
    assert info.value.code == "invalid_parameter"


def test_converse_request_sums_inline_images_and_videos_together() -> None:
    """The payload ceiling counts images and videos as one inline budget."""
    video = VideoContentPart(
        media_type="video/mp4",
        data=base64.b64encode(b"\0" * (15 * 1024 * 1024)).decode(),
    )
    small = ImageContentPart(media_type="image/png", data=base64.b64encode(b"\0" * 1024).decode())
    large = ImageContentPart(
        media_type="image/png",
        data=base64.b64encode(b"\0" * (3600 * 1024)).decode(),
    )
    payload = converse_request("amazon.nova-lite-v1:0", _inline_media_request(video, small))
    blocks = cast("list[JsonObject]", cast("list[JsonObject]", payload["messages"])[0]["content"])
    assert [next(iter(block)) for block in blocks] == ["video", "image", "text"]
    with pytest.raises(ProviderParameterError):
        converse_request("amazon.nova-lite-v1:0", _inline_media_request(video, large))


def test_converse_request_measures_the_complete_body_not_only_inline_media() -> None:
    """Text riding beside inline media counts toward the same 25 MB payload ceiling."""
    video = VideoContentPart(
        media_type="video/mp4",
        data=base64.b64encode(b"\0" * (15 * 1024 * 1024)).decode(),
    )
    prose = "x" * (2 * 1024 * 1024)
    converse_request("amazon.nova-lite-v1:0", _inline_media_request(video, system=prose))
    with pytest.raises(ProviderParameterError) as info:
        converse_request("amazon.nova-lite-v1:0", _inline_media_request(video, system=prose * 3))
    assert info.value.param == "messages"


def test_converse_request_does_not_cap_text_only_bodies() -> None:
    """Without inline media the payload ceiling does not apply."""
    request = ModelRequest(
        messages=(ModelMessage(role="user", content="y" * 26_000_000),),
        maximum_output_tokens=32,
    )
    assert "messages" in converse_request("amazon.nova-lite-v1:0", request)


def test_converse_request_emits_named_document_blocks_in_caller_order() -> None:
    """PDF parts become ``document`` blocks with per-turn ordinal names when unnamed."""
    pdf = "JVBERi0xLjQKJSBtaW5pbWFsIHBkZgo="
    request = ModelRequest(
        messages=(
            ModelMessage(
                role="user",
                content="compare these",
                content_parts=(
                    DocumentContentPart(data=pdf, name="Report (Q3).pdf"),
                    TextContentPart(text="compare these"),
                    DocumentContentPart(data="JVBERi0xLjcK"),
                ),
            ),
        ),
    )
    payload = converse_request("anthropic.claude-fixture", request)
    messages = cast(list[JsonObject], payload["messages"])
    assert messages[0]["content"] == [
        {
            "document": {
                "name": "Report (Q3)-pdf",
                "format": "pdf",
                "source": {"bytes": pdf},
            }
        },
        {"text": "compare these"},
        {
            "document": {
                "name": "document-2",
                "format": "pdf",
                "source": {"bytes": "JVBERi0xLjcK"},
            }
        },
    ]


def test_converse_folds_a_mid_conversation_system_turn_into_the_adjacent_user_turn() -> None:
    """Converse's top-level system hoists only the leading run; later ones ride as user blocks.

    After a tool result the folded instruction is merged into the same user
    message by ``push`` (Converse requires alternating roles), so the
    transcript stays well-formed with the text at its original position.
    """
    request = _tool_transcript_request()
    payload = converse_request(
        "us.anthropic.claude-sonnet-4-5",
        request.model_copy(
            update={
                "messages": (
                    *request.messages[:2],
                    ModelMessage(role="system", content="Reply in lowercase."),
                    *request.messages[2:],
                    ModelMessage(role="system", content="<total_tokens>1</total_tokens>"),
                )
            }
        ),
    )
    assert payload["system"] == [{"text": "You are precise."}]
    messages = cast(list[JsonObject], payload["messages"])
    assert [message["role"] for message in messages] == ["user", "assistant", "user"]
    assert messages[0]["content"] == [{"text": "Create a ticket.\n\nReply in lowercase."}]
    last = cast(list[JsonObject], messages[2]["content"])
    assert "toolResult" in last[0]
    assert last[1] == {"text": "<total_tokens>1</total_tokens>"}


def test_gateway_converse_retains_tool_breakpoints_and_automatic_cache() -> None:
    """Tools, tool calls, results and moving breakpoints use native checkpoints."""
    from exp.runtime.anthropic_protocol.requests import decode_messages
    from exp.runtime.models.providers.messages_payloads import bedrock_converse_stream_payload

    request = decode_messages(
        {
            "model": "coding",
            "max_tokens": 32,
            "cache_control": {"type": "ephemeral"},
            "tools": [
                {
                    "name": "lookup",
                    "input_schema": {"type": "object"},
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "messages": [
                {"role": "user", "content": "hello"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "call_1",
                            "name": "lookup",
                            "input": {},
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_1",
                            "content": "found",
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                },
            ],
        }
    ).request
    payload = bedrock_converse_stream_payload("anthropic.claude-sonnet-4-6", request)
    checkpoint = {"cachePoint": {"type": "default"}}
    tools = payload["toolConfig"]
    assert isinstance(tools, dict)
    declared = tools["tools"]
    assert isinstance(declared, list) and declared[-1] == checkpoint
    messages = payload["messages"]
    assert isinstance(messages, list)
    for index in (1, 2):
        message = messages[index]
        assert isinstance(message, dict)
        content = message["content"]
        assert isinstance(content, list) and content[-1] == checkpoint
        assert content.count(checkpoint) == 1


def test_converse_request_renders_tool_history_as_text_without_tool_config() -> None:
    """Replayed tool blocks become transcript text when the request sends no tools.

    Converse refuses ``toolUse``/``toolResult`` blocks unless ``toolConfig``
    is present, so a follow-up turn without tools keeps the exchange as text.
    """
    request = _tool_transcript_request().model_copy(update={"tools": (), "tool_choice": None})

    payload = converse_request("us.amazon.nova-pro-v1:0", request)

    assert "toolConfig" not in payload
    messages = cast("list[JsonObject]", payload["messages"])
    assert messages[1] == {
        "role": "assistant",
        "content": [{"text": '[tool call create_ticket id=call-old] {"priority":"normal"}'}],
    }
    assert messages[2] == {
        "role": "user",
        "content": [{"text": "[tool result id=call-old]"}, {"text": "created"}],
    }
    assert "toolUse" not in str(payload)
    assert "toolResult" not in str(payload)


def test_converse_request_with_none_choice_never_offers_tools_to_tool_history() -> None:
    """A ``none`` choice over tool history sends no tools and keeps the history as text."""
    request = _tool_transcript_request().model_copy(update={"tool_choice": "none"})
    screenshot = ModelMessage(
        role="tool",
        tool_call_id="call-old",
        content="",
        content_parts=(ImageContentPart(media_type="image/png", data="aGk="),),
    )
    request = request.model_copy(update={"messages": request.messages[:-1] + (screenshot,)})

    payload = converse_request("us.anthropic.claude-sonnet-4-5", request)

    assert "toolConfig" not in payload
    messages = cast("list[JsonObject]", payload["messages"])
    assert messages[2]["content"] == [
        {"text": "[tool result id=call-old]"},
        {"image": {"format": "png", "source": {"bytes": "aGk="}}},
    ]


def test_converse_request_keeps_native_tool_blocks_when_tools_are_declared() -> None:
    """Declared tools keep the native ``toolUse``/``toolResult`` blocks untouched."""
    payload = converse_request("us.anthropic.claude-sonnet-4-5", _tool_transcript_request())

    messages = cast("list[JsonObject]", payload["messages"])
    assert "toolUse" in cast("list[JsonObject]", messages[1]["content"])[0]
    assert "toolResult" in cast("list[JsonObject]", messages[2]["content"])[0]


def _every_position_marked_request() -> GatewayRequest:
    """Return a Messages request whose cache markers land on every checkpoint position."""
    from exp.runtime.anthropic_protocol.requests import decode_messages

    marker = {"type": "ephemeral"}
    return decode_messages(
        {
            "model": "coding",
            "max_tokens": 32,
            "system": [{"type": "text", "text": "be terse", "cache_control": marker}],
            "tools": [
                {"name": "lookup", "input_schema": {"type": "object"}, "cache_control": marker}
            ],
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "hi", "cache_control": marker}],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "looking", "cache_control": marker},
                        {
                            "type": "tool_use",
                            "id": "call_1",
                            "name": "lookup",
                            "input": {},
                            "cache_control": marker,
                        },
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_1",
                            "content": "found",
                            "cache_control": marker,
                        },
                        {"type": "text", "text": "go on", "cache_control": marker},
                    ],
                },
            ],
        }
    ).request


def _checkpoint_count(blocks: object) -> int:
    """Count the ``cachePoint`` blocks in one Converse block list."""
    assert isinstance(blocks, list)
    return sum(1 for block in blocks if isinstance(block, dict) and "cachePoint" in block)


def test_declared_positions_drop_every_checkpoint_the_rung_refuses() -> None:
    """A rung accepting only system and user-text checkpoints keeps exactly those.

    Some Bedrock models refuse a checkpoint in an assistant turn, after a
    ``toolResult`` block, or among the tools; the declared rung drops them and
    keeps the rest, while an undeclared rung keeps every checkpoint.
    """
    from exp.runtime.models.providers.bedrock_requests import request_cache_point_positions
    from exp.runtime.models.providers.messages_payloads import bedrock_converse_stream_payload

    request = _every_position_marked_request()
    assert request_cache_point_positions(request) == {
        "system",
        "tools",
        "user_text",
        "assistant",
        "tool_result",
    }
    undeclared = bedrock_converse_stream_payload("us.vendor.model-1", request)
    declared = bedrock_converse_stream_payload(
        "us.vendor.model-1",
        request,
        cache_point_positions=frozenset({"system", "user_text"}),
    )
    tool_config = declared["toolConfig"]
    assert isinstance(tool_config, dict)
    assert _checkpoint_count(tool_config["tools"]) == 0
    assert _checkpoint_count(declared["system"]) == 1
    messages = cast(list[JsonObject], declared["messages"])
    assert [_checkpoint_count(message["content"]) for message in messages] == [1, 0, 1]
    # The tool turn keeps only the checkpoint after its text, not the one after the result.
    assert cast(list[JsonObject], messages[2]["content"])[-1] == {"cachePoint": {"type": "default"}}
    assert "cachePoint" not in cast(list[JsonObject], messages[2]["content"])[1]
    undeclared_messages = cast(list[JsonObject], undeclared["messages"])
    assert [_checkpoint_count(message["content"]) for message in undeclared_messages] == [1, 2, 2]


def test_declared_positions_drop_the_moving_breakpoint_after_a_tool_result() -> None:
    """Automatic caching's breakpoint follows the last block, a refused position here."""
    from exp.runtime.anthropic_protocol.requests import decode_messages
    from exp.runtime.models.providers.bedrock_requests import request_cache_point_positions
    from exp.runtime.models.providers.messages_payloads import bedrock_converse_stream_payload

    request = decode_messages(
        {
            "model": "coding",
            "max_tokens": 32,
            "cache_control": {"type": "ephemeral"},
            "tools": [{"name": "lookup", "input_schema": {"type": "object"}}],
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "c1", "name": "lookup", "input": {}}],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "x"}],
                },
            ],
        }
    ).request
    assert request_cache_point_positions(request) == {"tool_result"}
    payload = bedrock_converse_stream_payload(
        "us.vendor.model-1", request, cache_point_positions=frozenset({"user_text"})
    )
    messages = cast(list[JsonObject], payload["messages"])
    assert sum(_checkpoint_count(message["content"]) for message in messages) == 0


def test_a_tool_result_rendered_as_text_is_classified_by_its_wire_position() -> None:
    """Without ``toolConfig`` the result becomes text, so its checkpoint follows text.

    The positions come from the body the builder would send, so a rung
    accepting user text keeps that checkpoint and nothing is disclosed for it.
    """
    from exp.runtime.anthropic_protocol.requests import decode_messages
    from exp.runtime.models.providers.bedrock_requests import request_cache_point_positions
    from exp.runtime.models.providers.messages_payloads import bedrock_converse_stream_payload

    request = decode_messages(
        {
            "model": "coding",
            "max_tokens": 32,
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "c1", "name": "lookup", "input": {}}],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "c1",
                            "content": "x",
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                },
            ],
        }
    ).request
    assert request_cache_point_positions(request) == {"user_text"}
    payload = bedrock_converse_stream_payload(
        "us.vendor.model-1", request, cache_point_positions=frozenset({"user_text"})
    )
    messages = cast(list[JsonObject], payload["messages"])
    assert _checkpoint_count(messages[-1]["content"]) == 1


def test_cache_ordering_counts_a_declared_rung_only_where_a_marker_lands() -> None:
    """A rung that would drop every marker is not a cache-capable rung for this request."""
    from exp.runtime.models.providers.base import GatewayWireProfile
    from exp.runtime.models.providers.prompt_cache_options import honors_markers

    request = _every_position_marked_request()
    url = "https://bedrock-runtime.us-east-1.amazonaws.com/model/m/converse-stream"
    assistant_only = GatewayWireProfile(
        dialect="bedrock_converse_stream", url=url, cache_point_positions=frozenset({"assistant"})
    )
    nothing = GatewayWireProfile(
        dialect="bedrock_converse_stream", url=url, cache_point_positions=frozenset()
    )
    undeclared = GatewayWireProfile(dialect="bedrock_converse_stream", url=url)
    assert honors_markers(assistant_only, request)
    assert not honors_markers(nothing, request)
    assert honors_markers(undeclared, request)


def test_the_gateway_breakpoint_is_dropped_where_a_declared_rung_refuses_it() -> None:
    """Automatic caching's checkpoint after an assistant turn is removed on such a rung."""
    from exp.runtime.gateway.automatic_prompt_caching import with_automatic_prompt_caching
    from exp.runtime.models.providers.bedrock_requests import without_unaccepted_cache_points

    payload: JsonObject = {
        "messages": [
            {"role": "user", "content": [{"text": "hi"}]},
            {"role": "assistant", "content": [{"text": "prefill"}]},
        ]
    }
    marked = with_automatic_prompt_caching(payload, "bedrock_converse_stream")
    frozen = json.dumps(marked)
    kept = without_unaccepted_cache_points(marked, frozenset({"user_text"}))
    assert kept["messages"] == payload["messages"]
    assert json.dumps(marked) == frozen  # a payload several rungs share is never mutated
