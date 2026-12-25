"""Tests for Messages tool choices and schema handling.

Anthropic builder tool-selection and strict-schema preflight; the rest of the
Messages-family builders are exercised in streaming_requests_test.py.
"""

from __future__ import annotations

from typing import cast

import pytest

from exp.common.core.artifacts import JsonObject
from exp.common.models.model import ToolCall
from exp.runtime.anthropic_protocol.requests import decode_messages
from exp.runtime.gateway.contracts import (
    GatewayApiSurface,
    GatewayMessage,
    GatewayNamedToolChoice,
    GatewayRequest,
    GatewayToolDefinition,
)
from exp.runtime.models.providers.errors import ProviderCapabilityError, ProviderParameterError
from exp.runtime.models.providers.messages_payloads import anthropic_messages_stream_payload


@pytest.mark.parametrize(
    "controls",
    (
        {"reasoning": {"effort": "high"}},
        {"output_config": {"effort": "high"}},
        {"reasoning": {"enabled": True}},
    ),
)
def test_budgeted_model_refuses_effort_when_no_thinking_budget_fits(controls: JsonObject) -> None:
    """Every public active-effort spelling must fit or receive a named refusal."""
    request = decode_messages(
        {
            "model": "claude-haiku-4-5",
            "max_tokens": 512,
            "messages": [{"role": "user", "content": "hi"}],
            **controls,
        }
    ).request
    with pytest.raises(ProviderParameterError) as error:
        anthropic_messages_stream_payload(
            "claude-haiku-4-5", request, supports_reasoning=True, maximum_output_tokens=64_000
        )
    assert error.value.param == request.caller_effort_parameter
    assert error.value.code == "invalid_parameter"


def test_anthropic_builder_refuses_to_invent_a_missing_cap() -> None:
    """A direct builder call needs caller authority or a declared model bound."""
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="hi"),),
    )
    with pytest.raises(ProviderParameterError, match="Supply an explicit max_tokens"):
        anthropic_messages_stream_payload("unknown-model", request)
    for maximum in (2_048, 128_000):
        assert (
            anthropic_messages_stream_payload(
                "declared-model", request, maximum_output_tokens=maximum
            )["max_tokens"]
            == maximum
        )
    for caller_limit in (1, 8_000, 128_000):
        assert (
            anthropic_messages_stream_payload(
                "declared-model",
                request.model_copy(update={"maximum_output_tokens": caller_limit}),
                maximum_output_tokens=128_000,
            )["max_tokens"]
            == caller_limit
        )


_LOOKUP = GatewayToolDefinition(
    name="lookup",
    parameters={
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    },
)


def _tool_request(**overrides: object) -> GatewayRequest:
    """Build one streaming Messages request carrying the lookup tool."""
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="weather in Paris"),),
        tools=(_LOOKUP,),
        stream=True,
        include_usage=True,
    )
    return request.model_copy(update=dict(overrides))


def _capability(exc_info: pytest.ExceptionInfo[ProviderCapabilityError]) -> str:
    """Return the capability literal of one raised preflight rejection."""
    return exc_info.value.capability


@pytest.mark.parametrize("choice", ("required", GatewayNamedToolChoice(name="lookup")))
@pytest.mark.parametrize("model_id", ("claude-fable-5-1", "claude-opus-5-5", "claude-sonnet-5-5"))
def test_model_declines_a_forced_tool_choice_before_dispatch(
    choice: str | GatewayNamedToolChoice, model_id: str
) -> None:
    """Release-specific tool restrictions reach admission before provider dispatch."""
    with pytest.raises(ProviderCapabilityError) as raised:
        anthropic_messages_stream_payload(
            model_id,
            _tool_request(tool_choice=choice),
            supports_reasoning=True,
            reasoning_effort="medium",
            maximum_output_tokens=128_000,
        )
    assert _capability(raised) == "forced_tool_choice"
    # auto and none stay servable on the same model.
    for open_choice in ("auto", "none", None):
        payload = anthropic_messages_stream_payload(
            model_id,
            _tool_request(tool_choice=open_choice),
            maximum_output_tokens=128_000,
        )
        assert payload.get("tool_choice") == (
            {"type": open_choice} if open_choice is not None else None
        )


def test_other_releases_force_tools_verbatim_under_adaptive_thinking() -> None:
    """Preserve forced tool choices on supported adaptive releases.

    opus-5 (and every non-5.1 release probed live) carries ``any``/``tool``
    verbatim, including beside the adaptive thinking config the rung emits.
    """
    payload = anthropic_messages_stream_payload(
        "claude-opus-5",
        _tool_request(tool_choice="required", reasoning_effort="high"),
        supports_reasoning=True,
        maximum_output_tokens=128_000,
    )
    assert payload["tool_choice"] == {"type": "any"}
    assert payload["thinking"] == {"type": "adaptive", "display": "summarized"}
    named = anthropic_messages_stream_payload(
        "claude-sonnet-4-6",
        _tool_request(tool_choice=GatewayNamedToolChoice(name="lookup")),
        maximum_output_tokens=128_000,
    )
    assert named["tool_choice"] == {"type": "tool", "name": "lookup"}


def test_budgeted_thinking_cannot_ride_beside_a_forced_choice() -> None:
    """Reject incompatible forced tools and explicit thinking budgets.

    Every model answers a forced choice plus ``thinking: enabled`` with
    "Thinking may not be enabled when tool_choice forces tool use" (live
    2026-09-05), whether the caller sent the budget or the rung derived one
    from an effort on a budgeted-only model.
    """
    with pytest.raises(ProviderCapabilityError) as caller_budget:
        anthropic_messages_stream_payload(
            "claude-sonnet-4-6",
            _tool_request(
                tool_choice="required",
                provider_thinking_config={"type": "enabled", "budget_tokens": 1024},
                maximum_output_tokens=4096,
            ),
            supports_reasoning=True,
            maximum_output_tokens=128_000,
        )
    assert _capability(caller_budget) == "forced_tool_choice"
    with pytest.raises(ProviderCapabilityError) as derived_budget:
        anthropic_messages_stream_payload(
            "claude-haiku-4-5",
            _tool_request(tool_choice="required", reasoning_effort="medium"),
            supports_reasoning=True,
            maximum_output_tokens=128_000,
        )
    assert _capability(derived_budget) == "forced_tool_choice"
    # A disabled config forces fine on a model that accepts it.
    payload = anthropic_messages_stream_payload(
        "claude-sonnet-4-6",
        _tool_request(tool_choice="required", provider_thinking_config={"type": "disabled"}),
        supports_reasoning=True,
        maximum_output_tokens=128_000,
    )
    assert payload["tool_choice"] == {"type": "any"}
    assert payload["thinking"] == {"type": "disabled"}


_ARRAY_WITH_MAX_ITEMS: JsonObject = {
    "type": "object",
    "properties": {"cities": {"type": "array", "items": {"type": "string"}, "maxItems": 3}},
    "required": ["cities"],
    "additionalProperties": False,
}


def test_strict_tools_with_unsupported_keywords_decline_as_strict_tools() -> None:
    """Identify strict tool keywords that cannot be honored.

    A strict schema the strict validator cannot compile (``maxItems``, live
    2026-09-05 on every current model) is declined as ``strict_tools`` with the
    schema untouched, so admission drops only ``strict`` when no rung can honor it.
    """
    strict = GatewayToolDefinition(name="list", parameters=_ARRAY_WITH_MAX_ITEMS, strict=True)
    with pytest.raises(ProviderCapabilityError) as raised:
        anthropic_messages_stream_payload(
            "claude-fable-5-1", _tool_request(tools=(strict,)), maximum_output_tokens=128_000
        )
    assert _capability(raised) == "strict_tools"

    # The same schema without strict forwards verbatim, and a supported strict
    # schema keeps its strict flag on the wire.
    loose = strict.model_copy(update={"strict": False})
    payload = anthropic_messages_stream_payload(
        "claude-fable-5-1", _tool_request(tools=(loose,)), maximum_output_tokens=128_000
    )
    tools = payload["tools"]
    assert isinstance(tools, list)
    assert tools[0] == {"name": "list", "input_schema": _ARRAY_WITH_MAX_ITEMS}
    clean = _LOOKUP.model_copy(update={"strict": True})
    payload = anthropic_messages_stream_payload(
        "claude-fable-5-1", _tool_request(tools=(clean,)), maximum_output_tokens=128_000
    )
    tools = payload["tools"]
    assert isinstance(tools, list)
    assert tools[0]["strict"] is True


def test_system_prompts_with_no_readable_text_are_omitted() -> None:
    """Omit empty system instructions.

    The wire rejects an empty system text block and an all-whitespace
    system prompt ("system: text content blocks must be non-empty" / "must
    contain non-whitespace text", live 2026-09-05); a prompt with nothing to
    read is omitted, and a readable one keeps its exact bytes.
    """

    def payload_for(*system: GatewayMessage) -> JsonObject:
        """Build the Anthropic payload for ``system`` turns plus one user turn."""
        request = GatewayRequest(
            surface=GatewayApiSurface.CHAT_COMPLETIONS,
            messages=(*system, GatewayMessage(role="user", content="hi")),
            stream=True,
            include_usage=True,
        )
        return anthropic_messages_stream_payload(
            "claude-fable-5-1", request, maximum_output_tokens=128_000
        )

    assert "system" not in payload_for(GatewayMessage(role="system", content=""))
    assert "system" not in payload_for(GatewayMessage(role="system", content="  \n"))
    assert "system" not in payload_for(
        GatewayMessage(role="system", content="  "), GatewayMessage(role="system", content="")
    )
    # Whitespace beside real instructions is accepted, so the joined bytes stay exact.
    assert (
        payload_for(
            GatewayMessage(role="system", content="  "),
            GatewayMessage(role="system", content="rules"),
        )["system"]
        == "  \n\nrules"
    )
    # A cache-marked run drops its empty blocks with the breakpoint migrated.
    marked = payload_for(
        GatewayMessage(
            role="system",
            content="rules",
            provider_text_blocks=(
                {"type": "text", "text": "", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "rules"},
            ),
        )
    )
    assert marked["system"] == [
        {"type": "text", "text": "rules", "cache_control": {"type": "ephemeral"}}
    ]
    assert "system" not in payload_for(
        GatewayMessage(
            role="system",
            content="",
            provider_text_blocks=(
                {"type": "text", "text": "", "cache_control": {"type": "ephemeral"}},
            ),
        )
    )


def test_a_marker_on_a_collapsed_assistant_turn_moves_to_a_neighboring_block() -> None:
    """Keep cache boundaries when collapsing assistant turns.

    A whitespace-only assistant run that carried a cache breakpoint has no
    block of its own once it dispatches as an empty array, so the marker lands
    on the closest retained block before it, or on the first block after it
    when nothing precedes, and never on a thinking block.
    """
    marked_blank: tuple[JsonObject, ...] = (
        {"type": "text", "text": " \n", "cache_control": {"type": "ephemeral"}},
    )

    def payload_for(*messages: GatewayMessage) -> list[JsonObject]:
        """Return the emitted Anthropic messages for ``messages``."""
        request = GatewayRequest(
            surface=GatewayApiSurface.MESSAGES,
            messages=messages,
            stream=True,
            include_usage=True,
        )
        built = anthropic_messages_stream_payload(
            "claude-fable-5-1", request, maximum_output_tokens=128_000
        )["messages"]
        assert isinstance(built, list)
        return built

    before = payload_for(
        GatewayMessage(role="user", content="hello"),
        GatewayMessage(role="assistant", content=" \n", provider_text_blocks=marked_blank),
        GatewayMessage(role="user", content="continue"),
    )
    assert before[0]["content"] == [
        {"type": "text", "text": "hello", "cache_control": {"type": "ephemeral"}}
    ]
    assert before[1] == {"role": "assistant", "content": []}
    assert before[2]["content"] == [{"type": "text", "text": "continue"}]

    after = payload_for(
        GatewayMessage(role="assistant", content=" \n", provider_text_blocks=marked_blank),
        GatewayMessage(role="user", content="continue"),
    )
    assert after[0] == {"role": "assistant", "content": []}
    assert after[1]["content"] == [
        {"type": "text", "text": "continue", "cache_control": {"type": "ephemeral"}}
    ]

    # Consecutive collapsed turns sit on one boundary: both markers land on
    # the same earlier block, none defers forward to a later, larger prefix.
    consecutive = payload_for(
        GatewayMessage(role="user", content="hello"),
        GatewayMessage(role="assistant", content=" \n", provider_text_blocks=marked_blank),
        GatewayMessage(role="assistant", content=" \n", provider_text_blocks=marked_blank),
        GatewayMessage(role="user", content="continue"),
    )
    assert consecutive == [
        {
            "role": "user",
            "content": [{"type": "text", "text": "hello", "cache_control": {"type": "ephemeral"}}],
        },
        {"role": "assistant", "content": []},
        {"role": "user", "content": [{"type": "text", "text": "continue"}]},
    ]

    # A block that already carries a marker keeps its own (one per boundary),
    # and a whitespace run beside a tool call is not collapsed at all, so its
    # marker stays where the caller put it.
    already = payload_for(
        GatewayMessage(
            role="user",
            content="hello",
            provider_text_blocks=(
                {
                    "type": "text",
                    "text": "hello",
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                },
            ),
        ),
        GatewayMessage(role="assistant", content=" \n", provider_text_blocks=marked_blank),
        GatewayMessage(role="user", content="continue"),
    )
    assert already[0]["content"] == [
        {"type": "text", "text": "hello", "cache_control": {"type": "ephemeral", "ttl": "1h"}}
    ]
    from exp.runtime.gateway.contracts import ToolCall

    beside_tool = payload_for(
        GatewayMessage(role="user", content="hello"),
        GatewayMessage(
            role="assistant",
            content=" \n",
            provider_text_blocks=marked_blank,
            tool_calls=(
                ToolCall(call_id="call-1", name="lookup", arguments={}, raw_arguments="{}"),
            ),
        ),
        GatewayMessage(role="tool", content="found", tool_call_id="call-1"),
    )
    assert beside_tool[1]["content"] == [
        {"type": "text", "text": " \n", "cache_control": {"type": "ephemeral"}},
        {"type": "tool_use", "id": "call-1", "name": "lookup", "input": {}},
    ]


def _plain_request(**overrides: object) -> GatewayRequest:
    """Build one streaming Messages request with no tools or reasoning controls."""
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="hi"),),
        stream=True,
        include_usage=True,
    )
    return request.model_copy(update=dict(overrides))


def test_an_explicit_caller_display_is_kept_verbatim() -> None:
    """A caller who chose ``omitted`` keeps it; the summarized default never overrides."""
    config: JsonObject = {"type": "adaptive", "display": "omitted"}
    payload = anthropic_messages_stream_payload(
        "claude-opus-5",
        _plain_request(provider_thinking_config=config),
        supports_reasoning=True,
        maximum_output_tokens=128_000,
    )
    assert payload["thinking"] == {"type": "adaptive", "display": "omitted"}


@pytest.mark.parametrize("model_id", ("claude-opus-4-7", "claude-opus-4-8"))
def test_generations_that_skip_thinking_without_a_config_gain_no_thinking(model_id: str) -> None:
    """Opus 4.7 and 4.8 run without thinking when none is asked, so none is added."""
    payload = anthropic_messages_stream_payload(
        model_id,
        _plain_request(),
        supports_reasoning=True,
        maximum_output_tokens=128_000,
    )
    assert "thinking" not in payload


@pytest.mark.parametrize(
    "config",
    (
        {"type": "between_tools"},
        {"type": "disabled"},
    ),
)
def test_display_free_thinking_configs_stay_untouched(config: JsonObject) -> None:
    """Configs that take no display reach the wire exactly as the caller sent them."""
    payload = anthropic_messages_stream_payload(
        "claude-opus-5",
        _plain_request(provider_thinking_config=config),
        supports_reasoning=True,
        maximum_output_tokens=128_000,
    )
    assert payload["thinking"] == config


def test_the_display_kill_switch_restores_omitted_thinking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``EXP_GATEWAY_REASONING_DISPLAY=0`` adds no display and no implicit thinking."""
    monkeypatch.setenv("EXP_GATEWAY_REASONING_DISPLAY", "0")
    implicit = anthropic_messages_stream_payload(
        "claude-opus-5-5", _plain_request(), supports_reasoning=True, maximum_output_tokens=128_000
    )
    assert "thinking" not in implicit
    config: JsonObject = {"type": "adaptive"}
    explicit = anthropic_messages_stream_payload(
        "claude-opus-5",
        _plain_request(provider_thinking_config=config),
        supports_reasoning=True,
        maximum_output_tokens=128_000,
    )
    assert explicit["thinking"] == {"type": "adaptive"}


def test_sampling_controls_keep_omitted_thinking_omitted() -> None:
    """A request carrying temperature gains no explicit thinking config."""
    payload = anthropic_messages_stream_payload(
        "claude-sonnet-5",
        _plain_request(temperature=0.2),
        supports_reasoning=True,
        supports_temperature=True,
        maximum_output_tokens=128_000,
    )
    assert payload.get("temperature") == 0.2
    assert "thinking" not in payload


def test_messages_end_user_id_reaches_the_anthropic_wire() -> None:
    """``metadata.user_id`` is Anthropic's own attribution key and is relayed."""
    request = decode_messages(
        {
            "model": "claude-sonnet-4-5",
            "max_tokens": 64,
            "metadata": {"user_id": "user-7f3a"},
            "messages": [{"role": "user", "content": "hi"}],
        }
    ).request
    payload = anthropic_messages_stream_payload("claude-sonnet-4-5", request)
    assert payload["metadata"] == {"user_id": "user-7f3a"}
    without = decode_messages(
        {
            "model": "claude-sonnet-4-5",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}],
        }
    ).request
    assert "metadata" not in anthropic_messages_stream_payload("claude-sonnet-4-5", without)


def test_chat_metadata_never_reaches_the_anthropic_wire() -> None:
    """Chat ``metadata`` is the caller's own store, even when it names a user_id."""
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="hi"),),
        metadata={"user_id": "user-7f3a"},
        maximum_output_tokens=64,
    )
    assert "metadata" not in anthropic_messages_stream_payload("claude-sonnet-4-5", request)


def test_tool_results_lead_a_user_turn_that_also_carries_an_instruction() -> None:
    """Codex records a reminder between a call and its output; tool_result still comes first."""
    request = GatewayRequest(
        surface=GatewayApiSurface.RESPONSES,
        messages=(
            GatewayMessage(role="user", content="Run both."),
            GatewayMessage(
                role="assistant",
                content="",
                tool_calls=(
                    ToolCall(call_id="call-1", name="shell", arguments={}),
                    ToolCall(call_id="call-2", name="shell", arguments={}),
                ),
            ),
            GatewayMessage(role="developer", content="<reminder>"),
            GatewayMessage(role="tool", content="one", tool_call_id="call-1"),
            GatewayMessage(role="tool", content="two", tool_call_id="call-2"),
        ),
    )
    payload = anthropic_messages_stream_payload(
        "declared-model", request, maximum_output_tokens=1_024
    )
    last = cast("list[JsonObject]", payload["messages"])[-1]
    assert last == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "call-1", "content": "one"},
            {"type": "tool_result", "tool_use_id": "call-2", "content": "two"},
            {"type": "text", "text": "<reminder>"},
        ],
    }


def test_an_instruction_after_tool_results_keeps_its_place() -> None:
    """Text that already follows the results is not moved."""
    request = GatewayRequest(
        surface=GatewayApiSurface.RESPONSES,
        messages=(
            GatewayMessage(role="user", content="Run it."),
            GatewayMessage(
                role="assistant",
                content="",
                tool_calls=(ToolCall(call_id="call-1", name="shell", arguments={}),),
            ),
            GatewayMessage(role="tool", content="one", tool_call_id="call-1"),
            GatewayMessage(role="developer", content="<reminder>"),
        ),
    )
    payload = anthropic_messages_stream_payload(
        "declared-model", request, maximum_output_tokens=1_024
    )
    last = cast("list[JsonObject]", payload["messages"])[-1]
    assert [block["type"] for block in cast("list[JsonObject]", last["content"])] == [
        "tool_result",
        "text",
    ]
