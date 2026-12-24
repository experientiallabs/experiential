"""Tests for the Responses-only fields of the canonical gateway request."""

import pytest
from pydantic import ValidationError

from exp.common.core.artifacts import JsonObject
from exp.runtime.gateway.contracts import (
    GatewayApiSurface,
    GatewayMessage,
    GatewayNamedToolChoice,
    GatewayRequest,
    GatewayToolDefinition,
)
from exp.runtime.gateway.tool_search.contracts import GatewayToolSearch


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("reasoning_summary", "auto"),
        ("response_store", False),
        ("include_output_text_logprobs", True),
        ("include_web_search_sources", True),
        ("include_encrypted_reasoning", True),
        ("reasoning_context", "current_turn"),
    ],
)
def test_responses_only_fields_are_refused_on_other_surfaces(field: str, value: object) -> None:
    """Each Responses-only field names itself when set on another surface."""
    with pytest.raises(ValidationError, match=f"{field} is valid only for Responses requests"):
        GatewayRequest.model_validate(
            {
                "surface": GatewayApiSurface.CHAT_COMPLETIONS,
                "messages": (GatewayMessage(role="user", content="hi"),),
                field: value,
            }
        )
    GatewayRequest.model_validate(
        {
            "surface": GatewayApiSurface.RESPONSES,
            "messages": (GatewayMessage(role="user", content="hi"),),
            field: value,
        }
    )


def test_unset_responses_only_fields_pass_on_other_surfaces() -> None:
    """Defaults (absent or false) never trip the check."""
    GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="hi"),),
    )


def test_reasoning_carrier_request_fields_are_surface_scoped() -> None:
    """store, include, and verbatim thinking config bind to their one surface."""
    messages = (GatewayMessage(role="user", content="hi"),)
    stored = GatewayRequest(
        surface=GatewayApiSurface.RESPONSES,
        messages=messages,
        response_store=False,
        include_encrypted_reasoning=True,
    )
    assert stored.response_store is False
    assert stored.include_encrypted_reasoning is True

    thinking = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=messages,
        provider_thinking_config={"type": "enabled", "budget_tokens": 2048},
    )
    assert thinking.provider_thinking_config == {"type": "enabled", "budget_tokens": 2048}
    # The verbatim config is authority-visible only, never in digests.
    assert "provider_thinking_config" not in thinking.model_dump(mode="json")

    with pytest.raises(ValidationError, match="response_store is valid only"):
        GatewayRequest(
            surface=GatewayApiSurface.CHAT_COMPLETIONS,
            messages=messages,
            response_store=True,
        )
    with pytest.raises(ValidationError, match="include_encrypted_reasoning is valid only"):
        GatewayRequest(
            surface=GatewayApiSurface.MESSAGES,
            messages=messages,
            include_encrypted_reasoning=True,
        )
    with pytest.raises(ValidationError, match="provider_thinking_config is valid only"):
        GatewayRequest(
            surface=GatewayApiSurface.RESPONSES,
            messages=messages,
            provider_thinking_config={"type": "enabled"},
        )


def test_tool_choice_may_name_a_server_tool() -> None:
    """Named and required selectors count verbatim server tools as tools."""
    server_entry: JsonObject = {"type": "web_search_20250305", "name": "web_search"}
    for tool_choice in (GatewayNamedToolChoice(name="web_search"), "required"):
        request = GatewayRequest(
            surface=GatewayApiSurface.MESSAGES,
            messages=(GatewayMessage(role="user", content="hi"),),
            provider_server_tools=(server_entry,),
            tool_choice=tool_choice,
        )
        assert request.provider_server_tools == (server_entry,)
    with pytest.raises(ValidationError, match="must name a request tool"):
        GatewayRequest(
            surface=GatewayApiSurface.MESSAGES,
            messages=(GatewayMessage(role="user", content="hi"),),
            provider_server_tools=(server_entry,),
            tool_choice=GatewayNamedToolChoice(name="absent"),
        )


def test_named_tool_choice_may_name_the_synthesized_tool_search_tool() -> None:
    """A named choice may target the gateway tool-search function before it exists.

    ``plan_tool_search`` only synthesizes the function once admission
    completes, but its name is deterministic from the declared tool names, so
    a caller naming it up front (the common shape for a forced first search)
    must not be rejected as incoherent.
    """
    search = GatewayToolSearch(declared_as="openrouter_tool", tool_type="openrouter:tool_search")
    deferred_tool = GatewayToolDefinition(
        name="get_weather",
        description="Look up the weather.",
        parameters={"type": "object"},
        defer_loading=True,
    )
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="hi"),),
        tools=(deferred_tool,),
        tool_search=search,
        tool_choice=GatewayNamedToolChoice(name="tool_search"),
    )
    assert request.tool_choice == GatewayNamedToolChoice(name="tool_search")

    # A name that collides with a declared tool falls back to the gateway's
    # collision-avoiding name; that fallback must be accepted too.
    taken_tool = GatewayToolDefinition(
        name="tool_search",
        description="A caller tool that happens to share the gateway's default name.",
        parameters={"type": "object"},
        defer_loading=True,
    )
    collision_request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="hi"),),
        tools=(taken_tool,),
        tool_search=search,
        tool_choice=GatewayNamedToolChoice(name="gateway_tool_search"),
    )
    assert collision_request.tool_choice == GatewayNamedToolChoice(name="gateway_tool_search")

    # Without a tool-search carrier, the same name is still incoherent.
    with pytest.raises(ValidationError, match="must name a request tool"):
        GatewayRequest(
            surface=GatewayApiSurface.CHAT_COMPLETIONS,
            messages=(GatewayMessage(role="user", content="hi"),),
            tools=(deferred_tool,),
            tool_choice=GatewayNamedToolChoice(name="tool_search"),
        )

    # A tool-search carrier does not excuse an unrelated absent name.
    with pytest.raises(ValidationError, match="must name a request tool"):
        GatewayRequest(
            surface=GatewayApiSurface.CHAT_COMPLETIONS,
            messages=(GatewayMessage(role="user", content="hi"),),
            tools=(deferred_tool,),
            tool_search=search,
            tool_choice=GatewayNamedToolChoice(name="absent"),
        )

    # No deferred tools means plan_tool_search never synthesizes the search
    # function at all (it drops the carrier instead), so the exemption must
    # not apply: the named choice is still incoherent.
    loaded_only_tool = deferred_tool.model_copy(update={"defer_loading": None})
    with pytest.raises(ValidationError, match="must name a request tool"):
        GatewayRequest(
            surface=GatewayApiSurface.CHAT_COMPLETIONS,
            messages=(GatewayMessage(role="user", content="hi"),),
            tools=(loaded_only_tool,),
            tool_search=search,
            tool_choice=GatewayNamedToolChoice(name="tool_search"),
        )
