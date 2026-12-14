"""Tool, media and API surface constraints on canonical gateway requests."""

from __future__ import annotations

from typing import TYPE_CHECKING

from exp.common.models.content import require_attachment_ceilings
from exp.runtime.gateway.surfaces import JSON_OBJECT_OUTPUT_SURFACES, GatewayApiSurface
from exp.runtime.gateway.tool_contracts import tool_choice_names
from exp.runtime.gateway.tool_search.contracts import gateway_tool_search_name

if TYPE_CHECKING:
    from exp.runtime.gateway.contracts import GatewayRequest


def require_no_responses_only_fields(request: GatewayRequest) -> None:
    """Refuse a Responses-only field on a request of another surface.

    Args:
        request: A canonical request whose surface is not Responses.

    Raises:
        ValueError: The request carries a field only Responses defines.
    """
    present = {
        "reasoning_summary": request.reasoning_summary is not None,
        "response_store": request.response_store is not None,
        "include_output_text_logprobs": request.include_output_text_logprobs,
        "include_web_search_sources": request.include_web_search_sources,
        "include_encrypted_reasoning": request.include_encrypted_reasoning,
        "reasoning_context": request.reasoning_context is not None,
        "max_tool_calls": request.max_tool_calls is not None,
    }
    for name, set_here in present.items():
        if set_here:
            raise ValueError(f"{name} is valid only for Responses requests")


def require_request_coherence(request: GatewayRequest) -> None:
    """Validate tool choices, media limits and fields specific to each API surface.

    Args:
        request: Canonical request being validated.

    Raises:
        ValueError: One or more fields conflict with the request contract.
    """
    names = tuple(tool.name for tool in request.tools)
    if len(set(names)) != len(names):
        raise ValueError("gateway tool names must not repeat")
    # Server tools are addressable by tool_choice too; the provider owns
    # cross-set name rules for the verbatim entries.
    server_names = tuple(
        str(entry["name"]) for entry in request.provider_server_tools if "name" in entry
    )
    if request.tool_search is not None and any(tool.defer_loading for tool in request.tools):
        server_names = (*server_names, gateway_tool_search_name(names))
    choice_names = tool_choice_names(request.tool_choice)
    if any(name not in names and name not in server_names for name in choice_names):
        raise ValueError("named gateway tool choice must name a request tool")
    if len(set(choice_names)) != len(choice_names):
        raise ValueError("allowed gateway tool names must not repeat")
    has_tools = bool(
        request.tools or request.provider_server_tools or request.provider_native_tools
    )
    if request.tool_choice == "required" and not has_tools:
        raise ValueError("required gateway tool choice needs at least one tool")
    if request.include_usage and not request.stream:
        raise ValueError("include_usage is valid only for streaming requests")
    if request.json_object_output and request.structured_text is not None:
        raise ValueError("json_object_output and structured_text are mutually exclusive")
    if request.json_object_output and request.surface not in JSON_OBJECT_OUTPUT_SURFACES:
        raise ValueError("json_object_output is valid only for Chat, Responses or generateContent")
    parts = (part for message in request.messages for part in message.content_parts)
    require_attachment_ceilings(parts)
    if len({handle.provider for handle in request.media_handles}) > 1:
        raise ValueError(
            "media handles in one request must all name the same provider; "
            "no single route can resolve handles from two providers"
        )
    if request.surface != GatewayApiSurface.RESPONSES:
        require_no_responses_only_fields(request)
    if request.provider_thinking_config is not None and request.surface not in {
        GatewayApiSurface.MESSAGES,
        GatewayApiSurface.CHAT_COMPLETIONS,
    }:
        raise ValueError("provider_thinking_config is valid only for Messages or Chat requests")
    if request.provider_output_config is not None and request.surface != GatewayApiSurface.MESSAGES:
        raise ValueError("provider_output_config is valid only for Messages requests")
    if request.text_verbosity is not None and request.surface not in {
        GatewayApiSurface.RESPONSES,
        GatewayApiSurface.CHAT_COMPLETIONS,
    }:
        raise ValueError("text_verbosity is valid only for Responses and Chat requests")
    if request.client_metadata is not None and request.surface != GatewayApiSurface.RESPONSES:
        raise ValueError("client_metadata is valid only for Responses requests")
    if request.context_management is not None and request.surface != GatewayApiSurface.MESSAGES:
        raise ValueError("context_management is valid only for Messages requests")
    if request.diagnostics is not None and request.surface != GatewayApiSurface.MESSAGES:
        raise ValueError("diagnostics is valid only for Messages requests")
    if request.speed is not None and request.surface != GatewayApiSurface.MESSAGES:
        raise ValueError("speed is valid only for Messages requests")
    if request.safeguards is not None and request.surface != GatewayApiSurface.MESSAGES:
        raise ValueError("safeguards is valid only for Messages requests")
    if request.provider_cache_control is not None and request.surface != GatewayApiSurface.MESSAGES:
        raise ValueError("provider_cache_control is valid only for Messages requests")
    if request.inference_geo is not None and request.surface != GatewayApiSurface.MESSAGES:
        raise ValueError("inference_geo is valid only for Messages requests")
    if (
        # defer_loading is shared with OpenAI and OpenRouter; the rest are Anthropic-only.
        any(
            tool.eager_input_streaming is not None
            or tool.allowed_callers is not None
            or tool.input_examples is not None
            for tool in request.tools
        )
        or any(
            call.provider_anthropic_caller is not None
            for message in request.messages
            for call in message.tool_calls
        )
    ) and request.surface != GatewayApiSurface.MESSAGES:
        raise ValueError("Anthropic tool carriers are valid only for Messages requests")
    if request.provider_beta_tokens and request.surface != GatewayApiSurface.MESSAGES:
        raise ValueError("provider_beta_tokens are valid only for Messages requests")
    if request.service_tier is not None and request.surface == GatewayApiSurface.MESSAGES:
        raise ValueError("service_tier is not valid for Messages requests")
    if request.provider_server_tools and request.surface != GatewayApiSurface.MESSAGES:
        raise ValueError("provider_server_tools are valid only for Messages requests")
    if request.provider_native_tools and request.surface not in {
        GatewayApiSurface.RESPONSES,
        GatewayApiSurface.CHAT_COMPLETIONS,
    }:
        raise ValueError("provider_native_tools are valid only for Responses and Chat requests")
    if request.provider_native_tools:
        # Positions must tile one tools array with the converted function
        # tools exactly, so native re-emission is total by construction.
        positions = tuple(entry.index for entry in request.provider_native_tools)
        declaration_count = len(request.tools) + len(positions)
        if len(set(positions)) != len(positions) or any(
            position >= declaration_count for position in positions
        ):
            raise ValueError(
                "provider_native_tools positions must be distinct indexes "
                "into the caller's tools array"
            )
    if (
        request.maximum_output_tokens_parameter is not None
        and request.maximum_output_tokens is None
    ):
        raise ValueError("maximum output parameter requires a maximum output value")
    if request.reasoning_summary_parameters and request.reasoning_summary is None:
        raise ValueError("reasoning summary parameter paths require a summary selector")
    if len(set(request.reasoning_summary_parameters)) != len(request.reasoning_summary_parameters):
        raise ValueError("reasoning summary parameter paths must not repeat")
