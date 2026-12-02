"""Canonical gateway request translation for launch-provider streaming protocols."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from exp.runtime.gateway.contracts import (
    GatewayApiSurface,
    GatewayMessage,
    GatewayNamedToolChoice,
    GatewayRequest,
)
from exp.runtime.gateway.surfaces import prompt_parameter, reasoning_carrier_parameter
from exp.runtime.gateway.tool_contracts import GatewayCustomToolChoice
from exp.runtime.gateway.tool_search.contracts import gateway_tool_search_name
from exp.runtime.models.providers.allowed_tools import (
    ALLOWED_TOOLS_CLEARED,
    ALLOWED_TOOLS_DISCLOSURE,
    needs_allowed_tools_translation,
    restrict_to_allowed_tools,
)
from exp.runtime.models.providers.anthropic_annotations import anthropic_annotation_disclosures
from exp.runtime.models.providers.bedrock_requests import (
    CACHE_POINT_DROPPED_DISCLOSURE,
    cache_marker_positions,
)
from exp.runtime.models.providers.codex_tools import (
    convert_native_history,
    translate_native_tools,
    translated_tool_choice,
)
from exp.runtime.models.providers.dialect_dispatch import (
    CACHE_CONTROL_NOT_FORWARDED_SUFFIX,
    THINKING_HISTORY_DROP_DISCLOSURE,
    WEB_SEARCH_SOURCES_DROPPED,
    WEB_SEARCH_SOURCES_DROPPED_ON_FALLBACK,
    disclose_gemini_missing_tool_results,
    disclose_tool_result_attachment_folds,
    responses_origin_refuses_web_search_sources,
)
from exp.runtime.models.providers.dialect_dispatch import (
    SERVICE_TIER_DIALECTS as SERVICE_TIER_DIALECTS,
)
from exp.runtime.models.providers.dialect_dispatch import (
    TOOL_RESULT_IMAGE_DROP_DISCLOSURE as TOOL_RESULT_IMAGE_DROP_DISCLOSURE,
)
from exp.runtime.models.providers.dialect_dispatch import (
    TOOL_RESULT_IMAGE_PLACEHOLDER as TOOL_RESULT_IMAGE_PLACEHOLDER,
)
from exp.runtime.models.providers.dialect_dispatch import (
    dialect_stream_payload as dialect_stream_payload,
)
from exp.runtime.models.providers.dialect_dispatch import (
    fireworks_continuation_required as fireworks_continuation_required,
)
from exp.runtime.models.providers.dialect_dispatch import (
    strip_tool_result_images as strip_tool_result_images,
)
from exp.runtime.models.providers.errors import (
    ProviderParameterError,
    UnsupportedReasoningEffortError,
)
from exp.runtime.models.providers.fireworks import require_responses_continuation_channel
from exp.runtime.models.providers.gemini_requests import disclose_dropped_thought_signatures
from exp.runtime.models.providers.generation_parameter_validation import (
    anthropic_reasoning_disengaged,
    disclose_anthropic_tool_schemas,
    output_limit_parameter,
    require_assistant_prefill_supported,
    require_route_reasoning_effort,
    require_tool_names_supported,
    resolve_level_less_enable,
    serves_reasoning_context,
    serves_reasoning_summary,
)
from exp.runtime.models.providers.generation_parameter_validation import (
    effective_profile_reasoning_effort as _effective_profile_reasoning_effort,
)
from exp.runtime.models.providers.generation_parameter_validation import (
    profile_reasoning_efforts as _profile_reasoning_efforts,
)
from exp.runtime.models.providers.generation_parameter_validation import (
    require_route_numeric_parameter as _require_route_numeric_parameter,
)
from exp.runtime.models.providers.instruction_turns import disclose_system_fold
from exp.runtime.models.providers.logprobs import require_chat_logprobs, require_responses_logprobs
from exp.runtime.models.providers.messages_payloads import (
    anthropic_messages_stream_payload as anthropic_messages_stream_payload,
)
from exp.runtime.models.providers.messages_payloads import (
    bedrock_converse_stream_payload as bedrock_converse_stream_payload,
)
from exp.runtime.models.providers.messages_payloads import (
    gemini_generate_content_stream_payload as gemini_generate_content_stream_payload,
)
from exp.runtime.models.providers.mistral import pin_greedy_top_p
from exp.runtime.models.providers.openai_payloads import (
    openai_compatible_stream_payload as openai_compatible_stream_payload,
)
from exp.runtime.models.providers.openai_payloads import (
    openai_responses_stream_payload as openai_responses_stream_payload,
)
from exp.runtime.models.providers.prompt_cache_options import (
    cache_marker_spelling,
    prompt_cache_disclosures,
)
from exp.runtime.models.providers.reasoning_compat import (
    require_between_tools_support,
    shape_anthropic_thinking_config,
)
from exp.runtime.models.providers.server_tools import (
    anthropic_server_tool_names,
    anthropic_server_tools_message,
    anthropic_server_tools_present,
    disclose_dropped_server_tools,
    shape_anthropic_advisor,
)
from exp.runtime.models.providers.thinking_budget import (
    qwen_uses_total_budget_cap,
    require_thinking_budget_support,
    thinking_budget_parameter,
    thinking_budget_value,
    thinking_budget_wire_field,
)
from exp.runtime.models.providers.tool_call_budget import shape_tool_call_budget
from exp.runtime.models.providers.tool_references import disclose_client_tool_search
from exp.runtime.models.providers.tool_turn_order import disclose_tool_turn_text_fold

if TYPE_CHECKING:
    from exp.runtime.models.providers.base import GatewayWireProfile

TOOL_ERROR_FOLD_DISCLOSURE = "messages.content.is_error->content"
"""Disclosure recorded when a tool-result error flag folds into result text.

Only the Anthropic wire has a ``tool_result.is_error`` field; every other
wire receives the flag as a fixed text prefix on the result (see
``folded_tool_error_content``). The flag is baked into the caller's history
on every failed tool call, so a rejection wedges the whole session, and a
silent drop would misstate that the invocation failed.
"""

REASONING_CONTEXT_DROPPED = "reasoning.context->dropped(unsupported_by_provider)"
"""Disclosure recorded when a rung that cannot read ``reasoning.context`` serves without it."""

OPENAI_MINIMUM_OUTPUT_TOKENS = 16
"""Smallest ``max_output_tokens`` the OpenAI Responses wire accepts.

A smaller explicit caller ceiling is refused, never increased during translation.
"""

_STRICT_STRUCTURED_OUTPUT_DIALECTS = frozenset(
    {"anthropic_messages", "gemini_generate_content", "bedrock_converse_stream"}
)
_JSON_OBJECT_OUTPUT_DIALECTS = frozenset(
    {
        "openai_responses",
        "openai_compatible",
        "anthropic_messages",
        "gemini_generate_content",
        "bedrock_converse_stream",
    }
)
"""Dialects that honor schema-free JSON mode, natively or via a system instruction."""
_NO_PARALLEL_TOOL_CONTROL_DIALECTS = frozenset(
    {"gemini_generate_content", "bedrock_converse_stream"}
)


_PENALTY_WIRES = frozenset({"openai_compatible", "gemini_generate_content"})
"""The wires whose builders emit presence and frequency penalties when the rung supports them."""


def route_generation_parameter_requests(
    profiles: Sequence[GatewayWireProfile],
    request: GatewayRequest,
) -> tuple[GatewayRequest, GatewayRequest]:
    """Apply one stable generation-control policy across a provider waterfall.

    A caller-visible semantic parameter is forwarded only when every deployment
    in the certified route supports its exact value. Unsupported or out-of-range
    values fail locally before dispatch. Controls that are provable no-ops, such
    as tool selection without any tool definitions, are removed and disclosed
    through ``ignored_parameters`` on the public request.

    Args:
        profiles: Ordered wire profiles for every deployment in the route.
        request: Decoded public request before provider streaming is forced.

    Returns:
        A pair of ``(public_request, provider_request)``. The public copy keeps
        caller values for response reflection and adds no-op-field disclosure;
        the provider copy removes only controls that cannot change semantics.

    Raises:
        ProviderParameterError: A semantic control is unsupported or invalid
            anywhere in the route.
        ValueError: The route has no wire profiles.
    """
    if not profiles:
        raise ValueError("generation parameter shaping requires at least one wire profile")
    require_between_tools_support(profiles, request)
    if request.surface == GatewayApiSurface.CHAT_COMPLETIONS:
        require_chat_logprobs(profiles, request)
    require_responses_logprobs(profiles, request)
    for profile in profiles:
        require_thinking_budget_support(profile, request)
        if fireworks_continuation_required(profile, request):
            require_responses_continuation_channel(request)

    ignored = list(request.ignored_parameters)
    budget = thinking_budget_value(request)
    if budget is not None:
        source = thinking_budget_parameter(request)
        for profile in profiles:
            target = thinking_budget_wire_field(profile)
            if target != source:
                disclosure = f"{source}->translated({target})"
                if disclosure not in ignored:
                    ignored.append(disclosure)
            if profile.dialect == "openai_compatible" and not qwen_uses_total_budget_cap(profile):
                disclosure = "max_tokens->translated(total_output_minus_thinking_budget)"
                if disclosure not in ignored:
                    ignored.append(disclosure)
    provider_updates: dict[str, object] = {}

    def ignore(field: str, public_path: str | None = None) -> None:
        """Drop one provider field and record the public path reported as ignored."""
        provider_updates[field] = None
        path = public_path or field
        if path not in ignored:
            ignored.append(path)

    if request.maximum_output_tokens is not None:
        if any(profile.omits_output_token_limit for profile in profiles):
            # A plan backend refuses any output ceiling, and a ceiling is caller
            # authority: the plan rung narrows out rather than serve unbounded.
            parameter = output_limit_parameter(request)
            raise ProviderParameterError(
                message=(
                    f"The parameter {parameter!r} is not accepted by a plan account on this "
                    "model route. Remove the ceiling or use a route with an API-key account."
                ),
                param=parameter,
                code="unsupported_parameter",
            )
        route_limits = tuple(
            profile.maximum_output_tokens
            for profile in profiles
            if profile.maximum_output_tokens is not None
        )
        if route_limits and request.maximum_output_tokens > min(route_limits):
            maximum = min(route_limits)
            param = output_limit_parameter(request)
            raise ProviderParameterError(
                message=(
                    f"The value {request.maximum_output_tokens!r} for {param!r} exceeds this "
                    f"model route's maximum of {maximum}."
                ),
                param=param,
                code="invalid_parameter",
            )
        # A ceiling is caller authority, not a sampling preference. A rung
        # that cannot accept it narrows out instead of increasing the budget.
        output_floor = max(
            max(
                profile.minimum_output_tokens or 0,
                OPENAI_MINIMUM_OUTPUT_TOKENS if profile.dialect == "openai_responses" else 0,
            )
            for profile in profiles
        )
        if request.maximum_output_tokens < output_floor:
            parameter = output_limit_parameter(request)
            raise ProviderParameterError(
                message=(
                    f"The parameter {parameter!r} must be at least {output_floor} on this "
                    "model route. Raise the value or choose a model that accepts this ceiling."
                ),
                param=parameter,
                code="invalid_parameter",
            )
    # Omission stays on the shared request. A required wire derives its own
    # ceiling at payload build, never from the tightest fallback's limit.
    # The rejection names the field the CALLER sent (the request knows which
    # of its surface's effort fields carried the value; see the property).
    effort_path = request.caller_effort_parameter

    def profile_reasoning_effort(profile: GatewayWireProfile) -> str | None:
        """Return the caller effort or this wire's required provider default."""
        return _effective_profile_reasoning_effort(profile, request.reasoning_effort)

    def sampling_declared(profile: GatewayWireProfile, *, top_p: bool = False) -> bool:
        """Return whether one rung declares this sampling control at all."""
        return profile.supports_top_p is True if top_p else profile.supports_temperature

    def sampling_supported(profile: GatewayWireProfile, *, top_p: bool = False) -> bool:
        """Return whether one rung accepts this request's sampling mode."""
        return sampling_declared(profile, top_p=top_p) and (
            not profile.sampling_requires_reasoning_none
            or profile_reasoning_effort(profile) == "none"
            # A budgeted-enabled Anthropic rung has no "none" effort on its
            # ladder; its srn hatch opens when the dispatch sends no thinking
            # budget at all, so ordinary thinking-off sampling is honored.
            or (
                profile.reasoning_wire_format == "anthropic_adaptive"
                and anthropic_reasoning_disengaged(request)
            )
        )

    def srn_only_block(*, top_p: bool = False) -> bool:
        """Return whether the ONLY reason the route blocks this control is srn.

        Every rung declares the control, but at least one is a reasoning route
        that accepts sampling only at ``reasoning_effort=none`` and is not at
        none here. Such a control is dropped-and-disclosed rather than rejected:
        the model does accept it, just not at this effort. A rung that does not
        declare the control at all (Anthropic constrained sampling) is a genuine
        unsupported case and is NOT covered here, so it still hard-rejects.
        """
        return all(sampling_declared(profile, top_p=top_p) for profile in profiles) and not all(
            sampling_supported(profile, top_p=top_p) for profile in profiles
        )

    # Sampling a rung cannot carry is DROPPED with disclosure; the 400 stays only
    # for an out-of-range value on a supporting route (2026-09-06: 1,483/289 orgs).
    if request.temperature is not None:
        if srn_only_block():
            ignore("temperature", "temperature->dropped(set_reasoning_effort_none)")
        elif not all(sampling_supported(profile) for profile in profiles):
            ignore("temperature", "temperature->dropped(unsupported_by_provider)")
        else:
            _require_route_numeric_parameter(
                profiles,
                param="temperature",
                value=request.temperature,
                supported=sampling_supported,
                minimum=lambda profile: profile.minimum_temperature,
                maximum=lambda profile: profile.maximum_temperature,
            )
    if request.top_p is not None:
        if srn_only_block(top_p=True):
            ignore("top_p", "top_p->dropped(set_reasoning_effort_none)")
        elif not all(sampling_supported(profile, top_p=True) for profile in profiles):
            ignore("top_p", "top_p->dropped(unsupported_by_provider)")
        else:
            _require_route_numeric_parameter(
                profiles,
                param="top_p",
                value=request.top_p,
                supported=lambda profile: sampling_supported(profile, top_p=True),
                minimum=lambda profile: profile.minimum_top_p,
                maximum=lambda profile: profile.maximum_top_p,
            )
            pin_greedy_top_p(profiles, request, provider_updates, ignored)
    if request.top_k is not None:

        def top_k_supported(profile: GatewayWireProfile) -> bool:
            return profile.supports_top_k and profile.dialect != "openai_responses"

        if not all(top_k_supported(profile) for profile in profiles):
            # top_k is a sampling preference: a rung that does not carry it still
            # returns a valid answer with its own default, so the committed route
            # drops it with disclosure rather than rejecting. Selection prefers a
            # rung that honors it (generation_route_compat), so this drop is the
            # last resort when no rung on the route accepts the field.
            ignore("top_k", "top_k->dropped(unsupported_by_provider)")
        else:
            _require_route_numeric_parameter(
                profiles,
                param="top_k",
                value=request.top_k,
                supported=top_k_supported,
                minimum=lambda profile: profile.minimum_top_k,
                maximum=lambda profile: profile.maximum_top_k,
            )

    # Sampling penalties are soft preferences: a rung that does not carry them
    # still returns a valid answer, so a route with any rung that lacks support
    # drops them with disclosure rather than rejecting. Honoring is gated on
    # _PENALTY_WIRES, the dialects whose payload builders emit penalties (the
    # OpenAI-compatible chat payload and the Gemini generateContent payload), so a
    # capability flag stamped on a non-emitting dialect (e.g. openai_responses)
    # can never claim "honored" and then silently omit the field. A dialect that
    # starts emitting penalties joins _PENALTY_WIRES in the same change.
    def penalty_honored(profile: GatewayWireProfile, *, presence: bool) -> bool:
        supported = (
            profile.supports_presence_penalty if presence else profile.supports_frequency_penalty
        )
        return supported and profile.dialect in _PENALTY_WIRES

    if request.frequency_penalty is not None and not all(
        penalty_honored(profile, presence=False) for profile in profiles
    ):
        ignore("frequency_penalty", "frequency_penalty->dropped(unsupported_by_provider)")
    if request.presence_penalty is not None and not all(
        penalty_honored(profile, presence=True) for profile in profiles
    ):
        ignore("presence_penalty", "presence_penalty->dropped(unsupported_by_provider)")
    if request.thinking_default_enable and request.reasoning_effort is None:
        # A level-less "enable thinking" (a translated thinking:{enabled|adaptive},
        # chat_template_kwargs / enable_thinking, reasoning:{enabled}) resolves
        # to the route's default depth here (generation_parameter_validation).
        resolved_default = resolve_level_less_enable(profiles, effort_path=effort_path)
        if resolved_default is None:
            provider_updates["thinking_default_enable"] = False
            ignored.append(f"{effort_path}->ignored(model_always_reasons)")
        else:
            provider_updates["reasoning_effort"] = resolved_default
    if request.reasoning_effort is not None:
        require_route_reasoning_effort(profiles, request, provider_updates, ignored)
    elif budget is None:
        # An omitted caller value remains omitted on the shared request. Each
        # dialect payload injects only its own provider-required default, so a
        # fallback never forces that default onto a wire where it is optional.
        for profile in profiles:
            required_effort = profile_reasoning_effort(profile)
            if required_effort is None:
                continue
            profile_efforts = _profile_reasoning_efforts(profile)
            if required_effort not in profile_efforts:
                raise UnsupportedReasoningEffortError(
                    effort=required_effort,
                    supported_efforts=profile_efforts,
                    param=effort_path,
                )
    # Stop sequences on a native Responses rung: the Responses API has no stop
    # field, so the data plane emulates them (the wire entry carries the exact
    # sequences and the stream is cut at the first match). Nothing to reject.
    # A reasoning summary is best effort on OpenAI's own wire (a model may
    # return none), so a route with no rung that carries summary parts serves
    # without them and discloses the drop. Per-rung narrowing still prefers a
    # summary-capable rung (``generation_route_compat``), so the drop applies
    # only when none survives (gpt-5-nano's Azure Chat, Novita and OpenRouter
    # lanes 400'd every summary request, 2026-10-08).
    if request.reasoning_summary is not None and not all(
        serves_reasoning_summary(profile) for profile in profiles
    ):
        for path in request.reasoning_summary_parameters or ("reasoning.summary",):
            ignore("reasoning_summary", f"{path}->dropped(unsupported_by_provider)")
        provider_updates["reasoning_summary_parameters"] = ()
    # ``reasoning.context`` (Codex sends it on every Responses turn) selects
    # which turns' reasoning a native Responses model may read. A Chat-wire rung
    # has no such field and keeps its own reasoning handling, so the selector is
    # dropped and disclosed there like a summary, never a 400 that fails every
    # Codex turn on the route; per-rung narrowing still prefers a rung that
    # carries it (``generation_route_compat``).
    if request.reasoning_context is not None and not all(
        serves_reasoning_context(profile) for profile in profiles
    ):
        ignore("reasoning_context", REASONING_CONTEXT_DROPPED)

    if (
        request.structured_text is not None
        and not request.structured_text.strict
        and any(profile.dialect in _STRICT_STRUCTURED_OUTPUT_DIALECTS for profile in profiles)
    ):
        path = (
            "text.format.strict"
            if request.surface.value == "responses"
            else "response_format.json_schema.strict"
        )
        raise ProviderParameterError(
            message=(
                f"The parameter {path!r} cannot be false on this model route. "
                "Every non-OpenAI structured-output deployment enforces the schema. "
                "Set it to true or choose a different model."
            ),
            param=path,
            code="unsupported_parameter",
        )
    if request.json_object_output and any(
        profile.dialect not in _JSON_OBJECT_OUTPUT_DIALECTS for profile in profiles
    ):
        field = "text.format" if request.surface == "responses" else "response_format"
        raise ProviderParameterError(
            message=(
                f"The parameter '{field}.type' value 'json_object' is not "
                "supported by every deployment in this model route. Use "
                "'json_schema' or choose a different model."
            ),
            param=f"{field}.type",
            code="unsupported_parameter",
        )

    if request.json_object_output and any(
        profile.dialect in {"anthropic_messages", "bedrock_converse_stream"} for profile in profiles
    ):
        disclosure = "response_format->instruction(json_object)"
        if disclosure not in ignored:
            ignored.append(disclosure)

    # A tool-result attachment rides every route: images natively on
    # Anthropic, Responses and Bedrock, documents natively on Anthropic
    # alone, and every other combination folded into a user turn after the
    # tool run, each disclosed once per route (dialect_dispatch).
    disclose_tool_result_attachment_folds(profiles, request.messages, ignored)
    disclose_client_tool_search(profiles, request, ignored)

    disclose_gemini_missing_tool_results(profiles, request.messages, ignored)
    disclose_tool_turn_text_fold(profiles, request.messages, ignored)
    # Only the Anthropic wire has a tool-result error flag. Every other wire
    # folds the flag into the result text at encoding (a fixed prefix, see
    # ``folded_tool_error_content``) so the model still learns the invocation
    # failed: rejecting wedges the session (the flag is baked into history and
    # Claude Code sets it on every failed tool call), and dropping it silently
    # would misstate what the tool did. Anthropic rungs keep the flag
    # verbatim; the route-level disclosure records the fold.
    if any(message.tool_is_error for message in request.messages) and not all(
        profile.dialect == "anthropic_messages" for profile in profiles
    ):
        if TOOL_ERROR_FOLD_DISCLOSURE not in ignored:
            ignored.append(TOOL_ERROR_FOLD_DISCLOSURE)

    # Context editing is Anthropic-native; any other rung cannot honor it,
    # so the omission is disclosed and the field dropped from dispatch,
    # never a rejection (Claude Code sends it by default).
    if request.context_management is not None and not all(
        profile.dialect == "anthropic_messages" for profile in profiles
    ):
        ignore("context_management")

    # Diagnostics correlation, fast mode, and forwarded beta tokens are
    # equally Anthropic-native; a mixed route drops them with disclosure
    # (Claude Code sends them conditionally), never a rejection.
    if request.diagnostics is not None and not all(
        profile.dialect == "anthropic_messages" for profile in profiles
    ):
        ignore("diagnostics")
    if request.speed is not None and not all(
        profile.dialect == "anthropic_messages" for profile in profiles
    ):
        ignore("speed")
    # Prompt-cache marker: honored on every Anthropic rung, so it is kept as
    # long as ANY rung is Anthropic (only the non-Anthropic rungs silently
    # cannot cache; a cache marker changes cost, not semantics). Dropping it the
    # moment one fallback rung is non-Anthropic used to strip prefix caching
    # from the winning Anthropic rung too, billing every turn's full context
    # uncached (~10x on input for a large system prompt).
    if request.provider_cache_control is not None and not any(
        profile.preserves_cache_control for profile in profiles
    ):
        ignore("provider_cache_control", f"cache_control{CACHE_CONTROL_NOT_FORWARDED_SUFFIX}")
    if request.inference_geo is not None and not all(
        profile.dialect == "anthropic_messages" for profile in profiles
    ):
        ignore("inference_geo")
    # A provider tier forwards where the caller pays that provider directly
    # (BYOK) OR on a host-funded rung that carries a per-tier pass-through card
    # for THIS SPECIFIC tier (profile.forwards_tier), on a tier-preserving wire.
    # Forwarding is per-tier, not lane-level: the shared request keeps the tier
    # as long as ANY candidate can bill it, and each non-billable candidate
    # strips it at its own payload build (openai_payloads gated on
    # forwards_tier), so forward and bill agree on whichever candidate is
    # selected. A route where NO candidate can bill the tier strips it up front
    # with the same 'service_tier' disclosure the capability_policy drop path
    # uses. Host-funded rungs without a card for this tier never emit it (they
    # bill catalog rates while the tier changes provider pricing: flex
    # discounted, priority premium) but stay in the route as untiered fallbacks.
    if request.service_tier is not None and not any(
        profile.forwards_tier(request.service_tier) for profile in profiles
    ):
        ignore("service_tier")
        provider_updates["service_tier"] = None
    if request.provider_beta_tokens and not all(
        profile.dialect == "anthropic_messages" for profile in profiles
    ):
        for token in request.provider_beta_tokens:
            path = f"anthropic-beta.{token}"
            if path not in ignored:
                ignored.append(path)
        provider_updates["provider_beta_tokens"] = ()

    # A caller output_config whose only content is a canonical effort rides
    # reasoning_effort everywhere; anything more is Anthropic-native and is
    # disclosed-dropped when any rung cannot honor it (Claude Code sends
    # {"effort": ...} by default).
    if request.provider_output_config is not None and not all(
        profile.dialect == "anthropic_messages" for profile in profiles
    ):
        effort_only = set(request.provider_output_config) <= {"effort"}
        if not (effort_only and request.reasoning_effort is not None):
            ignore("provider_output_config", "output_config")

    # Native Responses routes carry client metadata and verbosity. Other routes
    # omit them with disclosures that use the caller's spelling of each field.
    native_only = all(profile.dialect == "openai_responses" for profile in profiles)
    if request.client_metadata is not None and not native_only:
        ignore("client_metadata")
    if request.text_verbosity is not None and not native_only:
        chat = request.surface == GatewayApiSurface.CHAT_COMPLETIONS
        ignore("text_verbosity", "verbosity" if chat else "text.verbosity")
    shape_tool_call_budget(profiles, request, provider_updates=provider_updates, ignored=ignored)

    # A tool-call cache hint is honored only on the Anthropic wire; any other
    # rung silently cannot cache, so the omission is disclosed, never a
    # rejection (a cache hint changes cost, not semantics).
    if any(
        call.cache_control is not None
        for message in request.messages
        for call in message.tool_calls
    ) and not all(profile.preserves_cache_control for profile in profiles):
        tool_call_marker = f"messages.tool_calls.cache_control{CACHE_CONTROL_NOT_FORWARDED_SUFFIX}"
        if tool_call_marker not in ignored:
            ignored.append(tool_call_marker)

    # Block-level cache markers (system and message text runs, tool-result
    # breakpoints) follow the #699 rule: kept while ANY rung is Anthropic
    # (the marker changes cost, not semantics, and only the non-Anthropic
    # rungs silently cannot cache), disclosed only when no rung can honor
    # them. Claude Code marks its system prompt and conversation
    # breakpoints on every request.
    if any(
        message.provider_text_blocks
        or message.cache_control is not None
        or any(
            part.cache_control is not None
            for part in message.content_parts
            if part.kind == "text" or part.kind == "image" or part.kind == "document"
        )
        for message in request.messages
    ) and not any(
        profile.honors_cache_markers(openai_breakpoints=request.prompt_cache_breakpoints)
        for profile in profiles
    ):
        marker = cache_marker_spelling(request)
        content_marker = f"messages.content.{marker}{CACHE_CONTROL_NOT_FORWARDED_SUFFIX}"
        if content_marker not in ignored:
            ignored.append(content_marker)
    ignored.extend(d for d in prompt_cache_disclosures(profiles, request) if d not in ignored)
    # A Bedrock rung that declares where it accepts checkpoints drops a marker
    # at any other position when it builds its payload; the drop is disclosed
    # once per refused position, never rejected (a checkpoint changes cost, not
    # the answer).
    declared_positions = [
        profile.cache_point_positions
        for profile in profiles
        if profile.dialect == "bedrock_converse_stream"
        and profile.cache_point_positions is not None
    ]
    if declared_positions:
        requested_positions = cache_marker_positions(request)
        marker = cache_marker_spelling(request)
        for position in sorted(requested_positions):
            if any(position not in accepted for accepted in declared_positions):
                dropped = CACHE_POINT_DROPPED_DISCLOSURE.format(marker=marker, position=position)
                if dropped not in ignored:
                    ignored.append(dropped)

    # LiteLLM's echoed provider_specific_fields: no wire takes it; dropped with disclosure.
    if any(message.provider_specific_fields for message in request.messages):
        if "messages.provider_specific_fields" not in ignored:
            ignored.append("messages.provider_specific_fields")

    # Anthropic-native annotations drop elsewhere with disclosure.
    ignored.extend(
        d for d in anthropic_annotation_disclosures(profiles, request) if d not in ignored
    )

    # Responses tool-call attribution (the nested-tool `namespace` and the
    # SDK 3.0 programmatic `caller`, on calls and on their results) exists
    # only on the native Responses wire; every other rung rebuilds the call
    # or result without it. The call still executes with its exact name and
    # arguments, so the omission is disclosed per field rather than
    # rejected — but only the caller's attribution is dropped, never the
    # call itself.
    if not all(profile.dialect == "openai_responses" for profile in profiles):
        attribution_paths = (
            (
                "messages.tool_calls.namespace->dropped(unsupported_by_provider)",
                any(
                    call.provider_namespace is not None
                    for message in request.messages
                    for call in message.tool_calls
                ),
            ),
            (
                "messages.tool_calls.caller->dropped(unsupported_by_provider)",
                any(
                    call.provider_caller is not None
                    for message in request.messages
                    for call in message.tool_calls
                ),
            ),
            (
                "messages.tool_results.attribution->dropped(unsupported_by_provider)",
                any(
                    message.provider_tool_namespace is not None
                    or message.provider_tool_caller is not None
                    for message in request.messages
                ),
            ),
        )
        for path, present in attribution_paths:
            if present and path not in ignored:
                ignored.append(path)

    # The legacy tool-result name has a slot on BOTH OpenAI wires (Chat tool
    # messages and Responses function_call_output), so it drops with
    # disclosure only when some rung is on neither.
    if any(message.provider_tool_name is not None for message in request.messages) and not all(
        profile.dialect in {"openai_responses", "openai_compatible"} for profile in profiles
    ):
        name_path = "messages.tool_results.name->dropped(unsupported_by_provider)"
        if name_path not in ignored:
            ignored.append(name_path)

    # Opaque provider-reasoning carriers replay only on the one wire that
    # issued them, so a mixed waterfall is rejected instead of dropping them.
    # Plaintext reasoning an exposure-gated rung itself returned (Tencent/
    # DeepSeek) replays only to rungs that replay plaintext: an exposing rung
    # (the provider's wire accepts back what it issued) or DeepSeek's own
    # origin, which requires the field on tool-call history whether or not
    # its output is exposed. A mixed waterfall keeps it on those rungs and
    # discloses the drop on the others.
    exposed_reasoning_present = any(
        block.kind == "exposed_reasoning_content"
        for message in request.messages
        for block in message.provider_reasoning
    )
    if exposed_reasoning_present and not all(
        profile.replays_plaintext_reasoning for profile in profiles
    ):
        # Plaintext reasoning is baked into the caller's transcript (an
        # earlier turn on a reasoning-exposed rung, or a client-side AI-SDK
        # re-serialization), so a route that cannot replay it drops the block
        # with disclosure instead of rejecting: "remove the field" is not
        # actionable for a framework-managed history, and a session that ever
        # touched an exposed model would otherwise die the moment it switches
        # models. Exposing rungs — when the route has any — still forward the
        # plaintext verbatim; the others omit it at encoding. A carrying lead
        # drops it only if a failover reaches a fallback (the sources rule).
        carrier = reasoning_carrier_parameter(request.surface)
        ignore(
            carrier,
            f"{carrier}->dropped(unsupported_by_fallback_provider)"
            if profiles[0].replays_plaintext_reasoning
            else f"{carrier}->dropped(unsupported_by_provider)",
        )
    history_thinking_present = any(
        block.kind in {"thinking", "redacted_thinking"}
        for message in request.messages
        for block in message.provider_reasoning
    )
    non_anthropic_route = not all(profile.dialect == "anthropic_messages" for profile in profiles)
    if history_thinking_present and non_anthropic_route:
        # Anthropic-signed thinking replays only on its own wire; the blocks are
        # baked into a framework-managed transcript (Claude Code carries them
        # into every later turn), so like plaintext reasoning_content the route
        # serves and discloses the drop: foreign wires omit them at encoding.
        if THINKING_HISTORY_DROP_DISCLOSURE not in ignored:
            ignored.append(THINKING_HISTORY_DROP_DISCLOSURE)
    if request.provider_thinking_config is not None and non_anthropic_route and budget is None:
        # A thinking CONFIG (unlike replayed thinking blocks) has a serviceable
        # cross-wire reading. The named rejection here is what lets the admit
        # loop offer the disclosed thinking->reasoning_effort translation (or
        # the disclosed drop) in ``coerce_thinking_config``: the substitution
        # is semantic, so it lives in the coercion layer, where it runs only
        # after every rung declined verbatim and never steals narrowing
        # preference from an Anthropic rung that could honor the config.
        raise ProviderParameterError(
            message=(
                "The parameter 'thinking' is not supported by this model route. "
                "Remove the field or choose a native Anthropic-only route."
            ),
            param="thinking",
            code="unsupported_parameter",
        )
    if request.provider_thinking_config is not None and not non_anthropic_route:
        shape_anthropic_thinking_config(profiles, request, provider_updates, ignored)
    if anthropic_server_tools_present(request) and not all(
        profile.dialect == "anthropic_messages" for profile in profiles
    ):
        server_tool_names = anthropic_server_tool_names(request)
        if any(profile.dialect == "anthropic_messages" for profile in profiles):
            # A mixed route has a rung that could run the tool; the request
            # still cannot be served uniformly, so it rejects and NAMES the
            # tool (Claude Code's WebSearch is the common case).
            raise ProviderParameterError(
                message=anthropic_server_tools_message(server_tool_names),
                param="tools",
                code="unsupported_parameter",
            )
        # No rung on this route can run an Anthropic server tool: the
        # dispatched request drops the carriers with disclosure and the turn
        # serves (see ``disclose_dropped_server_tools``).
        current_messages = provider_updates.get("messages", request.messages)
        stripped_messages, clear_tool_choice = disclose_dropped_server_tools(
            request, cast("Sequence[GatewayMessage]", current_messages), ignored
        )
        provider_updates["messages"] = stripped_messages
        provider_updates["provider_server_tools"] = ()
        if clear_tool_choice:
            provider_updates["tool_choice"] = None
    else:
        shape_anthropic_advisor(profiles, request, provider_updates, ignored)
    # Codex native Responses tool declarations/history serve verbatim only on a
    # native Responses rung; a foreign wire gets them translated to function
    # tools (namespaces hoisted, custom tools as one ``input`` function; hosted
    # web_search/tool_search dropped with disclosure). The inverse mapping rides
    # on the provider request so the response path re-shapes tool calls back.
    native_history_present = any(
        message.provider_native_item is not None
        or any(call.provider_namespace is not None for call in message.tool_calls)
        for message in request.messages
    )
    if (request.provider_native_tools or native_history_present) and not all(
        profile.dialect == "openai_responses" for profile in profiles
    ):
        translation = translate_native_tools(request)
        native_mapping = translation.mapping
        if request.provider_native_tools:
            provider_updates["tools"] = translation.tools
            provider_updates["provider_native_tools"] = ()
            current_choice = provider_updates.get("tool_choice", request.tool_choice)
            if isinstance(current_choice, GatewayCustomToolChoice):
                provider_updates["tool_choice"] = translated_tool_choice(
                    current_choice, native_mapping
                )
            for disclosure in translation.disclosures:
                if disclosure not in ignored:
                    ignored.append(disclosure)
            if not translation.tools and (
                request.tool_choice == "required"
                or isinstance(request.tool_choice, GatewayNamedToolChoice)
            ):
                provider_updates["tool_choice"] = None
                if "tool_choice->cleared(no_serviceable_tool)" not in ignored:
                    ignored.append("tool_choice->cleared(no_serviceable_tool)")
        if native_history_present:
            current_messages = cast(
                "Sequence[GatewayMessage]", provider_updates.get("messages", request.messages)
            )
            converted, history_disclosures = convert_native_history(
                current_messages,
                native_mapping,
                tool_search_name=gateway_tool_search_name(tool.name for tool in request.tools),
            )
            provider_updates["messages"] = converted
            for disclosure in history_disclosures:
                if disclosure not in ignored:
                    ignored.append(disclosure)
        if native_mapping:
            provider_updates["native_tool_translation"] = native_mapping.as_dict()

    if any(profile.dialect == "anthropic_messages" for profile in profiles) and any(
        message.role == "user"
        and not (message.content or "").strip()
        and not message.content_parts
        and message.provider_anthropic_block is None
        and message.provider_native_item is None
        for message in request.messages
    ):
        # The Anthropic wire rejects empty or whitespace-only text blocks after
        # dispatch, and a user turn, unlike an assistant turn, cannot dispatch
        # as an empty array. Empty blocks inside a richer turn drop loss-free at
        # conversion, but dropping a whole user turn would change the
        # conversation structure, so it is refused by name pre-dispatch.
        raise ProviderParameterError(
            message=(
                "A user message with empty or whitespace-only content cannot be "
                "served by this model route: the provider rejects empty text "
                "content blocks. Add content to the message or remove it."
            ),
            param=prompt_parameter(request.surface),
            code="invalid_parameter",
        )

    require_assistant_prefill_supported(
        profiles,
        cast("Sequence[GatewayMessage]", provider_updates.get("messages", request.messages)),
        surface=request.surface,
    )
    require_tool_names_supported(profiles, request)
    disclose_anthropic_tool_schemas(profiles, request, ignored)
    disclose_system_fold(profiles, request, ignored)
    disclose_dropped_thought_signatures(profiles, request, ignored)

    if request.include_web_search_sources and not all(
        profile.dialect == "openai_responses" for profile in profiles
    ):
        # Only a native Responses provider understands the selector; on any
        # other route the gateway runs the search and renders its own
        # web_search_call item with the sources (native web_search.rs), so
        # the provider payload simply does not carry it.
        provider_updates["include_web_search_sources"] = False
    elif request.include_web_search_sources and any(
        responses_origin_refuses_web_search_sources(profile) for profile in profiles
    ):
        # A rung that relays the provider's search but refuses the selector
        # omits it from its own payload (``dialect_stream_payload``); direct
        # rungs still ask. Disclosure is route-level, so it names whether the
        # lead or only a fallback can serve without sources.
        lead_refuses = responses_origin_refuses_web_search_sources(profiles[0])
        ignored.append(
            WEB_SEARCH_SOURCES_DROPPED if lead_refuses else WEB_SEARCH_SOURCES_DROPPED_ON_FALLBACK
        )
    encrypted_reasoning_present = any(
        block.kind == "encrypted_reasoning"
        for message in request.messages
        for block in message.provider_reasoning
    )
    if encrypted_reasoning_present and not all(
        profile.dialect == "openai_responses" for profile in profiles
    ):
        raise ProviderParameterError(
            message=(
                "The parameter 'reasoning.encrypted_content' is not supported by this "
                "model route. Remove encrypted reasoning or choose a native OpenAI "
                "Responses-only route."
            ),
            param="include",
            code="unsupported_parameter",
        )
    # A carrier route seals under exactly one scheme, so a mixed route could not
    # replay what another rung issued: the channel needs every rung native
    # Responses, or every rung one gateway carrier scheme (Fireworks, or
    # Hunyuan, which also covers declared ``reasoning_content_native`` origins).
    encrypted_reasoning_channel = request.include_encrypted_reasoning and (
        all(profile.dialect == "openai_responses" for profile in profiles)
        or all(profile.fireworks_reasoning_route_sha256 is not None for profile in profiles)
        or all(profile.hunyuan_reasoning_route_sha256 is not None for profile in profiles)
    )
    if request.include_encrypted_reasoning and not encrypted_reasoning_channel:
        raise ProviderParameterError(
            message=(
                "The parameter 'reasoning.encrypted_content' requires one homogeneous "
                "native Responses or gateway reasoning-carrier route."
            ),
            param="include",
            code="unsupported_parameter",
        )

    def shape_parallel_tool_calls() -> None:
        """Drop, or emulate per rung, a parallel-tool control the route cannot carry."""
        if request.parallel_tool_calls is None:
            return
        if request.tool_choice == "none":
            ignore("parallel_tool_calls")
        elif all(profile.dialect in _NO_PARALLEL_TOOL_CONTROL_DIALECTS for profile in profiles):
            # No rung has a parallel-tool control: true drops, false is serialized per rung.
            if request.parallel_tool_calls:
                ignore("parallel_tool_calls", "parallel_tool_calls->dropped(provider_default)")
            else:
                ignore(
                    "parallel_tool_calls",
                    "parallel_tool_calls->emulated(serialized_by_gateway)",
                )
                provider_updates["serialize_tool_calls"] = True

    # Tool-selection controls have no semantics without tool definitions and
    # several provider APIs reject the otherwise harmless combination.
    # Verbatim server tools are tool definitions too: a request carrying only
    # web_search keeps its tool_choice on the wire.
    server_tool_names = tuple(
        str(entry["name"]) for entry in request.provider_server_tools if "name" in entry
    )
    if not request.tools and not request.provider_server_tools:
        if (request.tool_choice == "required" and not request.provider_native_tools) or isinstance(
            request.tool_choice, GatewayNamedToolChoice
        ):
            raise ProviderParameterError(
                message=(
                    "The parameter 'tool_choice' requires at least one matching tool "
                    "definition. Add the tool or remove the selector."
                ),
                param="tool_choice",
                code="invalid_parameter",
            )
        # Native-only declarations are tool definitions too, while any survive
        # on this route verbatim or translated: the selector (an allowed set,
        # a custom choice, a plain mode) still selects among them.
        native_served = bool(
            provider_updates.get("provider_native_tools", request.provider_native_tools)
            or provider_updates.get("tools")
        )
        if request.tool_choice is not None and not native_served:
            ignore("tool_choice")
        if request.parallel_tool_calls is not None and not native_served:
            ignore("parallel_tool_calls")
        elif native_served:
            shape_parallel_tool_calls()
    elif (
        isinstance(request.tool_choice, GatewayNamedToolChoice)
        and not any(tool.name == request.tool_choice.name for tool in request.tools)
        and request.tool_choice.name not in server_tool_names
    ):
        raise ProviderParameterError(
            message=(
                f"The tool named by 'tool_choice' ({request.tool_choice.name!r}) is not "
                "present in this request's tool definitions."
            ),
            param="tool_choice",
            code="invalid_parameter",
        )
    else:
        shape_parallel_tool_calls()

    if request.logprobs is False:
        ignore("logprobs")

    restricted: GatewayRequest | None = None
    if needs_allowed_tools_translation(profiles, request):
        restricted = restrict_to_allowed_tools(request.model_copy(update=provider_updates))
        disclosures = (ALLOWED_TOOLS_DISCLOSURE,)
        if restricted.tool_choice is None:
            disclosures = (*disclosures, ALLOWED_TOOLS_CLEARED)
        ignored.extend(item for item in disclosures if item not in ignored)
    ignored_parameters = tuple(ignored)
    public_request = request.model_copy(update={"ignored_parameters": ignored_parameters})
    provider_request = public_request.model_copy(update=provider_updates)
    if restricted is not None:
        provider_request = restrict_to_allowed_tools(provider_request)
    return public_request, provider_request
