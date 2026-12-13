"""Shared generation-parameter validation helpers."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from exp.runtime.gateway.contracts import GatewayApiSurface, GatewayMessage, GatewayRequest
from exp.runtime.gateway.surfaces import default_output_limit_parameter, prompt_parameter
from exp.runtime.models.providers.anthropic_tool_compat import (
    anthropic_input_schema_reshaping,
    anthropic_rejects_assistant_prefill,
)
from exp.runtime.models.providers.base import GatewayWireProfile
from exp.runtime.models.providers.errors import (
    ProviderParameterError,
    UnsupportedReasoningEffortError,
)
from exp.runtime.models.providers.reasoning_compat import (
    GEMINI_NONE_SUBSTITUTE_EFFORT,
    REASONING_EFFORTS,
    gemini_none_rides_minimal,
    maintained_reasoning_mandatory,
    reasoning_effort_ladder,
)
from exp.runtime.models.providers.thinking_budget import thinking_budget_value


def output_limit_parameter(request: GatewayRequest) -> str:
    """Name the caller's output limit, including the remedy for an omitted field."""
    return request.maximum_output_tokens_parameter or default_output_limit_parameter(
        request.surface
    )


def require_output_bound(request: GatewayRequest, *declared_bounds: int | None) -> int:
    """Resolve a finite output reservation without inventing a provider default.

    Explicit caller ceilings remain authoritative. Catalog maxima and total
    context windows bound omitted work; a window is not known remaining room,
    so no estimated input count is subtracted from it.

    Raises:
        ProviderParameterError: Neither caller nor metadata bounds generation.
    """
    bounds = tuple(
        bound for bound in (request.maximum_output_tokens, *declared_bounds) if bound is not None
    )
    if bounds:
        return min(bounds)
    parameter = output_limit_parameter(request)
    raise ProviderParameterError(
        message=(
            "This model route has no declared output or context limit. "
            f"Supply an explicit {parameter} to bound generation."
        ),
        param=parameter,
        code="invalid_parameter",
    )


def bounded_output_request(
    profile: GatewayWireProfile,
    request: GatewayRequest,
    *,
    model_maximum_output_tokens: int | None = None,
    context_window_tokens: int | None = None,
) -> tuple[GatewayRequest, int]:
    """Bound one dispatch financially, adding a cap only on a required wire.

    The shared request stays untouched so a tighter fallback never limits its
    selected sibling. The returned integer is the very same bound that must
    be frozen for attempt reservation. A required wire needs a declared output
    maximum; context can narrow it but cannot establish a legal wire maximum.
    On optional wires context alone can bound financial exposure. It is not a
    claim about exact remaining room; only the provider knows its input count.
    """
    if (
        request.maximum_output_tokens is None
        and profile.dialect == "anthropic_messages"
        and profile.maximum_output_tokens is None
        and model_maximum_output_tokens is None
    ):
        parameter = output_limit_parameter(request)
        raise ProviderParameterError(
            message=(
                "This model route requires an output cap but has no declared output maximum. "
                f"Supply an explicit {parameter}; a context window is not an output maximum."
            ),
            param=parameter,
            code="invalid_parameter",
        )
    bound = require_output_bound(
        request, profile.maximum_output_tokens, model_maximum_output_tokens, context_window_tokens
    )
    if request.maximum_output_tokens is not None and request.maximum_output_tokens > bound:
        parameter = output_limit_parameter(request)
        raise ProviderParameterError(
            message=(
                f"The parameter {parameter!r} exceeds this model's declared bound of {bound}. "
                "Lower the value or choose another model."
            ),
            param=parameter,
            code="invalid_parameter",
        )
    if request.maximum_output_tokens is None and (
        profile.dialect == "anthropic_messages" or thinking_budget_value(request) is not None
    ):
        if bound < (profile.minimum_output_tokens or 1):
            raise ProviderParameterError(
                message=(
                    "This model route's output bound is below its required minimum. "
                    "Choose another model."
                ),
                param=output_limit_parameter(request),
                code="invalid_parameter",
            )
        return request.model_copy(update={"maximum_output_tokens": bound}), bound
    return request, bound


def effective_profile_reasoning_effort(
    profile: GatewayWireProfile,
    requested_effort: str | None,
) -> str | None:
    """Return an explicit caller effort or one wire's required default."""
    if requested_effort is not None:
        return requested_effort
    return profile.reasoning_effort if profile.reasoning_effort_required else None


def profile_reasoning_efforts(profile: GatewayWireProfile) -> tuple[str, ...]:
    """Return the efforts one deployment wire profile accepts.

    A rung whose ladder is unknown (see :func:`profile_reasoning_ladder`)
    accepts every level: the caller's effort passes through as requested and
    the provider decides it, never a ladder invented from the catalog default.
    """
    ladder = profile_reasoning_ladder(profile)
    return REASONING_EFFORTS if ladder is None else ladder


def profile_reasoning_ladder(profile: GatewayWireProfile) -> tuple[str, ...] | None:
    """Return one rung's known effort ladder, empty when it never reasons, ``None`` if unknown."""
    if not profile.supports_reasoning or profile.reasoning_wire_format == "none":
        return ()
    return reasoning_effort_ladder(
        profile.model_id,
        profile.reasoning_wire_format,
        explicit_efforts=profile.supported_reasoning_efforts or None,
    )


def profile_reasoning_mandatory(profile: GatewayWireProfile) -> bool:
    """Whether one rung's contract says it reasons on every request (no off switch).

    The catalog declares it (``reasoning_mandatory``), or a maintained provider
    table documents it for the model's family. Only such a rung may serve a
    caller's ``none`` at a thinking tier; an unknown off switch never may.
    """
    return profile.supports_reasoning and (
        profile.reasoning_mandatory
        or maintained_reasoning_mandatory(profile.model_id, profile.reasoning_wire_format)
    )


def require_route_reasoning_effort(
    profiles: Sequence[GatewayWireProfile],
    request: GatewayRequest,
    provider_updates: dict[str, object],
    ignored: list[str],
) -> None:
    """Require the caller's effort on every rung, after the one disclosed substitute.

    Gemini 3 Flash has no thinking-off level; its "closest to off" is
    MINIMAL. A caller's ``none`` on a route whose only rungs lacking ``none``
    are such deployments dispatches as ``minimal``: the public request keeps
    ``none`` and the rewrite is disclosed (``<effort field>->minimal``),
    because minimal is not zero thinking. A rung that never reasons serves
    ``none`` as it is (no reasoning field is sent). Every other effort must be
    on every rung's ladder; an unknown ladder accepts it as requested.

    Args:
        profiles: The route's wire profiles.
        request: The caller's canonical request; ``reasoning_effort`` is set.
        provider_updates: The dispatched-request overrides, written in place.
        ignored: The route's disclosure list, appended in place.

    Raises:
        UnsupportedReasoningEffortError: Some rung cannot carry the effort.
    """
    effort = request.reasoning_effort
    if effort == "none" and _none_rides_minimal(profiles):
        effort = GEMINI_NONE_SUBSTITUTE_EFFORT
        provider_updates["reasoning_effort"] = effort
        disclosure = f"{request.caller_effort_parameter}->{effort}"
        if disclosure not in ignored:
            ignored.append(disclosure)
    portable = set(REASONING_EFFORTS)
    for profile in profiles:
        if effort == "none" and not profile.supports_reasoning:
            # A rung that never reasons already serves "none": its payload
            # carries no reasoning field, which is exactly no thinking.
            continue
        portable.intersection_update(profile_reasoning_efforts(profile))
    if effort not in portable:
        raise UnsupportedReasoningEffortError(
            effort=str(request.reasoning_effort),
            supported_efforts=tuple(level for level in REASONING_EFFORTS if level in portable),
            param=request.caller_effort_parameter,
        )


def raisable_efforts(
    profiles: Sequence[GatewayWireProfile], requested: str, ladder: set[str]
) -> set[str]:
    """Return the tiers an unservable effort may rise to on this route.

    ``none`` is the off switch: it may rise to a thinking tier only on a rung
    that reasons on every request (:func:`profile_reasoning_mandatory`), so
    only those rungs' ladders count. A rung whose off switch is merely
    unknown never turns ``none`` into thinking; the request is refused
    instead. Any other effort rises over the route's whole ladder.
    """
    if requested != "none":
        return ladder
    return {
        effort
        for profile in profiles
        if profile_reasoning_mandatory(profile)
        for effort in profile_reasoning_efforts(profile)
    }


def raise_stays_mandatory(
    profiles: Sequence[GatewayWireProfile], requested: str | None, indexes: Sequence[int]
) -> bool:
    """Whether a raised ``none`` would dispatch only to rungs that always reason."""
    return requested != "none" or all(
        profile_reasoning_mandatory(profiles[index]) for index in indexes
    )


def rides_minimal_for_none(profile: GatewayWireProfile) -> bool:
    """Whether one rung dispatches a caller's ``none`` as ``minimal`` (Gemini 3 Flash)."""
    efforts = profile_reasoning_efforts(profile)
    return (
        GEMINI_NONE_SUBSTITUTE_EFFORT in efforts
        and "none" not in efforts
        and profile.reasoning_wire_format in {"gemini_thinking", "reasoning"}
        and gemini_none_rides_minimal(profile.model_id)
    )


def _none_rides_minimal(profiles: Sequence[GatewayWireProfile]) -> bool:
    """Whether a caller's ``none`` dispatches as ``minimal`` across this route.

    True when at least one rung is a Gemini 3 Flash deployment whose ladder
    has no ``none`` (see ``gemini_none_rides_minimal``), every rung lacking
    ``none`` is such a deployment, and every rung can carry ``minimal``. A rung
    of any other family that cannot honor ``none`` keeps the typed refusal.
    """
    riders = 0
    for profile in profiles:
        efforts = profile_reasoning_efforts(profile)
        if GEMINI_NONE_SUBSTITUTE_EFFORT not in efforts:
            return False
        if "none" in efforts:
            continue
        if profile.reasoning_wire_format not in {
            "gemini_thinking",
            "reasoning",
        } or not gemini_none_rides_minimal(profile.model_id):
            return False
        riders += 1
    return riders > 0


def resolve_level_less_enable(
    profiles: Sequence[GatewayWireProfile], *, effort_path: str
) -> str | None:
    """Resolve a level-less "enable thinking" to the tier the route should pin.

    The LANE default (the first rung in route order pinning an active catalog
    ``reasoning_default_effort``) when every rung can serve it, else a
    route-wide required default when portable, else the LOWEST portable
    non-none tier (default-not-high avoids surprising cost).

    Returns ``None`` when the enable is already satisfied: no rung can be
    turned off (``none`` on no ladder: kimi-k2-thinking) and the ladders share
    no tier to pin, so whichever rung serves reasons anyway (the caller
    discloses the no-op; 605 rejections across 44 organizations in the 7 days
    to 2026-09-15 told callers to "choose a reasoning model" about one).

    Raises:
        ProviderParameterError: No rung offers a reasoning mode, or the rungs
            CAN be off yet share no on-tier (clearing the enable there could
            serve the request without the reasoning the caller asked for).
    """
    portable = set(REASONING_EFFORTS)
    for profile in profiles:
        portable.intersection_update(profile_reasoning_efforts(profile))
    portable_non_none = tuple(e for e in REASONING_EFFORTS if e in portable and e != "none")
    if not portable_non_none:
        if all(
            profile.supports_reasoning and "none" not in profile_reasoning_efforts(profile)
            for profile in profiles
        ):
            return None
        raise ProviderParameterError(
            message=(
                "This model does not support thinking: no rung on its route offers a "
                "reasoning mode. Remove the enable-thinking field or choose a reasoning model."
            ),
            param=effort_path,
            code="unsupported_parameter",
        )
    lane_default = lane_default_reasoning_effort(profiles)
    if lane_default in portable_non_none:
        return lane_default
    required_defaults = {
        profile.reasoning_effort
        for profile in profiles
        if profile.reasoning_effort_required and profile.reasoning_effort in portable_non_none
    }
    if len(required_defaults) == 1:
        return next(iter(required_defaults))
    return portable_non_none[0]


def lane_default_reasoning_effort(profiles: Sequence[GatewayWireProfile]) -> str | None:
    """Return the depth a level-less "think" asks for on a route of effort rungs.

    A budget-less thinking config (``adaptive``, or the bare ``enabled`` Claude
    Code sends) asks the MODEL to pick its depth, and on an effort rung the
    model's own depth is its catalog default (``reasoning_default_effort``,
    carried on the wire profile as ``reasoning_effort``): the first rung in
    route order that pins an active default it can serve names the tier, so an
    operator sets a lane's think-mode depth by catalog, not by code. A ``none``
    default is not a depth (that rung reasons only when asked) and is skipped.

    Args:
        profiles: Ordered wire profiles for every live route deployment.

    Returns:
        The lane's default tier, or ``None`` when no rung pins a servable one.
    """
    for profile in profiles:
        default = profile.reasoning_effort
        if (
            default is not None
            and default in REASONING_EFFORTS
            and default != "none"
            and default in profile_reasoning_efforts(profile)
        ):
            return default
    return None


def require_route_numeric_parameter(
    profiles: Sequence[GatewayWireProfile],
    *,
    param: str,
    value: float | int,
    supported: Callable[[GatewayWireProfile], bool],
    minimum: Callable[[GatewayWireProfile], float | int],
    maximum: Callable[[GatewayWireProfile], float | int | None],
) -> None:
    """Require every waterfall rung to accept one exact numeric control."""
    if not all(supported(profile) for profile in profiles):
        raise ProviderParameterError(
            message=(
                f"The parameter {param!r} is not supported by this model route. "
                "Remove the field or choose a different model."
            ),
            param=param,
            code="unsupported_parameter",
        )
    route_minimum = max(minimum(profile) for profile in profiles)
    maxima = tuple(bound for profile in profiles if (bound := maximum(profile)) is not None)
    route_maximum = min(maxima) if maxima else None
    if value >= route_minimum and (route_maximum is None or value <= route_maximum):
        return
    range_text = (
        f"{route_minimum} or greater"
        if route_maximum is None
        else f"between {route_minimum} and {route_maximum}"
    )
    raise ProviderParameterError(
        message=(
            f"The value {value!r} for {param!r} is not supported by this model route. "
            f"Supported values are {range_text}."
        ),
        param=param,
        code="invalid_parameter",
    )


REASONING_SUMMARY_DIALECTS = frozenset({"openai_responses", "anthropic_messages"})


def serves_reasoning_context(profile: GatewayWireProfile) -> bool:
    """Return whether one rung forwards the Responses ``reasoning.context`` selector.

    Only OpenAI's own Responses wire, on a reasoning deployment, reads which
    turns' reasoning the model may see; every other wire has no such field.

    Args:
        profile: One certified deployment wire profile from the route.

    Returns:
        Whether this deployment carries a requested ``reasoning.context``.
    """
    return profile.dialect == "openai_responses" and profile.supports_reasoning


def serves_reasoning_summary(profile: GatewayWireProfile) -> bool:
    """Return whether one rung's reasoning reaches Responses summary parts.

    Native Responses deployments carry summary parts on the wire, and
    Anthropic thinking text is projected onto the same parts by the
    Responses encoder. Every other dialect either has no reasoning text or
    surfaces a reasoning item the summary channel cannot carry.

    Args:
        profile: One certified deployment wire profile from the route.

    Returns:
        Whether this deployment can serve a requested reasoning summary.
    """
    return profile.supports_reasoning and profile.dialect in REASONING_SUMMARY_DIALECTS


def anthropic_reasoning_disengaged(request: GatewayRequest) -> bool:
    """Whether an Anthropic dispatch will send no extended-thinking budget.

    On the native Messages wire the model reasons only when the caller asks:
    a numeric thinking budget, a ``thinking`` config of type ``enabled``/``adaptive``,
    or a reasoning effort turns it on, and their absence leaves thinking OFF. This is the
    inverse of the OpenAI effort-native models, whose default IS reasoning, so
    it governs the srn sampling hatch ONLY for the anthropic_adaptive wire
    (a budgeted-enabled route such as haiku-4-5): with thinking off, Anthropic
    accepts an ordinary temperature, so srn must not drop it.
    """
    config = request.provider_thinking_config
    thinking_on = config is not None and config.get("type") in {"enabled", "adaptive"}
    effort_on = request.reasoning_effort is not None and request.reasoning_effort != "none"
    return thinking_budget_value(request) is None and not thinking_on and not effort_on


def require_assistant_prefill_supported(
    profiles: Sequence[GatewayWireProfile],
    messages: Sequence[GatewayMessage],
    *,
    surface: GatewayApiSurface = GatewayApiSurface.CHAT_COMPLETIONS,
) -> None:
    """Refuse a trailing assistant turn before dispatch on rungs whose model rejects it.

    Anthropic's 4.6+ and 5-generation releases answer assistant prefill with a
    400 after the request was dispatched and billed for admission. The rungs
    that carry such a model narrow out here with the same fact stated for the
    caller; a route with no other rung surfaces it as the request's 400. The
    check keys on the MODEL, not the wire: relays (OpenRouter's
    ``anthropic/claude-opus-5``, Azure Foundry's Claude deployments) forward
    the same rejection (live 2026-09-07: "Azure: This model does not support
    assistant message prefill" through OpenRouter), and the release matcher
    only ever matches a Claude release id.

    Args:
        profiles: The route's wire profiles.
        messages: The history as it will be dispatched, after any foreign-wire
            conversion (a dropped native item can expose a trailing assistant turn).
        surface: The public surface, which names the field the history arrived in.

    Raises:
        ProviderParameterError: The final message is an assistant turn and a
            profile's model refuses prefill.
    """
    if not messages or messages[-1].role != "assistant":
        return
    if messages[-1].provider_native_item is not None:
        return
    for profile in profiles:
        if not anthropic_rejects_assistant_prefill(profile.model_id):
            continue
        raise ProviderParameterError(
            message=(
                f"{profile.model_id} does not accept an assistant message as the final "
                "turn (assistant prefill). End the conversation with a user message, or "
                "choose a model alias that supports prefill."
            ),
            param=prompt_parameter(surface),
            code="unsupported_parameter",
        )


_ANTHROPIC_TOOL_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,128}$")
_ANTHROPIC_TOOL_NAME_DIALECTS = frozenset({"anthropic_messages", "bedrock_converse_stream"})


def require_tool_names_supported(
    profiles: Sequence[GatewayWireProfile], request: GatewayRequest
) -> None:
    """Refuse a tool name the Anthropic wire will 400 by name, before dispatch.

    Anthropic (and Bedrock, which relays the same rule) accepts tool names
    matching ``^[a-zA-Z0-9_-]{1,128}$``; a client sending dots, spaces, or
    a longer name learned that only from the provider's 400 after dispatch
    ("tools.0.custom.name: String should match pattern"). The rung narrows
    out with the index named; the name itself is caller content and stays
    out of the message.

    Raises:
        ProviderParameterError: A profile speaks an Anthropic wire and a tool
            name does not match.
    """
    if not request.tools or not any(
        profile.dialect in _ANTHROPIC_TOOL_NAME_DIALECTS for profile in profiles
    ):
        return
    for index, tool in enumerate(request.tools):
        if _ANTHROPIC_TOOL_NAME.fullmatch(tool.name) is None:
            raise ProviderParameterError(
                message=(
                    f"tools[{index}].name is not accepted by this model route: tool names "
                    "must match ^[a-zA-Z0-9_-]{1,128} (letters, digits, underscore, "
                    "hyphen). Rename the tool or choose a different model alias."
                ),
                param=f"tools[{index}].name",
                code="invalid_parameter",
            )


_ANTHROPIC_SCHEMA_DIALECTS = frozenset({"anthropic_messages", "bedrock_converse_stream"})


def disclose_anthropic_tool_schemas(
    profiles: Sequence[GatewayWireProfile], request: GatewayRequest, ignored: list[str]
) -> None:
    """Record every tool schema an Anthropic-family rung will reshape at dispatch.

    ``anthropic_input_schema`` flattens a root oneOf/anyOf/allOf into one
    object and adds a missing root ``type``; the caller reads the change in
    ``ignored_parameters`` as ``tools[i].parameters->reshaped(<kind>)``.
    """
    if not request.tools or not any(
        profile.dialect in _ANTHROPIC_SCHEMA_DIALECTS for profile in profiles
    ):
        return
    for index, tool in enumerate(request.tools):
        kind = anthropic_input_schema_reshaping(tool.parameters)
        if kind is not None:
            note = f"tools[{index}].parameters->reshaped({kind})"
            if note not in ignored:
                ignored.append(note)
