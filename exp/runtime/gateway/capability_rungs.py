"""Capability-first rung selection for hard request features some rungs lack.

Admission ranks a route's rungs by how exactly they keep the caller's soft
preferences (sampling, thinking) before it checks the hard capabilities each
rung's catalog declares. When the rung that keeps the preferences exactly is
the one that cannot carry a hard feature, that ranking narrows the route to it
and the capability check then refuses a request another rung could serve
(qwen3.8-27b: a structured-output request with a ``temperature`` its
schema-enforcing rung does not take, 2026-10-17). A hard feature therefore
narrows the route FIRST, to the rungs that declare it, in route order; the
soft preferences are judged among those rungs only.

The hard features handled here are all decided by the decoded request alone:

- Function tools and media inputs (images, video, audio, PDFs): content the
  caller sent that no shaping removes, and that the per-rung preflight
  refuses on any rung declaring it unsupported. Narrowing to the rungs that
  declare it therefore never drops a rung that could have served; it only
  stops the sampling preference from picking one that cannot (gpt-6-astra:
  GitHub Copilot's tools with ``temperature`` and ``top_p``, which only the
  tool-less Novita rung takes, were refused as unsupported ``tools`` while
  the OpenAI rung serves tools, 2026-10-20). They narrow first.
- Structured output (``response_format`` / ``text.format`` json_schema): no
  later shaping or coercion can remove it. It narrows among the rungs the
  content features kept, so when no rung carries both the refusal names the
  feature the kept rungs lack rather than the one they carry.
- Explicit thinking (an active ``thinking`` config, an enable-thinking toggle,
  or an effort above ``none``): a rung that cannot reason would otherwise lead
  the per-rung ranking and the route-wide shaping would refuse a request the
  reasoning rungs serve (claude-sonnet-5 behind a non-reasoning Novita lead,
  deepseek-v4-flash with a rung whose effort ladder is undeclared, production
  2026-10-18). The route narrows to the reasoning rungs; when their ladders
  share no tier for a level-less enable, it narrows further to the rungs that
  declare one. Structured output narrows first, and thinking narrows only
  among the rungs it kept.
- A thinking off switch (``thinking: {type: disabled}``): it narrows to the
  rungs that honor it exactly (a rung that never reasons, one with a ``none``
  tier, or Anthropic's native wire), so a rung that cannot stop reasoning is
  only used when no rung can.
- OpenAI's 12-hour prompt cache lifetime (``prompt_cache_options.ttl:
  "12h"``): only rungs whose catalog declares ``supports_prompt_cache_ttl_12h``
  and whose wire carries it (OpenAI's own Responses API) write at that
  lifetime and price, so the route narrows to them first and a rung that would
  write at the default lifetime (Azure, OpenRouter, a ChatGPT plan rung, a
  pre-GPT-5.6 model) is never asked. With no such rung the request is refused.

When no rung carries a feature the route is left whole and the existing
checks and disclosed coercions decide. A narrowing that would keep only
``failover_only_on`` rungs counts as no rung carrying the feature: such a rung
never takes a first dial, so the route stays whole and the request is refused
on the feature, never handed to a rung reserved for failover.

A caller-pinned route (``gateway.routing.route_id``) never moves: the caller
named the rung. A reasoning-pinned continuation keeps its issuing rung first
through every preference here, but not past a content feature the issuing rung
cannot carry (tools, media, structured output, the 12-hour cache lifetime):
refusing would fail a request another rung serves, so the route narrows past
the issuer, the pin goes stale and every surviving rung dispatches without the
issuer's sealed reasoning, exactly as on a failover past it (the ledger records
``reasoning_continuation_failover``). Thinking preferences never move a live
pin: the issuer already reasoned.
"""

from __future__ import annotations

from collections.abc import Callable

from exp.common.models.gateway_catalog import ExactModelDeployment
from exp.runtime.gateway.contracts import GatewayRequest
from exp.runtime.gateway.native_execution import select_route_deployments
from exp.runtime.gateway.native_fallback_rules import rung_rules
from exp.runtime.gateway.routing import GatewayRoute
from exp.runtime.gateway.surfaces import default_structured_text_parameter, prompt_parameter
from exp.runtime.models.providers.anthropic_tool_compat import matches_anthropic_release
from exp.runtime.models.providers.base import GatewayWireProfile
from exp.runtime.models.providers.errors import ProviderParameterError
from exp.runtime.models.providers.generation_parameter_validation import (
    profile_reasoning_efforts,
    profile_reasoning_mandatory,
    resolve_level_less_enable,
    rides_minimal_for_none,
)
from exp.runtime.models.providers.generation_route_compat import (
    compatible_generation_parameter_profile_indexes,
)
from exp.runtime.models.providers.protocol import NativeWireClient
from exp.runtime.models.providers.reasoning_compat import anthropic_always_thinks

STRUCTURED_OUTPUT_RUNG_SUFFIX = "->routed(structured_output_rung)"
"""Disclosure suffix recorded when structured output moves the request off the lead rung."""

TOOLS_RUNG_DISCLOSURE = "tools->routed(tools_rung)"
"""Disclosure recorded when function tools move the request off the lead rung."""

REASONING_RUNG_SUFFIX = "->routed(reasoning_rung)"
"""Disclosure suffix recorded when explicit thinking moves the request off the lead rung."""

REASONING_OFF_RUNG_SUFFIX = "->routed(reasoning_off_rung)"
"""Disclosure suffix recorded when a reasoning off switch moves the request off the lead rung."""

REASONING_OFF_RUNG_DISCLOSURE = "thinking" + REASONING_OFF_RUNG_SUFFIX
"""Disclosure recorded when a thinking off switch moves the request off the lead rung."""

PROMPT_CACHE_TTL_RUNG_DISCLOSURE = "prompt_cache_options.ttl->routed(prompt_cache_ttl_12h_rung)"
"""Disclosure recorded when the 12-hour cache lifetime moves the request off the lead rung."""

_ResolvedWires = tuple[tuple[GatewayWireProfile, NativeWireClient], ...]


def serves_structured_output(deployment: ExactModelDeployment) -> bool:
    """Whether one rung's catalog declares structured output, as preflight judges it.

    Mirrors ``preflight_gateway_request``: the deployment must declare
    structured text, and its model capabilities (when the catalog carries
    them) must declare structured output.
    """
    model = deployment.capabilities
    return deployment.gateway.capabilities.supports_structured_text and (
        model is None or model.supports_structured_output
    )


def serves_function_tools(deployment: ExactModelDeployment) -> bool:
    """Whether one rung's catalog declares function tools, as preflight judges it.

    Mirrors ``preflight_gateway_request``: only an explicit
    ``supports_tools=False`` refuses, and a rung whose catalog carries no model
    capabilities is not judged on tools at all.
    """
    model = deployment.capabilities
    return model is None or model.supports_tools is not False


def _media_requirements(
    request: GatewayRequest,
) -> tuple[tuple[str, Callable[[ExactModelDeployment], bool]], ...]:
    """Media inputs the request carries, each with the deployment flag preflight reads."""
    media: tuple[tuple[bool, str, Callable[[ExactModelDeployment], bool]], ...] = (
        (
            bool(request.images),
            "image_input",
            lambda deployment: deployment.gateway.capabilities.supports_image_input,
        ),
        (
            bool(request.videos),
            "video_input",
            lambda deployment: deployment.gateway.capabilities.supports_video_input,
        ),
        (
            bool(request.audios),
            "audio_input",
            lambda deployment: deployment.gateway.capabilities.supports_audio_input,
        ),
        (
            bool(request.documents),
            "pdf_input",
            lambda deployment: deployment.gateway.capabilities.supports_pdf_input,
        ),
    )
    return tuple((label, serves) for present, label, serves in media if present)


def requests_thinking(request: GatewayRequest) -> bool:
    """Whether the caller explicitly asked the model to reason.

    An active ``thinking`` config (``enabled`` or ``adaptive``), a level-less
    enable toggle, or an effort above ``none``. An off switch and an absent
    signal ask for nothing a non-reasoning rung cannot give; a numeric budget
    (``budget_tokens`` or the Chat ``thinking_budget``) already narrows to the
    budget-capable rungs in the per-rung check.
    """
    config = request.provider_thinking_config
    if config is not None and config.get("type") in ("enabled", "adaptive"):
        return "budget_tokens" not in config
    if request.reasoning_effort is not None:
        return request.reasoning_effort != "none"
    return request.thinking_default_enable


def _honors_thinking_off(profile: GatewayWireProfile) -> bool:
    """Whether one rung serves a thinking off switch without reasoning.

    An Anthropic rung honors ``thinking: disabled`` verbatim unless the release
    always thinks (Fable, Mythos, Opus 5.5: the off switch is substituted with
    low adaptive thinking) or refuses it outright (Sonnet 5.5). Counting those
    as honorers kept them beside an ordinary Anthropic rung, and the mixed set
    was then refused instead of narrowed to the rung that can stop.
    """
    if profile.dialect == "anthropic_messages":
        return not (
            anthropic_always_thinks(profile.model_id)
            or matches_anthropic_release(profile.model_id, ("claude-sonnet-5-5",))
        )
    return not profile.supports_reasoning or "none" in profile_reasoning_efforts(profile)


def _mandatory_reasoning_indexes(profiles: tuple[GatewayWireProfile, ...]) -> tuple[int, ...]:
    """Rungs that always reason, the only ones that may serve an off switch at a thinking tier.

    When no rung can stop reasoning, admission keeps only these, so the
    disclosed raise is never refused merely because a rung whose off switch
    is unknown shares the route (it could not serve the off switch anyway).
    """
    return tuple(
        index for index, profile in enumerate(profiles) if profile_reasoning_mandatory(profile)
    )


def _effort_none_indexes(profiles: tuple[GatewayWireProfile, ...]) -> tuple[int, ...]:
    """Rungs that serve an explicit ``none`` effort, best tier first.

    An exact honorer (a rung that never reasons, or whose ladder offers
    ``none``, an unknown ladder included) beats a Gemini 3 Flash rung that
    rides ``minimal``, which still thinks a little. Rungs that would need
    ``none`` raised to a thinking tier are never kept while either exists;
    without either, only rungs that always reason are kept (the raise is
    allowed there alone), and a route with none of the three is left whole
    for the typed refusal.
    """
    exact = tuple(
        index
        for index, profile in enumerate(profiles)
        if not profile.supports_reasoning or "none" in profile_reasoning_efforts(profile)
    )
    if exact:
        return exact
    riders = tuple(
        index for index, profile in enumerate(profiles) if rides_minimal_for_none(profile)
    )
    if riders:
        return riders
    return _mandatory_reasoning_indexes(profiles)


def _thinking_off_indexes(profiles: tuple[GatewayWireProfile, ...]) -> tuple[int, ...]:
    """Rungs that serve a thinking ``disabled`` config, honorers before always-reasoning rungs."""
    honoring = tuple(
        index for index, profile in enumerate(profiles) if _honors_thinking_off(profile)
    )
    return honoring or _mandatory_reasoning_indexes(profiles)


def _thinking_parameter(request: GatewayRequest) -> str:
    """The public field that asked for thinking, named in the reorder disclosure."""
    if request.provider_thinking_config is not None:
        return "thinking"
    if request.reasoning_effort is None and request.thinking_default_enable:
        return "enable_thinking"
    return request.caller_effort_parameter


def _reasoning_indexes(
    profiles: tuple[GatewayWireProfile, ...], request: GatewayRequest
) -> tuple[int, ...]:
    """Route positions that can carry the caller's explicit thinking, in route order.

    Every reasoning rung qualifies. A level-less enable additionally needs
    the kept rungs to share a tier it can pin (the route-wide shaping pins
    one effort for every rung): when the reasoning rungs share none because
    some declare no ladder at all, only the rungs that declare one are kept,
    and when even those share none the reasoning set stands and the shaping
    names the refusal.
    """
    reasoning = tuple(index for index, profile in enumerate(profiles) if profile.supports_reasoning)
    if not request.thinking_default_enable or request.reasoning_effort is not None:
        return reasoning
    for candidate in (
        reasoning,
        tuple(
            index
            for index in reasoning
            if set(profile_reasoning_efforts(profiles[index])) - {"none"}
        ),
    ):
        if not candidate:
            continue
        try:
            resolve_level_less_enable(
                tuple(profiles[index] for index in candidate),
                effort_path=request.caller_effort_parameter,
            )
        except ProviderParameterError:
            continue
        return candidate
    return reasoning


def live_issuer_index(route: GatewayRoute) -> int | None:
    """The route position of a live reasoning pin's issuing rung, else ``None``.

    Live means the issuing rung is still on the route and the caller did not
    pin a route of their own. Admission keeps that rung through every soft
    preference (sampling exactness), so reasoning continuity wins and the
    caller's sampling adapts or drops on it, disclosed, as on any rung that
    cannot honor it.
    """
    if route.resolved_route_id is not None:
        return None
    pinned = route.reasoning_pinned_deployment_id
    ids = [deployment.deployment_id for deployment in route.deployments]
    return ids.index(pinned) if pinned in ids else None


def first_dial_profiles(
    route: GatewayRoute, resolved_wires: _ResolvedWires
) -> tuple[GatewayWireProfile, ...]:
    """Return the wire profiles of the rungs that may take the first dial.

    A disclosed generation coercion is searched over these alone: a
    ``failover_only_on`` rung that would accept the caller's value verbatim
    never vetoes the repair an unrestricted rung needs. A route with no
    unrestricted rung returns every profile (``require_unrestricted_rung``
    names that case).
    """
    profiles = tuple(profile for profile, _client in resolved_wires)
    dialable = tuple(
        profile
        for profile, deployment in zip(profiles, route.deployments, strict=True)
        if rung_rules(deployment) is None
    )
    return dialable or profiles


def generation_parameter_indexes(
    route: GatewayRoute, resolved_wires: _ResolvedWires, request: GatewayRequest
) -> tuple[int, ...]:
    """Rank the route's rungs by generation-parameter exactness, keeping a first dial.

    The ranking keeps a live reasoning pin's issuing rung in the most exact
    tier that holds it (``live_issuer_index``). When the most exact tier would
    keep only ``failover_only_on`` rungs, none of which may take the first
    dial, the result is instead the most exact tier that holds the
    unrestricted rung the normal ranking prefers among the unrestricted rungs:
    what it cannot honor adapts or drops, disclosed, rather than the request
    failing on a route that serves it. A failover-only rung ranked ahead of
    that rung is left out, so the first dial also leads route-wide shaping.

    Args:
        route: The route ``resolved_wires`` is aligned with.
        resolved_wires: Ordered wire profiles and clients per deployment.
        request: The decoded request the ranking judges.

    Returns:
        Ordered route positions of the selected rungs.

    Raises:
        ProviderParameterError: No rung that may take the first dial can serve
            the request's generation parameters (the first such rung's own
            rejection, see ``compatible_generation_parameter_profile_indexes``).
    """
    profiles = tuple(profile for profile, _client in resolved_wires)
    indexes = compatible_generation_parameter_profile_indexes(
        profiles, request, keep=live_issuer_index(route)
    )
    dialable = [
        index
        for index, deployment in enumerate(route.deployments)
        if rung_rules(deployment) is None
    ]
    if not dialable or any(index in dialable for index in indexes):
        return indexes
    # The first dial is the dialable rungs' own ranking leader, the one that
    # best preserves the request. When none serves verbatim this raises its
    # rejection, so admission tries the disclosed coercion (and otherwise names
    # the field), never a route of failover-only rungs that fails internally.
    ranked = compatible_generation_parameter_profile_indexes(
        tuple(profiles[index] for index in dialable), request
    )
    lead = dialable[ranked[0]]
    kept = compatible_generation_parameter_profile_indexes(profiles, request, keep=lead)
    # Route-wide shaping reads the first kept rung as the lead (level-less
    # reasoning defaults, lead-scoped disclosures), so a failover-only rung
    # ranked ahead of the first dial is left out rather than shaping for it.
    return tuple(
        index for index in kept if index >= lead or rung_rules(route.deployments[index]) is None
    )


def narrow_to_capable_rungs(
    route: GatewayRoute, resolved_wires: _ResolvedWires, request: GatewayRequest
) -> tuple[GatewayRoute, _ResolvedWires, tuple[str, ...]]:
    """Keep only the rungs that can carry the request's hard features.

    Args:
        route: Frozen ordered route aligned with ``resolved_wires``.
        resolved_wires: Ordered wire profiles and clients per deployment.
        request: Decoded public request.

    Returns:
        The narrowed route and wires plus the reorder disclosures, each
        recorded only when its feature passed over the lead rung. The inputs
        come back unchanged when the request asks for no hard feature, every
        rung or no rung that may take a first dial carries it, or the caller
        pinned the route. A live reasoning pin is kept unless its issuing rung
        cannot carry a content feature the caller sent.
    """
    if route.resolved_route_id is not None:
        return route, resolved_wires, ()
    disclosures: list[str] = []
    if request.prompt_cache_ttl == "12h":
        route, resolved_wires = _narrow(
            route,
            resolved_wires,
            tuple(
                index
                for index, deployment in enumerate(route.deployments)
                if deployment.gateway.capabilities.supports_prompt_cache_ttl_12h
                and resolved_wires[index][0].forwards_prompt_cache_ttl
            ),
            PROMPT_CACHE_TTL_RUNG_DISCLOSURE,
            disclosures,
        )
    if request.tools or request.provider_native_tools:
        route, resolved_wires = _narrow(
            route,
            resolved_wires,
            tuple(
                index
                for index, deployment in enumerate(route.deployments)
                if serves_function_tools(deployment)
            ),
            TOOLS_RUNG_DISCLOSURE,
            disclosures,
        )
    content_field = prompt_parameter(request.surface)
    for label, serves in _media_requirements(request):
        route, resolved_wires = _narrow(
            route,
            resolved_wires,
            tuple(
                index for index, deployment in enumerate(route.deployments) if serves(deployment)
            ),
            f"{content_field}->routed({label}_rung)",
            disclosures,
        )
    if request.structured_text is not None:
        route, resolved_wires = _narrow(
            route,
            resolved_wires,
            tuple(
                index
                for index, deployment in enumerate(route.deployments)
                if serves_structured_output(deployment)
            ),
            (
                request.structured_text_parameter
                or default_structured_text_parameter(request.surface)
            )
            + STRUCTURED_OUTPUT_RUNG_SUFFIX,
            disclosures,
        )
    if live_issuer_index(route) is not None:
        # The issuing rung carries every content feature above; it leads.
        return route, resolved_wires, tuple(disclosures)
    if requests_thinking(request):
        route, resolved_wires = _narrow(
            route,
            resolved_wires,
            _reasoning_indexes(tuple(profile for profile, _client in resolved_wires), request),
            _thinking_parameter(request) + REASONING_RUNG_SUFFIX,
            disclosures,
        )
    config = request.provider_thinking_config
    profiles = tuple(profile for profile, _client in resolved_wires)
    if config is not None and config.get("type") == "disabled":
        route, resolved_wires = _narrow(
            route,
            resolved_wires,
            _thinking_off_indexes(profiles),
            REASONING_OFF_RUNG_DISCLOSURE,
            disclosures,
        )
    elif request.reasoning_effort == "none":
        # The off switch spelled as an effort: rungs that can honor it lead, so
        # admission never has to raise "none" to a thinking tier while a rung
        # that stops reasoning (or never reasons) stands on the route.
        route, resolved_wires = _narrow(
            route,
            resolved_wires,
            _effort_none_indexes(profiles),
            request.caller_effort_parameter + REASONING_OFF_RUNG_SUFFIX,
            disclosures,
        )
    return route, resolved_wires, tuple(disclosures)


def _narrow(
    route: GatewayRoute,
    resolved_wires: _ResolvedWires,
    indexes: tuple[int, ...],
    disclosure: str,
    disclosures: list[str],
) -> tuple[GatewayRoute, _ResolvedWires]:
    """Select ``indexes`` unless they keep every rung or none, disclosing a moved lead.

    A selection of ``failover_only_on`` rungs alone keeps none: no rung of it
    may take the first dial.
    """
    if (
        not indexes
        or len(indexes) == len(route.deployments)
        or all(rung_rules(route.deployments[index]) is not None for index in indexes)
    ):
        return route, resolved_wires
    if indexes[0] != 0:
        disclosures.append(disclosure)
    return (
        select_route_deployments(route, indexes),
        tuple(resolved_wires[index] for index in indexes),
    )
