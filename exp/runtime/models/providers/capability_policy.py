"""Capability-preservation policy for one certified gateway route.

Admission prefers a rung that preserves every caller semantic verbatim; that
preference already exists in three layers (operational deadness skipping in
``native_execution.dispatchable_route_profiles``, per-rung generation-control
narrowing in ``generation_route_compat``, and the per-deployment capability
preflight plus payload build in the control plane's admit loop). This module
owns the step AFTER all three fail: the minimal COERCE-WITH-DISCLOSURE that
keeps a request servable when semantics allow; when they do not, the rung's
own field-scoped rejection stays the answer. A coercion is never silent:
every substitution is disclosed through ``ignored_parameters`` in
``path->effective`` form, logged, and counted by the control plane's
admission metrics.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

from exp.common.core.artifacts import JsonObject
from exp.common.models.model import ReasoningEffort
from exp.runtime.gateway.contracts import (
    GatewayApiSurface,
    GatewayNamedToolChoice,
    GatewayRequest,
    GatewayToolDefinition,
)
from exp.runtime.gateway.tool_contracts import GatewayAllowedToolsChoice, GatewayCustomToolChoice
from exp.runtime.models.providers.adaptive_thinking_budget import budgeted_enabled_request
from exp.runtime.models.providers.dialect_dispatch import (
    IMAGE_INPUT_DROP_DISCLOSURE,
    TOOL_RESULT_DOCUMENT_DROP_DISCLOSURE,
    strip_message_images,
    strip_tool_result_documents,
)
from exp.runtime.models.providers.errors import (
    ProviderCapabilityError,
    ProviderParameterError,
)
from exp.runtime.models.providers.generation_parameter_validation import (
    lane_default_reasoning_effort,
    profile_reasoning_efforts,
)
from exp.runtime.models.providers.generation_route_compat import (
    compatible_generation_parameter_profile_indexes,
)
from exp.runtime.models.providers.reasoning_compat import (
    MINIMUM_THINKING_BUDGET_TOKENS,
    REASONING_EFFORTS,
    efforts_by_nearness,
)
from exp.runtime.models.providers.route_repairs import apply_route_repairs
from exp.runtime.models.providers.schema_closing import close_schema_objects
from exp.runtime.models.providers.streaming_requests import (
    TOOL_RESULT_IMAGE_DROP_DISCLOSURE,
    route_generation_parameter_requests,
    strip_tool_result_images,
)
from exp.runtime.models.providers.thinking_budget_coercion import coerce_budget_to_effort

if TYPE_CHECKING:
    from exp.runtime.models.providers.base import GatewayWireProfile

STRICT_TOOLS_DISCLOSURE = "tools.strict->false"
"""Disclosure recorded when strict tools degrade to best-effort schemas."""

FORCED_TOOL_CHOICE_DISCLOSURE = "tool_choice->auto"
"""Disclosure recorded when a forced tool choice relaxes to ``auto`` because no
rung can force a tool (the model rejects it by name, or a budgeted thinking
config forbids it)."""

STRICT_TOOL_SCHEMA_CLOSED_DISCLOSURE = "tools.parameters.additionalProperties->false"
"""Disclosure recorded when strict tool schemas have their objects closed for a
rung whose strict validator requires it."""

EFFORT_DROP_DISCLOSURE = "reasoning_effort"
"""Disclosure recorded when a zero-reasoning route drops the caller effort."""

THINKING_DROP_DISCLOSURE = "thinking->dropped(unsupported_by_route)"
"""Disclosure recorded when a route that cannot honor any depth drops the
thinking config (no reasoning rung, or no legal budget under the ceiling)."""

THINKING_SUPERSEDED_BY_EFFORT_DISCLOSURE = "thinking->dropped(superseded_by_effort)"
"""Disclosure recorded when the caller's own effort (``output_config.effort``
or ``reasoning.effort``) states the depth and the thinking config beside it is
therefore redundant. Named so a caller never reads it as a stripped depth:
Harbor read a bare ``thinking`` as "effort high does not apply" (2026-09-11)."""


THINKING_NO_SERVABLE_TIER_DROP_DISCLOSURE = "thinking->dropped(no_servable_tier)"
"""Disclosure recorded when the route CAN reason but no tier of its ladder
serves this request end to end beside the caller's other controls, so the
config drops and the rung answers at its own default depth. Distinct from
``unsupported_by_route`` (no rung reasons at all) so a caller can tell "this
model never thinks" from "this request could not state a depth"."""

THINKING_EFFORT_DISCLOSURE_PREFIX = "thinking->reasoning_effort:"
"""Disclosure prefix recorded when a thinking config translates to the effort
a reasoning route speaks; the effective tier and the source that named it
follow, rendered by :func:`thinking_effort_disclosure`."""

ThinkingEffortSource = Literal["lane_default", "gateway_default", "disabled", "no_off_tier"]
"""What named the depth a thinking config translated to.

``lane_default``: a budget-less config (``adaptive``, or the bare ``enabled``
Claude Code sends) read as the rung's catalog default depth
(``reasoning_default_effort``). ``gateway_default``: the same config on a
route whose rungs pin no default, so the provider-default analog (medium)
stands in. ``disabled``: the explicit off switch. ``no_off_tier``: the off
switch on a route that cannot turn reasoning off, served at its lowest tier
exactly like an explicit ``none`` effort (``lowest_supported``).
"""

THINKING_ALREADY_OFF_DISCLOSURE = "thinking->dropped(no_reasoning_on_route)"
"""Disclosure recorded when an off switch reaches a route with no reasoning
rung: the request is already served without thinking, so the config drops."""

EFFORT_BESIDE_DISABLED_SUFFIX = "->ignored(thinking_disabled)"
"""Disclosure suffix recorded on the caller's effort field when a disabled
thinking config beside it is translated for a foreign wire with one effort
channel: the off switch states this call's intent (Claude Code pins its
effort on every call, side calls included), so the effort yields."""


def thinking_effort_disclosure(tier: str, source: ThinkingEffortSource) -> str:
    """Render ``thinking->reasoning_effort:<tier>(<source>)`` for one translation.

    Args:
        tier: The EFFECTIVE tier after the nearest-tier snap onto the ladder.
        source: What asked for that depth (see :data:`ThinkingEffortSource`).

    Returns:
        The disclosure string admission records in ``ignored_parameters``.
    """
    return f"{THINKING_EFFORT_DISCLOSURE_PREFIX}{tier}({source})"


CLOSED_SCHEMA_DISCLOSURE = "json_schema.additionalProperties->false"
"""Disclosure recorded when an open structured-output schema is closed."""

_SCHEMA_DIALECTS_REQUIRING_CLOSED_OBJECTS = frozenset({"anthropic_messages", "openai_responses"})
"""Wire dialects whose strict-schema validator rejects open objects.

Anthropic's structured-output and strict-tool validators require
``additionalProperties: false`` on every object, and so does OpenAI's strict
mode on the Responses wire ("'additionalProperties' is required to be supplied
and to be false", the Structured Outputs supported-schema rules). OpenAI-compatible
servers accept open objects under ``strict`` and are left alone."""

SERVICE_TIER_DROP_DISCLOSURE = "service_tier"
"""Disclosure recorded when no route rung can carry a processing-tier hint."""


@dataclass(frozen=True)
class RequestCoercion:
    """One disclosed request substitution admission may retry with."""

    request: GatewayRequest
    disclosures: tuple[str, ...]


def _coerce_adaptive_budget(
    profiles: Sequence[GatewayWireProfile],
    request: GatewayRequest,
) -> RequestCoercion | None:
    """Translate an adaptive thinking config for a budgeted-enabled route, disclosed.

    See :func:`adaptive_thinking_budget.budgeted_enabled_request` for when the
    translation applies, how the budget is chosen, and why an effort drops.
    """
    translated = budgeted_enabled_request(profiles, request)
    if translated is None:
        return None
    return RequestCoercion(request=translated[0], disclosures=translated[1])


THINKING_HEADROOM_DISCLOSURE = "reasoning_effort->none(max_tokens_headroom)"
"""Disclosure recorded when default-on reasoning is turned off because the
caller's ``max_tokens`` cannot hold any thinking (see
:func:`reserve_thinking_headroom`)."""


def reserve_thinking_headroom(
    profiles: Sequence[GatewayWireProfile],
    request: GatewayRequest,
) -> RequestCoercion | None:
    """Turn default-on reasoning off when the caller's ceiling cannot hold thinking.

    A lane that reasons by default (every rung pins an active catalog
    ``reasoning_default_effort``) spends the caller's ``max_tokens`` on thinking
    first, so a Messages request with a small ceiling and no reasoning signal
    of its own ends as thinking cut off at ``max_tokens`` with no text at all
    (hy4-preview at ``max_tokens: 32``, 48 such attempts in one day). Anthropic
    refuses any ENABLED config whose budget cannot fit under the ceiling and
    admits none below 1024 tokens, so a ceiling under that minimum is one no
    caller could expect thinking to fit; rather than refuse (a client that
    never asked for thinking has nothing to remove) the request dispatches at
    ``reasoning_effort: none`` with disclosure and the model answers in text.
    Only a route whose EVERY rung reasons by default AND offers a ``none``
    tier is coerced: a rung without an active default already answers in
    text, and a rung that cannot turn reasoning off (Anthropic's adaptive
    generation) keeps its own behavior. A caller who stated any reasoning
    signal (``thinking``, ``output_config.effort``, ``reasoning``) is never
    second-guessed here.

    Args:
        profiles: Ordered wire profiles for every live route deployment.
        request: Decoded public request before narrowing.

    Returns:
        The disclosed coercion, or ``None`` when the rule does not apply.
    """
    if request.surface != GatewayApiSurface.MESSAGES:
        return None
    if request.provider_thinking_config is not None or request.reasoning_effort is not None:
        return None
    if request.provider_output_config is not None and "effort" in request.provider_output_config:
        return None
    ceiling = request.maximum_output_tokens
    if not profiles or ceiling is None or ceiling >= MINIMUM_THINKING_BUDGET_TOKENS:
        return None
    for profile in profiles:
        default = profile.reasoning_effort
        if default is None or default == "none" or default not in REASONING_EFFORTS:
            return None
        if "none" not in profile_reasoning_efforts(profile):
            return None
    return RequestCoercion(
        request=request.model_copy(update={"reasoning_effort": "none"}),
        disclosures=(THINKING_HEADROOM_DISCLOSURE,),
    )


def _requested_thinking_tier(
    profiles: Sequence[GatewayWireProfile],
    config: Mapping[str, object],
) -> tuple[ReasoningEffort, ThinkingEffortSource]:
    """Resolve the depth one thinking config asks for on a route of effort rungs.

    Numerical budgets cannot translate to advisory effort. A budget-less config
    (``adaptive``, or the bare ``enabled`` Claude Code sends in think mode)
    asks the MODEL to pick its depth, and on an effort rung the model's own
    depth is its catalog default (``reasoning_default_effort``, carried on the
    wire profile as ``reasoning_effort``): the first rung in route order that
    pins an active default it can serve names the tier, so an operator sets a
    lane's think-mode depth by catalog, not by code. A route whose rungs pin no
    default falls back to medium, the provider-default analog. A ``none``
    default is not a depth (that rung reasons only when asked), so it is
    skipped rather than reading an active config as no reasoning.

    Args:
        profiles: Ordered wire profiles for every live route deployment.
        config: Verbatim caller ``thinking`` object.

    Returns:
        The requested tier and the source that named it.
    """
    if config.get("type") == "disabled":
        return "none", "disabled"
    default = lane_default_reasoning_effort(profiles)
    if default is not None:
        # Membership in REASONING_EFFORTS is checked by the resolver; the
        # profile field is a plain string, hence the cast.
        return cast("ReasoningEffort", default), "lane_default"
    return "medium", "gateway_default"


def _coerce_thinking_to_effort(
    profiles: Sequence[GatewayWireProfile],
    request: GatewayRequest,
    *,
    admits: Callable[[GatewayRequest], bool] | None = None,
) -> RequestCoercion | None:
    """Translate a thinking config onto the route's effort ladder.

    Claude Code pins a ``thinking`` config on every model, so the named
    rejection at route shaping would make whole sessions unusable against
    reasoning models the provider itself serves fine through an effort. Once
    every rung has declined the config verbatim (an all-non-Anthropic route
    always does; a mixed route reaches here only when its Anthropic rung
    declined too, for the config or for another control), the config
    translates to the nearest effort the route actually serves, disclosed as
    ``thinking->reasoning_effort:<tier>(<source>)``. The requested tier comes
    from :func:`_requested_thinking_tier`: a budget-less config from the lane's
    catalog default depth (medium
    when no rung pins one). The combined ladder is a union of per-rung
    ladders, so the naive nearest tier may be served only by rungs that reject
    some other control; candidates are therefore tried in nearness order (ties
    prefer the lower tier) and the translation is the closest tier that
    survives full route construction and the caller's admission probe,
    mirroring the explicit-effort snap in :func:`coerce_generation_parameters`.

    An explicit disabled config only translates to an exact off tier; when
    none serves it keeps the typed refusal. Where no active tier serves an
    enabled config, it drops with disclosure: the route's default is stated
    openly, which is the rule every first-party-pinned field follows here (a
    zero-reasoning route drops a pinned effort the same way). A route with no
    reasoning rung discloses ``unsupported_by_route``; a route that reasons
    but cannot state any tier beside this request's other controls discloses
    ``no_servable_tier``. The drop is offered only when the admission probe
    accepts it, so a request whose real blocker is another control keeps that
    rejection. An explicit caller effort is the same channel already stated in
    the route's own vocabulary, so it wins verbatim and the config drops with
    one disclosure. Replayed thinking blocks are signed provider state no
    translation can carry; route shaping strips them from a foreign wire with
    disclosure, so their presence never blocks the translation (and the
    gateway never fabricates unsigned blocks on the response side).

    Args:
        profiles: Ordered wire profiles for every live route deployment.
        request: Decoded public request that no rung accepted verbatim.
        admits: Optional caller probe that must accept a candidate before it
            is offered, threaded through so a nearer tier that dies one
            layer later never blocks a farther tier that serves.

    Returns:
        The disclosed translation or drop, or ``None`` when the request
        carries no thinking config or no offered request passes the probe.
    """
    config = request.provider_thinking_config
    if config is None or not profiles:
        return None
    if "budget_tokens" in config:
        # An advisory effort cannot enforce a numerical thinking-token bound,
        # even when the caller also supplied an effort. Keep the refusal.
        return None
    if all(profile.dialect == "anthropic_messages" for profile in profiles):
        # The config is native on every rung: shaping forwards, fills, or
        # family-gates it itself and never raises the unsupported-parameter
        # rejection, so whatever declined the request here lies elsewhere and
        # a translation would replace real thinking for nothing.
        return None

    def admitted(coercion: RequestCoercion) -> RequestCoercion | None:
        """Offer one coercion only when the caller's probe accepts it."""
        if admits is not None and not admits(coercion.request):
            return None
        return coercion

    ladder: set[str] = set()
    for profile in profiles:
        ladder.update(profile_reasoning_efforts(profile))
    disabled = config.get("type") == "disabled"
    if not ladder:
        if disabled and not any(profile.supports_reasoning for profile in profiles):
            # No rung reasons, so the off switch is already honored: the
            # config drops and the request serves as asked (Claude Code's
            # side calls send it to every model; claude-sonnet-5 behind its
            # non-reasoning lanes refused them, production 2026-10-18).
            dropped, disclosures = _drop_thinking_and_effort(
                request, disclosure=THINKING_ALREADY_OFF_DISCLOSURE
            )
            return admitted(RequestCoercion(request=dropped, disclosures=disclosures))
        if disabled or any(profile.supports_reasoning for profile in profiles):
            # An empty effort ladder can describe an always-reasoning model,
            # not just a model with no reasoning channel. Never fall back to
            # its unknown default after the caller supplied a control.
            return None
        dropped, disclosures = _drop_thinking_and_effort(request)
        return admitted(RequestCoercion(request=dropped, disclosures=disclosures))
    yielded: tuple[str, ...] = ()
    if disabled and request.reasoning_effort not in (None, "none"):
        yielded = (f"{request.caller_effort_parameter}{EFFORT_BESIDE_DISABLED_SUFFIX}",)
        request = _without_effort(request)
    if request.reasoning_effort is not None and not disabled:
        superseded = request.model_copy(update={"provider_thinking_config": None})
        if admits is not None and not _route_serves(profiles, superseded, admits):
            # The caller's effort wins, but this route may not speak it:
            # snap it exactly as a bare effort would be snapped (Claude Code
            # sends adaptive thinking beside effort medium or xhigh to routes
            # whose ladder skips them, production 2026-10-18).
            snapped = _coerce_generation_semantics(profiles, superseded, admits=admits)
            if snapped is not None:
                return RequestCoercion(
                    request=snapped.request,
                    disclosures=(THINKING_SUPERSEDED_BY_EFFORT_DISCLOSURE, *snapped.disclosures),
                )
        return admitted(
            RequestCoercion(
                request=superseded,
                disclosures=(THINKING_SUPERSEDED_BY_EFFORT_DISCLOSURE,),
            )
        )
    requested_tier, source = _requested_thinking_tier(profiles, config)
    candidates = set(ladder)
    if source == "disabled":
        # An exact off tier preserves a disabled config. A route whose every
        # rung reasons and none can stop serves it at its lowest tier, the
        # rule an explicit ``none`` effort already follows
        # (``lowest_supported``), disclosed so the caller knows reasoning
        # stayed on. A route that still has a rung that never reasons keeps
        # the refusal here: admission narrows to that rung first.
        if "none" in ladder:
            candidates.intersection_update({"none"})
        elif all(profile.supports_reasoning for profile in profiles):
            source = "no_off_tier"
        else:
            return None
    else:
        # An active config asked for reasoning; snapping it to 'none' would
        # silently disable reasoning while calling it a translation, so a
        # route whose only level is 'none' takes the disclosed drop instead.
        candidates.discard("none")
    for candidate in efforts_by_nearness(requested_tier, candidates):
        translated_request = request.model_copy(
            update={"provider_thinking_config": None, "reasoning_effort": candidate}
        )
        try:
            indexes = compatible_generation_parameter_profile_indexes(profiles, translated_request)
            # Per-rung admission is not enough here either: only a candidate
            # whose narrowed rung set survives full route construction is a
            # real translation (see the explicit-effort snap below).
            route_generation_parameter_requests(
                tuple(profiles[index] for index in indexes),
                translated_request,
            )
        except (ProviderParameterError, ProviderCapabilityError):
            continue
        if admits is not None and not admits(translated_request):
            continue
        return RequestCoercion(
            request=translated_request,
            disclosures=(*yielded, thinking_effort_disclosure(candidate, source)),
        )
    if disabled:
        return None
    dropped, disclosures = _drop_thinking_and_effort(
        request,
        disclosure=(
            THINKING_NO_SERVABLE_TIER_DROP_DISCLOSURE if candidates else THINKING_DROP_DISCLOSURE
        ),
    )
    return admitted(RequestCoercion(request=dropped, disclosures=disclosures))


def _without_effort(request: GatewayRequest) -> GatewayRequest:
    """Clear the caller effort from ``reasoning_effort`` and ``output_config.effort``."""
    updates: dict[str, object] = {"reasoning_effort": None}
    if request.provider_output_config is not None and "effort" in request.provider_output_config:
        remaining = {
            key: value for key, value in request.provider_output_config.items() if key != "effort"
        }
        updates["provider_output_config"] = remaining or None
    return request.model_copy(update=updates)


def _drop_thinking_and_effort(
    request: GatewayRequest,
    *,
    disclosure: str = THINKING_DROP_DISCLOSURE,
) -> tuple[GatewayRequest, tuple[str, ...]]:
    """Null the thinking config and effort channels for a route that cannot honor them.

    Shared drop for the routes that cannot honor a reasoning signal: the
    thinking config, the caller effort, and the Messages ``output_config.effort``
    channel all go, and a ``clear_thinking`` context edit rides on the thinking
    config and is stripped with it. Every removal is disclosed; ``disclosure``
    names why the config went (no reasoning rung, or no servable tier). History
    thinking blocks are NOT touched: Anthropic accepts replayed blocks without a
    live thinking config.
    """
    updates: dict[str, object] = {"provider_thinking_config": None}
    disclosures: list[str] = []
    if request.reasoning_effort is not None:
        disclosures.append(EFFORT_DROP_DISCLOSURE)
    disclosures.append(disclosure)
    if request.context_management is not None:
        updates["context_management"] = _without_clear_thinking_edits(request.context_management)
    return _without_effort(request).model_copy(update=updates), tuple(disclosures)


def coerce_generation_parameters(
    profiles: Sequence[GatewayWireProfile],
    request: GatewayRequest,
    *,
    admits: Callable[[GatewayRequest], bool] | None = None,
) -> RequestCoercion | None:
    """Build the minimal disclosed coercion after verbatim narrowing failed.

    The independent route repairs (``route_repairs``: an out-of-range output
    ceiling, a thinking toggle no rung can honor, encrypted reasoning no rung
    can carry) apply first and compose with each other; when the repaired
    request still does not serve, the effort substitutions below run on it and
    both sets of disclosures are returned together. See
    :func:`_coerce_generation_semantics` for the effort rules.

    Args:
        profiles: Ordered wire profiles for every live route deployment.
        request: Decoded public request that no rung accepted verbatim.
        admits: Optional caller probe that must accept a candidate.

    Returns:
        The disclosed substitution to retry with, or ``None``.
    """
    repair = apply_route_repairs(profiles, request)
    if repair is None:
        return _coerce_generation_semantics(profiles, request, admits=admits)
    if _route_serves(profiles, repair.request, admits):
        return RequestCoercion(request=repair.request, disclosures=repair.disclosures)
    semantic = _coerce_generation_semantics(profiles, repair.request, admits=admits)
    if semantic is not None:
        return RequestCoercion(
            request=semantic.request,
            disclosures=(*repair.disclosures, *semantic.disclosures),
        )
    if admits is None:
        # Unprobed: carry the repair forward so the stage that actually
        # refuses names the caller's remedy.
        return RequestCoercion(request=repair.request, disclosures=repair.disclosures)
    return None


def _route_serves(
    profiles: Sequence[GatewayWireProfile],
    request: GatewayRequest,
    admits: Callable[[GatewayRequest], bool] | None,
) -> bool:
    """Whether a candidate survives narrowing, full route shaping, and the probe."""
    try:
        indexes = compatible_generation_parameter_profile_indexes(profiles, request)
        route_generation_parameter_requests(tuple(profiles[index] for index in indexes), request)
    except (ProviderParameterError, ProviderCapabilityError):
        return False
    return admits is None or admits(request)


def _coerce_generation_semantics(
    profiles: Sequence[GatewayWireProfile],
    request: GatewayRequest,
    *,
    admits: Callable[[GatewayRequest], bool] | None = None,
) -> RequestCoercion | None:
    """Build the minimal disclosed effort or thinking substitution.

    Only substitutions whose semantics survive are offered: an explicit
    reasoning effort snaps down to the nearest supported level first; only
    when no level at or below it serves does it rise to the nearest level
    above (disclosed as ``nearest_supported``, or ``lowest_supported`` for
    ``none``/``minimal`` below a route's whole ladder): the route cannot
    serve the asked depth, and refusing pinned clients wedges every turn. A
    thinking ``disabled`` config must remain off or receive a typed refusal.
    An effort on a route
    with no reasoning support at all is dropped with disclosure. A
    zero-reasoning route cannot honor any
    depth, so the only serviceable semantic is the model's sole behavior,
    and first-party clients pin effort globally (Claude Code sends its
    configured effortLevel to every model), so a named rejection here makes
    whole sessions unusable against non-reasoning models the provider
    itself serves fine without the parameter (owner decision, 2026-09-01;
    previously only an explicit ``none`` dropped).

    Args:
        profiles: Ordered wire profiles for every live route deployment.
        request: Decoded public request that no rung accepted verbatim.
        admits: Optional caller probe that must accept a candidate before it
            is offered. Admission passes its full downstream pipeline here
            (deployment capability preflight included), because this module
            sees only wire profiles and a candidate that dies one layer
            later would block a farther candidate that serves.

    Returns:
        The disclosed substitution to retry with, or ``None`` when nothing
        coercible applies.
    """
    if (
        request.logprobs is True
        or request.include_output_text_logprobs
        or request.top_logprobs is not None
    ):
        return None
    budgeted = coerce_budget_to_effort(profiles, request, admits=admits)
    if budgeted is not None:
        return RequestCoercion(request=budgeted[0], disclosures=(budgeted[1],))
    if (
        request.provider_thinking_config is not None
        and request.provider_thinking_config.get("type") == "between_tools"
    ):
        # No effort-only substitution preserves the absence of up-front thinking.
        return None
    adaptive_budget = _coerce_adaptive_budget(profiles, request)
    if adaptive_budget is not None:
        if admits is not None and not admits(adaptive_budget.request):
            return None
        return adaptive_budget
    thinking_effort = _coerce_thinking_to_effort(profiles, request, admits=admits)
    if thinking_effort is not None:
        return thinking_effort
    if request.provider_thinking_config is not None and (
        request.provider_thinking_config.get("type") == "disabled"
        or "budget_tokens" in request.provider_thinking_config
    ):
        return None
    ladder: set[str] = set()
    for profile in profiles:
        ladder.update(profile_reasoning_efforts(profile))
    adaptive_thinking = (
        request.provider_thinking_config is not None
        and request.provider_thinking_config.get("type") == "adaptive"
    )
    # An adaptive config with no effort beside it still cannot survive a route
    # with no reasoning rung (the provider rejects it by name), so it reaches
    # the drop path below instead of returning here. A budgeted-enabled route
    # already translated it in ``_coerce_adaptive_budget``; a route that
    # accepts adaptive verbatim keeps a non-empty ladder and returns here.
    if request.reasoning_effort is None and not (adaptive_thinking and not ladder):
        return None
    if not ladder:
        if any(profile.supports_reasoning for profile in profiles):
            return None
        updates: dict[str, object] = {"reasoning_effort": None}
        disclosures: tuple[str, ...] = (
            (EFFORT_DROP_DISCLOSURE,) if request.reasoning_effort is not None else ()
        )
        if request.provider_output_config is not None:
            # The Messages surface carries the same effort verbatim inside
            # output_config; a dropped effort must not reach the provider
            # through that channel (the provider rejects it by name).
            remaining = {
                key: value
                for key, value in request.provider_output_config.items()
                if key != "effort"
            }
            updates["provider_output_config"] = remaining or None
        if adaptive_thinking:
            # Adaptive thinking is the effort's own channel on the Messages
            # surface (the model picks its depth from output_config.effort),
            # so a route with no reasoning rung cannot honor it either and
            # the provider rejects it by name, with or without an effort beside
            # it. A budgeted config is left verbatim: its semantics do not
            # depend on an effort level. A clear_thinking context edit rides on
            # the thinking config and is stripped with it.
            updates["provider_thinking_config"] = None
            disclosures = (*disclosures, THINKING_DROP_DISCLOSURE)
            if request.context_management is not None:
                updates["context_management"] = _without_clear_thinking_edits(
                    request.context_management
                )
        dropped_request = request.model_copy(update=updates)
        if admits is not None and not admits(dropped_request):
            return None
        return RequestCoercion(request=dropped_request, disclosures=disclosures)
    if request.reasoning_effort is None or request.reasoning_effort in ladder:
        # The effort itself is portable; the verbatim failure lies elsewhere
        # and a snap would change semantics for nothing.
        return None
    # A heterogeneous waterfall can carry a nearby effort only on rungs that
    # reject some other control, so candidates are tried in nearness order
    # and the snap is the closest level that actually admits a rung.
    permitted = set(REASONING_EFFORTS[: REASONING_EFFORTS.index(request.reasoning_effort) + 1])
    if request.reasoning_effort != "none":
        # An active effort never snaps down to off: that would silently turn
        # reasoning off while calling it the nearest tier (glm-5.1's zai rung,
        # none or high, served "medium" with no reasoning at all).
        permitted.discard("none")
    candidates = efforts_by_nearness(request.reasoning_effort, ladder & permitted)
    # When no tier at or below the request admits a rung, the request would
    # otherwise be refused, so the nearest tier ABOVE it serves instead,
    # nearest first (a tie with a lower tier never reaches here: every lower
    # tier was already tried). "none"/"minimal" below the whole ladder keep
    # their own reason: the route cannot turn reasoning off or go that
    # shallow (pinned clients send "none" to every model; the gateway
    # refused 925 such requests a day). Any other effort between or below
    # the ladder's tiers is ``nearest_supported`` (a lane whose ladder was
    # only "high" refused "medium" by name, gemini-3.8-flash in production
    # 2026-10-17, before its real low/medium/high ladder was recorded).
    above = tuple(
        effort
        for effort in REASONING_EFFORTS[REASONING_EFFORTS.index(request.reasoning_effort) + 1 :]
        if effort in ladder
    )
    raised_reason = (
        "lowest_supported"
        if request.reasoning_effort in ("none", "minimal")
        else "nearest_supported"
    )
    for candidate in (*candidates, *above):
        snap_updates: JsonObject = {"reasoning_effort": candidate}
        if (
            request.provider_output_config is not None
            and "effort" in request.provider_output_config
        ):
            snap_updates["provider_output_config"] = {
                **request.provider_output_config,
                "effort": candidate,
            }
        snapped_request = request.model_copy(update=snap_updates)
        try:
            indexes = compatible_generation_parameter_profile_indexes(profiles, snapped_request)
            # Per-rung admission is not enough: the narrowed rung set changes
            # with the candidate, and a route-wide gate (for example the
            # homogeneous encrypted-reasoning channel) can reject a mixed set
            # that a farther candidate would narrow past. Only a candidate
            # that survives full route construction is a real snap.
            route_generation_parameter_requests(
                tuple(profiles[index] for index in indexes),
                snapped_request,
            )
        except (ProviderParameterError, ProviderCapabilityError):
            continue
        if admits is not None and not admits(snapped_request):
            continue
        return RequestCoercion(
            request=snapped_request,
            disclosures=(
                f"reasoning_effort->{candidate}({raised_reason})"
                if candidate in above
                else f"reasoning_effort->{candidate}",
            ),
        )
    return None


def _without_clear_thinking_edits(context_management: JsonObject) -> JsonObject | None:
    """Return the context-management object without ``clear_thinking_*`` edits.

    A ``clear_thinking`` context edit requires an active thinking config, so it
    is stripped alongside a dropped thinking config; the provider rejects it by
    name once the config is gone. Other edits are preserved verbatim.

    Args:
        context_management: Verbatim caller ``context_management`` object.

    Returns:
        The same object minus clear-thinking edits, or ``None`` when no edit
        survives so the field is omitted entirely.
    """
    edits = context_management.get("edits")
    if not isinstance(edits, list):
        return context_management
    retained = [
        edit
        for edit in edits
        if not (isinstance(edit, dict) and str(edit.get("type", "")).startswith("clear_thinking"))
    ]
    if len(retained) == len(edits):
        return context_management
    if not retained:
        remaining = {key: value for key, value in context_management.items() if key != "edits"}
        return remaining or None
    return {**context_management, "edits": retained}


def coerce_capability(
    capability: str, request: GatewayRequest, image_input_notice: str | None = None
) -> RequestCoercion | None:
    """Build the disclosed coercion for one preflight capability rejection.

    Four coercions exist, all only here (after every rung declined the
    verbatim request) and all only as a disclosed substitution. Degrading
    ``strict: true`` tools to best-effort schemas weakens a correctness
    guarantee. Relaxing a forced ``tool_choice`` to ``auto`` weakens a
    structural guarantee the same way (the model still sees the tools and the
    prompt, so it usually calls one, but nothing forces it); a named
    rejection instead would fail every forced-choice request against a model
    the provider serves fine under ``auto``. Dropping ``service_tier`` changes
    pricing and latency semantics, which the caller can act on only when told,
    so the drop is disclosed rather than silent. Images degrade to placeholder
    text on an image-incapable route (a screenshot in history wedges every
    later turn when refused; a tool screenshot always, a caller-turn image only
    beside caller text somewhere in the request); ``pdf_input`` and
    ``pdf_url_input`` degrade only documents a tool returned. Every other
    capability names a feature with no approximation and stays fail-closed.

    Args:
        capability: Stable capability literal from the preflight rejection.
        request: Decoded request no rung could preserve.
        image_input_notice: Host per-model copy for the latest-turn image notice.

    Returns:
        The disclosed substitution to retry with, or ``None`` when the
        capability cannot be coerced.
    """
    if capability == "image_input":
        pasted = any(message.role != "tool" and message.images for message in request.messages)
        if pasted and not any(
            message.role in ("user", "assistant", "tool") and (message.content or "").strip()
            for message in request.messages
        ):
            return None
        disclosures: list[str] = []
        messages = request.messages
        if (tool_stripped := strip_tool_result_images(messages)) is not None:
            messages = tool_stripped
            disclosures.append(TOOL_RESULT_IMAGE_DROP_DISCLOSURE)
        if (stripped := strip_message_images(messages, image_input_notice)) is not None:
            messages = stripped
            disclosures.append(IMAGE_INPUT_DROP_DISCLOSURE)
        if not disclosures:
            return None
        return RequestCoercion(
            request=request.model_copy(update={"messages": messages}),
            disclosures=tuple(disclosures),
        )
    if capability in ("pdf_input", "pdf_url_input"):
        if any(message.role != "tool" and message.documents for message in request.messages):
            return None
        stripped = strip_tool_result_documents(request.messages)
        if stripped is None:
            return None
        return RequestCoercion(
            request=request.model_copy(update={"messages": stripped}),
            disclosures=(TOOL_RESULT_DOCUMENT_DROP_DISCLOSURE,),
        )
    if capability == "service_tier":
        if request.service_tier is None:
            return None
        return RequestCoercion(
            request=request.model_copy(update={"service_tier": None}),
            disclosures=(SERVICE_TIER_DROP_DISCLOSURE,),
        )
    if capability == "forced_tool_choice":
        choice = request.tool_choice
        if isinstance(choice, GatewayAllowedToolsChoice) and choice.mode == "required":
            relaxed: object = choice.model_copy(update={"mode": "auto"})
        elif choice == "required" or isinstance(
            choice, (GatewayNamedToolChoice, GatewayCustomToolChoice)
        ):
            relaxed = "auto"
        else:
            return None
        return RequestCoercion(
            request=request.model_copy(update={"tool_choice": relaxed}),
            disclosures=(FORCED_TOOL_CHOICE_DISCLOSURE,),
        )
    if capability != "strict_tools" or not any(tool.strict for tool in request.tools):
        return None
    return RequestCoercion(
        request=request.model_copy(
            update={
                "tools": tuple(
                    tool.model_copy(update={"strict": False}) if tool.strict else tool
                    for tool in request.tools
                )
            }
        ),
        disclosures=(STRICT_TOOLS_DISCLOSURE,),
    )


def coerce_route_rejections(
    errors: Sequence[ProviderParameterError | ProviderCapabilityError],
    deployment_count: int,
    request: GatewayRequest,
    image_input_notice: str | None = None,
) -> RequestCoercion | None:
    """Pick the one disclosed coercion a set of per-rung rejections allows.

    A unanimous capability rejection may coerce any coercible capability.
    Mixed rejections may drop only the service tier: rungs declining for
    different reasons mean some rung offered to preserve any given guarantee,
    so degrading one (strict tools) would weaken semantics a rung could have
    kept — but the tier is a routing hint whose only alternative is a
    rejection the caller cannot act on, so the disclosed drop is offered
    whenever any rung named it and the per-rung probe decides whether the
    dropped request actually serves.

    Args:
        errors: One rejection per declined deployment, in route order.
        deployment_count: Number of deployments the route offered.
        request: Decoded request no rung could preserve.
        image_input_notice: Host per-model copy for the latest-turn image notice.

    Returns:
        The disclosed substitution to retry with, or ``None`` when nothing
        coercible applies.
    """
    capability = route_wide_capability(errors, deployment_count)
    if capability is not None:
        return coerce_capability(capability, request, image_input_notice)
    if any(
        isinstance(error, ProviderCapabilityError) and error.capability == "service_tier"
        for error in errors
    ):
        return coerce_capability("service_tier", request)
    return None


def route_wide_capability(
    errors: Sequence[ProviderParameterError | ProviderCapabilityError],
    deployment_count: int,
) -> str | None:
    """Return the one capability EVERY route deployment rejected, if any.

    Deployments can decline different requirements; a capability coercion is
    honest only when a single capability was rejected by every rung, so mixed
    rejections keep the first rung's own field-specific error instead of
    degrading a field some rung could have preserved.

    Args:
        errors: One rejection per declined deployment, in route order.
        deployment_count: Number of deployments the route offered.

    Returns:
        The universally rejected capability literal, or ``None``.
    """
    if len(errors) != deployment_count:
        return None
    capabilities = {
        error.capability for error in errors if isinstance(error, ProviderCapabilityError)
    }
    if len(capabilities) == 1 and all(
        isinstance(error, ProviderCapabilityError) for error in errors
    ):
        return next(iter(capabilities))
    return None


def coerce_structured_text_schema(
    profiles: Sequence[GatewayWireProfile],
    request: GatewayRequest,
) -> RequestCoercion | None:
    """Close every object in a structured-output schema for a rung that needs it.

    The Anthropic Messages validator and OpenAI's strict Responses validator
    reject a strict schema whose objects leave ``additionalProperties`` open,
    while OpenAI-compatible servers accept the same schema, so a
    caller who tested against one provider gets a post-dispatch 400 from the
    other. Closing the objects is
    the only serviceable reading of the request (the provider has no open
    mode), and it tightens the output contract rather than loosening it, so
    it happens here as a disclosed coercion instead of a rejection. Schemas
    already closed everywhere, and routes with no rung on such a dialect,
    pass through untouched.

    Args:
        profiles: Ordered wire profiles for the rungs the request will reach.
        request: Admitted request, after generation-parameter narrowing.

    Returns:
        The disclosed substitution to dispatch, or ``None`` when nothing
        needs closing.
    """
    if request.structured_text is None:
        return None
    if not request.structured_text.strict:
        # A non-strict schema is permissive by the caller's own declaration
        # (notably a translated ``json_object`` = "any JSON object"). Closing it
        # would over-constrain the very intent the caller marked loose — a bare
        # open object would become "no properties allowed" — so it is left as-is
        # rather than silently tightened.
        return None
    if not any(
        profile.dialect in _SCHEMA_DIALECTS_REQUIRING_CLOSED_OBJECTS for profile in profiles
    ):
        return None
    closed, changed = close_schema_objects(request.structured_text.json_schema)
    if not changed:
        return None
    return RequestCoercion(
        request=request.model_copy(
            update={
                "structured_text": request.structured_text.model_copy(
                    update={"json_schema": closed}
                )
            }
        ),
        disclosures=(CLOSED_SCHEMA_DISCLOSURE,),
    )


def coerce_strict_tool_schemas(
    profiles: Sequence[GatewayWireProfile],
    request: GatewayRequest,
) -> RequestCoercion | None:
    """Close every object in each ``strict`` tool schema for a rung that needs it.

    The Anthropic strict validator requires ``additionalProperties: false``
    on every object of a strict tool's ``input_schema`` (verified live
    2026-09-05: an absent or ``true`` value is a 400 by name), exactly as it
    does for structured-output schemas, and OpenAI's strict function tools on
    the Responses wire carry the same rule. Closing the objects tightens the
    input contract the caller already asked to have enforced, so it is a
    disclosed coercion rather than a reason to drop ``strict``. Non-strict
    tools, schemas already closed everywhere, and routes with no rung on such
    a dialect pass through untouched.

    Args:
        profiles: Ordered wire profiles for the rungs the request will reach.
        request: Admitted request, after generation-parameter narrowing.

    Returns:
        The disclosed substitution to dispatch, or ``None`` when nothing
        needs closing.
    """
    if not any(tool.strict for tool in request.tools):
        return None
    if not any(
        profile.dialect in _SCHEMA_DIALECTS_REQUIRING_CLOSED_OBJECTS for profile in profiles
    ):
        return None
    changed_any = False
    tools: list[GatewayToolDefinition] = []
    for tool in request.tools:
        if not tool.strict:
            tools.append(tool)
            continue
        closed, changed = close_schema_objects(tool.parameters)
        changed_any = changed_any or changed
        tools.append(tool.model_copy(update={"parameters": closed}) if changed else tool)
    if not changed_any:
        return None
    return RequestCoercion(
        request=request.model_copy(update={"tools": tuple(tools)}),
        disclosures=(STRICT_TOOL_SCHEMA_CLOSED_DISCLOSURE,),
    )
