"""Lead a Claude Code auto-mode request with the rungs that carry its safeguards.

Claude Code sends auto-mode ``safeguards`` (beside the
``dangerous-tool-use-2026-09-03`` beta) so Anthropic runs its server-side
review of dangerous tool calls. Only Anthropic's own API runs that review:
:func:`~exp.runtime.models.providers.anthropic.safeguards_for_upstream` drops
the field on every other origin (Novita, Bedrock, Vertex, Azure Foundry, a
proxy), and that attempt answers as an ordinary turn.

So a request carrying ``safeguards`` has its admitted route stably
partitioned, within each model stage: rungs whose upstream URL is Anthropic's
own API (house or BYOK) first, every other rung after them in its configured
relative order. No rung is dropped, so the request keeps every fallback. A
request without ``safeguards`` keeps the configured order exactly. The
caller's own routing wins as in :mod:`~exp.runtime.gateway.signature_affinity`:
a named route, ``provider.order`` and a reasoning-pinned continuation are left
alone, and a ``failover_only_on`` rung is never promoted to a first dial.

:func:`order` applies the partition; the no-fallback preselection runs it
before narrowing to one rung, so ``allow_fallbacks: false`` keeps Anthropic.
:func:`lead` (full admission) applies it, re-applies the caller's
``provider.order``, and only then judges the final route. A moved route
discloses :data:`SAFEGUARDS_FIRST_DISCLOSURE` on its ``fallback_reason``. A
final route whose first first-dial-eligible rung cannot forward the field (no
Anthropic-direct rung, or one the caller's routing kept behind) discloses
:data:`SAFEGUARDS_UNFORWARDED_DISCLOSURE` and logs a warning, so a turn that
serves without the review is recorded, never silent. A failover onto a
non-forwarding rung mid-request is read from the same ledger row: the
disclosure marks the request and the serving attempt names its provider.

The ``dangerous-tool-use`` beta alone is not a trigger: it is field-bound
(:data:`~exp.runtime.anthropic_protocol.manifest.MESSAGES_BETA_TOKENS_FIELD_BOUND`)
and never forwarded without ``safeguards``, so it has nothing to lose on any
rung.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Protocol

from exp.runtime.gateway.contracts import GatewayRequest
from exp.runtime.gateway.native_execution import reorder_route_deployments
from exp.runtime.gateway.native_fallback_rules import eligible_ladder, rung_rules
from exp.runtime.gateway.provider_preferences import reorder_admitted_route
from exp.runtime.gateway.routing import GatewayRoute
from exp.runtime.gateway.sticky_affinity import AffinityPlacement
from exp.runtime.models.providers.anthropic import anthropic_official_origin

logger = logging.getLogger(__name__)

SAFEGUARDS_FIRST_DISCLOSURE = "safeguards_anthropic_first"
"""``fallback_reason`` token of a route led by its Anthropic-direct rungs."""

SAFEGUARDS_UNFORWARDED_DISCLOSURE = "safeguards_unforwarded"
"""``fallback_reason`` token of a safeguards route whose first dial drops them."""


class _Profile(Protocol):
    """The part of a resolved wire profile this module reads."""

    @property
    def url(self) -> str:
        """Full upstream endpoint URL."""
        ...


def _disclose(route: GatewayRoute, token: str) -> GatewayRoute:
    """Append ``token`` to the route's ``fallback_reason``."""
    disclosed = ",".join(item for item in (route.fallback_reason, token) if item)
    return route.model_copy(update={"fallback_reason": disclosed})


def _stage(route: GatewayRoute, depth: int) -> int:
    """Return the model-stage index of ``depth`` (0 for a single-stage route)."""
    snapshot = route.snapshot
    return snapshot.stage_for_depth(depth).stage_index if snapshot.model_stages else 0


def _forwards[ClientT](wires: tuple[tuple[_Profile, ClientT], ...]) -> list[bool]:
    """Whether each rung's upstream is Anthropic's own API, in route order."""
    return [anthropic_official_origin(profile.url) for profile, _client in wires]


def order[ProfileT: _Profile, ClientT](
    route: GatewayRoute,
    wires: tuple[tuple[ProfileT, ClientT], ...],
    request: GatewayRequest,
    placement: AffinityPlacement | None,
) -> tuple[GatewayRoute, tuple[tuple[ProfileT, ClientT], ...], AffinityPlacement | None]:
    """Move the rungs that forward ``safeguards`` ahead of the rest, per model stage.

    Args:
        route: Admitted route after the engine's own scheduling.
        wires: Resolved ``(profile, client)`` wires in route order; reordered in step.
        request: The caller's decoded request.
        placement: The admission's affinity placement facts, if any.

    Returns:
        The route, wires and placement; reordered (and the sticky binding no
        longer leading) only when a safeguards request's route changes.
    """
    if (
        request.safeguards is None
        or route.resolved_route_id is not None
        or route.reasoning_pinned_deployment_id is not None
        or (request.provider_preferences or {}).get("order")
    ):
        return route, wires, placement
    forwards = _forwards(wires)
    deployments = route.deployments
    permutation: list[int] = []
    start = 0
    while start < len(deployments):
        end = start
        while end < len(deployments) and _stage(route, end) == _stage(route, start):
            end += 1
        group = range(start, end)
        promoted = [i for i in group if forwards[i] and rung_rules(deployments[i]) is None]
        permutation.extend(promoted)
        permutation.extend(i for i in group if i not in promoted)
        start = end
    reordered = reorder_route_deployments(route, tuple(permutation))
    if reordered is route:
        return route, wires, placement
    if placement is not None:
        placement = replace(placement, sticky_preferred=False)
    return (
        _disclose(reordered, SAFEGUARDS_FIRST_DISCLOSURE),
        tuple(wires[index] for index in permutation),
        placement,
    )


def lead[ProfileT: _Profile, ClientT](
    route: GatewayRoute,
    wires: tuple[tuple[ProfileT, ClientT], ...],
    request: GatewayRequest,
    placement: AffinityPlacement,
    components: object,
) -> tuple[GatewayRoute, tuple[tuple[ProfileT, ClientT], ...], AffinityPlacement]:
    """Order for safeguards, re-apply ``provider.order``, then judge the final first dial.

    Args:
        route: Admitted route after the engine's own scheduling.
        wires: Resolved ``(profile, client)`` wires in route order; reordered in step.
        request: The caller's decoded request.
        placement: The admission's affinity placement facts.
        components: Host components, for ``provider.order`` labels.

    Returns:
        The final route, wires and placement, disclosing
        :data:`SAFEGUARDS_UNFORWARDED_DISCLOSURE` when its first dial drops the field.
    """
    route, wires, kept = order(route, wires, request, placement)
    placement = placement if kept is None else kept
    route, wires = reorder_admitted_route(route, wires, request, components)
    if request.safeguards is None:
        return route, wires, placement
    ladder = eligible_ladder(route, None)
    first = ladder[0] if ladder else 0
    if not _forwards(wires)[first]:
        route = _disclose(route, SAFEGUARDS_UNFORWARDED_DISCLOSURE)
        logger.warning(
            "safeguards request %s first dials %s (%s), which drops auto-mode safeguards",
            route.snapshot.authorization.request_id,
            route.deployments[first].deployment_id,
            route.deployments[first].provider,
        )
    return route, wires, placement
