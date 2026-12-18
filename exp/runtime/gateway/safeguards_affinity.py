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

A moved route discloses :data:`SAFEGUARDS_FIRST_DISCLOSURE` on its
``fallback_reason``. A route whose first rung still cannot forward the field
(no Anthropic-direct rung, or one the caller's routing kept behind) discloses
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
from collections.abc import Sequence
from dataclasses import replace

from exp.runtime.gateway.contracts import GatewayRequest
from exp.runtime.gateway.native_execution import reorder_route_deployments
from exp.runtime.gateway.native_fallback_rules import rung_rules
from exp.runtime.gateway.routing import GatewayRoute
from exp.runtime.gateway.sticky_affinity import AffinityPlacement
from exp.runtime.models.providers.anthropic import anthropic_official_origin

logger = logging.getLogger(__name__)

SAFEGUARDS_FIRST_DISCLOSURE = "safeguards_anthropic_first"
"""``fallback_reason`` token of a route led by its Anthropic-direct rungs."""

SAFEGUARDS_UNFORWARDED_DISCLOSURE = "safeguards_unforwarded"
"""``fallback_reason`` token of a safeguards route whose first rung drops them."""


def _disclose(route: GatewayRoute, token: str) -> GatewayRoute:
    disclosed = ",".join(item for item in (route.fallback_reason, token) if item)
    return route.model_copy(update={"fallback_reason": disclosed})


def _stage(route: GatewayRoute, depth: int) -> int:
    snapshot = route.snapshot
    return snapshot.stage_for_depth(depth).stage_index if snapshot.model_stages else 0


def lead[WireT](
    route: GatewayRoute,
    wires: tuple[WireT, ...],
    urls: Sequence[str],
    request: GatewayRequest,
    placement: AffinityPlacement,
) -> tuple[GatewayRoute, tuple[WireT, ...], AffinityPlacement]:
    """Move the rungs that forward ``safeguards`` ahead of the rest, per model stage.

    Args:
        route: Admitted route after the engine's own scheduling.
        wires: Resolved wires in route order; reordered in step.
        urls: Each rung's upstream endpoint URL, in route order.
        request: The caller's decoded request.
        placement: The admission's affinity placement facts.

    Returns:
        The route, wires and placement; reordered (and the sticky binding no
        longer leading) only when a safeguards request's route changes.
    """
    if request.safeguards is None:
        return route, wires, placement
    forwards = [anthropic_official_origin(url) for url in urls]
    if (
        route.resolved_route_id is not None
        or route.reasoning_pinned_deployment_id is not None
        or (request.provider_preferences or {}).get("order")
    ):
        order = tuple(range(len(wires)))
    else:
        deployments = route.deployments
        order_list: list[int] = []
        start = 0
        while start < len(deployments):
            end = start
            while end < len(deployments) and _stage(route, end) == _stage(route, start):
                end += 1
            group = range(start, end)
            promoted = [i for i in group if forwards[i] and rung_rules(deployments[i]) is None]
            order_list.extend(promoted)
            order_list.extend(i for i in group if i not in promoted)
            start = end
        order = tuple(order_list)
    reordered = reorder_route_deployments(route, order)
    moved = reordered is not route
    if moved:
        reordered = _disclose(reordered, SAFEGUARDS_FIRST_DISCLOSURE)
        placement = replace(placement, sticky_preferred=False)
    if not forwards[order[0]]:
        reordered = _disclose(reordered, SAFEGUARDS_UNFORWARDED_DISCLOSURE)
        logger.warning(
            "safeguards request %s leads on %s (%s), which drops auto-mode safeguards",
            route.snapshot.authorization.request_id,
            reordered.deployments[0].deployment_id,
            reordered.deployments[0].provider,
        )
    if reordered is route:
        return route, wires, placement
    return reordered, tuple(wires[index] for index in order), placement
