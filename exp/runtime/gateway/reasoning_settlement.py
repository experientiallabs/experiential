"""The reasoning effort each attempt was asked for and actually served, for settlement.

Admission may serve a caller's effort at another level: it snaps an effort to
the nearest tier a route offers, rides ``none`` as ``minimal`` on Gemini 3
Flash, raises ``none`` on a rung that always reasons, or drops the effort on a
rung that never reasons. The disclosure reaches the caller in a response
header; this module freezes the same fact per route depth at admission so the
terminal settlement can hand it to the host ledger, which can then count
``requested != effective`` per lane instead of reading it from headers.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import cast

from exp.common.core.artifacts import ContractModel, JsonObject
from exp.common.models.model import ReasoningEffort
from exp.runtime.gateway.contracts import GatewayRequest
from exp.runtime.models.providers.base import GatewayWireProfile
from exp.runtime.models.providers.reasoning_compat import REASONING_EFFORTS


class GatewayReasoningSettlement(ContractModel):
    """One attempt's requested and served reasoning effort.

    Attributes:
        requested: The caller's effort (``none`` for a ``thinking`` off switch), or
            ``None`` when the caller named no reasoning control.
        effective: The effort the attempt's rung was dispatched at: ``none`` on a
            rung that never reasons or that turned thinking off, the wire's
            required default when the caller named none, or ``None`` when the
            provider's own default applies and is not known to the gateway.
        substituted: Whether the caller named an effort and the rung served a
            different one (snapped, raised, ridden as ``minimal`` or dropped).
    """

    requested: ReasoningEffort | None
    effective: ReasoningEffort | None
    substituted: bool


def requested_reasoning_effort(request: GatewayRequest) -> ReasoningEffort | None:
    """Return the effort a caller asked for, reading a ``thinking`` off switch as ``none``.

    The off switch wins over a pinned effort sent beside it, as it does at
    admission (which narrows to rungs that can stop reasoning) and on the wire.
    """
    config = request.provider_thinking_config
    if config is not None and config.get("type") == "disabled":
        return "none"
    if request.reasoning_effort is not None:
        return request.reasoning_effort
    output_effort = (request.provider_output_config or {}).get("effort")
    if isinstance(output_effort, str) and output_effort in REASONING_EFFORTS:
        return cast("ReasoningEffort", output_effort)
    return None


def _dispatched_effort(
    dispatched: GatewayRequest, profile: GatewayWireProfile
) -> ReasoningEffort | None:
    """Return the effort one rung is dispatched at, from the route-shaped request."""
    if not profile.supports_reasoning:
        return "none"
    effort = requested_reasoning_effort(dispatched)
    if effort is not None:
        return effort
    if profile.reasoning_effort_required and profile.reasoning_effort in REASONING_EFFORTS:
        return cast("ReasoningEffort", profile.reasoning_effort)
    return None


def reasoning_settlements(
    requested: GatewayRequest,
    dispatched: GatewayRequest,
    profiles: Sequence[GatewayWireProfile],
) -> tuple[GatewayReasoningSettlement, ...]:
    """Freeze each route depth's requested and served effort at admission.

    Args:
        requested: The caller's decoded request, before any disclosed coercion.
        dispatched: The route-shaped provider request every rung receives.
        profiles: The admitted route's wire profiles, in depth order.

    Returns:
        One settlement fact per route depth.
    """
    asked = requested_reasoning_effort(requested)
    settlements: list[GatewayReasoningSettlement] = []
    for profile in profiles:
        served = _dispatched_effort(dispatched, profile)
        settlements.append(
            GatewayReasoningSettlement(
                requested=asked,
                effective=served,
                substituted=asked is not None and served != asked,
            )
        )
    return tuple(settlements)


def first_content_at_from_settlement(data: JsonObject | None) -> datetime | None:
    """Return the attempt's first visible-content time from a settlement payload.

    The native data plane includes ``first_content_at`` (ISO-8601) only when
    the attempt streamed visible answer content: text, a refusal, an image or
    a tool call. Reasoning deltas never stamp it, so it is the time to the
    first answer token of a thinking model. Missing or malformed reads ``None``.

    Args:
        data: Parsed native settlement payload; ``None`` (a cancelled sweep) names none.

    Returns:
        The timezone-aware first-content time, or ``None``.
    """
    raw = None if data is None else data.get("first_content_at")
    if not isinstance(raw, str):
        return None
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return None
