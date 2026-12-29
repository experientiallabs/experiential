"""Public errors of the video surface, and its answer to a refused reservation."""

from __future__ import annotations

from collections.abc import Callable

from exp.runtime.gateway.budgets import BudgetReservationRejected, BudgetScopeKind
from exp.runtime.gateway.native_accounting_errors import NativeBridgeError
from exp.runtime.gateway.native_settlement import budget_quota_protocol_error
from exp.runtime.openai_protocol.errors import OpenAIProtocolError


def not_a_video_model_error(alias: str) -> OpenAIProtocolError:
    """Build the public 400 for an alias none of whose rungs generate video."""
    return OpenAIProtocolError(
        status_code=400,
        code="unsupported_capability",
        message=(
            f"The model {alias!r} does not generate video. Choose a video model from "
            "GET /v1/models and resend the request to /v1/videos."
        ),
        param="model",
    )


def video_not_found_error(video_id: str) -> OpenAIProtocolError:
    """Build the public 404 shared by absent, deleted, and foreign video ids."""
    return OpenAIProtocolError(
        status_code=404,
        code="not_found",
        message=f"No video found with id {video_id!r}.",
        param="video_id",
    )


def reservation_refusal(
    rejection: BudgetReservationRejected,
    *,
    more_rungs: bool,
    raw_key: str,
    factory: Callable[[str], NativeBridgeError] | None,
) -> NativeBridgeError | None:
    """Answer a money limit that refused a video rung's reservation.

    The same public answer as the chat surfaces (the host's mapping, a 402 or
    429 naming the gate), never the boundary's unclassified 500 (production
    2026-12-19: fifty 500s in ten minutes from one caller over its budget).

    Args:
        rejection: The ledger's refusal.
        more_rungs: Whether a later rung of the route could still serve.
        raw_key: The caller's bearer key, which the host mapping reads.
        factory: The host's refused-reservation mapping, if it installs one.

    Returns:
        None when only this rung's own allocation refused and a later rung may
        serve (skip to it); otherwise the error to raise.
    """
    if rejection.scope_kind is BudgetScopeKind.DEPLOYMENT and more_rungs:
        return None
    if factory is None:
        return NativeBridgeError(budget_quota_protocol_error())
    return factory(raw_key)
