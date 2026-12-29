"""Tests for the video surface's public errors and its refused-reservation answer."""

from __future__ import annotations

from exp.runtime.gateway.budgets import BudgetReservationRejected, BudgetScopeKind
from exp.runtime.gateway.native_accounting_errors import NativeBridgeError
from exp.runtime.gateway.video.errors import (
    not_a_video_model_error,
    reservation_refusal,
    video_not_found_error,
)
from exp.runtime.openai_protocol.errors import OpenAIProtocolError


def _rejection(kind: BudgetScopeKind) -> BudgetReservationRejected:
    """Create a budget limit rejection for the specified scope."""
    return BudgetReservationRejected(scope_kind=kind, reason="limit")


def test_a_rungs_own_allocation_skips_while_another_rung_may_serve() -> None:
    """Only a deployment-scope refusal with a later rung left is a skip (None)."""
    deployment = _rejection(BudgetScopeKind.DEPLOYMENT)
    assert reservation_refusal(deployment, more_rungs=True, raw_key="k", factory=None) is None
    last = reservation_refusal(deployment, more_rungs=False, raw_key="k", factory=None)
    assert isinstance(last, NativeBridgeError)


def test_a_wider_refusal_answers_through_the_host_mapping_or_the_engine_quota() -> None:
    """A team refusal never skips; the host mapping gets the bearer key, else the engine's 429."""
    team = _rejection(BudgetScopeKind.TEAM)
    mapped = NativeBridgeError(OpenAIProtocolError(status_code=402, code="x", message="y"))
    keys: list[str] = []

    def factory(raw_key: str) -> NativeBridgeError:
        """Record which key the gateway passes to the host's error mapper."""
        keys.append(raw_key)
        return mapped

    assert reservation_refusal(team, more_rungs=True, raw_key="xpl_k", factory=factory) is mapped
    assert keys == ["xpl_k"]
    fallback = reservation_refusal(team, more_rungs=True, raw_key="k", factory=None)
    assert fallback is not None
    assert "internal_error" not in fallback.public_error_json


def test_the_public_errors_name_the_model_and_the_id() -> None:
    """The 400 names the alias and the 404 the video id."""
    assert "'sora'" in not_a_video_model_error("sora").detail.message
    assert video_not_found_error("video_1").status_code == 404
