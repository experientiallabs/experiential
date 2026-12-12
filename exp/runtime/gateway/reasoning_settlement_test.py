"""Tests for the per-attempt requested and served reasoning effort."""

from __future__ import annotations

from datetime import UTC, datetime

from exp.runtime.gateway.contracts import GatewayApiSurface, GatewayMessage, GatewayRequest
from exp.runtime.gateway.reasoning_settlement import (
    first_content_at_from_settlement,
    reasoning_settlements,
    requested_reasoning_effort,
)
from exp.runtime.models.providers.base import GatewayWireProfile


def _request(**fields: object) -> GatewayRequest:
    """One Chat request with the given reasoning controls."""
    return GatewayRequest.model_validate(
        {
            "surface": GatewayApiSurface.CHAT_COMPLETIONS,
            "messages": (GatewayMessage(role="user", content="hi"),),
            **fields,
        }
    )


def _profile(**fields: object) -> GatewayWireProfile:
    """One OpenAI-compatible rung."""
    return GatewayWireProfile(
        dialect="openai_compatible",
        url="https://rung.test",
        model_id="model",
        **fields,  # ty: ignore[invalid-argument-type] - test-only field overrides
    )


def test_each_depth_records_requested_served_and_substitution() -> None:
    """A non-reasoning rung serves ``none``; a raised rung records the substitution."""
    plain = _profile()
    reasoning = _profile(supports_reasoning=True, reasoning_wire_format="reasoning_effort")
    requested = _request(reasoning_effort="none")
    unchanged = reasoning_settlements(requested, requested, (plain, reasoning))
    assert [(s.requested, s.effective, s.substituted) for s in unchanged] == [
        ("none", "none", False),
        ("none", "none", False),
    ]
    raised = reasoning_settlements(requested, _request(reasoning_effort="low"), (reasoning,))
    assert [(s.requested, s.effective, s.substituted) for s in raised] == [("none", "low", True)]


def test_a_dropped_effort_and_a_silent_caller_are_told_apart() -> None:
    """An effort dropped on a non-reasoning rung is a substitution; no control is none."""
    plain = _profile()
    (dropped,) = reasoning_settlements(_request(reasoning_effort="high"), _request(), (plain,))
    assert (dropped.requested, dropped.effective, dropped.substituted) == ("high", "none", True)
    reasoning = _profile(
        supports_reasoning=True,
        reasoning_wire_format="reasoning_effort",
        reasoning_effort="medium",
        reasoning_effort_required=True,
    )
    (defaulted,) = reasoning_settlements(_request(), _request(), (reasoning,))
    assert (defaulted.requested, defaulted.effective, defaulted.substituted) == (
        None,
        "medium",
        False,
    )


def test_a_thinking_off_switch_reads_as_none() -> None:
    """``thinking: {type: disabled}`` is the caller asking for ``none``."""
    request = _request(provider_thinking_config={"type": "disabled"})
    assert requested_reasoning_effort(request) == "none"


def test_a_thinking_off_switch_wins_over_a_pinned_effort() -> None:
    """An off switch beside ``high`` or an output-config effort settles as ``none``."""
    reasoning = _profile(supports_reasoning=True, reasoning_wire_format="reasoning_effort")
    for request in (
        _request(reasoning_effort="high", provider_thinking_config={"type": "disabled"}),
        _request(
            surface=GatewayApiSurface.MESSAGES,
            provider_output_config={"effort": "high"},
            provider_thinking_config={"type": "disabled"},
        ),
    ):
        assert requested_reasoning_effort(request) == "none"
        (settled,) = reasoning_settlements(request, request, (reasoning,))
        assert (settled.requested, settled.effective, settled.substituted) == (
            "none",
            "none",
            False,
        )


def test_first_content_at_parses_the_native_wire_and_tolerates_absence() -> None:
    """The data plane's RFC 3339 string parses; absent or malformed is ``None``."""
    assert first_content_at_from_settlement(
        {"first_content_at": "2023-11-14T22:13:20.750+00:00"}
    ) == datetime(2023, 11, 14, 22, 13, 20, 750_000, tzinfo=UTC)
    assert first_content_at_from_settlement(None) is None
    assert first_content_at_from_settlement({}) is None
    assert first_content_at_from_settlement({"first_content_at": "later"}) is None
