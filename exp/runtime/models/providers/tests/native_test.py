"""Shared provider refusal semantics across native adapters."""

from __future__ import annotations

import pytest

from exp.runtime.models.providers.anthropic import (
    anthropic_messages_response,
)
from exp.runtime.models.providers.errors import (
    ProviderRefusalError,
    ProviderRefusalSignal,
)
from exp.runtime.models.providers.gemini import gemini_generate_response
from exp.runtime.models.providers.openai import (
    openai_responses_response,
)
from exp.runtime.models.providers.openai_compatible_test import _snapshot


def test_native_provider_refusals_are_typed_without_exposing_refusal_text() -> None:
    """OpenAI, Anthropic, and Gemini preserve content-free refusal signals."""
    openai_canary = "openai-refusal-canary"
    with pytest.raises(ProviderRefusalError) as openai_error:
        openai_responses_response(
            {
                "id": "resp_refusal",
                "object": "response",
                "created_at": 1.0,
                "status": "completed",
                "model": "gpt-fixture",
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
                "output": [
                    {
                        "type": "message",
                        "id": "msg_refusal",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "refusal", "refusal": openai_canary}],
                    }
                ],
            },
            configured_model=_snapshot("openai", "gpt-fixture"),
            latency_seconds=0.1,
        )
    assert openai_error.value.signal is ProviderRefusalSignal.PROVIDER_REFUSAL
    assert openai_canary not in str(openai_error.value)

    with pytest.raises(ProviderRefusalError) as anthropic_error:
        anthropic_messages_response(
            {
                "content": [{"type": "text", "text": "anthropic-refusal-canary"}],
                "stop_reason": "refusal",
            },
            configured_model=_snapshot("anthropic", "claude-fixture"),
            latency_seconds=0.1,
        )
    assert anthropic_error.value.signal is ProviderRefusalSignal.PROVIDER_REFUSAL
    assert "anthropic-refusal-canary" not in str(anthropic_error.value)

    with pytest.raises(ProviderRefusalError) as gemini_error:
        gemini_generate_response(
            {
                "candidates": [
                    {
                        "finishReason": "SAFETY",
                        "content": {"parts": [{"text": "gemini-refusal-canary"}]},
                    }
                ]
            },
            configured_model=_snapshot("gemini", "gemini-fixture"),
            latency_seconds=0.1,
        )
    assert gemini_error.value.signal is ProviderRefusalSignal.SAFETY
    assert "gemini-refusal-canary" not in str(gemini_error.value)
