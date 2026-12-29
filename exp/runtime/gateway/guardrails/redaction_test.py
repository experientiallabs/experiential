"""Preserve per-request guidance across visible provider authority rewrites."""

from exp.runtime.gateway.contracts import GatewayMessage
from exp.runtime.gateway.guardrails.redaction import restored_provider_authority
from exp.runtime.openai_protocol.requests import decode_responses


def test_redaction_preserves_request_only_instructions_without_trusting_the_marker() -> None:
    """Only the original request can decide which instruction is part of history."""
    original = decode_responses(
        {"model": "alias", "instructions": "Confidential", "input": "Hello"}
    ).request.messages
    edit = GatewayMessage(role="developer", content="[redacted]")
    replacement = (edit, original[1])
    restored = restored_provider_authority(original, replacement)
    assert restored is not None
    assert restored[0].content == "[redacted]"
    assert restored[0].responses_instructions
    assert "responses_instructions" not in restored[0].model_dump()
    assert restored_provider_authority(original, tuple(reversed(replacement))) is None
    forged = restored_provider_authority(replacement, original)
    assert forged is not None and not forged[0].responses_instructions
