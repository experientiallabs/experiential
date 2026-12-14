"""Role and serialization checks for replayed messages."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from exp.runtime.gateway.contracts import GatewayApiSurface, GatewayMessage, GatewayRequest


def test_provider_reasoning_carrier_is_ordered_assistant_only_and_digest_free() -> None:
    """Opaque reasoning blocks ride assistant turns without perturbing digests."""
    from exp.common.core.artifacts import sha256_json
    from exp.runtime.gateway.contracts import (
        EncryptedReasoningBlock,
        RedactedThinkingBlock,
        ThinkingBlock,
    )

    blocks = (
        ThinkingBlock(text="step one", signature="sig-1"),
        RedactedThinkingBlock(data="opaque"),
    )
    carried = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="assistant", content="done", provider_reasoning=blocks),),
    )
    bare = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="assistant", content="done"),),
    )
    assert carried.messages[0].provider_reasoning == blocks
    assert carried.model_dump(mode="json") == bare.model_dump(mode="json")
    assert sha256_json(carried) == sha256_json(bare)
    # Plain digests stay byte-identical (immutable artifacts, pre-carrier
    # requests), but replay identity distinguishes reasoning content so a
    # reused caller operation key with different reasoning conflicts.
    from exp.runtime.gateway.replay_identity import canonical_request_sha256

    assert canonical_request_sha256(bare) == sha256_json(bare)
    assert canonical_request_sha256(carried) != canonical_request_sha256(bare)
    recarried = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="assistant", content="done", provider_reasoning=blocks),),
    )
    assert canonical_request_sha256(recarried) == canonical_request_sha256(carried)
    changed = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(
            GatewayMessage(
                role="assistant",
                content="done",
                provider_reasoning=(ThinkingBlock(text="step one", signature="sig-2"),),
            ),
        ),
    )
    assert canonical_request_sha256(changed) != canonical_request_sha256(carried)

    # A thinking-only assistant turn is legal history (e.g. a turn cut off
    # mid-thinking), so the carrier alone satisfies message coherence.
    reasoning_only = GatewayMessage(
        role="assistant",
        provider_reasoning=(EncryptedReasoningBlock(id="rs_1", encrypted_content="blob"),),
    )
    assert reasoning_only.content is None

    with pytest.raises(ValidationError, match="valid only for assistant messages"):
        GatewayMessage(
            role="user",
            content="hi",
            provider_reasoning=(ThinkingBlock(text="x", signature=None),),
        )


def test_block_cache_markers_are_identity_inert_and_role_scoped() -> None:
    """Cache markers change cost, not semantics: no digest or replay effect."""
    from exp.common.core.artifacts import sha256_json
    from exp.runtime.gateway.replay_identity import canonical_request_sha256

    marked = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(
            GatewayMessage(
                role="system",
                content="a\n\nb",
                provider_text_blocks=(
                    {"type": "text", "text": "a"},
                    {"type": "text", "text": "b", "cache_control": {"type": "ephemeral"}},
                ),
            ),
            GatewayMessage(role="user", content="hi"),
        ),
    )
    bare = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(
            GatewayMessage(role="system", content="a\n\nb"),
            GatewayMessage(role="user", content="hi"),
        ),
    )
    assert marked.model_dump(mode="json") == bare.model_dump(mode="json")
    assert sha256_json(marked) == sha256_json(bare)
    assert canonical_request_sha256(marked) == canonical_request_sha256(bare)

    marked_tool = GatewayMessage(
        role="tool",
        content="ok",
        tool_call_id="call-1",
        cache_control={"type": "ephemeral"},
    )
    bare_tool = GatewayMessage(role="tool", content="ok", tool_call_id="call-1")
    assert sha256_json(marked_tool) == sha256_json(bare_tool)

    with pytest.raises(ValidationError, match="valid only for tool messages"):
        GatewayMessage(role="user", content="hi", cache_control={"type": "ephemeral"})
    with pytest.raises(ValidationError, match="must flatten to the message content"):
        GatewayMessage(
            role="user",
            content="different",
            provider_text_blocks=({"type": "text", "text": "hi"},),
        )
    with pytest.raises(ValidationError, match="not valid for tool messages"):
        GatewayMessage(
            role="tool",
            content="ok",
            tool_call_id="call-1",
            provider_text_blocks=({"type": "text", "text": "ok"},),
        )


def test_responses_instructions_require_developer_text() -> None:
    """Only a developer message with text can carry per-request Responses instructions."""
    message = GatewayMessage(role="developer", content="Guide", responses_instructions=True)
    assert message.responses_instructions
    assert "responses_instructions" not in message.model_dump()
    with pytest.raises(ValidationError, match="Responses instructions require"):
        GatewayMessage(role="user", content="Misleading", responses_instructions=True)
    with pytest.raises(ValidationError, match="Responses instructions require"):
        GatewayMessage(role="developer", responses_instructions=True)
