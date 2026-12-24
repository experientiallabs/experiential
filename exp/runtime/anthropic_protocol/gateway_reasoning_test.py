"""Tests for recognizing the gateway's own thinking-shaped Messages blocks."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from exp.runtime.anthropic_protocol.gateway_reasoning import (
    EMPTY_GATEWAY_BLOCK,
    gateway_reasoning_block,
    merge_exposed_reasoning,
)
from exp.runtime.gateway.contracts import (
    ExposedReasoningContentBlock,
    SealedReasoningContentBlock,
    ThinkingBlock,
)
from exp.runtime.openai_protocol.errors import OpenAIProtocolError

_CARRIER = "x-experiential-hunyuan-reasoning-v1:ZGVwbG95bWVudC0x:c2VhbGVkLWVudmVsb3Bl"


@dataclass(frozen=True)
class _Thinking:
    """Minimal visible thinking block for reasoning classification.

    Attributes:
        type: Wire discriminator selecting the payload variant. Defaults to 'thinking'.
        thinking: Thinking text retained for a later turn. Empty by default.
        signature: Opaque provider signature preserved for replay.
    """

    type: str = "thinking"
    thinking: str = ""
    signature: str | None = None


@dataclass(frozen=True)
class _Redacted:
    """Minimal opaque thinking block for reasoning classification.

    Attributes:
        type: Wire discriminator selecting the payload variant. Defaults to 'redacted_thinking'.
        data: Opaque redacted thinking payload for replay. Empty by default.
    """

    type: str = "redacted_thinking"
    data: str = ""


def test_unsigned_thinking_is_exposed_plaintext_and_signed_thinking_is_anthropics() -> None:
    """Anthropic signs every block it issues; an unsigned one is the gateway's."""
    exposed = gateway_reasoning_block(_Thinking(thinking="the plan"), "messages.1.content.0")
    assert isinstance(exposed, ExposedReasoningContentBlock)
    assert exposed.content == "the plan"
    assert gateway_reasoning_block(_Thinking(thinking=""), "p") is EMPTY_GATEWAY_BLOCK
    assert gateway_reasoning_block(_Thinking(thinking="x", signature="sig=="), "p") is None
    with pytest.raises(OpenAIProtocolError, match="8,388,608"):
        gateway_reasoning_block(_Thinking(thinking="x" * (8 * 1024 * 1024 + 1)), "p")


def test_carrier_prefixed_redacted_thinking_is_the_sealed_carrier() -> None:
    """A gateway-prefixed payload parses as the sealed carrier; any other payload is Anthropic's."""
    sealed = gateway_reasoning_block(_Redacted(data=_CARRIER), "p")
    assert isinstance(sealed, SealedReasoningContentBlock)
    assert sealed.deployment_hint == "deployment-1"
    assert gateway_reasoning_block(_Redacted(data="opaque=="), "p") is None
    with pytest.raises(OpenAIProtocolError, match="complete gateway reasoning carrier"):
        gateway_reasoning_block(
            _Redacted(data="x-experiential-hunyuan-reasoning-v1:broken"), "messages.1.content.2"
        )


def test_exposed_slices_concatenate_in_place_and_other_blocks_keep_order() -> None:
    """Exposed slices fold into one block at the first slice's position."""
    signed = ThinkingBlock(text="anthropic", signature="sig==")
    first = ExposedReasoningContentBlock(content="one ")
    second = ExposedReasoningContentBlock(content="two")
    merged = merge_exposed_reasoning([first, signed, second], "messages.1.content")
    assert merged[1] is signed
    assert [block.kind for block in merged] == ["exposed_reasoning_content", "thinking"]
    assert isinstance(merged[0], ExposedReasoningContentBlock)
    assert merged[0].content == "one two"
    assert merge_exposed_reasoning([first], "p") == [first]
    half = ExposedReasoningContentBlock(content="x" * (4 * 1024 * 1024 + 1))
    with pytest.raises(OpenAIProtocolError, match="8,388,608"):
        merge_exposed_reasoning([half, half], "p")
