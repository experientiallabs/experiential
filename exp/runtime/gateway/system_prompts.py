"""Apply a model's configured system prompt after its alias is authorized.

The source receives the authenticated organization and granted alias,
never an unauthenticated model name. Explicit system or developer messages win.
The same transformation runs before generation and token estimation.
"""

from __future__ import annotations

from collections.abc import Callable

from exp.runtime.gateway.contracts import GatewayMessage, GatewayRequest
from exp.runtime.gateway.native_accounting import NativeBridgeError
from exp.runtime.openai_protocol.errors import OpenAIProtocolError

type SystemPromptDefaults = Callable[[tuple[str, str]], str | None]

MAXIMUM_SYSTEM_PROMPT_CHARACTERS = 20_000


def with_system_prompt_default(
    request: GatewayRequest,
    authority: tuple[str, str],
    source: SystemPromptDefaults | None,
) -> GatewayRequest:
    """Prepend one exact model default only when the caller supplied no instructions.

    Args:
        request: Validated conversation, including any resolved continuation.
        authority: Authenticated organization ID and granted canonical alias.
        source: In-memory default resolver; None leaves every request unchanged.

    Returns:
        The original request or a copy with one leading system message.

    Raises:
        NativeBridgeError: The configured default cannot be read or is invalid.
    """
    if source is None or any(m.role in {"system", "developer"} for m in request.messages):
        return request
    try:
        prompt = source(authority)
        if prompt is None:
            return request
        if (
            not isinstance(prompt, str)
            or not prompt.strip()
            or len(prompt) > MAXIMUM_SYSTEM_PROMPT_CHARACTERS
        ):
            raise ValueError("Invalid model system prompt")
        prompt.encode("utf-8")
    except Exception:  # noqa: BLE001 - never disclose configured prompt content.
        raise NativeBridgeError(
            OpenAIProtocolError(
                status_code=503,
                code="model_system_prompt_unavailable",
                message="This model's system prompt is unavailable. Retry later.",
                error_type="api_error",
            )
        ) from None
    return request.model_copy(
        update={
            "messages": (
                GatewayMessage(role="system", content=prompt, model_system_prompt_default=True),
                *request.messages,
            )
        }
    )
