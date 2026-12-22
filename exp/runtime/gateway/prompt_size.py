# Copyright (c) 2026 Experiential Labs. All rights reserved.
"""Pre-dispatch context-window narrowing for the prompt and its output budget.

A prompt that cannot fit any rung's context window is doomed before dispatch:
the provider only 400s it back, after a reservation, a round trip, and with a
provider-specific message. The gateway has no tokenizer for every model, so it
never guesses the exact count. It bounds it from BELOW: at
:data:`MAXIMUM_BYTES_PER_TOKEN` bytes of UTF-8 text per token, real tokenizers
on prose, code, or CJK text all produce MORE tokens than this estimate, so a
prompt whose lower bound (plus the caller's requested output budget) exceeds a
rung's declared window is certain to fail THERE, so that rung is skipped and
the request falls to the next one; only when no rung can hold it is the
request refused, with the exact numbers. The bound is a documented heuristic,
not a tokenizer proof, so it is deliberately loose, and a rung that leaves its
window undeclared is permissive. A prompt under the bound is dispatched and
left to the provider's precise count.

Only text is counted. Inline media (images, audio, documents) tokenizes by its
own rules and is left to the provider.
"""

from __future__ import annotations

import json
import threading
from typing import TYPE_CHECKING

from exp.common.core.artifacts import JsonValue
from exp.common.models.content import TextContentPart
from exp.runtime.gateway.contracts import GatewayRequest
from exp.runtime.gateway.surfaces import default_output_limit_parameter, prompt_parameter
from exp.runtime.models.providers.errors import ProviderParameterError

if TYPE_CHECKING:
    from exp.runtime.gateway.routing import GatewayRoute

# Conservative UTF-8 bytes per token. English prose runs near 4, code near
# 3.5, CJK near 1.5 to 4.5, and even indentation-heavy code stays well under
# this, so the estimate is a lower bound in practice. It is a heuristic, not a
# tokenizer proof: only text dominated by very long whitespace runs could
# approach it, which is why the margin is twice typical prose rather than the
# tight 5 or 6 a precise count would allow.
MAXIMUM_BYTES_PER_TOKEN = 8

CONTEXT_LENGTH_EXCEEDED_CODE = "context_length_exceeded"

# Bytes per token assumed when sizing a clamped output budget beside a prompt
# too large for the strict one-token-per-byte bound to leave room. Typical
# prose and code run 3.5 to 4, so this over-counts the prompt for most text.
TYPICAL_BYTES_PER_TOKEN = 3

# Tokens held back for chat-template framing (role markers, tool wrappers)
# that the text bytes do not count.
TEMPLATE_RESERVE_TOKENS = 256

CONTEXT_WINDOW_CLAMP_REASON = "context_window"
"""Reason named in the ``ignored_parameters`` entry of an oversized output ceiling."""


def prompt_text_bytes(request: GatewayRequest) -> int:
    """Count the UTF-8 bytes of every text the model will read.

    Args:
        request: Canonical gateway request.

    Returns:
        Bytes across message text, tool-call arguments, echoed provider items,
        and tool definitions. Inline media parts contribute nothing.
    """
    # Admission sizes one prompt three or four times (the output clamp, the
    # window check before and after shaping, the prompt cap) over the same
    # immutable tuples; shaping copies share them, so identity finds the repeat.
    key = (request.messages, request.tools, request.provider_server_tools)
    last: tuple[tuple[object, object, object], int] | None = getattr(_LAST_SIZED, "value", None)
    if last is not None and all(a is b for a, b in zip(last[0], key, strict=True)):
        return last[1]
    total = _count_text_bytes(request)
    # The slot is per thread and holds only the newest request's tuples.
    _LAST_SIZED.value = (key, total)
    return total


_LAST_SIZED = threading.local()


def _count_text_bytes(request: GatewayRequest) -> int:
    """Count :func:`prompt_text_bytes` from scratch."""
    total = 0
    for message in request.messages:
        if message.content is not None:
            # ``content`` already joins every text part (the decoders mirror
            # text parts into it), so parts are only read when it is absent.
            total += len(message.content.encode("utf-8"))
        else:
            for part in message.content_parts:
                if isinstance(part, TextContentPart):
                    total += len(part.text.encode("utf-8"))
        for call in message.tool_calls:
            total += len(call.name.encode("utf-8"))
            arguments = (
                call.raw_arguments
                if call.raw_arguments is not None
                else json.dumps(call.arguments, separators=(",", ":"))
            )
            total += len(arguments.encode("utf-8"))
        for verbatim in (message.provider_native_item, message.provider_anthropic_block):
            if verbatim is not None:
                text = json.dumps(_without_media(verbatim), separators=(",", ":"))
                total += len(text.encode("utf-8"))
    for tool in request.tools:
        total += len(tool.name.encode("utf-8"))
        if tool.description:
            total += len(tool.description.encode("utf-8"))
        total += len(json.dumps(tool.parameters, separators=(",", ":")).encode("utf-8"))
    for entry in request.provider_server_tools:
        total += len(json.dumps(entry, separators=(",", ":")).encode("utf-8"))
    return total


_MEDIA_PART_TYPES = frozenset({"input_image", "input_file", "input_audio", "image", "document"})
"""Part types inside a verbatim item that carry media, not text the model reads as text."""


def _without_media(value: JsonValue) -> JsonValue:
    """Return a verbatim item without inline media or ciphertext, for text sizing.

    A verbatim item (an ``agent_message`` image, an Anthropic image block)
    can embed a base64 data URL that tokenizes by its own rules; counting it
    as UTF-8 text would read a valid image as millions of text tokens. An
    ``encrypted_content`` carrier (compacted history, an encrypted agent
    message part) is opaque, and its length bounds nothing about the tokens
    the provider reconstructs, so it is left out too.

    Args:
        value: One JSON value from a verbatim provider item.

    Returns:
        The value without media parts; the caller's object is not modified.
    """
    if isinstance(value, dict):
        return {
            key: _without_media(child) for key, child in value.items() if key != "encrypted_content"
        }
    if isinstance(value, list):
        return [
            _without_media(child)
            for child in value
            if not (isinstance(child, dict) and child.get("type") in _MEDIA_PART_TYPES)
        ]
    return value


def _output_limit_parameter(request: GatewayRequest) -> str:
    """The caller's output-ceiling field, or the surface's when none was sent."""
    return request.maximum_output_tokens_parameter or default_output_limit_parameter(
        request.surface
    )


def minimum_prompt_tokens(request: GatewayRequest) -> int:
    """Lower-bound the prompt's token count from its text bytes.

    Args:
        request: Canonical gateway request.

    Returns:
        The fewest tokens any realistic tokenizer produces for this text.
    """
    return prompt_text_bytes(request) // MAXIMUM_BYTES_PER_TOKEN


def clamp_output_to_context_window(
    route: GatewayRoute,
    request: GatewayRequest,
) -> tuple[GatewayRequest, tuple[str, ...]]:
    """Lower an output ceiling that no rung's context window can reserve.

    Clients send ``max_tokens`` far above any window (10,000,000 to a
    131,072-token route, production 2026-10-17) on routes that declare no
    output maximum, so the output-range repair never sees them and the window
    check refused a prompt of two tokens. When the prompt itself fits the
    largest declared window but prompt plus ceiling fits no rung, the ceiling
    is lowered to what that window leaves and disclosed as
    ``<param>-><n>(context_window)``, the same shape as the output-range clamp.
    The prompt is sized from ABOVE here, unlike the narrowing below: at most
    one token per byte (byte-level tokenizers never emit more) plus a template
    reserve, so the lowered ceiling fits whatever the real count. A prompt too
    large for that bound to leave room is sized at
    :data:`TYPICAL_BYTES_PER_TOKEN` instead. A rung that declares no window,
    or that already holds the request, keeps it verbatim; a prompt the bound
    cannot fit at all is left to the refusal below. Only the output ceiling
    (``max_tokens`` / ``max_completion_tokens`` / ``max_output_tokens``) is
    ever changed, never the prompt.

    Args:
        route: Resolved ordered route.
        request: Canonical decoded request.

    Returns:
        The request (lowered or unchanged) and its disclosures.
    """
    requested = request.maximum_output_tokens
    if requested is None:
        return request, ()
    windows: list[int] = []
    for deployment in route.deployments:
        window = (
            None
            if deployment.capabilities is None
            else deployment.capabilities.context_window_tokens
        )
        if window is None:
            return request, ()
        windows.append(window)
    if not windows:
        return request, ()
    text_bytes = prompt_text_bytes(request)
    minimum = text_bytes // MAXIMUM_BYTES_PER_TOKEN
    if any(minimum + requested <= window for window in windows):
        return request, ()
    largest = max(windows)
    target = largest - text_bytes - TEMPLATE_RESERVE_TOKENS
    if target < 1:
        typical = -(-text_bytes // TYPICAL_BYTES_PER_TOKEN)
        target = largest - typical - TEMPLATE_RESERVE_TOKENS
    if target < 1:
        return request, ()
    parameter = _output_limit_parameter(request)
    return (
        request.model_copy(update={"maximum_output_tokens": target}),
        (f"{parameter}->{target}({CONTEXT_WINDOW_CLAMP_REASON})",),
    )


def context_window_compatible_indexes(
    route: GatewayRoute,
    request: GatewayRequest,
) -> tuple[int, ...]:
    """Return the rungs whose declared context window can hold this request.

    A rung is compatible when it declares no window (permissive: the provider's
    own count decides) or when its window holds the prompt's lower-bound token
    count PLUS the caller's requested ``max_tokens`` (any spelling). An
    explicit ceiling is never increased to meet a provider floor: generation
    policy rejects that rung instead. Omission contributes no output here;
    required-wire caps and financial reservations are derived independently
    from declared bounds at per-rung admission, never from this loose prompt
    estimate. Per-rung windows differ on one model: the Experiential Cloud
    qwen3.8-27b box serves
    262,144 tokens while the OpenRouter and Novita rungs serve 1,000,000 — so
    a request the box cannot hold must fall to a rung that can instead of
    being refused by the box after a reservation and a round trip (140 such
    terminal refusals in the week to 2026-09-15; 116 of them fit the box's
    window on prompt alone and died on prompt + max_tokens).

    ``max_tokens`` is never clamped to a smaller rung's window here: the
    prompt estimate is a loose lower bound, so a clamp computed from it could
    still overflow at the provider, and it would silently change the caller's
    request on one rung of the route. The rung is skipped; a ceiling no rung
    can hold is lowered beforehand, disclosed, by
    :func:`clamp_output_to_context_window`, and the refusal (when no rung
    fits even so) names the largest budget that would.

    Args:
        route: Resolved ordered route.
        request: Canonical request (decoded, or shaped for the provider).

    Returns:
        Strictly increasing indexes into ``route.deployments``.

    Raises:
        ProviderParameterError: No rung can hold the request
            (``code='context_length_exceeded'``); the message carries the
            prompt bound, the requested output budget, and the largest window.
    """
    text_bytes = prompt_text_bytes(request)
    minimum = text_bytes // MAXIMUM_BYTES_PER_TOKEN
    requested = request.maximum_output_tokens or 0
    compatible: list[int] = []
    largest: int | None = None
    reserve = requested
    for index, deployment in enumerate(route.deployments):
        window = (
            None
            if deployment.capabilities is None
            else deployment.capabilities.context_window_tokens
        )
        if window is None or minimum + requested <= window:
            compatible.append(index)
        if window is not None and (largest is None or window > largest):
            largest = window
    if compatible or largest is None:
        return tuple(compatible)
    if minimum > largest:
        param = prompt_parameter(request.surface)
        message = (
            f"The prompt is at least {minimum:,} tokens ({text_bytes:,} bytes of text), "
            f"but the largest context window on this model route is {largest:,} tokens. "
            "Shorten the conversation or choose a model with a larger context window."
        )
    else:
        param = _output_limit_parameter(request)
        message = (
            f"The prompt is at least {minimum:,} tokens ({text_bytes:,} bytes of text) and "
            f"the request reserves {reserve:,} output tokens, but the largest context "
            f"window on this model route is {largest:,} tokens. Lower {param} to at most "
            f"{largest - minimum:,}, shorten the conversation, or choose a model with a "
            "larger context window."
        )
    raise ProviderParameterError(message=message, param=param, code=CONTEXT_LENGTH_EXCEEDED_CODE)


def prompt_cap_indexes(route: GatewayRoute, request: GatewayRequest) -> tuple[int, ...] | None:
    """The rungs to keep once ``max_prompt_tokens`` caps are applied, or ``None`` to keep all.

    A rung whose authored prompt cap (``GatewayRungDispatchPolicy.max_prompt_tokens``)
    the prompt's lower-bound estimate reaches is dropped, counting the prompt
    only (a large ``max_tokens`` never drops it), but only when an uncapped
    rung of the same exact model stays on the route: the cap is a preference
    (a dedicated low-batch replica keeping long cold prefills off), never a
    reason to refuse or to move the request to another model. It runs after
    the window, capability and tier narrowing; the generation-profile and
    protocol narrowing follow it, which a dedicated replica of the same model
    on the same wire passes exactly as its main lane does.
    """
    minimum = prompt_text_bytes(request) // MAXIMUM_BYTES_PER_TOKEN
    capped: set[int] = set()
    for index, deployment in enumerate(route.deployments):
        dispatch = deployment.gateway.dispatch
        cap = None if dispatch is None else dispatch.max_prompt_tokens
        if cap is not None and minimum >= cap:
            capped.add(index)
    if not capped:
        return None
    served_models = {
        deployment.exact_model_id
        for index, deployment in enumerate(route.deployments)
        if index not in capped
    }
    keep = tuple(
        index
        for index, deployment in enumerate(route.deployments)
        if index not in capped or deployment.exact_model_id not in served_models
    )
    return None if len(keep) == len(route.deployments) else keep
