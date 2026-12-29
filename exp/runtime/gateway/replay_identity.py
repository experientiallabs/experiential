"""Replay identity over canonical gateway requests and their excluded carriers."""

from __future__ import annotations

import hashlib
import threading
from typing import assert_never

from exp.common.core.artifacts import JsonObject, Sha256, sha256_json
from exp.runtime.gateway.audio_contracts import SpeechRequest, TranscriptionRequest
from exp.runtime.gateway.contracts import EncryptedReasoningBlock, GatewayRequest
from exp.runtime.gateway.decisions_contracts import DecisionRequest
from exp.runtime.gateway.embeddings_contracts import EmbeddingsRequest, ServingRequest
from exp.runtime.gateway.images_contracts import ImagesRequest
from exp.runtime.gateway.video.contracts import VideoRequest


def caller_operation_sha256(request: GatewayRequest) -> Sha256 | None:
    """Hash an opted-in caller operation without retaining the raw identifier.

    Only the standard ``Idempotency-Key`` names a retriable operation.
    ``client_request_id`` is a caller correlation identity that real
    sessions reuse across distinct sequential requests, so it never keys
    duplicate detection.

    Args:
        request: Canonical gateway request.

    Returns:
        Namespaced caller-operation digest, or ``None`` for ordinary requests.
    """
    if request.idempotency_key is None:
        return None
    return hashlib.sha256(
        f"gateway-caller-operation-v1\0{request.idempotency_key}".encode()
    ).hexdigest()


def provider_replay_authority(request: GatewayRequest) -> JsonObject | None:
    """Collect the provider-significant input excluded from serialization.

    The carriers (replayed reasoning, native items, verbatim provider
    configurations) are excluded from model serialization so immutable
    artifacts and pre-existing request digests stay byte-identical, but the
    provider still reads them as input. Replay identity folds this envelope
    into :func:`canonical_request_sha256`, and reservation adds its bytes to
    the conservative input bound so an excluded carrier can never push a
    request across a pricing threshold unreserved.

    Args:
        request: Canonical gateway request as decoded from the public wire.

    Returns:
        The envelope of excluded provider input, or ``None`` when the plain
        serialization already covers everything.
    """
    return _replay_envelope(request, *_replay_carriers(request))


def shared_provider_replay_authority(request: GatewayRequest) -> JsonObject | None:
    """Return :func:`provider_replay_authority`, sharing one request's carrier walk per thread.

    One admission reads the envelope several times over the same immutable
    message and tool tuples (the replay digest, the reservation's prompt walk,
    the capture context); the per-message walk is the expensive part, so it
    runs once per request. The envelope's carrier lists are shared with the
    next call for the same request and must never be mutated: a caller that
    edits the envelope uses :func:`provider_replay_authority`, or copies
    what it changes.

    Args:
        request: Canonical gateway request as decoded from the public wire.

    Returns:
        The same envelope :func:`provider_replay_authority` returns, read-only.
    """
    key = (request.messages, request.tools)
    last: tuple[tuple[object, object], tuple[list[JsonObject], list[JsonObject]]] | None = getattr(
        _LAST_CARRIERS, "value", None
    )
    if last is not None and last[0][0] is key[0] and last[0][1] is key[1]:
        carriers = last[1]
    else:
        carriers = _replay_carriers(request)
        # Per thread, holding only the newest request's tuples, so an identity
        # match can never be a recycled object.
        _LAST_CARRIERS.value = (key, carriers)
    return _replay_envelope(request, *carriers)


_LAST_CARRIERS = threading.local()


def _replay_carriers(request: GatewayRequest) -> tuple[list[JsonObject], list[JsonObject]]:
    """Walk the messages and tools into their excluded carriers (replay entries, retained tools)."""
    replay: list[JsonObject] = []
    for message_index, message in enumerate(request.messages):
        authority: JsonObject = {"message_index": message_index}
        if message.responses_instructions:
            authority["responses_instructions"] = True
        if message.provider_item_id is not None:
            authority["provider_item_id"] = message.provider_item_id
            authority["provider_output_index"] = message.provider_output_index
            authority["provider_status"] = message.provider_status
            authority["provider_phase"] = message.provider_phase
        if message.provider_native_item is not None:
            authority["provider_native_item"] = message.provider_native_item
        if message.provider_anthropic_block is not None:
            authority["provider_anthropic_block"] = message.provider_anthropic_block
        if message.provider_reasoning:
            blocks: list[JsonObject] = []
            for block in message.provider_reasoning:
                serialized = block.model_dump(mode="json")
                if isinstance(block, EncryptedReasoningBlock):
                    if block.id is None:
                        serialized.pop("id", None)
                    serialized["output_index"] = block.output_index
                    serialized["status"] = block.status
                blocks.append(serialized)
            authority["provider_reasoning"] = blocks
        retained_calls: list[JsonObject] = []
        for tool_call_index, call in enumerate(message.tool_calls):
            if (
                call.raw_arguments is None
                and call.provider_item_id is None
                and call.provider_output_index is None
                and call.provider_status is None
                and call.provider_namespace is None
                and call.provider_caller is None
                and call.provider_anthropic_caller is None
                and call.provider_thought_signature is None
                and not call.call_id_minted
            ):
                continue
            retained_call: JsonObject = {
                "tool_call_index": tool_call_index,
                "call_id": call.call_id,
                "name": call.name,
                "raw_arguments": call.raw_arguments,
                "provider_item_id": call.provider_item_id,
                "provider_output_index": call.provider_output_index,
                "provider_status": call.provider_status,
            }
            # Joins only when present so every namespace-free request keeps
            # its exact pre-existing digest.
            if call.provider_namespace is not None:
                retained_call["provider_namespace"] = call.provider_namespace
            if call.provider_caller is not None:
                retained_call["provider_caller"] = call.provider_caller
            if call.provider_anthropic_caller is not None:
                retained_call["provider_anthropic_caller"] = call.provider_anthropic_caller
            if call.provider_thought_signature is not None:
                retained_call["provider_thought_signature"] = call.provider_thought_signature
            if call.call_id_minted:
                retained_call["call_id_minted"] = True
            retained_calls.append(retained_call)
        if retained_calls:
            authority["tool_calls"] = retained_calls
        if message.tool_is_error:
            authority["tool_is_error"] = True
        if message.tool_references:
            # A loaded deferred tool changes what the model can call.
            authority["tool_references"] = list(message.tool_references)
        if message.provider_tool_name is not None:
            authority["provider_tool_name"] = message.provider_tool_name
        if message.provider_tool_namespace is not None:
            authority["provider_tool_namespace"] = message.provider_tool_namespace
        if message.provider_tool_caller is not None:
            authority["provider_tool_caller"] = message.provider_tool_caller
        if len(authority) > 1:
            replay.append(authority)
    retained_tools: list[JsonObject] = []
    for tool_index, tool in enumerate(request.tools):
        if not tool.has_anthropic_tool_carriers():
            continue
        retained_tool: JsonObject = {"tool_index": tool_index, "name": tool.name}
        if tool.eager_input_streaming is not None:
            retained_tool["eager_input_streaming"] = tool.eager_input_streaming
        if tool.defer_loading is not None:
            retained_tool["defer_loading"] = tool.defer_loading
        if tool.allowed_callers is not None:
            retained_tool["allowed_callers"] = list(tool.allowed_callers)
        if tool.input_examples is not None:
            retained_tool["input_examples"] = list(tool.input_examples)
        retained_tools.append(retained_tool)
    return replay, retained_tools


def _replay_envelope(
    request: GatewayRequest, replay: list[JsonObject], retained_tools: list[JsonObject]
) -> JsonObject | None:
    """Fold the carriers and the request's excluded settings into the envelope."""
    if (
        not replay
        and not retained_tools
        and request.thinking_budget is None
        and request.provider_thinking_config is None
        and request.reasoning_context is None
        and request.context_management is None
        and request.provider_output_config is None
        and request.diagnostics is None
        and request.safeguards is None
        and request.speed is None
        and request.inference_geo is None
        and request.service_tier is None
        and request.sampling_extras is None
        and not request.include_output_text_logprobs
        and not request.include_web_search_sources
        and not request.json_object_output
        and not request.include_thoughts
        and not request.provider_beta_tokens
        and not request.provider_server_tools
        and not request.provider_native_tools
        and request.provider_preferences is None
        and request.web_search is None
        and request.tool_search is None
        and request.max_tool_calls is None
    ):
        return None
    envelope: JsonObject = {
        "provider_replay": replay,
        "provider_thinking_config": request.provider_thinking_config,
        "reasoning_context": request.reasoning_context,
        "context_management": request.context_management,
        "provider_output_config": request.provider_output_config,
    }
    # The newer Messages carriers join the envelope only when present, so
    # every request decoded before they existed keeps its exact digest.
    if request.thinking_budget is not None:
        envelope["thinking_budget"] = request.thinking_budget
    if request.include_thoughts:
        # Thought summaries change the caller-visible parts, so the enabled
        # selector joins identity; the false default keeps every digest.
        envelope["include_thoughts"] = True
    if request.diagnostics is not None:
        envelope["diagnostics"] = request.diagnostics
    if request.safeguards is not None:
        envelope["safeguards"] = list(request.safeguards)
    if request.speed is not None:
        envelope["speed"] = request.speed
    if request.inference_geo is not None:
        envelope["inference_geo"] = request.inference_geo
    if request.service_tier is not None:
        # A provider tier changes pricing and scheduling for the same body.
        envelope["service_tier"] = request.service_tier
    if request.sampling_extras is not None:
        # Sampling extras change the answer distribution for the same body.
        envelope["sampling_extras"] = request.sampling_extras.model_dump(
            mode="json", exclude_none=True
        )
    if request.provider_preferences is not None:
        # The caller's OpenRouter routing preferences change which upstream
        # serves the same body, so a reused operation key with a different
        # object is a conflict, never a replay of the earlier answer.
        envelope["provider_preferences"] = request.provider_preferences
    if request.include_output_text_logprobs:
        envelope["include_output_text_logprobs"] = True
    if request.include_web_search_sources:
        envelope["include_web_search_sources"] = True
    if request.json_object_output:
        # Schema-free JSON mode changes the answer shape for the same body.
        envelope["json_object_output"] = True
    if request.web_search is not None:
        # A pre-answer web search changes the answer for the same body; the
        # fetched results are derived at admission and never join identity.
        envelope["web_search"] = request.web_search.model_dump(mode="json")
    if request.tool_search is not None:
        # Deferred-tool discovery changes what the model can see and call.
        envelope["tool_search"] = request.tool_search.model_dump(mode="json")
    if request.max_tool_calls is not None:
        # A built-in tool-call budget changes what the response may do.
        envelope["max_tool_calls"] = request.max_tool_calls
    if retained_tools:
        envelope["tools"] = retained_tools
    if request.provider_beta_tokens:
        envelope["provider_beta_tokens"] = list(request.provider_beta_tokens)
    if request.provider_server_tools:
        envelope["provider_server_tools"] = list(request.provider_server_tools)
    if request.provider_native_tools:
        envelope["provider_native_tools"] = [
            {"index": entry.index, "tool": entry.tool} for entry in request.provider_native_tools
        ]
    return envelope


def canonical_request_sha256(request: ServingRequest) -> Sha256:
    """Digest one canonical request including excluded provider replay authority.

    A caller operation key reused with different replayed reasoning must be
    a rejected conflict, never a silent replay of the earlier response. A
    request with no carrier digests exactly as its plain serialization, so
    every request decoded before the carriers existed keeps its identity.

    The embeddings, images, decisions, speech, transcription, and video surfaces have no
    messages, tools, or excluded provider carriers, so they digest exactly as
    their plain serialization.

    Args:
        request: Canonical serving request as decoded from the public wire.

    Returns:
        The stable canonical request digest.
    """
    match request:
        case (
            EmbeddingsRequest()
            | ImagesRequest()
            | DecisionRequest()
            | SpeechRequest()
            | TranscriptionRequest()
            | VideoRequest()
        ):
            return sha256_json(request)
        case GatewayRequest():
            envelope = shared_provider_replay_authority(request)
            policy = None if request.gateway is None else request.gateway.replay_identity()
            if envelope is None and not policy:
                return sha256_json(request)
            identity: JsonObject = {"request_sha256": sha256_json(request), **(envelope or {})}
            if policy:
                identity["gateway"] = policy
            return sha256_json(identity)
        case _:  # pragma: no cover - exhaustive over the ServingRequest union.
            assert_never(request)
