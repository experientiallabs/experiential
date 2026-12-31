"""Shared non-streaming OpenAI-compatible conversion with the compatible and OpenRouter clients."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import ClassVar, Literal, cast

from pydantic import JsonValue

from exp.common.core.artifacts import JsonObject
from exp.common.models import (
    AssistantAction,
    ChatMaxTokensField,
    Embedding,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelSnapshot,
    RawEmbedding,
    RawEmbeddingBatch,
    ReasoningEffort,
    ToolCall,
    Usage,
)
from exp.common.models.usage_observability import (
    fold_openai_shaped_reasoning,
    unreported_token_details,
)
from exp.common.traces.ingest.json_strict import reject_duplicate_json_keys
from exp.runtime.gateway.images_contracts import ImagesRequest
from exp.runtime.gateway.json_object import JsonObjectFormat, json_object_response_format
from exp.runtime.models.providers.base import (
    DEFAULT_RETRY_POLICY,
    DEFAULT_TIMEOUT_SECONDS,
    GatewayWireProfile,
    ProviderHttpClient,
    ReasoningWireFormat,
)
from exp.runtime.models.providers.deepseek import (
    is_deepseek_base_url,
    is_deepseek_model_id,
)
from exp.runtime.models.providers.errors import (
    ProviderRefusalError,
    ProviderRefusalSignal,
    ProviderResponseError,
    ProviderRetryableResponseError,
    ProviderTruncatedResponseError,
    require_array,
    require_integer,
    require_object,
    require_string,
)
from exp.runtime.models.providers.fireworks import (
    is_fireworks_base_url,
    reasoning_content_route_sha256,
)
from exp.runtime.models.providers.hunyuan import is_hunyuan_base_url
from exp.runtime.models.providers.instruction_turns import (
    fold_instruction_turns_after_the_first,
    fold_trailing_instruction_turns,
)
from exp.runtime.models.providers.json_prefix import incomplete_json_object_prefix
from exp.runtime.models.providers.openai_payloads import instruct_json_object
from exp.runtime.models.providers.openrouter_routing import (
    OPENROUTER_PROVIDER_ID,
    openrouter_cache_writes_within_reads,
)
from exp.runtime.models.providers.prompt_cache_options import openai_prompt_cache_origin
from exp.runtime.models.providers.reasoning_compat import (
    openai_reasoning_effort,
    require_sampling_reasoning_compatibility,
)
from exp.runtime.models.providers.xai import xai_videos_url
from exp.runtime.transport.contracts import ProviderTransport
from exp.runtime.transport.retry import RetryPolicy

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_REFERER = "https://github.com/experientiallabs/experiential"
OPENROUTER_TITLE = "experiential"


class OpenAICompatibleResponseError(ProviderResponseError):
    """An OpenAI-compatible endpoint returned a response outside the typed contract."""


def openai_compatible_request(
    model_id: str,
    request: ModelRequest,
    *,
    token_limit_key: ChatMaxTokensField = "max_tokens",
    supports_temperature: bool = True,
    supports_top_p: bool | None = None,
    supports_top_k: bool = False,
    supports_logprobs: bool = False,
    supports_reasoning: bool = False,
    reasoning_effort: str | None = None,
    reasoning_wire_format: ReasoningWireFormat = "reasoning_effort",
    sampling_requires_reasoning_none: bool = False,
    deepseek_reasoning_history: bool = False,
    system_messages_leading_only: bool = False,
    json_object_format: JsonObjectFormat = "json_object",
) -> JsonObject:
    """Convert a EXP request into one non-streaming Chat Completions payload.

    Args:
        model_id: Provider model identifier to place on the wire.
        request: Typed EXP request.
        token_limit_key: Output-token ceiling field; Azure reasoning deployments require
            ``max_completion_tokens`` instead of ``max_tokens``.
        supports_temperature: Whether this exact model accepts explicit sampling controls.
        supports_top_p: Whether this exact model accepts nucleus sampling. ``None`` follows
            ``supports_temperature`` for older catalog records.
        supports_top_k: Whether this exact route accepts top-k sampling.
        supports_logprobs: Reserved capability; ignored until normalized responses carry logprobs.
        supports_reasoning: Whether this exact model accepts a reasoning control.
        reasoning_effort: Optional catalog-pinned reasoning effort.
        reasoning_wire_format: Provider field used for normalized reasoning effort.
        deepseek_reasoning_history: Backfill assistant messages with empty reasoning content
            for DeepSeek thinking, matching ``openai_chat_message`` in the streaming builder.
        system_messages_leading_only: Fold non-leading instruction turns into user text,
            matching ``fold_instruction_turns_after_the_first`` in the streaming builder.
        sampling_requires_reasoning_none: Whether sampling controls require disabling reasoning.
        json_object_format: How this route carries a JSON-object request; any spelling other
            than ``json_object`` also adds the JSON-only system instruction, matching the
            streaming builder.

    Returns:
        A JSON object for ``/chat/completions``.

    Raises:
        ValueError: A request message cannot be represented without losing tool context.
    """
    messages: Sequence[ModelMessage] = request.messages
    if deepseek_reasoning_history or is_deepseek_model_id(model_id):
        # Same DeepSeek trailing-instruction rule as the streaming builder.
        messages = fold_trailing_instruction_turns(messages)
    if system_messages_leading_only:
        messages = fold_instruction_turns_after_the_first(messages)
    wire_messages: list[JsonObject] = [
        _openai_message(message, deepseek_reasoning_history=deepseek_reasoning_history)
        for message in messages
    ]
    if request.json_object_output and json_object_format != "json_object":
        # The route refuses the json_object spelling, so the instruction
        # states the contract (alone, or beside the permissive schema).
        instruct_json_object(wire_messages)
    payload: JsonObject = {
        "model": model_id,
        "messages": cast("JsonValue", wire_messages),
        "stream": False,
    }
    if request.tools:
        payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                },
            }
            for tool in request.tools
        ]
    if request.tool_choice is not None:
        payload["tool_choice"] = (
            {
                "type": "function",
                "function": {"name": request.tool_choice.name},
            }
            if not isinstance(request.tool_choice, str)
            else request.tool_choice
        )
    effective_reasoning_effort = request.reasoning_effort or reasoning_effort
    require_sampling_reasoning_compatibility(
        reasoning_effort=effective_reasoning_effort,
        sampling_requires_reasoning_none=sampling_requires_reasoning_none,
        temperature_requested=request.temperature is not None,
        top_p_requested=request.top_p is not None,
    )
    if request.temperature is not None and supports_temperature:
        payload["temperature"] = request.temperature
    top_p_supported = supports_temperature if supports_top_p is None else supports_top_p
    if request.top_p is not None and top_p_supported:
        payload["top_p"] = request.top_p
    if request.top_k is not None and supports_top_k:
        payload["top_k"] = request.top_k
    # The public compatibility manifest accepts logprob controls, but the
    # normalized response has no probability representation. Ignore them
    # consistently instead of forwarding a request whose result is discarded.
    del supports_logprobs
    if request.maximum_output_tokens is not None:
        payload[token_limit_key] = request.maximum_output_tokens
    if request.json_object_output and (
        response_format := json_object_response_format(json_object_format)
    ):
        payload["response_format"] = response_format
    if supports_reasoning and effective_reasoning_effort is not None:
        if reasoning_wire_format == "reasoning":
            payload["reasoning"] = {"effort": effective_reasoning_effort}
        elif reasoning_wire_format == "reasoning_effort":
            payload["reasoning_effort"] = openai_reasoning_effort(
                model_id, effective_reasoning_effort
            )
    return payload


def openai_embedding_request(
    model_id: str,
    texts: Sequence[str] | Sequence[Sequence[int]],
    *,
    dimensions: int | None = None,
    encoding_format: Literal["float", "base64"] | None = None,
) -> JsonObject:
    """Convert ordered text or token inputs into an OpenAI-compatible embedding request.

    Args:
        model_id: Served embedding model id.
        texts: Homogeneous ordered text values or token sequences to embed. Token IDs
            are passed unchanged and must use the served model's tokenizer.
        dimensions: Optional output dimensionality the caller requested. Omitted
            from the wire when absent so the provider's native width applies.
        encoding_format: Optional caller vector encoding. Omitted when absent so
            the provider default (``float``) applies.

    Returns:
        The OpenAI-compatible ``/embeddings`` request body.
    """
    request: JsonObject = {
        "model": model_id,
        "input": [item if isinstance(item, str) else list(item) for item in texts],
    }
    if dimensions is not None:
        request["dimensions"] = dimensions
    if encoding_format is not None:
        request["encoding_format"] = encoding_format
    return request


_BASE64_ONLY_IMAGE_MODEL_PREFIXES = ("gpt-image", "chatgpt-image")
"""Wire-id prefixes of OpenAI's GPT image models (``gpt-image-1``, ``gpt-image-1.5``,
``gpt-image-2``, ``chatgpt-image-latest``, ...)."""


def returns_base64_images_only(model_id: str, exact_model_id: str | None = None) -> bool:
    """Whether one served image model always answers base64 and refuses ``response_format``.

    OpenAI's Images API defines ``response_format`` for ``dall-e-2`` and
    ``dall-e-3`` only: "This parameter isn't supported for the GPT image
    models, which always return base64-encoded images" (the official
    ``ImageGenerateParams`` reference), and the provider answers a GPT image
    model that receives it with ``400 Unknown parameter: 'response_format'``.

    Azure names a deployment freely, so its wire id need not spell the model;
    an Azure caller passes the lane's catalog model id, which then alone
    decides. Every other provider's wire id is the model id itself.

    Args:
        model_id: The served image model id (optionally vendor-prefixed).
        exact_model_id: On Azure, the lane's catalog model id; otherwise None.

    Returns:
        True when the deciding id names a GPT image model.
    """
    deciding = model_id if exact_model_id is None else exact_model_id
    return deciding.rsplit("/", 1)[-1].lower().startswith(_BASE64_ONLY_IMAGE_MODEL_PREFIXES)


def openai_images_request(
    model_id: str,
    request: ImagesRequest,
    *,
    inline_images: bool = False,
    exact_model_id: str | None = None,
) -> JsonObject:
    """Convert one canonical image-generation request into the OpenAI wire body.

    Every optional control is omitted when absent so the provider default
    applies; ``user`` is never forwarded (metadata-only in the manifest). A
    GPT image model never receives ``response_format``: ``b64_json`` is what it
    returns anyway, and admission excludes such a rung from a ``url`` request
    (:func:`returns_base64_images_only`).

    Args:
        model_id: Served image model id.
        request: Canonical image-generation request.
        inline_images: Force ``response_format: "b64_json"`` whatever the caller
            asked, for a provider that keeps hosted images (xAI refuses ``url``
            output for Zero Data Retention teams). The caller then receives
            ``b64_json`` items; the gateway hosts no images to link to.
        exact_model_id: On Azure, the lane's catalog model id (the served id
            is a freely chosen deployment name); otherwise None.

    Returns:
        The OpenAI-compatible ``/images/generations`` request body.

    Raises:
        ValueError: A ``url`` request reached a GPT image model, which cannot
            honor it.
    """
    body: JsonObject = {"model": model_id, "prompt": request.prompt, "n": request.n}
    for field in (
        "size",
        "quality",
        "background",
        "output_format",
        "output_compression",
        "moderation",
        "response_format",
        "style",
    ):
        value = getattr(request, field)
        if value is not None:
            body[field] = value
    if returns_base64_images_only(model_id, exact_model_id):
        if request.response_format == "url":
            raise ValueError(f"{model_id!r} returns base64 images only and cannot serve 'url'")
        body.pop("response_format", None)
    elif inline_images:
        body["response_format"] = "b64_json"
    return body


def _message_text(content: JsonValue) -> str | None:
    """Return a Chat message's answer text from string or typed-part content.

    Mistral answers ``content`` as an array of typed parts whenever the model
    reasons: ``thinking`` parts hold the reasoning and ``text`` parts the
    answer. Only the text parts are the answer; this contract carries no
    reasoning output, so thinking parts are not part of it.

    Args:
        content: The wire ``message.content`` value.

    Returns:
        The concatenated answer text, or ``None`` when the message has none.

    Raises:
        ProviderResponseError: A content part is not a JSON object, or a text
            part's ``text`` is neither text nor null.
    """
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return None
    texts: list[str] = []
    for part in content:
        if not isinstance(part, dict):
            raise ProviderResponseError("OpenAI-compatible content part must be an object")
        if part.get("type") != "text":
            continue
        text = part.get("text")
        if text is not None and not isinstance(text, str):
            raise ProviderResponseError("OpenAI-compatible text part must be text")
        if text:
            texts.append(text)
    return "".join(texts) if texts else None


def openai_compatible_response(
    payload: JsonObject,
    *,
    configured_model: ModelSnapshot,
    latency_seconds: float,
) -> ModelResponse:
    """Convert one complete Chat Completions response into EXP's shared contract.

    Args:
        payload: Decoded provider response.
        configured_model: Resolved identity before the request was sent.
        latency_seconds: Wall-clock duration for the successful request sequence.

    Returns:
        Typed output, actual-or-configured model identity, and observed usage and latency.

    Raises:
        ProviderResponseError: The response has no usable first choice or invalid tools.
    """
    choices = require_array(payload.get("choices"), "choices")
    if not choices:
        raise ProviderRetryableResponseError("OpenAI-compatible response has no choices")
    choice = require_object(choices[0], "choices[0]")
    message = require_object(choice.get("message"), "choices[0].message")
    if choice.get("finish_reason") in {"content_filter", "safety"} or isinstance(
        message.get("refusal"), str
    ):
        raise ProviderRefusalError(
            provider="openai-compatible",
            signal=ProviderRefusalSignal.CONTENT_POLICY,
        )
    content = _message_text(message.get("content"))
    tool_call_values = _array_or_empty(message)
    tool_calls = tuple(
        parse_openai_wire_tool_call(
            value, index, hit_length_limit=choice.get("finish_reason") == "length"
        )
        for index, value in enumerate(tool_call_values)
    )
    try:
        output = AssistantAction(content=content, tool_calls=tool_calls)
    except ValueError as exc:
        raise ProviderRetryableResponseError(
            "OpenAI-compatible response has neither text nor a complete tool call",
            hit_length_limit=choice.get("finish_reason") == "length",
        ) from exc
    return ModelResponse.completed(
        output=output,
        configured_model=configured_model,
        served_model_id=payload.get("model"),
        usage=_usage(
            payload,
            cache_writes_within_reads=(
                configured_model.provider == OPENROUTER_PROVIDER_ID
                and openrouter_cache_writes_within_reads(configured_model.model_id)
            ),
        ),
        latency_seconds=latency_seconds,
        hit_length_limit=choice.get("finish_reason") == "length",
    )


def openai_embedding_response(payload: JsonObject, *, expected_count: int) -> tuple[Embedding, ...]:
    """Convert and normalize an OpenAI-compatible embedding response.

    Args:
        payload: Decoded ``/embeddings`` response.
        expected_count: Number of requested input strings.

    Returns:
        One normalized embedding in input order for every input.

    Raises:
        ProviderResponseError: The provider omitted, duplicated, or malformed vectors.
    """
    data = require_array(payload.get("data"), "data")
    if len(data) != expected_count:
        raise OpenAICompatibleResponseError(
            f"embedding response count {len(data)} does not match request count {expected_count}"
        )
    ordered: list[Embedding | None] = [None] * expected_count
    for position, value in enumerate(data):
        item = require_object(value, f"data[{position}]")
        index_value = item.get("index", position)
        if not isinstance(index_value, int) or isinstance(index_value, bool):
            raise OpenAICompatibleResponseError(f"data[{position}].index must be an integer")
        if index_value < 0 or index_value >= expected_count or ordered[index_value] is not None:
            raise OpenAICompatibleResponseError(
                "embedding response indexes must be unique input indexes"
            )
        vector = require_array(item.get("embedding"), f"data[{position}].embedding")
        ordered[index_value] = Embedding(values=normalize_embedding_vector(vector))
    if any(item is None for item in ordered):
        raise OpenAICompatibleResponseError("embedding response omitted an input index")
    return tuple(cast("Embedding", item) for item in ordered)


def openai_embedding_response_raw(payload: JsonObject, *, expected_count: int) -> RawEmbeddingBatch:
    """Convert an OpenAI-compatible embedding response without renormalizing.

    The public embeddings surface returns the provider's exact vectors and
    bills the reported input tokens, so this parser preserves raw magnitudes
    and requires the ``usage.prompt_tokens`` count the normalized router-facing
    :func:`openai_embedding_response` discards.

    Args:
        payload: Decoded ``/embeddings`` response.
        expected_count: Number of requested input strings.

    Returns:
        Ordered raw embeddings with the provider's input-token usage.

    Raises:
        ProviderResponseError: The provider omitted, duplicated, or malformed
            vectors, or omitted the input-token usage the surface bills on.
    """
    data = require_array(payload.get("data"), "data")
    if len(data) != expected_count:
        raise OpenAICompatibleResponseError(
            f"embedding response count {len(data)} does not match request count {expected_count}"
        )
    ordered: list[RawEmbedding | None] = [None] * expected_count
    for position, value in enumerate(data):
        item = require_object(value, f"data[{position}]")
        index_value = item.get("index", position)
        if not isinstance(index_value, int) or isinstance(index_value, bool):
            raise OpenAICompatibleResponseError(f"data[{position}].index must be an integer")
        if index_value < 0 or index_value >= expected_count or ordered[index_value] is not None:
            raise OpenAICompatibleResponseError(
                "embedding response indexes must be unique input indexes"
            )
        vector = require_array(item.get("embedding"), f"data[{position}].embedding")
        ordered[index_value] = RawEmbedding(values=_finite_embedding_vector(vector))
    if any(item is None for item in ordered):
        raise OpenAICompatibleResponseError("embedding response omitted an input index")
    usage = require_object(payload.get("usage"), "usage")
    # The surface bills on this count, so an omitted prompt_tokens is a malformed
    # response, never the zero that require_integer folds an absent usage field to.
    prompt_tokens = usage.get("prompt_tokens")
    if not isinstance(prompt_tokens, int) or isinstance(prompt_tokens, bool) or prompt_tokens < 0:
        raise OpenAICompatibleResponseError("usage.prompt_tokens must be a non-negative integer")
    served_model = payload.get("model")
    return RawEmbeddingBatch(
        embeddings=tuple(cast("RawEmbedding", item) for item in ordered),
        prompt_tokens=prompt_tokens,
        served_model_id=served_model if isinstance(served_model, str) else None,
    )


class OpenAIEmbeddingMixin(ProviderHttpClient):
    """Adds the shared OpenAI-wire embeddings endpoint to one HTTP provider client."""

    supports_idempotency_key: ClassVar[bool] = True

    def _embedding_model_id(self) -> str:
        """Return the model id placed on the embeddings wire.

        The configured identity by default; a client whose provider spells the wire id
        differently from the catalog record (Vertex MaaS collapses a resource path onto
        ``<publisher>/<model>``) overrides this so both routes name the same model.
        """
        return self._model.model_id

    def embed(self, texts: Sequence[str]) -> tuple[Embedding, ...]:
        """Embed ordered text through the configured model without making empty requests.

        Args:
            texts: Ordered visible text values to embed.

        Returns:
            Unit-normalized embeddings in the input order, or an empty tuple for no texts.
        """
        if not texts:
            return ()
        response = self._post(
            "embeddings", openai_embedding_request(self._embedding_model_id(), texts)
        )
        return openai_embedding_response(response, expected_count=len(texts))

    def embed_raw(
        self,
        texts: Sequence[str],
        *,
        dimensions: int | None = None,
        encoding_format: Literal["float"] | None = None,
    ) -> RawEmbeddingBatch:
        """Embed ordered text and return raw vectors with input-token usage.

        The public ``/v1/embeddings`` surface serves the provider's exact
        vectors and bills input tokens, so this sibling of :meth:`embed` keeps
        raw magnitudes and the ``prompt_tokens`` count. ``base64`` re-emission
        belongs to the surface response builder, so this convenience wrapper
        parses numeric vectors only and does not accept ``encoding_format``
        other than ``float``.

        Args:
            texts: Ordered visible text values to embed; at least one.
            dimensions: Optional output dimensionality the caller requested.
            encoding_format: Optional wire encoding; only ``float`` is decoded here.

        Returns:
            Ordered raw embeddings with the provider's input-token usage.

        Raises:
            ValueError: No input text was supplied.
            ProviderResponseError: The provider response was malformed.
        """
        if not texts:
            raise ValueError("embed_raw requires at least one input text")
        response = self._post(
            "embeddings",
            openai_embedding_request(
                self._embedding_model_id(),
                texts,
                dimensions=dimensions,
                encoding_format=encoding_format,
            ),
        )
        return openai_embedding_response_raw(response, expected_count=len(texts))


class OpenAICompatibleClient(OpenAIEmbeddingMixin):
    """Calls one explicit OpenAI-compatible connection without cross-provider failover."""

    token_limit_key: ClassVar[ChatMaxTokensField] = "max_tokens"
    reasoning_wire_format: ClassVar[ReasoningWireFormat] = "reasoning_effort"

    def __init__(
        self,
        *,
        model: ModelSnapshot,
        api_key: str,
        base_url: str,
        transport: ProviderTransport | None = None,
        retry_policy: RetryPolicy = DEFAULT_RETRY_POLICY,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        supports_temperature: bool = True,
        supports_top_p: bool | None = None,
        supports_top_k: bool = False,
        supports_logprobs: bool = False,
        supports_frequency_penalty: bool = False,
        supports_presence_penalty: bool = False,
        supports_reasoning: bool = False,
        reasoning_effort: ReasoningEffort | None = None,
        chat_max_tokens_field: ChatMaxTokensField | None = None,
        sampling_requires_reasoning_none: bool = False,
        reasoning_output_exposed: bool = False,
        reasoning_content_native: bool = False,
        system_messages_leading_only: bool = False,
        supports_forced_tool_choice: bool | None = None,
        json_object_format: JsonObjectFormat = "json_object",
    ) -> None:
        """Create one compatible client with explicit model wire capabilities.

        ``reasoning_content_native`` declares that this origin returns the
        model's chain-of-thought in the standard ``reasoning_content`` field and
        accepts it back on assistant turns, so the rung is a preserved-thinking
        carrier route whatever its hostname (a self-hosted vLLM origin with a
        reasoning parser). Tencent's own origins carry that contract by
        recognition and need no declaration. The declaration decides the
        carrier route and exposure only; the ``prompt_cache_key`` node pin stays
        keyed on Tencent's hosts.

        ``system_messages_leading_only`` declares that this origin's chat
        template accepts a system message only as the very first message (the
        official Qwen3.6+ template raises ``System message must be at the
        beginning.`` for any other position, a second leading system turn
        included), so every other instruction turn is folded into user text
        before dispatch instead of 400ing the whole request.

        ``supports_forced_tool_choice = False`` declares that this origin
        refuses a ``required`` or named ``tool_choice``; the rung then declines
        a forced choice before dispatch (``None`` forces as requested).
        ``json_object_format`` is how it carries a JSON-object request.
        """
        super().__init__(
            model=model,
            api_key=api_key,
            base_url=base_url,
            transport=transport,
            retry_policy=retry_policy,
            timeout_seconds=timeout_seconds,
            reasoning_effort=reasoning_effort,
        )
        self._supports_temperature = supports_temperature
        self._supports_top_p = supports_temperature if supports_top_p is None else supports_top_p
        self._supports_top_k = supports_top_k
        self._supports_logprobs = supports_logprobs
        self._supports_frequency_penalty = supports_frequency_penalty
        self._supports_presence_penalty = supports_presence_penalty
        self._supports_reasoning = supports_reasoning
        self._token_limit_key: ChatMaxTokensField = chat_max_tokens_field or self.token_limit_key
        self._sampling_requires_reasoning_none = sampling_requires_reasoning_none
        self._reasoning_output_exposed = reasoning_output_exposed
        self._fireworks_reasoning_route_sha256 = (
            reasoning_content_route_sha256(model) if is_fireworks_base_url(self._base_url) else None
        )
        # A native ``reasoning_content`` origin returns the model's plaintext
        # reasoning and accepts it back; the gateway exposes it for display and
        # round-trips it through a domain-separated opaque carrier, so this rung
        # is both a carrier route and an exposed-plaintext route. Tencent's own
        # origins are recognized by host; any other origin declares the contract
        # per rung. Fireworks keeps its own carrier and wire flag, so the
        # declaration never doubles a Fireworks rung's route.
        self._reasoning_content_native = (
            is_hunyuan_base_url(self._base_url) or reasoning_content_native
        ) and self._fireworks_reasoning_route_sha256 is None
        self._hunyuan_reasoning_route_sha256 = (
            reasoning_content_route_sha256(model) if self._reasoning_content_native else None
        )
        # DeepSeek's own API enforces reasoning_content on every assistant
        # message of the current turn in thinking mode (400 otherwise); both the
        # streaming wire profile and the buffered request builder read this.
        self._deepseek_reasoning_history = is_deepseek_base_url(self._base_url)
        self._system_messages_leading_only = system_messages_leading_only
        self._refuses_forced_tool_choice = supports_forced_tool_choice is False
        self._json_object_format: JsonObjectFormat = json_object_format

    def gateway_wire_profile(self) -> GatewayWireProfile:
        """Return the Chat Completions wire profile for this connection."""
        return GatewayWireProfile(
            dialect="openai_compatible",
            url=f"{self._base_url}/{self._request_path(self._completion_path())}",
            embeddings_url=f"{self._base_url}/{self._request_path('embeddings')}",
            images_url=f"{self._base_url}/{self._request_path('images/generations')}",
            speech_url=f"{self._base_url}/{self._request_path('audio/speech')}",
            transcriptions_url=f"{self._base_url}/{self._request_path('audio/transcriptions')}",
            videos_url=xai_videos_url(self._base_url),
            headers=self._headers(),
            model_id=self._model.model_id,
            timeout_seconds=self._timeout_seconds,
            supports_temperature=self._supports_temperature,
            supports_top_p=self._supports_top_p,
            supports_top_k=self._supports_top_k,
            supports_logprobs=self._supports_logprobs,
            supports_frequency_penalty=self._supports_frequency_penalty,
            supports_presence_penalty=self._supports_presence_penalty,
            supports_reasoning=self._supports_reasoning,
            reasoning_wire_format=self.reasoning_wire_format,
            reasoning_effort=self._reasoning_effort,
            token_limit_key=self._token_limit_key,
            sampling_requires_reasoning_none=self._sampling_requires_reasoning_none,
            fireworks_reasoning_route_sha256=self._fireworks_reasoning_route_sha256,
            hunyuan_reasoning_route_sha256=self._hunyuan_reasoning_route_sha256,
            # Expose plaintext reasoning only when the rung explicitly declares
            # it AND resolves a reasoning-carrier route: an absent capability
            # fails closed and stays stripped even on the Hunyuan endpoint, so
            # exposure is per-rung, never per-endpoint.
            reasoning_output_exposed=(
                self._reasoning_output_exposed and self._hunyuan_reasoning_route_sha256 is not None
            ),
            # The DeepSeek rung replays caller plaintext and backfills the
            # field WITHOUT the exposure stamp: a house lane that fails every
            # agent loop by default is wrong, and the stamp only governs
            # output exposure.
            deepseek_reasoning_history=self._deepseek_reasoning_history,
            system_messages_leading_only=self._system_messages_leading_only,
            refuses_forced_tool_choice=self._refuses_forced_tool_choice,
            json_object_format=self._json_object_format,
            # Tencent's prefix cache is per node behind its load balancer;
            # prompt_cache_key pins a session to one node (verified live
            # 2026-09-05). The hint stays host-keyed: a rung declaring
            # ``reasoning_content_native`` says only that its origin speaks the
            # reasoning_content contract, and a strict compatible server that
            # does may still reject an unknown top-level field, so the
            # declaration never widens what is sent, BYOK or not.
            forwards_prompt_cache_key=is_hunyuan_base_url(self._base_url),
            forwards_prompt_cache_options=self._carries_prompt_cache_options(),
        )

    def _carries_prompt_cache_options(self) -> bool:
        """Whether this origin carries OpenAI's ``prompt_cache_options`` and breakpoints."""
        return openai_prompt_cache_origin(self._base_url)

    def _completion_path(self) -> str:
        """Return the shared Chat Completions route."""
        return "chat/completions"

    def _build_request(self, request: ModelRequest) -> JsonObject:
        """Convert one typed request into a Chat Completions payload."""
        return openai_compatible_request(
            self._model.model_id,
            request,
            token_limit_key=self._token_limit_key,
            supports_temperature=self._supports_temperature,
            supports_top_p=self._supports_top_p,
            supports_top_k=self._supports_top_k,
            supports_logprobs=self._supports_logprobs,
            supports_reasoning=self._supports_reasoning,
            reasoning_effort=self._reasoning_effort,
            reasoning_wire_format=self.reasoning_wire_format,
            sampling_requires_reasoning_none=self._sampling_requires_reasoning_none,
            deepseek_reasoning_history=self._deepseek_reasoning_history,
            system_messages_leading_only=self._system_messages_leading_only,
            json_object_format=self._json_object_format,
        )

    def _parse_response(self, payload: JsonObject, *, latency_seconds: float) -> ModelResponse:
        """Convert one Chat Completions payload into the shared response contract."""
        return openai_compatible_response(
            payload, configured_model=self._model, latency_seconds=latency_seconds
        )


class OpenRouterClient(OpenAICompatibleClient):
    """Calls one OpenRouter model with attribution headers and no failover chain."""

    default_headers: ClassVar[Mapping[str, str]] = {
        "HTTP-Referer": OPENROUTER_REFERER,
        "X-Title": OPENROUTER_TITLE,
    }
    reasoning_wire_format: ClassVar[ReasoningWireFormat] = "reasoning"

    def gateway_wire_profile(self) -> GatewayWireProfile:
        """Return the compatible profile with OpenRouter's sticky-routing hint on.

        OpenRouter load-balances one model across upstream providers and pins a
        conversation to the provider that served it only once a cache hit has
        been observed, keyed by ``session_id`` else the OpenAI-style
        ``prompt_cache_key`` (its documented fallback sticky key). Without the
        hint two identical prefixes can land on different providers or nodes,
        so the miss a caller sees is real and its metering is correct.
        Forwarding the tenant-namespaced key makes placement deterministic per
        conversation, and OpenRouter forwards provider-specific fields
        upstream, so a per-node pin such as Tencent's rides along.
        """
        return replace(
            super().gateway_wire_profile(),
            forwards_prompt_cache_key=True,
            forwards_cache_control=True,
        )


def _openai_message(
    message: ModelMessage, *, deepseek_reasoning_history: bool = False
) -> JsonObject:
    """Convert one EXP message while retaining assistant tool history.

    On DeepSeek's own origin every assistant message gains ``reasoning_content: ""``:
    the provider 400s a tools request when any assistant message of the current
    turn lacks the field and accepts an empty one everywhere (see
    ``openai_chat_message`` for the streaming twin of this rule).
    """
    if message.role == "tool":
        return {
            "role": "tool",
            "content": message.content or "",
            "tool_call_id": message.tool_call_id or "",
        }
    if message.role != "assistant":
        if message.assistant_action is not None:
            raise ValueError(f"{message.role} messages cannot carry assistant actions")
        if message.content is None:
            raise ValueError(f"{message.role} messages need text content")
        return {"role": message.role, "content": message.content}
    action = message.assistant_action
    content = message.content if message.content is not None else action.content if action else None
    payload: JsonObject = {"role": "assistant", "content": content or ""}
    if action is not None and action.tool_calls:
        payload["tool_calls"] = [
            {
                "id": call.call_id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments_json()},
            }
            for call in action.tool_calls
        ]
    if deepseek_reasoning_history:
        payload["reasoning_content"] = ""
    return payload


def parse_openai_wire_tool_call(
    value: object, index: int, *, hit_length_limit: bool = False
) -> ToolCall:
    """Parse one OpenAI-wire tool call without accepting malformed JSON arguments.

    Args:
        value: One decoded ``tool_calls`` array element.
        index: Zero-based array position used in error messages.
        hit_length_limit: Retained termination flag permits only EOF truncation classification.

    Returns:
        The typed tool call with its arguments decoded as a JSON object.

    Raises:
        ProviderResponseError: The call lacks identity fields or its arguments do not decode
            to a JSON object.
    """
    item = require_object(cast("JsonValue", value), f"tool_calls[{index}]")
    call_id = require_string(item.get("id"), f"tool_calls[{index}].id")
    function = require_object(item.get("function"), f"tool_calls[{index}].function")
    name = require_string(function.get("name"), f"tool_calls[{index}].function.name")
    raw_arguments = require_string(
        function.get("arguments"), f"tool_calls[{index}].function.arguments"
    )
    try:
        arguments = json.loads(raw_arguments, object_pairs_hook=reject_duplicate_json_keys)
    except json.JSONDecodeError as exc:
        if hit_length_limit and incomplete_json_object_prefix(raw_arguments):
            raise ProviderTruncatedResponseError(
                f"tool_calls[{index}].function.arguments ended inside JSON "
                "at the response length boundary"
            ) from exc
        raise OpenAICompatibleResponseError(
            f"tool_calls[{index}].function.arguments is not JSON"
        ) from exc
    except ValueError as exc:
        raise OpenAICompatibleResponseError(
            f"tool_calls[{index}].function.arguments contains duplicate JSON keys"
        ) from exc
    if not isinstance(arguments, dict):
        raise OpenAICompatibleResponseError(
            f"tool_calls[{index}].function.arguments must decode to an object"
        )
    return ToolCall(
        call_id=call_id,
        name=name,
        arguments=arguments,
        raw_arguments=raw_arguments,
    )


def _array_or_empty(message: JsonObject) -> list[JsonValue]:
    """Return optional tool calls as an array, rejecting every other wire shape."""
    value = message.get("tool_calls")
    if value is None:
        return []
    return require_array(value, "choices[0].message.tool_calls")


def _usage(payload: JsonObject, *, cache_writes_within_reads: bool) -> Usage | None:
    """Read optional OpenAI-compatible token usage without inventing absent measurements."""
    value = payload.get("usage")
    if value is None:
        return None
    usage = require_object(value, "usage")
    try:
        unknown = unreported_token_details(usage)
    except ValueError as error:
        raise OpenAICompatibleResponseError(str(error)) from error
    prompt_tokens = require_integer(usage.get("prompt_tokens"), "usage.prompt_tokens")
    completion_tokens = require_integer(usage.get("completion_tokens"), "usage.completion_tokens")

    def detail(group: str, field: str) -> int | None:
        """Preserve a reported token subset without treating omission as zero."""
        if field in unknown:
            return None
        raw = usage.get(group)
        if raw is None:
            return None
        value = require_object(raw, f"usage.{group}").get(field)
        return None if value is None else require_integer(value, f"usage.{group}.{field}")

    reasoning = detail("completion_tokens_details", "reasoning_tokens")
    raw_top_level = usage.get("reasoning_tokens")
    if raw_top_level is not None:
        # Azure AI Foundry's DeepSeek models report the same subset as a top-level
        # count, validated like the native mapper; the nested placement wins.
        top_level = require_integer(raw_top_level, "usage.reasoning_tokens")
        if reasoning is None and "reasoning_tokens" not in unknown:
            reasoning = top_level
    raw_total = usage.get("total_tokens")
    total = None if raw_total is None else require_integer(raw_total, "usage.total_tokens")
    try:
        completion_tokens = fold_openai_shaped_reasoning(
            prompt_tokens, completion_tokens, reasoning, total
        )
    except ValueError as error:
        raise OpenAICompatibleResponseError(str(error)) from error
    tier = payload.get("service_tier")
    cached = detail("prompt_tokens_details", "cached_tokens")
    written = detail("prompt_tokens_details", "cache_write_tokens")
    if (
        cache_writes_within_reads
        and cached is not None
        and written is not None
        and written <= cached
    ):
        # Match the native normalizer's disjoint contract. This provider's
        # authored write rate includes the read charge on the written tokens.
        cached -= written
    return Usage(
        input_tokens=prompt_tokens,
        output_tokens=completion_tokens,
        cached_input_tokens=cached,
        cache_write_input_tokens=written,
        cache_write_1h_input_tokens=detail("prompt_tokens_details", "cache_write_1h_tokens"),
        reasoning_tokens=reasoning,
        service_tier=None if tier is None else require_string(tier, "service_tier"),
    )


def _finite_embedding_vector(values: Sequence[JsonValue]) -> tuple[float, ...]:
    """Return one finite, non-empty vector from a provider response, unnormalized.

    Args:
        values: Numeric values in one provider-returned embedding vector.

    Returns:
        The provider's vector as finite floats in wire order.

    Raises:
        OpenAICompatibleResponseError: A value is nonnumeric or nonfinite, or the vector is empty.
    """
    vector: list[float] = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise OpenAICompatibleResponseError(f"embedding values[{index}] must be numeric")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise OpenAICompatibleResponseError(f"embedding values[{index}] must be finite")
        vector.append(numeric)
    if not vector:
        raise OpenAICompatibleResponseError("embedding vectors cannot be empty")
    return tuple(vector)


def normalize_embedding_vector(values: Sequence[JsonValue]) -> tuple[float, ...]:
    """Return one finite, non-zero unit vector from a provider response.

    Args:
        values: Numeric values in one provider-returned embedding vector.

    Returns:
        The same vector normalized to unit length.

    Raises:
        OpenAICompatibleResponseError: A value is nonnumeric, nonfinite, or the vector is zero.
    """
    vector = _finite_embedding_vector(values)
    norm = math.sqrt(sum(item * item for item in vector))
    if norm == 0:
        raise OpenAICompatibleResponseError("embedding vectors cannot have zero norm")
    return tuple(item / norm for item in vector)
