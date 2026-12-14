"""Native non-streaming OpenAI Responses conversion and model client."""

from __future__ import annotations

import json

from openai.types.responses import (
    Response,
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputRefusal,
    ResponseOutputText,
    ResponseReasoningItem,
    ResponseUsage,
)
from pydantic import ValidationError

from exp.common.core.artifacts import JsonObject, JsonValue
from exp.common.models import (
    AssistantAction,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelSnapshot,
    ReasoningEffort,
    ToolCall,
    Usage,
)
from exp.common.models.usage_observability import (
    fold_openai_shaped_reasoning,
    unreported_token_details,
)
from exp.runtime.models.providers.async_transport import AsyncJsonHttpTransport
from exp.runtime.models.providers.base import (
    DEFAULT_RETRY_POLICY,
    DEFAULT_TIMEOUT_SECONDS,
    GatewayWireProfile,
)
from exp.runtime.models.providers.errors import (
    ProviderRefusalError,
    ProviderRefusalSignal,
    ProviderResponseError,
    ProviderRetryableResponseError,
    require_integer,
    require_object,
)
from exp.runtime.models.providers.openai_compatible import OpenAIEmbeddingMixin
from exp.runtime.models.providers.prompt_cache_options import openai_prompt_cache_origin
from exp.runtime.models.providers.reasoning_compat import (
    openai_reasoning_effort,
    require_sampling_reasoning_compatibility,
)
from exp.runtime.models.providers.transport import JsonHttpTransport, RetryPolicy

OPENAI_BASE_URL = "https://api.openai.com/v1"


def openai_responses_request(
    model_id: str,
    request: ModelRequest,
    *,
    supports_temperature: bool = True,
    supports_top_p: bool | None = None,
    supports_top_k: bool = False,
    supports_logprobs: bool = False,
    supports_reasoning: bool = False,
    reasoning_effort: str | None = None,
    sampling_requires_reasoning_none: bool = False,
) -> JsonObject:
    """Convert one EXP request into OpenAI's native Responses API shape.

    Args:
        model_id: OpenAI model identifier.
        request: Typed EXP request.
        supports_temperature: Catalog declaration that the model accepts an explicit sampling
            temperature. Unsupported optional controls are omitted before dispatch.
        supports_top_p: Catalog declaration for nucleus sampling. ``None`` follows
            ``supports_temperature`` for older catalog records.
        supports_top_k: Whether this route accepts top-k sampling. Native OpenAI does not.
        supports_logprobs: Reserved route capability retained for contract parity. Responses
            logprob controls are currently ignored because the normalized gateway response
            cannot return provider logprob details.
        supports_reasoning: Catalog declaration that this exact model accepts the Responses
            ``reasoning`` object. Unsupported routes omit it before dispatch.
        reasoning_effort: Optional catalog-pinned reasoning-effort level sent verbatim.
        sampling_requires_reasoning_none: Whether sampling controls require disabling reasoning.

    Returns:
        Non-streaming Responses API JSON with provider-side storage disabled.

    Raises:
        ValueError: A message cannot be represented without losing tool linkage.
    """
    instructions: list[str] = []
    input_items: list[JsonObject] = []
    for message in request.messages:
        if message.role == "system":
            if message.content is None:
                raise ValueError("system messages need text content")
            instructions.append(message.content)
            continue
        input_items.extend(_responses_items_for_message(message))
    payload: JsonObject = {
        "model": model_id,
        "input": input_items,
        "store": False,
        "stream": False,
    }
    if instructions:
        payload["instructions"] = "\n\n".join(instructions)
    if request.tools:
        payload["tools"] = [
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
            }
            for tool in request.tools
        ]
    if request.tool_choice is not None:
        payload["tool_choice"] = (
            {"type": "function", "name": request.tool_choice.name}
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
    # Native OpenAI Responses has no top-k request field. Keep the shared
    # parameter in the signature so route capability plumbing stays uniform,
    # but never let a mistaken catalog flag put this extension on the wire.
    del supports_top_k
    # The public compatibility manifest accepts top_logprobs, but Responses
    # output normalization has no probability representation. Ignore it rather
    # than forwarding a request whose result the gateway cannot return.
    del supports_logprobs
    if supports_reasoning and effective_reasoning_effort is not None:
        payload["reasoning"] = {
            "effort": openai_reasoning_effort(model_id, effective_reasoning_effort)
        }
    if request.maximum_output_tokens is not None:
        payload["max_output_tokens"] = request.maximum_output_tokens
    if request.json_object_output:
        payload["text"] = {"format": {"type": "json_object"}}
    return payload


def openai_responses_response(
    payload: JsonObject,
    *,
    configured_model: ModelSnapshot,
    latency_seconds: float,
    twelve_hour_writes_requested: bool = False,
) -> ModelResponse:
    """Convert one completed native Responses response into a shared EXP response.

    Args:
        payload: Decoded completed OpenAI Responses payload.
        configured_model: Resolved catalog identity used for the request.
        latency_seconds: Observed duration of the successful request sequence.
        twelve_hour_writes_requested: Whether the request carried
            ``prompt_cache_options.ttl: "12h"``. Writes reported without their
            lifetime split then meter as 12-hour writes, as the native parser does.

    Returns:
        The typed assistant action, served model identity, and observed economics.

    Raises:
        ProviderRetryableResponseError: The completed output carries no text or tool call,
            typically because reasoning consumed the entire output budget.
        ProviderResponseError: The response status, output, tools, or usage is malformed.
    """
    try:
        parsed = Response.model_validate(payload)
    except ValidationError as exc:
        raise ProviderResponseError("OpenAI Responses payload is malformed") from exc
    status = parsed.status
    if status not in {None, "completed", "incomplete"}:
        raise ProviderResponseError(f"OpenAI response ended with status {status!r}")
    reason = parsed.incomplete_details.reason if parsed.incomplete_details else None
    if status == "incomplete" and reason != "max_output_tokens":
        raise ProviderResponseError(
            f"OpenAI response ended incompletely for unsupported reason {reason!r}"
        )
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    for index, item in enumerate(parsed.output):
        if isinstance(item, ResponseOutputMessage):
            for part in item.content:
                if isinstance(part, ResponseOutputText):
                    text_parts.append(part.text)
                elif isinstance(part, ResponseOutputRefusal):
                    raise ProviderRefusalError(
                        provider="openai",
                        signal=ProviderRefusalSignal.PROVIDER_REFUSAL,
                    )
                else:
                    raise ProviderResponseError(
                        f"OpenAI Responses output[{index}] has unsupported content type "
                        f"{type(part).__name__!r}"
                    )
        elif isinstance(item, ResponseFunctionToolCall):
            tool_calls.append(_tool_call(item, index))
        elif isinstance(item, ResponseReasoningItem):
            continue
        else:
            raise ProviderResponseError(
                f"OpenAI Responses output[{index}] has unsupported type {item.type!r}"
            )
    content = "".join(text_parts) if text_parts else None
    try:
        action = AssistantAction(content=content, tool_calls=tuple(tool_calls))
    except ValueError as exc:
        raise ProviderRetryableResponseError(
            "OpenAI Responses output has no text or tool call",
            hit_length_limit=status == "incomplete",
        ) from exc
    return ModelResponse.completed(
        output=action,
        configured_model=configured_model,
        served_model_id=parsed.model,
        usage=_usage(
            parsed.usage,
            raw=payload.get("usage"),
            service_tier=parsed.service_tier,
            twelve_hour_writes_requested=twelve_hour_writes_requested,
        ),
        latency_seconds=latency_seconds,
        hit_length_limit=status == "incomplete",
    )


class OpenAIClient(OpenAIEmbeddingMixin):
    """Calls direct OpenAI through its native Responses and embeddings endpoints."""

    def __init__(
        self,
        *,
        model: ModelSnapshot,
        api_key: str,
        base_url: str = OPENAI_BASE_URL,
        transport: AsyncJsonHttpTransport | JsonHttpTransport | None = None,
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
        sampling_requires_reasoning_none: bool = False,
    ) -> None:
        """Create a direct OpenAI client with one explicitly resolved credential.

        Args:
            model: Resolved catalog identity for every request.
            api_key: Non-empty provider credential.
            base_url: Provider endpoint root.
            transport: Optional injected JSON transport for deterministic tests.
            retry_policy: Bounded retry behavior for transient transport failures.
            timeout_seconds: Positive per-attempt timeout floor; completion attempts scale
                above it with the requested maximum output tokens.
            supports_temperature: Catalog declaration that the model accepts an explicit
                sampling temperature; ``False`` omits requested temperatures from payloads.
            supports_reasoning: Catalog declaration that the model accepts the Responses
                ``reasoning`` object.
            reasoning_effort: Optional catalog-pinned reasoning-effort level.
            sampling_requires_reasoning_none: Whether sampling controls require disabling
                reasoning.
            supports_frequency_penalty: Whether token frequency penalties can be forwarded.
            supports_logprobs: Whether token log probabilities may be requested.
            supports_presence_penalty: Whether token presence penalties can be forwarded.
            supports_top_k: Whether the upstream model accepts top-k sampling.
            supports_top_p: Whether the upstream model accepts nucleus sampling.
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
        self._sampling_requires_reasoning_none = sampling_requires_reasoning_none

    def gateway_wire_profile(self) -> GatewayWireProfile:
        """Return the native Responses wire profile for this connection."""
        return GatewayWireProfile(
            dialect="openai_responses",
            url=f"{self._base_url}/{self._request_path(self._completion_path())}",
            embeddings_url=f"{self._base_url}/{self._request_path('embeddings')}",
            images_url=f"{self._base_url}/{self._request_path('images/generations')}",
            openai_decisions_url=f"{self._base_url}/{self._request_path('decisions')}",
            speech_url=f"{self._base_url}/{self._request_path('audio/speech')}",
            transcriptions_url=f"{self._base_url}/{self._request_path('audio/transcriptions')}",
            headers=self._headers(),
            model_id=self._model.model_id,
            timeout_seconds=self._timeout_seconds,
            supports_temperature=self._supports_temperature,
            supports_top_p=self._supports_top_p,
            supports_top_k=self._supports_top_k,
            supports_logprobs=self._supports_logprobs,
            supports_responses_logprobs=self._supports_logprobs,
            supports_frequency_penalty=self._supports_frequency_penalty,
            supports_presence_penalty=self._supports_presence_penalty,
            supports_reasoning=self._supports_reasoning,
            reasoning_wire_format="openai_responses",
            reasoning_effort=self._reasoning_effort,
            sampling_requires_reasoning_none=self._sampling_requires_reasoning_none,
            # OpenAI documents prompt_cache_key as its prefix-cache routing hint.
            forwards_prompt_cache_key=True,
            # Responses prompt_cache_options.ttl (the 12-hour cache lifetime).
            forwards_prompt_cache_ttl=True,
            # prompt_cache_options.mode and prompt_cache_breakpoint, where the
            # origin documents or relays them (a Novita or custom Responses root
            # does not).
            forwards_prompt_cache_options=openai_prompt_cache_origin(self._base_url),
        )

    def _completion_path(self) -> str:
        """Return the native non-streaming Responses route."""
        return "responses"

    def _build_request(self, request: ModelRequest) -> JsonObject:
        """Convert one typed request into a native Responses payload."""
        return openai_responses_request(
            self._model.model_id,
            request,
            supports_temperature=self._supports_temperature,
            supports_top_p=self._supports_top_p,
            supports_top_k=self._supports_top_k,
            supports_logprobs=self._supports_logprobs,
            supports_reasoning=self._supports_reasoning,
            reasoning_effort=self._reasoning_effort,
            sampling_requires_reasoning_none=self._sampling_requires_reasoning_none,
        )

    def _parse_response(self, payload: JsonObject, *, latency_seconds: float) -> ModelResponse:
        """Convert one completed Responses payload into the shared response contract."""
        return openai_responses_response(
            payload, configured_model=self._model, latency_seconds=latency_seconds
        )


def _responses_items_for_message(message: ModelMessage) -> list[JsonObject]:
    """Convert one typed history message into its native Responses input items."""
    if message.role == "tool":
        return [
            {
                "type": "function_call_output",
                "call_id": message.tool_call_id or "",
                "output": message.content or "",
            }
        ]
    if message.role in {"user", "developer"}:
        if message.content is None:
            raise ValueError(f"{message.role} messages need text content")
        return [{"role": message.role, "content": message.content}]
    if message.role != "assistant":
        raise ValueError(f"unsupported Responses message role {message.role!r}")
    action = message.assistant_action
    text = message.content if message.content is not None else action.content if action else None
    items: list[JsonObject] = []
    if text is not None:
        items.append({"role": "assistant", "content": text})
    if action is not None:
        items.extend(
            {
                "type": "function_call",
                "call_id": call.call_id,
                "name": call.name,
                "arguments": call.arguments_json(),
            }
            for call in action.tool_calls
        )
    if not items:
        raise ValueError("assistant messages need text or a tool call")
    return items


def _tool_call(item: ResponseFunctionToolCall, index: int) -> ToolCall:
    """Map one typed native function call while validating object arguments."""
    try:
        arguments = json.loads(item.arguments)
    except json.JSONDecodeError as exc:
        raise ProviderResponseError(
            f"OpenAI Responses output[{index}].arguments is not JSON"
        ) from exc
    if not isinstance(arguments, dict):
        raise ProviderResponseError(
            f"OpenAI Responses output[{index}].arguments must decode to an object"
        )
    try:
        return ToolCall(
            call_id=item.call_id,
            name=item.name,
            arguments=arguments,
            raw_arguments=item.arguments,
        )
    except ValidationError as exc:
        raise ProviderResponseError(
            f"OpenAI Responses output[{index}] tool call is incomplete"
        ) from exc


def _usage(
    usage: ResponseUsage | None,
    *,
    raw: JsonValue,
    service_tier: str | None = None,
    twelve_hour_writes_requested: bool = False,
) -> Usage | None:
    """Map optional typed Responses usage without accepting negative token counts."""
    if usage is None:
        return None
    try:
        unknown = unreported_token_details(require_object(raw, "usage"), responses=True)
        input_extra = usage.input_tokens_details.model_extra or {}
        raw_hour = input_extra.get("cache_write_1h_tokens")
        hour = (
            None if raw_hour is None else require_integer(raw_hour, "OpenAI cache_write_1h_tokens")
        )
        half_day = _twelve_hour_writes(input_extra.get("cache_write_tokens_details"))
        if half_day is None and twelve_hour_writes_requested:
            # A 12-hour request whose writes arrive without the split bills every
            # write at 12 hours, never the cheaper default lifetime (the native
            # parser's resolve_twelve_hour_writes).
            half_day = usage.input_tokens_details.cache_write_tokens
        reasoning = (
            None if "reasoning_tokens" in unknown else usage.output_tokens_details.reasoning_tokens
        )
        return Usage(
            input_tokens=usage.input_tokens,
            output_tokens=fold_openai_shaped_reasoning(
                usage.input_tokens, usage.output_tokens, reasoning, usage.total_tokens
            ),
            cached_input_tokens=(
                None if "cached_tokens" in unknown else usage.input_tokens_details.cached_tokens
            ),
            cache_write_input_tokens=(
                None
                if "cache_write_tokens" in unknown
                else usage.input_tokens_details.cache_write_tokens
            ),
            cache_write_1h_input_tokens=(None if "cache_write_1h_tokens" in unknown else hour),
            cache_write_12h_input_tokens=(None if "cache_write_tokens" in unknown else half_day),
            reasoning_tokens=reasoning,
            service_tier=service_tier,
        )
    except ValueError as exc:
        raise ProviderResponseError(
            "OpenAI Responses usage values or observability are invalid"
        ) from exc


def _twelve_hour_writes(details: JsonValue | None) -> int | None:
    """Read OpenAI's 12-hour cache-write subset from ``cache_write_tokens_details``.

    OpenAI reports ``ttl_30m_tokens`` and ``ttl_12h_tokens`` on every Responses
    usage of a model that takes ``prompt_cache_options``; the two never overlap
    and sum to ``cache_write_tokens``. An absent object leaves the subset
    unreported (no 12-hour write was possible).

    Raises:
        ProviderResponseError: The details value is not an object.
        ValueError: The 12-hour count is not a non-negative integer.
    """
    if details is None:
        return None
    raw = require_object(details, "OpenAI cache_write_tokens_details").get("ttl_12h_tokens")
    return None if raw is None else require_integer(raw, "OpenAI ttl_12h_tokens")
