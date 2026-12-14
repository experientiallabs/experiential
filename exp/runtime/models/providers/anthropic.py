"""Native Anthropic Messages conversion and focused non-streaming client."""

from __future__ import annotations

from typing import Literal
from urllib.parse import urlsplit

from exp.common.core.artifacts import JsonObject
from exp.common.models import (
    AssistantAction,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelSnapshot,
    ReasoningEffort,
    ToolCall,
    ToolChoice,
    Usage,
)
from exp.common.models.known_models import known_model_metadata
from exp.runtime.gateway.contracts import GatewayRequest
from exp.runtime.gateway.json_object import JSON_OBJECT_SYSTEM_INSTRUCTION
from exp.runtime.models.providers.async_transport import AsyncJsonHttpTransport
from exp.runtime.models.providers.base import (
    DEFAULT_MAXIMUM_OUTPUT_TOKENS,
    DEFAULT_RETRY_POLICY,
    DEFAULT_TIMEOUT_SECONDS,
    GatewayWireProfile,
    ProviderHttpClient,
)
from exp.runtime.models.providers.errors import (
    ProviderCapabilityError,
    ProviderRefusalError,
    ProviderRefusalSignal,
    ProviderResponseError,
    require_array,
    require_integer,
    require_object,
    require_string,
)
from exp.runtime.models.providers.reasoning_compat import anthropic_reasoning_effort
from exp.runtime.models.providers.transport import JsonHttpTransport, RetryPolicy

ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"
ANTHROPIC_VERSION = "2023-06-01"


def anthropic_official_origin(url: str) -> bool:
    """Whether ``url`` is an endpoint on Anthropic's own Messages API.

    The ``anthropic_messages`` dialect also serves Azure AI Foundry Claude and
    connections with a custom base URL; this is the exact origin check that
    tells Anthropic's own API (where provider-only betas are known to exist)
    apart from those compatible hosts.

    Args:
        url: Full upstream endpoint URL of one wire profile.

    Returns:
        True only for an ``https`` URL on the official host and port whose
        path lies under :data:`ANTHROPIC_BASE_URL`.
    """
    official = urlsplit(ANTHROPIC_BASE_URL)
    candidate = urlsplit(url)
    return (
        candidate.scheme == official.scheme
        and candidate.username is None
        and candidate.password is None
        and candidate.hostname == official.hostname
        and candidate.port in (None, 443)
        and candidate.path.startswith(f"{official.path}/")
    )


def safeguards_for_upstream(url: str, request: GatewayRequest) -> GatewayRequest:
    """Drop Claude Code auto-mode ``safeguards`` unless ``url`` is Anthropic's own API.

    Only the official API is known to run the server-side review behind the
    ``dangerous-tool-use`` beta; a compatible host (Azure AI Foundry, a proxy
    origin) may refuse the unknown field or beta. The drop is silent, so that
    attempt answers like an ordinary turn and the caller reviews tool calls
    itself. Applied per attempt, so a failover onto such a rung is covered.

    Args:
        url: Full upstream endpoint URL of the rung about to be dispatched.
        request: Canonical request for that rung.

    Returns:
        ``request`` unchanged, or a copy with ``safeguards`` cleared.
    """
    if request.safeguards is None or anthropic_official_origin(url):
        return request
    return request.model_copy(update={"safeguards": None})


def anthropic_messages_request(
    model_id: str,
    request: ModelRequest,
    *,
    supports_temperature: bool = True,
    supports_top_p: bool = True,
    supports_top_k: bool = False,
    supports_reasoning: bool = False,
    reasoning_effort: str | None = None,
    supports_forced_tool_choice: bool | None = None,
) -> JsonObject:
    """Convert one EXP request into native Anthropic Messages JSON.

    Args:
        model_id: Anthropic model identifier.
        request: Typed EXP request.
        supports_forced_tool_choice: The catalog's declaration for this model; ``None`` is
            unknown and forces as requested. When false, a forced choice of the only offered
            tool is sent as ``auto`` with parallel calls disabled and an instruction naming the
            tool; callers keep validating that exactly one call of that tool came back.
        reasoning_effort: Requested reasoning level when supported by the model.
        supports_reasoning: Whether this model supports reasoning controls.
        supports_temperature: Whether the upstream request accepts temperature.
        supports_top_k: Whether the upstream model accepts top-k sampling.
        supports_top_p: Whether the upstream model accepts nucleus sampling.

    Returns:
        Native Messages payload preserving tool-use and tool-result blocks.

    Raises:
        ProviderCapabilityError: ``forced_tool_choice`` when the model cannot force a tool and
            more than one tool is offered, so ``auto`` would let it pick another one, or when
            the declaration is unset on a model the maintained records say rejects forcing.
        ValueError: A visible request message cannot be represented by the native protocol.
    """
    steered_tool = _unforceable_tool(model_id, request, supports_forced_tool_choice)
    system_parts: list[str] = []
    messages: list[JsonObject] = []
    for message in request.messages:
        if message.role in {"system", "developer"}:
            if message.content is None:
                raise ValueError("system messages need text content")
            system_parts.append(message.content)
            continue
        role, blocks = _anthropic_blocks(message)
        _append_anthropic_message(messages, role, blocks)
    if request.json_object_output:
        system_parts.append(JSON_OBJECT_SYSTEM_INSTRUCTION)
    if steered_tool is not None:
        system_parts.append(f"Respond only by calling the {steered_tool} tool.")
    payload: JsonObject = {
        "model": model_id,
        "messages": messages,
        "max_tokens": request.maximum_output_tokens or DEFAULT_MAXIMUM_OUTPUT_TOKENS,
    }
    if system_parts:
        payload["system"] = "\n\n".join(system_parts)
    if request.tools:
        tools: list[JsonObject] = []
        for tool in request.tools:
            translated: JsonObject = {"name": tool.name, "input_schema": tool.input_schema}
            # Anthropic rejects an explicit null description ("Input should
            # be a valid string"), so an absent description stays absent.
            if tool.description is not None:
                translated["description"] = tool.description
            tools.append(translated)
        payload["tools"] = tools
    if steered_tool is not None:
        payload["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}
    elif request.tool_choice is not None:
        payload["tool_choice"] = _anthropic_tool_choice(request.tool_choice)
    if request.temperature is not None and supports_temperature:
        payload["temperature"] = request.temperature
    if request.top_p is not None and supports_top_p:
        payload["top_p"] = request.top_p
    if request.top_k is not None and supports_top_k:
        payload["top_k"] = request.top_k
    effective_reasoning_effort = request.reasoning_effort or reasoning_effort
    if supports_reasoning and effective_reasoning_effort is not None:
        payload["thinking"] = {"type": "adaptive"}
        payload["output_config"] = {
            "effort": anthropic_reasoning_effort(model_id, effective_reasoning_effort)
        }
    return payload


def anthropic_messages_response(
    payload: JsonObject,
    *,
    configured_model: ModelSnapshot,
    latency_seconds: float,
) -> ModelResponse:
    """Convert native Anthropic content blocks without OpenAI-wire intermediates.

    Args:
        payload: Decoded completed Anthropic response.
        configured_model: Resolved catalog identity used for the request.
        latency_seconds: Observed duration of the successful request sequence.

    Returns:
        The typed assistant action, served model identity, and observed economics.

    Raises:
        ProviderResponseError: The completed response has malformed or unsupported content.
    """
    if payload.get("stop_reason") == "refusal":
        raise ProviderRefusalError(
            provider="anthropic",
            signal=ProviderRefusalSignal.PROVIDER_REFUSAL,
        )
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    for index, value in enumerate(require_array(payload.get("content"), "Anthropic content")):
        block = require_object(value, f"Anthropic content[{index}]")
        block_type = block.get("type")
        if block_type == "text":
            text = block.get("text")
            if not isinstance(text, str):
                raise ProviderResponseError(f"Anthropic content[{index}].text must be text")
            text_parts.append(text)
        elif block_type == "refusal":
            raise ProviderRefusalError(
                provider="anthropic",
                signal=ProviderRefusalSignal.PROVIDER_REFUSAL,
            )
        elif block_type == "tool_use":
            tool_calls.append(_anthropic_tool_call(block, index))
        elif block_type in {"thinking", "redacted_thinking"}:
            # Extended-thinking blocks are expected whenever the route pins a
            # reasoning effort. The typed client contract carries final
            # content and tool calls only, and thinking tokens are already a
            # priced subset of the reported output usage, so the blocks are
            # accepted and not surfaced here.
            continue
        else:
            raise ProviderResponseError(
                f"Anthropic content[{index}] has unsupported type {block_type!r}"
            )
    content = "".join(text_parts) if text_parts else None
    try:
        output = AssistantAction(content=content, tool_calls=tuple(tool_calls))
    except ValueError as exc:
        raise ProviderResponseError("Anthropic response has no text or tool call") from exc
    return ModelResponse.completed(
        output=output,
        configured_model=configured_model,
        served_model_id=payload.get("model"),
        usage=_anthropic_usage(payload),
        latency_seconds=latency_seconds,
        hit_length_limit=payload.get("stop_reason") == "max_tokens",
    )


class AnthropicClient(ProviderHttpClient):
    """Calls one Anthropic Messages model, which intentionally has no embedding method."""

    def __init__(
        self,
        *,
        model: ModelSnapshot,
        api_key: str,
        base_url: str = ANTHROPIC_BASE_URL,
        transport: AsyncJsonHttpTransport | JsonHttpTransport | None = None,
        retry_policy: RetryPolicy = DEFAULT_RETRY_POLICY,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        supports_temperature: bool = True,
        supports_top_p: bool = True,
        supports_top_k: bool = False,
        supports_logprobs: bool = False,
        supports_frequency_penalty: bool = False,
        supports_presence_penalty: bool = False,
        supports_reasoning: bool = False,
        reasoning_effort: ReasoningEffort | None = None,
        authorization_bearer: bool = False,
        inference_geo: Literal["us"] | None = None,
        serves_advisor_tool: bool = True,
        supports_forced_tool_choice: bool | None = None,
    ) -> None:
        """Create an Anthropic client with explicit generation capability gates.

        ``authorization_bearer`` sends the credential as ``Authorization: Bearer``
        instead of ``x-api-key``. Anthropic's own API uses ``x-api-key``; Azure AI
        Foundry serves the same native Messages API at ``{endpoint}/anthropic/v1``
        but authenticates with a Bearer token, so a Foundry-hosted Claude routes
        through this client with ``authorization_bearer=True``.
        ``serves_advisor_tool`` is false for an endpoint that serves the Messages
        wire without Anthropic's advisor tool (Azure AI Foundry).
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
        self._supports_top_p = supports_top_p
        self._supports_top_k = supports_top_k
        self._supports_logprobs = supports_logprobs
        self._supports_frequency_penalty = supports_frequency_penalty
        self._supports_presence_penalty = supports_presence_penalty
        self._supports_reasoning = supports_reasoning
        self._authorization_bearer = authorization_bearer
        self._inference_geo = inference_geo
        self._serves_advisor_tool = serves_advisor_tool
        self._supports_forced_tool_choice = supports_forced_tool_choice

    def _headers(self) -> dict[str, str]:
        """Build native Anthropic Messages headers with the connection's auth scheme."""
        auth = (
            {"Authorization": f"Bearer {self._api_key}"}
            if self._authorization_bearer
            else {"x-api-key": self._api_key}
        )
        return {
            **auth,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }

    def gateway_wire_profile(self) -> GatewayWireProfile:
        """Return the native Messages wire profile for this connection."""
        return GatewayWireProfile(
            dialect="anthropic_messages",
            inference_geo=self._inference_geo,
            url=f"{self._base_url}/{self._request_path(self._completion_path())}",
            headers=self._headers(),
            model_id=self._model.model_id,
            timeout_seconds=self._timeout_seconds,
            supports_temperature=self._supports_temperature,
            maximum_temperature=1.0,
            supports_top_p=self._supports_top_p,
            supports_top_k=self._supports_top_k,
            supports_logprobs=self._supports_logprobs,
            supports_frequency_penalty=self._supports_frequency_penalty,
            supports_presence_penalty=self._supports_presence_penalty,
            supports_reasoning=self._supports_reasoning,
            reasoning_wire_format="anthropic_adaptive",
            reasoning_effort=self._reasoning_effort,
            serves_advisor_tool=self._serves_advisor_tool,
        )

    def _completion_path(self) -> str:
        """Return the native Messages route."""
        return "messages"

    def _build_request(self, request: ModelRequest) -> JsonObject:
        """Convert one typed request into a native Messages payload."""
        payload = anthropic_messages_request(
            self._model.model_id,
            request,
            supports_temperature=self._supports_temperature,
            supports_top_p=self._supports_top_p,
            supports_top_k=self._supports_top_k,
            supports_reasoning=self._supports_reasoning,
            reasoning_effort=self._reasoning_effort,
            supports_forced_tool_choice=self._supports_forced_tool_choice,
        )

        if self._inference_geo is not None:
            payload["inference_geo"] = self._inference_geo
        return payload

    def _parse_response(self, payload: JsonObject, *, latency_seconds: float) -> ModelResponse:
        """Convert one completed Messages payload into the shared response contract."""
        return anthropic_messages_response(
            payload, configured_model=self._model, latency_seconds=latency_seconds
        )


def _anthropic_blocks(message: ModelMessage) -> tuple[str, list[JsonObject]]:
    """Map one EXP message to native role and content blocks."""
    if message.role == "tool":
        return (
            "user",
            [
                {
                    "type": "tool_result",
                    "tool_use_id": message.tool_call_id or "",
                    "content": message.content or "",
                }
            ],
        )
    if message.role == "user":
        if message.content is None:
            raise ValueError("user messages need text content")
        return "user", [{"type": "text", "text": message.content}]
    if message.role != "assistant":
        raise ValueError(f"unsupported Anthropic message role {message.role!r}")
    action = message.assistant_action
    text = message.content if message.content is not None else action.content if action else None
    blocks: list[JsonObject] = []
    # Anthropic rejects an empty text content block ("text content blocks must be
    # non-empty"), so an empty assistant string is dropped, not emitted. Clients
    # (e.g. OpenCode) routinely send content:"" on an assistant turn that carries
    # tool calls; the tool_use blocks below still stand on their own.
    if text:
        blocks.append({"type": "text", "text": text})
    if action is not None:
        blocks.extend(
            {
                "type": "tool_use",
                "id": call.call_id,
                "name": call.name,
                "input": call.arguments,
            }
            for call in action.tool_calls
        )
    if not blocks:
        raise ValueError("assistant messages need text or tool calls")
    return "assistant", blocks


def _append_anthropic_message(
    messages: list[JsonObject], role: str, blocks: list[JsonObject]
) -> None:
    """Append or merge consecutive native roles, which Anthropic forbids on the wire."""
    if messages and messages[-1].get("role") == role:
        existing = messages[-1].get("content")
        if isinstance(existing, list):
            existing.extend(blocks)
            return
        raise ValueError("Anthropic message content must remain an array")
    messages.append({"role": role, "content": blocks})


def _anthropic_tool_choice(
    choice: Literal["auto", "none", "required"] | ToolChoice,
) -> JsonObject:
    """Map the closed EXP tool-choice shape to native Anthropic semantics."""
    if choice == "auto":
        return {"type": "auto"}
    if choice == "none":
        return {"type": "none"}
    if choice == "required":
        return {"type": "any"}
    if isinstance(choice, ToolChoice):
        return {"type": "tool", "name": choice.name}
    raise ValueError("unsupported Anthropic tool choice")


def _unforceable_tool(
    model_id: str, request: ModelRequest, supports_forced_tool_choice: bool | None
) -> str | None:
    """Return the tool a forced choice must be steered to on a model that cannot force one.

    ``ModelRequest`` already guarantees a forced choice names one of the offered tools. The
    catalog decides; the maintained record is consulted only to refuse an undeclared model
    that is known to answer a forced choice with a 400, never to change the request.

    Raises:
        ProviderCapabilityError: ``auto`` would leave the model another tool to pick, or the
            catalog leaves the declaration unset on a model known to reject a forced choice.
    """
    if request.tool_choice in (None, "auto", "none") or supports_forced_tool_choice:
        return None
    if supports_forced_tool_choice is None:
        known = known_model_metadata("anthropic", model_id)
        if known is None or known.supports_forced_tool_choice is not False:
            return None
        raise ProviderCapabilityError(
            capability="forced_tool_choice",
            detail=(
                f"{model_id} rejects a forced tool_choice; declare "
                "supports_forced_tool_choice = false in this alias's catalog capabilities, "
                "or re-sync the catalog, so requests use auto with the single tool"
            ),
        )
    if len(request.tools) != 1:
        raise ProviderCapabilityError(capability="forced_tool_choice")
    return request.tools[0].name


def _anthropic_tool_call(block: JsonObject, index: int) -> ToolCall:
    """Validate one native Anthropic tool-use block."""
    call_id = require_string(block.get("id"), f"Anthropic content[{index}].id")
    name = require_string(block.get("name"), f"Anthropic content[{index}].name")
    arguments = block.get("input")
    if not isinstance(arguments, dict):
        raise ProviderResponseError(f"Anthropic content[{index}].input must be an object")
    return ToolCall(call_id=call_id, name=name, arguments=arguments)


def _anthropic_usage(payload: JsonObject) -> Usage | None:
    """Normalize Anthropic's separate cache counters into shared Usage semantics."""
    raw = payload.get("usage")
    if raw is None:
        return None
    usage = require_object(raw, "Anthropic usage")
    input_tokens = require_integer(usage.get("input_tokens"), "Anthropic usage.input_tokens")
    cache_read = require_integer(
        usage.get("cache_read_input_tokens"), "Anthropic usage.cache_read_input_tokens"
    )
    cache_write = require_integer(
        usage.get("cache_creation_input_tokens"), "Anthropic usage.cache_creation_input_tokens"
    )
    hour = _anthropic_write_hour_subset(usage, total=cache_write)
    return Usage(
        input_tokens=input_tokens + cache_read + cache_write,
        output_tokens=require_integer(usage.get("output_tokens"), "Anthropic usage.output_tokens"),
        cached_input_tokens=cache_read,
        cache_write_input_tokens=cache_write,
        cache_write_1h_input_tokens=hour,
    )


def _anthropic_write_hour_subset(usage: JsonObject, *, total: int) -> int | None:
    """Preserve only a complete, consistent TTL split, matching the native normalizer.

    Missing or partial evidence remains unknown. Every present count is validated
    even when its counterpart is absent, so malformed partial usage cannot hide.

    Raises:
        ProviderResponseError: A TTL count is malformed or contradicts the write total.
    """
    raw = usage.get("cache_creation")
    if raw is None:
        return None
    details = require_object(raw, "Anthropic usage.cache_creation")
    counts = tuple(
        None
        if details.get(key) is None
        else require_integer(details[key], f"Anthropic usage.cache_creation.{key}")
        for key in ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")
    )
    if any(count is not None and (count > total or count > 2**63 - 1) for count in counts):
        raise ProviderResponseError("Anthropic usage.cache_creation TTL count exceeds total")
    five, hour = counts
    if five is None or hour is None:
        return None
    if five + hour > 2**63 - 1 or five + hour != total:
        raise ProviderResponseError("Anthropic usage.cache_creation TTL counts differ from total")
    return hour
