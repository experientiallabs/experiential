"""Canonical model identities, actions, usage, and economics."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from enum import StrEnum
from operator import not_
from typing import Final, Literal

from pydantic import (
    Field,
    JsonValue,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from exp.common.core.artifacts import ArtifactId, ContractModel, JsonObject, Sha256, sha256_json
from exp.common.models.content import (
    AudioContentPart,
    DocumentContentPart,
    ImageContentPart,
    MessageContentPart,
    VideoContentPart,
)
from exp.common.tasks import ToolSchema

ModelAlias = ArtifactId
_JSON_OBJECT_ADAPTER = TypeAdapter(JsonObject)
_RAW_ARGUMENTS_PARSED = "_exp_raw_arguments_parsed"
"""Private instance key holding ``(raw text object, its parsed object)`` once proved."""


def _parsed_raw_arguments(call: ContractModel, raw: str) -> JsonObject:
    """Parse ``raw`` tool arguments, decoding each raw text object once per call.

    Pydantic re-runs a model's ``after`` validators every time an existing call
    is placed in another model's field (a message, then a request), which parsed
    the same raw JSON again at each level on the request path. The call
    remembers the parse of the very string object it proved, outside its fields
    (so equality, hashing and serialization never see it); the comparison with
    ``arguments`` still runs on every pass, so nothing it refuses changes.

    Raises:
        ValueError: ``raw`` is not one JSON object.
    """
    memo = call.__dict__.get(_RAW_ARGUMENTS_PARSED)
    if memo is not None and memo[0] is raw:
        return memo[1]
    try:
        parsed = _JSON_OBJECT_ADAPTER.validate_json(raw)
    except ValidationError as exc:
        raise ValueError("raw tool arguments must encode one JSON object") from exc
    call.__dict__[_RAW_ARGUMENTS_PARSED] = (raw, parsed)
    return parsed


ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "ultra", "max"]
ChatMaxTokensField = Literal["max_tokens", "max_completion_tokens"]
CachePointPosition = Literal[
    "system", "tools", "user_text", "user_media", "tool_result", "assistant"
]
"""Where a Bedrock Converse ``cachePoint`` block may sit.

``system``: after a system text block. ``tools``: after a tool definition in
``toolConfig.tools``. ``user_text``: after a text block in a user turn.
``user_media``: after an image or document block in a user turn.
``tool_result``: after a ``toolResult`` block. ``assistant``: anywhere in an
assistant turn.
"""
ToolArgumentsTreatment = Literal[
    "double_encoded_json", "truncated_json", "non_object_json", "invalid_json"
]
"""How a replayed call's ``arguments`` object stands in for raw text that encodes no object.

``double_encoded_json``: the text is a JSON string whose value encodes the object.
``truncated_json``: the text is a cut-off object prefix, closed without inventing content.
``non_object_json``: the text is a JSON value that is not an object, kept verbatim in a wrapper.
``invalid_json``: the text is not JSON at all, kept verbatim in a wrapper.
"""

MAXIMUM_TOOL_CALL_ID_CHARACTERS: Final = 65_536
"""Bound opaque tool identifiers, including provider-carried reasoning signatures."""

MAXIMUM_THOUGHT_SIGNATURE_CHARACTERS: Final = 1_048_576
"""Bound one Gemini thought signature, matching the gateway's 1 MiB evidence bound."""

DEFAULT_REASONING_EFFORT: Final[ReasoningEffort] = "medium"
"""Reasoning effort pinned by default for models known to accept the parameter.

OpenAI documents ``medium`` as the balanced default effort and recommends lowering effort for
latency- and throughput-sensitive workloads, so provider setup pins ``medium`` on every
reasoning-capable model unless the user picks a different effort for that entry. Every request
through the resolved client, serving and optimization alike, uses the entry's pinned effort;
models without a pinned effort never receive the parameter.
"""


class BillingSource(StrEnum):
    """Credential owner responsible for one provider-backed model operation."""

    HOST_MANAGED = "host_managed"
    CUSTOMER_MANAGED = "customer_managed"


class ModelSnapshot(ContractModel):
    """Resolved model identity captured at an immutable artifact boundary.

    The connection digest identifies the normalized, secret-free provider endpoint used for the
    model. It never carries a credential value or credential reference.
    """

    provider: str = Field(min_length=1, max_length=128)
    model_id: str = Field(min_length=1, max_length=512)
    revision: str | None = Field(default=None, max_length=256)
    billing_source: BillingSource
    capabilities_sha256: Sha256
    connection_sha256: Sha256


class RoutedCandidateSnapshot(ContractModel):
    """A stable local alias paired with the model identity used at evaluation time."""

    alias: ModelAlias
    model: ModelSnapshot


class Usage(ContractModel):
    """Provider-neutral token accounting for one operation.

    Cache-read and cache-write counts are subsets of ``input_tokens`` when present. They never
    replace the total input count and must not be added a second time by callers.
    ``output_tokens`` is total generated usage, including provider-reported reasoning tokens;
    reasoning is a subset and must not be added again.

    Attributes:
        input_tokens: Total observed input, including cache-read and cache-write subsets.
        output_tokens: Total observed generated tokens, including reasoning.
        cached_input_tokens: Observed read subset, or None when unreported.
        cache_write_input_tokens: Observed write subset, or None when unreported.
        cache_write_1h_input_tokens: Observed one-hour portion of writes; zero and None differ.
        cache_write_12h_input_tokens: Observed OpenAI 12-hour portion of writes, disjoint
            from the one-hour portion; None when the provider reported no lifetime split.
        reasoning_tokens: Observed reasoning portion of output, or None when unreported.
        service_tier: Explicitly returned processing tier; None uses the ordinary request basis.
    """

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cached_input_tokens: int | None = Field(default=None, ge=0)
    cache_write_input_tokens: int | None = Field(default=None, ge=0)
    cache_write_1h_input_tokens: int | None = Field(
        default=None, ge=0, exclude_if=lambda value: value is None
    )
    cache_write_12h_input_tokens: int | None = Field(
        default=None, ge=0, exclude_if=lambda value: value is None
    )
    reasoning_tokens: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    service_tier: str | None = Field(
        default=None, min_length=1, max_length=64, exclude_if=lambda value: value is None
    )


class NumericMeasurement(ContractModel):
    """A numeric value with explicit observed versus estimated provenance."""

    value: float
    provenance: Literal["observed", "estimated"]

    @field_validator("value")
    @classmethod
    def _require_finite_value(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("numeric measurements must be finite")
        return value


class OperationEconomics(ContractModel):
    """Usage, cost, and latency observed for one isolated operation.

    Attributes:
        provider_attempts: Observed dispatch attempts, or None when not reported.
        unbilled_attempts: Trusted pre-dispatch refusals included in provider_attempts. Zero is
            omitted from serialized evidence to preserve artifacts without admission retries.
        usage: Successful-response token accounting, when available.
        cost_usd: Observed or conservatively estimated provider charge.
        latency_seconds: Observed or estimated operation duration.
    """

    provider_attempts: int | None = Field(default=None, ge=1)
    unbilled_attempts: int = Field(default=0, ge=0, exclude_if=lambda value: value == 0)
    usage: Usage | None = None
    cost_usd: NumericMeasurement | None = None
    latency_seconds: NumericMeasurement | None = None

    @model_validator(mode="after")
    def validate_unbilled_attempts(self) -> OperationEconomics:
        """Require a complete observed attempt count before releasing known unpaid retries."""
        if self.unbilled_attempts and (
            self.provider_attempts is None or self.unbilled_attempts > self.provider_attempts
        ):
            raise ValueError("unbilled attempts require a matching observed total attempt count")
        return self


def combine_economics(
    records: Sequence[OperationEconomics],
    *,
    require_complete_usage: bool = True,
) -> OperationEconomics:
    """Aggregate per-operation economics without representing a partial total as complete.

    Args:
        records: Economics observed for each aggregated operation.
        require_complete_usage: When ``True``, report usage only if every record carries it.
            When ``False``, sum the records that report usage and omit usage only when all
            records lack it.

    Returns:
        One economics value. Cost and latency are summed only when every record exposes that
        measurement, preserving a clear unknown rather than a partial sum.
    """
    if not records:
        return OperationEconomics()
    usages = tuple(record.usage for record in records)
    present = tuple(item for item in usages if item is not None)
    usage: Usage | None = None
    if present and (not require_complete_usage or len(present) == len(usages)):
        usage = _sum_usage(present)
    return OperationEconomics(
        usage=usage,
        cost_usd=_sum_measurements(tuple(record.cost_usd for record in records)),
        latency_seconds=_sum_measurements(tuple(record.latency_seconds for record in records)),
    )


def _sum_usage(values: Sequence[Usage]) -> Usage:
    """Sum provider token usage without manufacturing missing cache counts.

    Args:
        values: Usage records reported by the aggregated operations.

    Returns:
        Summed input and output tokens, with cached and cache-write input tokens
        summed only when every record reports them.
    """
    cached = tuple(value.cached_input_tokens for value in values)
    cached_total: int | None = None
    if all(item is not None for item in cached):
        cached_total = sum(item for item in cached if item is not None)
    written = tuple(value.cache_write_input_tokens for value in values)
    written_total: int | None = None
    if all(item is not None for item in written):
        written_total = sum(item for item in written if item is not None)
    return Usage(
        input_tokens=sum(value.input_tokens for value in values),
        output_tokens=sum(value.output_tokens for value in values),
        cached_input_tokens=cached_total,
        cache_write_input_tokens=written_total,
        cache_write_1h_input_tokens=_sum_optional_counts(
            tuple(value.cache_write_1h_input_tokens for value in values)
        ),
        cache_write_12h_input_tokens=_sum_optional_counts(
            tuple(value.cache_write_12h_input_tokens for value in values)
        ),
        reasoning_tokens=_sum_optional_counts(tuple(value.reasoning_tokens for value in values)),
        service_tier=(
            values[0].service_tier
            if all(value.service_tier == values[0].service_tier for value in values)
            else None
        ),
    )


def _sum_optional_counts(values: Sequence[int | None]) -> int | None:
    """Sum one observed subset only when every constituent reports it."""
    return (
        sum(value for value in values if value is not None)
        if all(value is not None for value in values)
        else None
    )


def _sum_measurements(
    values: Sequence[NumericMeasurement | None],
) -> NumericMeasurement | None:
    """Sum a measurement series while retaining its weakest provenance.

    Args:
        values: Optional measurements from each aggregated operation.

    Returns:
        The summed measurement, or ``None`` when any operation omitted it.
    """
    present: list[NumericMeasurement] = []
    for value in values:
        if value is None:
            return None
        present.append(value)
    return NumericMeasurement(
        value=sum(item.value for item in present),
        provenance=(
            "observed" if all(item.provenance == "observed" for item in present) else "estimated"
        ),
    )


class ToolCall(ContractModel):
    """One complete tool invocation emitted by an assistant.

    ``arguments`` retains the existing parsed-object contract used by environments and
    optimization artifacts. The excluded replay fields preserve the provider's exact arguments,
    item identity, and output position for immediate protocol replay. They remain absent from
    immutable artifacts but join gateway idempotency identity explicitly.

    Attributes:
        provider_anthropic_caller: Anthropic Messages ``caller`` attribution on a replayed
            ``tool_use`` block (``{"type": "direct"}`` or a code execution caller with its
            ``tool_id``), which Messages clients echo in history. Kept apart from
            ``provider_caller`` because the vocabularies differ: this one re-emits verbatim only
            on the Anthropic Messages wire and drops with disclosure elsewhere. Excluded from
            serialization like the other replay fields; joins gateway replay identity explicitly.
        call_id_minted: Whether the gateway minted ``call_id`` because the caller's wire carried
            none (a Google generateContent ``functionCall`` may omit its ``id``). Default false;
            excluded from serialization; a minted id is never echoed to a provider as the caller's.
    """

    call_id: str = Field(min_length=1, max_length=MAXIMUM_TOOL_CALL_ID_CHARACTERS)
    name: str = Field(min_length=1, max_length=256)
    arguments: JsonObject = Field(default_factory=dict)
    raw_arguments: str | None = Field(
        default=None,
        max_length=4_000_000,
        exclude=True,
    )
    arguments_treatment: ToolArgumentsTreatment | None = Field(default=None, exclude=True)
    """Set when ``raw_arguments`` is a replayed call's exact text that encodes no JSON object.

    Agent sessions replay calls the model itself emitted malformed or cut off
    at ``max_tokens``; OpenAI's own API treats such text as opaque. The raw
    text then stays verbatim for wires that take it, and ``arguments`` is the
    faithful object stand-in every object wire receives (see
    ``exp.runtime.models.providers.history_tool_arguments``). Excluded from
    serialization like the other replay fields.
    """
    cache_control: JsonObject | None = Field(default=None, exclude=True)
    """Validated caller prompt-caching hint attached to this tool call.

    OpenAI-compatible callers (the @ai-sdk stack) attach an Anthropic-style
    ephemeral ``cache_control`` to a message's last content part, which lands
    inside the ``tool_calls`` entry when that part is a tool call. The hint
    forwards onto the native Anthropic ``tool_use`` block and is a no-op on
    other wires. Like ``raw_arguments``, it is excluded from serialization so
    a cache hint can never affect immutable artifacts or request digests.
    """
    provider_item_id: str | None = Field(default=None, min_length=1, max_length=256, exclude=True)
    provider_output_index: int | None = Field(default=None, ge=0, exclude=True)
    provider_status: Literal["in_progress", "completed", "incomplete"] | None = Field(
        default=None,
        exclude=True,
    )
    provider_namespace: str | None = Field(
        default=None,
        min_length=1,
        max_length=256,
        exclude=True,
    )
    """Nested tool tree (OpenAI Responses ``namespace``) that declared this call.

    Set when a Responses caller replays a ``function_call`` item carrying
    ``namespace``, or when the provider emits one; the field must round-trip
    verbatim because the provider rejects a namespaced call replayed without
    it. The tree itself is declared through ``GatewayProviderNativeTool``
    ``namespace`` entries; this is the per-item linkage back to it. Excluded
    from serialization like the other replay fields, and joins gateway replay
    identity explicitly.
    """
    provider_caller: JsonObject | None = Field(default=None, exclude=True)
    custom: bool = Field(default=False, exclude=True)
    """Whether this call targets a freeform OpenAI Responses ``custom`` tool.

    Set when a Codex ``custom`` tool declaration was translated to a function
    tool for a foreign wire; the Responses response inverts it back to a
    ``custom_tool_call`` whose ``input`` is the freeform text. Excluded from
    serialization like the other replay carriers; it rides on the live
    response only and never on an immutable artifact."""
    """Opaque SDK 3.0 ``caller`` attribution on a Responses tool-call item.

    Programmatic tool calling attributes a ``function_call`` or
    ``custom_tool_call`` to the program that invoked it (for example
    ``{"type": "program", "id": ...}``). The object's internal shape is an
    evolving provider surface, so it is validated only as an object and
    round-trips verbatim like ``provider_namespace``: set when a Responses
    caller replays an item carrying ``caller`` or when the provider emits
    one. Excluded from serialization like the other replay fields, and joins
    gateway replay identity explicitly.
    """
    provider_anthropic_caller: JsonObject | None = Field(default=None, exclude=True)
    call_id_minted: bool = Field(default=False, exclude=True)
    provider_thought_signature: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAXIMUM_THOUGHT_SIGNATURE_CHARACTERS,
        exclude=True,
    )
    """Gemini's opaque ``thoughtSignature`` for this call.

    Gemini signs a function call (the first one of a parallel batch) and
    expects the signature back with that call on the next turn; without it,
    the replayed call carries Google's documented placeholder, which Google
    warns may degrade reasoning. Chat and Responses callers round-trip it as
    ``extra_content.google.thought_signature``, the shape Google's own
    OpenAI-compatible endpoint uses; a Chat tool call also accepts it as a
    top-level ``thought_signature``. Only the Gemini and Vertex wires read it;
    every other wire ignores it (a Chat route with no such rung discloses it).
    Excluded from serialization like the other replay fields, and joins
    gateway replay identity explicitly.
    """

    @model_validator(mode="after")
    def _require_matching_raw_arguments(self) -> ToolCall:
        """Require retained raw JSON to decode to the existing parsed object.

        Returns:
            The validated tool call.

        Raises:
            ValueError: Untreated raw arguments are invalid JSON, not an object, or change the
                parsed value, or a treatment names no raw text.
        """
        if self.arguments_treatment is not None:
            # The raw text deliberately encodes no object; ``arguments`` is
            # the decoder's stand-in for it, so the two cannot match.
            if self.raw_arguments is None:
                raise ValueError(
                    "a tool arguments treatment requires the raw text it stands in for"
                )
        elif self.raw_arguments is not None:
            parsed = _parsed_raw_arguments(self, self.raw_arguments)
            if parsed != self.arguments:
                raise ValueError("raw tool arguments must match parsed tool arguments")
        if self.provider_item_id is not None and self.provider_output_index is None:
            raise ValueError("provider tool-call item identity requires retained output order")
        if self.provider_status is not None and self.provider_output_index is None:
            raise ValueError("provider tool-call status requires retained output order")
        return self

    def arguments_json(self, *, sort_keys: bool = False, compact: bool = False) -> str:
        """Return provider-order raw JSON or encode the parsed object for one caller.

        Args:
            sort_keys: Whether fallback encoding sorts object keys.
            compact: Whether fallback encoding omits insignificant separators.

        Returns:
            Exact retained JSON when present and no canonicalization was requested. Otherwise,
            encoded parsed arguments honoring the requested canonicalization options.
        """
        if self.raw_arguments is not None and not sort_keys and not compact:
            return self.raw_arguments
        separators = (",", ":") if compact else None
        return json.dumps(self.arguments, sort_keys=sort_keys, separators=separators)


class AssistantAction(ContractModel):
    """One complete assistant output, including zero or more tool calls."""

    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()

    @model_validator(mode="after")
    def _require_content_or_tool_call(self) -> AssistantAction:
        if self.content is None and not self.tool_calls:
            raise ValueError("an assistant action needs content or at least one tool call")
        return self


class ModelMessage(ContractModel):
    """One request-visible message exchanged with a model.

    Attributes:
        role: Required system, developer, user, assistant, or tool author role.
        content: Optional visible text; required unless an assistant action is supplied.
        tool_call_id: Optional tool-result linkage, allowed only for tool messages.
        assistant_action: Optional structured output, allowed only for assistant messages.
        content_parts: Ordered text/media content, empty by default and excluded from serialization.
            Text parts concatenate to content; supported providers retain the exact interleaving.
    """

    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | None = None
    tool_call_id: str | None = None
    assistant_action: AssistantAction | None = None
    content_parts: tuple[MessageContentPart, ...] = Field(default=(), exclude=True)

    @model_validator(mode="after")
    def _require_message_payload(self) -> ModelMessage:
        if self.content is None and self.assistant_action is None:
            raise ValueError("a model message needs text or an assistant action")
        if self.role != "tool" and self.tool_call_id is not None:
            raise ValueError("tool_call_id is valid only for tool messages")
        if self.role != "assistant" and self.assistant_action is not None:
            raise ValueError("assistant_action is valid only for assistant messages")
        if self.role == "tool" and self.tool_call_id is None:
            raise ValueError("tool messages require tool_call_id")
        if self.content_parts:
            # Tool results carry screenshots too (Bedrock toolResult image
            # blocks); the Gemini and Bedrock wires build from this contract.
            if self.role not in ("user", "tool", "assistant"):
                raise ValueError(
                    "content parts are valid only for user, tool, and assistant messages"
                )
            if self.role in ("tool", "assistant") and any(
                part.kind not in ("text", "image") for part in self.content_parts
            ):
                raise ValueError(f"{self.role} messages carry only text and image parts")
            texts = [part.text for part in self.content_parts if part.kind == "text"]
            if (self.content or "") != "".join(texts):
                raise ValueError("content parts must flatten to the message content")
        return self

    @property
    def images(self) -> tuple[ImageContentPart, ...]:
        """Return this message's image parts in caller order."""
        return tuple(part for part in self.content_parts if part.kind == "image")

    @property
    def videos(self) -> tuple[VideoContentPart, ...]:
        """Return this message's video parts in caller order."""
        return tuple(part for part in self.content_parts if part.kind == "video")

    @property
    def audios(self) -> tuple[AudioContentPart, ...]:
        """Return this message's audio parts in caller order."""
        return tuple(part for part in self.content_parts if part.kind == "audio")

    @property
    def documents(self) -> tuple[DocumentContentPart, ...]:
        """Return this message's document parts in caller order."""
        return tuple(part for part in self.content_parts if part.kind == "document")


class ModelFinishReason(StrEnum):
    """Terminal condition reported by a non-streaming provider completion."""

    COMPLETED = "completed"
    LENGTH = "length"


class ModelResponse(ContractModel):
    """A completed model response with resolved identity and operation accounting."""

    output: AssistantAction
    model: ModelSnapshot
    economics: OperationEconomics
    finish_reason: ModelFinishReason = ModelFinishReason.COMPLETED

    @classmethod
    def completed(
        cls,
        *,
        output: AssistantAction,
        configured_model: ModelSnapshot,
        served_model_id: JsonValue | None,
        usage: Usage | None,
        latency_seconds: float,
        hit_length_limit: bool = False,
    ) -> ModelResponse:
        """Build the shared completed-response shape every provider returns.

        Args:
            output: Typed assistant action parsed from the provider payload.
            configured_model: Resolved catalog identity used for the request.
            served_model_id: Provider-reported model identifier, preferred over the
                configured identity when it is a non-empty string.
            usage: Provider-reported token accounting, when present.
            latency_seconds: Observed duration of the successful request sequence.
            hit_length_limit: Whether the provider stopped at its output-token limit.

        Returns:
            A completed response with observed latency and the served model identity.
        """
        model = (
            configured_model.model_copy(update={"model_id": served_model_id})
            if isinstance(served_model_id, str) and served_model_id
            else configured_model
        )
        return cls(
            output=output,
            model=model,
            economics=OperationEconomics(
                usage=usage,
                latency_seconds=NumericMeasurement(value=latency_seconds, provenance="observed"),
            ),
            finish_reason=(
                ModelFinishReason.LENGTH if hit_length_limit else ModelFinishReason.COMPLETED
            ),
        )


class ModelCapabilities(ContractModel):
    """Static capabilities known before a model request is sent.

    The runtime records a digest of this object in every resolved model identity. The fields
    describe protocol support, not a claim that a provider accepts every possible prompt.

    ``supports_tools`` and ``supports_embeddings`` are tri-state: ``True`` and ``False`` are
    explicit operator declarations, while ``None`` means unknown. Unknown support is permissive
    at runtime so an undeclared or newly released model stays usable; only an explicit ``False``
    blocks the corresponding protocol feature before dispatch.

    ``supports_temperature`` and the optional sampling capability fields declare whether the
    provider accepts the corresponding generation controls for this model. ``None`` means the
    older catalog did not carry an explicit declaration; runtime clients fall back to the broad
    temperature capability for ``top_p`` and omit the less portable controls. Reasoning models
    that pin their sampling reject temperature and nucleus sampling, so clients omit both when
    the route says they are unsupported. ``supports_logprobs`` remains provider metadata, but
    direct model responses cannot return probabilities; gateway Chat has its own lossless contract.
    ``supports_reasoning`` is an explicit wire capability, not an inference from
    ``reasoning_effort``. ``reasoning_effort`` pins an explicit reasoning-effort level only when
    that capability is true.
    """

    supports_tools: bool | None = None
    supports_embeddings: bool | None = None
    # Image generation is served only on a positive claim, like embeddings:
    # ``None`` is unknown and never dispatches to the images surface.
    supports_image_generation: bool | None = None
    # Mixed text/image output on Chat Completions. This drives native output
    # admission and stream bounds independently of the dedicated Images API,
    # whose admission is controlled by supports_image_generation.
    emits_images: bool = False
    supports_structured_output: bool = False
    supports_completions: bool | None = None
    supports_temperature: bool = True
    supports_top_p: bool | None = None
    supports_top_k: bool | None = None
    supports_logprobs: bool | None = None
    supports_frequency_penalty: bool | None = None
    supports_presence_penalty: bool | None = None
    supports_reasoning: bool = False
    reasoning_effort: ReasoningEffort | None = None
    sampling_requires_reasoning_none: bool = False
    """Whether temperature and top-p are valid only with ``reasoning_effort='none'``."""
    reasoning_output_exposed: bool = False
    """Whether this rung's native plaintext reasoning is surfaced to the caller.

    Off by default so hidden-reasoning providers (OpenAI o-series) never leak
    chain-of-thought. Turned on per rung only for the exposable-plaintext
    category (e.g. Tencent Hunyuan) so the caller sees the thinking it is already
    billed for; the tool-loop round-trip token always stays the domain-separated
    opaque carrier regardless of this flag. Exposure is additionally gated at the
    wire on a carrier-route identity, so an absent capability fails closed and
    reasoning stays stripped even on an otherwise-exposable endpoint.
    """
    reasoning_output_hidden: bool = False
    """Whether this rung withholds its model's reasoning text from the caller.

    Off by default: every rung returns the readable reasoning its provider
    streams (plaintext reasoning, thinking, and reasoning summaries) as display
    copy beside the content. Display never changes replay or the sealed
    carrier. Stamping it is the per-rung operator opt-out.
    """
    reasoning_content_native: bool = False
    """Whether this OpenAI-compatible rung speaks the native ``reasoning_content`` contract.

    The origin returns the model's chain-of-thought in the standard
    ``reasoning_content`` response field and accepts it back on assistant turns
    (Tencent Hunyuan's contract, and a self-hosted vLLM origin started with a
    reasoning parser). Declaring it makes the rung a preserved-thinking carrier
    route regardless of its hostname, so the same model self-hosted keeps the
    contract Tencent's own origins carry by recognition. Off by default: an
    undeclared origin never gets a carrier route, and exposure still requires
    ``reasoning_output_exposed`` on top.
    """
    system_messages_leading_only: bool = False
    """Whether this rung's chat template accepts a system message only as the first message.

    The official Qwen3.6+ ``chat_template.jinja`` raises ``System message must
    be at the beginning.`` for any system turn that is not the first message
    (a second leading system turn included), so a vLLM origin serving that
    template 400s the whole request when a coding agent injects a system turn
    mid-conversation. On a declared rung the Chat wire builder folds every
    instruction turn past the first into user text in place; an undeclared
    rung's messages are never rewritten. A per-rung serving-stack fact, so it
    is an operator declaration and stays out of the frozen identity like the
    other gateway flags.
    """
    supports_forced_tool_choice: bool | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    """Whether this model accepts a ``required`` or named ``tool_choice``.

    ``None`` is unknown and forces as requested; only an explicit ``False`` makes the Anthropic
    clients send ``auto`` with the single offered tool instead, and refuse a forced choice among
    several tools before dispatch. On an OpenAI-compatible rung ``False`` declines every forced
    choice before dispatch, so admission prefers a rung that can force the tool and otherwise
    discloses the relaxation to ``auto``. Like the other wire declarations it stays out of the
    identity digest, and an unset value stays out of serialization, so a structured completion
    profile that binds these capabilities changes only when a catalog declares the fact.
    """
    cache_point_positions: tuple[CachePointPosition, ...] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    """Where this Bedrock rung accepts a Converse ``cachePoint`` block.

    ``None`` is unknown and keeps every checkpoint the caller's cache markers produce. A
    declared tuple names the only positions the model accepts; the Converse builder drops a
    checkpoint anywhere else (with an ``ignored_parameters`` disclosure on the route) instead
    of sending a request the provider refuses. Some Bedrock models refuse a checkpoint in an
    assistant turn, after a ``toolResult`` block, or in ``toolConfig.tools``, while Claude on
    Bedrock accepts all of them, so this is a per-rung declaration, never a model-id rule.
    Like the other wire declarations it stays out of the identity digest, and an unset value
    stays out of serialization.
    """
    chat_max_tokens_field: ChatMaxTokensField | None = None
    minimum_temperature: float | None = Field(default=None, ge=0, le=2)
    maximum_temperature: float | None = Field(default=None, ge=0, le=2)
    minimum_top_p: float | None = Field(default=None, ge=0, le=1)
    maximum_top_p: float | None = Field(default=None, ge=0, le=1)
    minimum_top_k: int | None = Field(default=None, ge=0)
    maximum_top_k: int | None = Field(default=None, ge=0)
    context_window_tokens: int | None = Field(default=None, gt=0)
    maximum_output_tokens: int | None = Field(default=None, gt=0)
    input_cost_per_million_tokens_usd: float | None = Field(default=None, ge=0)
    output_cost_per_million_tokens_usd: float | None = Field(default=None, ge=0)
    cached_input_cost_per_million_tokens_usd: float | None = Field(default=None, ge=0)
    cache_write_cost_per_million_tokens_usd: float | None = Field(default=None, ge=0)
    service_tier_pricing_enabled: bool = False
    """Whether this model carries per-provider-tier PASS-THROUGH pricing.

    When set, a HOST-funded rung forwards ``service_tier`` to the provider for a
    tier it carries a card for (see ``GatewayWireProfile.forwards_tier``) and
    settlement bills the REQUESTED tier at that card's per-tier rates (v1 prices
    the requested tier; billing the served tier the provider reports back is a
    follow-up). A flex/priority request to a model with no card for that tier
    fails closed at admission. BYOK rungs forward regardless. Additive and
    excluded from the capability identity digest: tier pricing propagates
    through the catalog publish, not the digest.
    """

    @field_validator(
        "input_cost_per_million_tokens_usd",
        "output_cost_per_million_tokens_usd",
        "cached_input_cost_per_million_tokens_usd",
        "cache_write_cost_per_million_tokens_usd",
    )
    @classmethod
    def _require_finite_prices(cls, value: float | None) -> float | None:
        """Reject non-finite catalog prices before they enter budget arithmetic.

        Args:
            value: Optional nonnegative price declared by the operator.

        Returns:
            The unchanged finite price or ``None`` when pricing is unknown.

        Raises:
            ValueError: The declared price is infinite or NaN.
        """
        if value is not None and not math.isfinite(value):
            raise ValueError("model token prices must be finite")
        return value

    @model_validator(mode="after")
    def _require_ordered_generation_ranges(self) -> ModelCapabilities:
        """Reject inverted per-model generation-control ranges."""
        ranges = (
            ("temperature", self.minimum_temperature, self.maximum_temperature),
            ("top_p", self.minimum_top_p, self.maximum_top_p),
            ("top_k", self.minimum_top_k, self.maximum_top_k),
        )
        for name, minimum, maximum in ranges:
            if minimum is not None and maximum is not None and minimum > maximum:
                raise ValueError(f"minimum_{name} cannot exceed maximum_{name}")
        if self.reasoning_effort is not None and not self.supports_reasoning:
            raise ValueError("reasoning_effort requires reasoning support")
        if self.sampling_requires_reasoning_none and not self.supports_reasoning:
            raise ValueError("conditional sampling requires reasoning support")
        return self

    def identity_sha256(self) -> Sha256:
        """Hash capabilities that identify the provider model protocol.

        Workflow-only completion, structured-output, sampling, and pricing declarations are
        excluded from provider model identity. Router evaluation freezes its exact execution
        declarations in a separate candidate capability digest and freezes prices in the pricing
        snapshot.

        Unknown tool and embedding support hashes as its own tri-state value: runtime dispatch
        treats unknown support permissively and an explicit ``False`` as a hard denial, so
        moving between them is a semantic change that must invalidate frozen identities.

        Returns:
            Stable digest of capability fields that identify the provider protocol boundary.
        """
        excluded = {
            "supports_structured_output",
            "supports_temperature",
            "supports_top_p",
            "supports_top_k",
            "supports_logprobs",
            "supports_frequency_penalty",
            "supports_presence_penalty",
            "supports_reasoning",
            "reasoning_effort",
            "sampling_requires_reasoning_none",
            "reasoning_output_exposed",
            "reasoning_output_hidden",
            "reasoning_content_native",
            "system_messages_leading_only",
            "supports_forced_tool_choice",
            "cache_point_positions",
            "chat_max_tokens_field",
            "minimum_temperature",
            "maximum_temperature",
            "minimum_top_p",
            "maximum_top_p",
            "minimum_top_k",
            "maximum_top_k",
            "input_cost_per_million_tokens_usd",
            "output_cost_per_million_tokens_usd",
            "cached_input_cost_per_million_tokens_usd",
            "cache_write_cost_per_million_tokens_usd",
            # Pricing/policy, not a protocol-boundary capability: kept out of the
            # identity like the cost fields so enabling per-tier pass-through
            # pricing propagates through the catalog publish, not a re-digest.
            "service_tier_pricing_enabled",
        }
        excluded.add("supports_completions")
        # Image generation is admitted fail-closed on its own surface, so the
        # claim never changes what a chat or embeddings dispatch may do; keep
        # it out of the identity like supports_completions so existing traces
        # and frozen catalogs keep their digests.
        excluded.add("supports_image_generation")
        # Same reasoning: emitting images changes how the data plane settles an
        # output-less turn, never what a dispatch may do.
        excluded.add("emits_images")
        return sha256_json(self.model_dump(mode="json", exclude=excluded))


class ToolChoice(ContractModel):
    """A request to require one named tool when the provider supports forced tools."""

    name: str = Field(min_length=1, max_length=256)


class ModelRequest(ContractModel):
    """A complete non-streaming model request independent of provider wire format.

    Args:
        messages: Ordered visible conversation messages.
        tools: Tool schemas available for this turn.
        tool_choice: Optional automatic, disabled, required, or named-tool selection.
        temperature: Optional sampling temperature.
        top_p: Optional nucleus-sampling probability mass in ``[0, 1]``.
        top_k: Optional maximum number of candidate tokens considered during sampling.
        logprobs: Optional probability control, unsupported by direct ModelResponse projection.
            Gateway Chat serving uses a separate lossless response contract.
        top_logprobs: Optional count for alternate token probabilities, subject to the same
            lossless-response requirement as ``logprobs``.
        reasoning_effort: Optional caller-selected reasoning effort, preserved only on routes that
            explicitly declare support.
        maximum_output_tokens: Optional upper bound for generated tokens.
        json_object_output: Request one JSON object, without a JSON schema. Chat, Responses,
            and Gemini use native JSON mode; other adapters add an explicit instruction.
            Callers must still validate the response. Omitted when false to retain ordinary
            saved request identities.
    """

    messages: tuple[ModelMessage, ...] = Field(min_length=1)
    tools: tuple[ToolSchema, ...] = ()
    tool_choice: Literal["auto", "none", "required"] | ToolChoice | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    top_k: int | None = Field(default=None, ge=0)
    logprobs: bool | None = None
    top_logprobs: int | None = Field(default=None, ge=0, le=20)
    reasoning_effort: ReasoningEffort | None = None
    maximum_output_tokens: int | None = Field(default=None, gt=0)
    json_object_output: bool = Field(default=False, exclude_if=not_)

    @model_validator(mode="after")
    def _require_coherent_tools_and_messages(self) -> ModelRequest:
        tool_names = tuple(tool.name for tool in self.tools)
        if len(set(tool_names)) != len(tool_names):
            raise ValueError("model request tool names must be unique")
        if isinstance(self.tool_choice, ToolChoice) and self.tool_choice.name not in tool_names:
            raise ValueError("named tool_choice must name a request tool")
        if self.tool_choice == "required" and not self.tools:
            raise ValueError("required tool_choice needs at least one request tool")
        for message in self.messages:
            if message.role == "tool" and message.assistant_action is not None:
                raise ValueError("tool messages cannot carry assistant actions")
        return self


class Embedding(ContractModel):
    """One normalized vector returned for a request-visible text input."""

    values: tuple[float, ...] = Field(min_length=1)

    @field_validator("values")
    @classmethod
    def _require_finite_values(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        if not all(math.isfinite(item) for item in value):
            raise ValueError("embedding values must be finite")
        norm = math.sqrt(sum(item * item for item in value))
        if not math.isclose(norm, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("embedding values must have unit norm")
        return value


class RawEmbedding(ContractModel):
    """One provider-returned embedding vector preserved without renormalization.

    Unlike :class:`Embedding`, which unit-normalizes for cosine routing, the
    public ``/v1/embeddings`` surface must return the provider's exact vector,
    so this carrier keeps the raw magnitude and validates finiteness only.
    """

    values: tuple[float, ...] = Field(min_length=1)

    @field_validator("values")
    @classmethod
    def _require_finite_values(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        if not all(math.isfinite(item) for item in value):
            raise ValueError("embedding values must be finite")
        return value


class RawEmbeddingBatch(ContractModel):
    """Ordered raw embeddings with the provider's input-token usage.

    The public embeddings surface bills input tokens, so the provider's
    ``prompt_tokens`` count is carried alongside the vectors rather than
    dropped. ``served_model_id`` is the exact model the provider reported, kept
    for attribution and never invented when the provider omits it.
    """

    embeddings: tuple[RawEmbedding, ...] = Field(min_length=1)
    prompt_tokens: int = Field(ge=0)
    served_model_id: str | None = None
