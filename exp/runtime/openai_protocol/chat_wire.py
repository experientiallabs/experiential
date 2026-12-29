"""Chat Completions tool, sampling and request schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, StrictBool, StrictInt, field_validator, model_validator
from pydantic.types import JsonValue

from exp.common.core.artifacts import JsonObject
from exp.common.core.decoded_json import DecodedJsonObject
from exp.common.models.model import ReasoningEffort
from exp.runtime.gateway.request_policy import GatewayRequestPolicy
from exp.runtime.gateway.sampling_extras import SamplingExtraFields
from exp.runtime.gateway.service_tiers import ServiceTier
from exp.runtime.models.providers.openrouter_routing import ProviderRoutingPreferences
from exp.runtime.openai_protocol.custom_tool_wire import ChatCustomTool
from exp.runtime.openai_protocol.prompt_cache_controls import ChatPromptCacheOptions
from exp.runtime.openai_protocol.web_search import ChatPlugin, WebSearchOptions
from exp.runtime.openai_protocol.wire_models import (
    _MAXIMUM_FORMAT_DESCRIPTION_CHARACTERS,
    _Message,
    _WireModel,
)


class _FunctionDefinition(_WireModel):
    """One function schema offered through Chat Completions.

    Attributes:
        name: Required nonempty name, at most 256 characters.
        description: Optional verbatim instructions within the aggregate request limit.
        parameters: Input JSON Schema, empty by default.
        strict: Whether strict schema mode is requested, false by default.
    """

    name: str = Field(min_length=1, max_length=256)
    description: str | None = None
    parameters: DecodedJsonObject = Field(default_factory=dict)
    strict: bool = False


class _ChatTool(_WireModel):
    """Chat Completions function or custom tool wrapper.

    OpenRouter's ``openrouter:tool_search`` server tool rides the same array
    without a ``function`` body; ``defer_loading`` (OpenRouter's spelling of
    Anthropic's deferred-loading marker) makes a function tool searchable
    instead of loaded up front. An OpenAI ``custom`` (freeform) tool carries
    its own ``custom`` body instead.

    Attributes:
        type: Kind of tool declaration, defaulting to a function.
        function: Function declaration or invocation carried by this item.
        custom: Custom tool payload.
        defer_loading: Whether the definition is loaded only after tool search.
        max_results: Maximum results to return per search. At least 1, at most 10.
    """

    type: Literal["function", "custom", "openrouter:tool_search"] = "function"
    function: _FunctionDefinition | None = None
    custom: ChatCustomTool | None = None
    defer_loading: bool | None = None
    max_results: int | None = Field(default=None, ge=1, le=10)

    @model_validator(mode="after")
    def _require_function_body(self) -> _ChatTool:
        """Each tool type carries exactly its own body; a server tool carries none."""
        if (self.type == "function") != (self.function is not None):
            raise ValueError("a function object is required exactly on a function tool")
        if (self.type == "custom") != (self.custom is not None):
            raise ValueError("a custom object is required exactly on a custom tool")
        return self


class _StructuredSchema(_WireModel):
    """Named strict JSON Schema in a Chat response format.

    Attributes:
        name: Required nonempty format name, at most 256 characters.
        description: Optional format instructions, at most 65,536 characters.
        schema_: Required JSON Schema carried as the public schema field.
        strict: Whether strict output validation is requested, true by default.
    """

    name: str = Field(min_length=1, max_length=256)
    description: str | None = Field(default=None, max_length=_MAXIMUM_FORMAT_DESCRIPTION_CHARACTERS)
    schema_: JsonObject = Field(alias="schema")
    strict: bool = True


class _ChatResponseFormat(_WireModel):
    """Supported Chat text, JSON-object, or strict structured-text format.

    ``json_object`` is the schema-free JSON mode; each wire dialect honors it
    natively or through an injected instruction. It carries no ``json_schema``
    details, exactly like ``text``.

    Attributes:
        type: Choice of plain text, JSON object or JSON Schema output.
        json_schema: JSON Schema against which the output is constrained.
    """

    type: Literal["text", "json_object", "json_schema"]
    json_schema: _StructuredSchema | None = None

    @model_validator(mode="after")
    def _require_schema(self) -> _ChatResponseFormat:
        """Require schema details only for the JSON Schema format."""
        if (self.type == "json_schema") != (self.json_schema is not None):
            raise ValueError("json_schema details must match response_format.type")
        return self


class _ChatStreamOptions(_WireModel):
    """Supported Chat streaming options.

    Attributes:
        include_usage: Whether a stream includes usage information. Defaults to False.
    """

    include_usage: bool = False


class _ChatReasoning(_WireModel):
    """Nested ``reasoning`` object on a Chat request.

    The Responses-style ``effort`` some clients send on /v1/chat/completions,
    plus OpenRouter's unified reasoning object (``enabled``, ``max_tokens``,
    ``exclude``; docs "Reasoning Tokens", read 2026-09-15). All are translated
    to the canonical reasoning control at decode; ``effort`` and ``max_tokens``
    are mutually exclusive there as on OpenRouter.

    Attributes:
        effort: Reasoning effort selected by the caller.
        enabled: Whether the caller enabled reasoning.
        max_tokens: Budget for reasoning tokens. Above 0.
        exclude: Whether to exclude reasoning from visible output.
    """

    effort: ReasoningEffort | None = None
    enabled: bool | None = None
    max_tokens: int | None = Field(default=None, gt=0)
    exclude: bool | None = None

    @model_validator(mode="after")
    def _require_one_depth_control(self) -> _ChatReasoning:
        """Reject an effort tier beside a token budget (OpenRouter's own rule)."""
        if self.effort is not None and self.max_tokens is not None:
            raise ValueError("reasoning.effort and reasoning.max_tokens are mutually exclusive")
        return self


class _ThinkingConfig(_WireModel):
    """Anthropic-style ``thinking`` config on a Chat request.

    Attributes:
        type: Required enabled/adaptive or disabled mode, mapped to reasoning controls.
        budget_tokens: Optional strict integer of at least 1,024; preserved only on qualified wires.
    """

    type: Literal["enabled", "disabled", "adaptive"]
    budget_tokens: int | None = Field(default=None, ge=1024, strict=True)


class _ChatTemplateKwargs(_WireModel):
    """vLLM/Hunyuan-native ``chat_template_kwargs`` on a Chat request.

    Only ``enable_thinking`` is recognized and translated to the canonical
    reasoning control; the field is never forwarded verbatim to any wire.
    ``preserve_thinking`` (Qwen's keep-prior-reasoning template switch) is
    accepted and disclosed as ignored, because no wire receives the object.

    Attributes:
        enable_thinking: Whether the chat template enables thinking.
        preserve_thinking: Whether thinking is retained across turns.
    """

    enable_thinking: bool | None = None
    preserve_thinking: bool | None = None


class _ChatRequest(SamplingExtraFields, _WireModel):
    """Closed gateway Chat Completions request profile.

    Attributes:
        max_output_tokens: Optional positive strict integer, normalized as a caller output cap.
        logprobs: Optional strict boolean requesting token probabilities.
        top_logprobs: Optional strict integer from zero through twenty; requires logprobs=true.
        thinking_budget: Optional strict numeric budget of at least -1; provider owns sentinels.
        n: Optional completion count, accepted only at the supported value of one.
        store: Optional provider retention selector, accepted only when false.
        enable_thinking: Optional DashScope switch normalized to the canonical reasoning control.
        model: Public model alias supplied by the caller, 1 to 256 characters.
        messages: Conversation turns in request order. Minimum length 1.
        tools: Definitions of tools available to the assistant. Empty by default.
        tool_choice: Constraint on the tool the model may invoke.
        parallel_tool_calls: Whether the model may issue multiple calls together.
        max_tokens: Upper bound on tokens to generate. Above 0.
        max_completion_tokens: Upper bound including internal reasoning tokens. Above 0.
        stop: Sequences that end generation.
        temperature: Sampling temperature requested by the caller. At least 0, at most 2.
        top_p: Probability mass retained for nucleus sampling. At least 0, at most 1.
        top_k: Number of candidates retained before sampling. At least 0.
        frequency_penalty: Adjustment based on how often tokens have occurred. At least -2, at most
            2.
        presence_penalty: Adjustment for tokens already present in the output. At least -2, at most
            2.
        reasoning_effort: Requested reasoning level when explicitly selected.
        reasoning: Reasoning data or generation controls for this request.
        thinking: Provider-specific configuration for thinking.
        chat_template_kwargs: Provider-specific chat template parameters.
        response_format: Requested text or structured output format.
        stream: Whether to deliver incremental output. Defaults to False.
        stream_options: Settings controlling streamed response metadata.
        metadata: Request metadata supplied by the caller. Empty by default.
        safety_identifier: Opaque caller identifier for provider safety attribution. Maximum length
            1024.
        user: End-user identifier supplied by the caller. Maximum length 1024.
        prompt_cache_key: Key supplied to group provider prompt-cache entries. Maximum length 1024.
        prompt_cache_options: Options governing prompt cache usage.
        service_tier: Requested processing and billing tier.
        provider: Caller preferences for upstream routing.
        gateway: Provider processing tier, forwarded only on BYOK OpenAI-family rungs.
        web_search_options: Search behavior requested on the Chat surface.
        plugins: Extensions requested by the client. Empty by default.
        verbosity: Output-length hint (GPT-5 family), the Chat spelling of Responses
            ``text.verbosity``. Forwarded on native Responses rungs and dropped with disclosure
            elsewhere; the value itself stays validated so a typo is still a named 400.
    """

    model: str = Field(min_length=1, max_length=256)
    messages: tuple[_Message, ...] = Field(min_length=1)
    tools: tuple[_ChatTool, ...] = ()
    tool_choice: JsonValue = None
    parallel_tool_calls: bool | None = None
    max_tokens: int | None = Field(default=None, gt=0)
    max_completion_tokens: int | None = Field(default=None, gt=0)
    max_output_tokens: int | None = Field(default=None, gt=0, strict=True)
    stop: str | tuple[str, ...] | None = None
    n: int | None = None

    @field_validator("n")
    @classmethod
    def _require_single_completion(cls, value: int | None) -> int | None:
        """Accept the completion count only as already satisfied."""
        if value is not None and value != 1:
            raise ValueError(
                "supported only at its default of 1: this gateway serves "
                "exactly one completion per request"
            )
        return value

    store: bool | None = None

    @field_validator("store")
    @classmethod
    def _require_no_retention(cls, value: bool | None) -> bool | None:
        """Accept retention only as already satisfied (the gateway retains nothing)."""
        if value:
            raise ValueError(
                "supported only at false: this gateway does not retain Chat completions output"
            )
        return value

    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    top_k: int | None = Field(default=None, ge=0)
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    logprobs: StrictBool | None = None
    top_logprobs: StrictInt | None = Field(default=None, ge=0, le=20)
    reasoning_effort: ReasoningEffort | None = None
    reasoning: _ChatReasoning | None = None
    thinking: _ThinkingConfig | None = None
    chat_template_kwargs: _ChatTemplateKwargs | None = None
    thinking_budget: int | None = Field(default=None, ge=-1, strict=True)
    enable_thinking: bool | None = None
    response_format: _ChatResponseFormat | None = None
    stream: bool = False
    stream_options: _ChatStreamOptions | None = None
    metadata: JsonObject = Field(default_factory=dict)
    # Direct OpenAI attempts can forward the explicit safety identifier.
    safety_identifier: str | None = Field(default=None, max_length=1024)
    user: str | None = Field(default=None, max_length=1024)
    prompt_cache_key: str | None = Field(default=None, max_length=1024)
    prompt_cache_options: ChatPromptCacheOptions | None = None
    service_tier: ServiceTier | None = None
    provider: ProviderRoutingPreferences | None = None
    gateway: GatewayRequestPolicy | None = None
    web_search_options: WebSearchOptions | None = None
    plugins: tuple[ChatPlugin, ...] = ()
    verbosity: Literal["low", "medium", "high"] | None = None

    @model_validator(mode="after")
    def _require_coherent_options(self) -> _ChatRequest:
        """Reject orphaned logprob options.

        Several output-limit spellings together are reconciled after validation
        (``client_field_repairs.chat_output_cap``), and ``stream_options`` on a
        non-streaming call is removed with disclosure before it.
        """
        if self.top_logprobs is not None and self.logprobs is not True:
            raise ValueError("top_logprobs requires logprobs=true")
        return self
