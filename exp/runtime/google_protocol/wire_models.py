"""Gemini wire schemas, protobuf field aliases and representation constraints."""

from __future__ import annotations

from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from exp.common.core.artifacts import JsonObject, JsonValue
from exp.runtime.gateway.request_policy import GatewayRequestPolicy
from exp.runtime.models.providers.openrouter_routing import ProviderRoutingPreferences

_THOUGHT_SIGNATURE_MAX = 65_536


def _names(camel: str, snake: str) -> AliasChoices:
    """Both JSON spellings of one protobuf field."""
    return AliasChoices(camel, snake)


class _Wire(BaseModel):
    """Strict private Gemini wire model rejecting unknown nested fields."""

    model_config = ConfigDict(extra="forbid")


class _Blob(_Wire):
    """Inline media bytes.

    Attributes:
        mime_type: MIME type of the referenced media. Maximum length 256.
        data: Inline base64-encoded media bytes.
    """

    mime_type: str = Field(validation_alias=_names("mimeType", "mime_type"), max_length=256)
    data: str


class _FileData(_Wire):
    """A URI-referenced media part; only public HTTP(S) URLs can be served.

    Attributes:
        mime_type: MIME type of the referenced media. Maximum length 256.
        file_uri: Location of the uploaded or remote file. Maximum length 8192.
    """

    mime_type: str | None = Field(
        default=None, validation_alias=_names("mimeType", "mime_type"), max_length=256
    )
    file_uri: str = Field(validation_alias=_names("fileUri", "file_uri"), max_length=8_192)


class _FunctionCall(_Wire):
    """A replayed model function call.

    Attributes:
        id: Identifier carried on the provider item. Minimum length 1, maximum length 256.
        name: Tool name as declared on the request. Minimum length 1, maximum length 256.
        args: Arguments passed to the declared function.
    """

    id: str | None = Field(default=None, min_length=1, max_length=256)
    name: str = Field(min_length=1, max_length=256)
    args: JsonObject | None = None


class _FunctionResponse(_Wire):
    """The caller's answer to one function call.

    Attributes:
        id: Identifier carried on the provider item. Minimum length 1, maximum length 256.
        name: Tool name as declared on the request. Minimum length 1, maximum length 256.
        response: Result from executing the named function.
    """

    id: str | None = Field(default=None, min_length=1, max_length=256)
    name: str = Field(min_length=1, max_length=256)
    response: JsonObject | None = None


class _Part(_Wire):
    """One Gemini content part; executable-code parts are refused by name below.

    Attributes:
        text: Text carried by this part.
        inline_data: Media bytes carried directly by this part.
        file_data: File reference carried by this part.
        function_call: Function invocation requested by the model.
        function_response: Result of a previous function invocation.
        thought: Whether the part contains model thinking.
        thought_signature: Opaque signature retained when replaying a signed turn.
        executable_code: Provider code execution request.
        code_execution_result: Provider code execution result.
        video_metadata: Timing and sampling metadata for the video.
    """

    text: str | None = None
    inline_data: _Blob | None = Field(
        default=None, validation_alias=_names("inlineData", "inline_data")
    )
    file_data: _FileData | None = Field(
        default=None, validation_alias=_names("fileData", "file_data")
    )
    function_call: _FunctionCall | None = Field(
        default=None, validation_alias=_names("functionCall", "function_call")
    )
    function_response: _FunctionResponse | None = Field(
        default=None, validation_alias=_names("functionResponse", "function_response")
    )
    thought: bool | None = None
    thought_signature: str | None = Field(
        default=None,
        validation_alias=_names("thoughtSignature", "thought_signature"),
        max_length=_THOUGHT_SIGNATURE_MAX,
    )
    executable_code: JsonObject | None = Field(
        default=None, validation_alias=_names("executableCode", "executable_code")
    )
    code_execution_result: JsonObject | None = Field(
        default=None, validation_alias=_names("codeExecutionResult", "code_execution_result")
    )
    video_metadata: JsonObject | None = Field(
        default=None, validation_alias=_names("videoMetadata", "video_metadata")
    )


class _Content(_Wire):
    """One conversation turn.

    Attributes:
        role: Participant that contributed this message.
        parts: Content parts in wire order. Minimum length 1.
    """

    role: Literal["user", "model"] | None = None
    parts: tuple[_Part, ...] = Field(min_length=1)


class _FunctionDeclaration(_Wire):
    """One caller function the model may call.

    Attributes:
        name: Tool name as declared on the request. Minimum length 1, maximum length 256.
        description: Description shown to the model.
        parameters: Parameter schema for the function.
        parameters_json_schema: JSON Schema spelling of the function inputs.
        response: Schema describing the function result.
        response_json_schema: JSON Schema spelling of the result type.
        behavior: Requested function scheduling behavior. Maximum length 64.
    """

    name: str = Field(min_length=1, max_length=256)
    description: str | None = None
    parameters: JsonObject | None = None
    parameters_json_schema: JsonObject | None = Field(
        default=None, validation_alias=_names("parametersJsonSchema", "parameters_json_schema")
    )
    response: JsonObject | None = None
    response_json_schema: JsonObject | None = Field(
        default=None, validation_alias=_names("responseJsonSchema", "response_json_schema")
    )
    behavior: str | None = Field(default=None, max_length=64)


_SERVER_TOOL_FIELDS = (
    ("googleSearch", "google_search"),
    ("googleSearchRetrieval", "google_search_retrieval"),
    ("codeExecution", "code_execution"),
    ("urlContext", "url_context"),
    ("fileSearch", "file_search"),
    ("computerUse", "computer_use"),
    ("googleMaps", "google_maps"),
    ("enterpriseWebSearch", "enterprise_web_search"),
    ("retrieval", "retrieval"),
    ("mcpServers", "mcp_servers"),
)


class _Tool(_Wire):
    """One tools entry; Google's server-executed tools are refused by name.

    Attributes:
        function_declarations: Functions the model may invoke.
        google_search: Settings for the provider search tool.
        google_search_retrieval: Retrieval configuration for search grounding.
        code_execution: Provider code execution configuration.
        url_context: URL context tool settings.
        file_search: File search tool settings.
        computer_use: Computer interaction tool settings.
        google_maps: Map grounding tool settings.
        enterprise_web_search: Enterprise search grounding configuration.
        retrieval: Configured source for retrieval.
        mcp_servers: Remote tool server definitions.
    """

    function_declarations: tuple[_FunctionDeclaration, ...] | None = Field(
        default=None, validation_alias=_names("functionDeclarations", "function_declarations")
    )
    google_search: JsonObject | None = Field(
        default=None, validation_alias=_names(*_SERVER_TOOL_FIELDS[0])
    )
    google_search_retrieval: JsonObject | None = Field(
        default=None, validation_alias=_names(*_SERVER_TOOL_FIELDS[1])
    )
    code_execution: JsonObject | None = Field(
        default=None, validation_alias=_names(*_SERVER_TOOL_FIELDS[2])
    )
    url_context: JsonObject | None = Field(
        default=None, validation_alias=_names(*_SERVER_TOOL_FIELDS[3])
    )
    file_search: JsonObject | None = Field(
        default=None, validation_alias=_names(*_SERVER_TOOL_FIELDS[4])
    )
    computer_use: JsonObject | None = Field(
        default=None, validation_alias=_names(*_SERVER_TOOL_FIELDS[5])
    )
    google_maps: JsonObject | None = Field(
        default=None, validation_alias=_names(*_SERVER_TOOL_FIELDS[6])
    )
    enterprise_web_search: JsonObject | None = Field(
        default=None, validation_alias=_names(*_SERVER_TOOL_FIELDS[7])
    )
    retrieval: JsonObject | None = None
    mcp_servers: JsonValue | None = Field(
        default=None, validation_alias=_names(*_SERVER_TOOL_FIELDS[9])
    )


class _FunctionCallingConfig(_Wire):
    """Google's tool-choice selector.

    Attributes:
        mode: Rule for selecting a function on this turn.
        allowed_function_names: Function names eligible for selection.
    """

    mode: Literal["MODE_UNSPECIFIED", "AUTO", "ANY", "NONE", "VALIDATED"] | None = None
    allowed_function_names: tuple[str, ...] | None = Field(
        default=None, validation_alias=_names("allowedFunctionNames", "allowed_function_names")
    )


class _ToolConfig(_Wire):
    """The tool configuration object.

    Attributes:
        function_calling_config: Function selection and invocation controls.
    """

    function_calling_config: _FunctionCallingConfig | None = Field(
        default=None, validation_alias=_names("functionCallingConfig", "function_calling_config")
    )


class _ThinkingConfig(_Wire):
    """Gemini thinking controls.

    Attributes:
        include_thoughts: Whether the caller requested visible reasoning.
        thinking_budget: Token budget requested for thinking. At least -1.
        thinking_level: Requested level of thinking. Maximum length 32.
    """

    include_thoughts: bool | None = Field(
        default=None, validation_alias=_names("includeThoughts", "include_thoughts")
    )
    thinking_budget: int | None = Field(
        default=None, validation_alias=_names("thinkingBudget", "thinking_budget"), ge=-1
    )
    thinking_level: str | None = Field(
        default=None, validation_alias=_names("thinkingLevel", "thinking_level"), max_length=32
    )


class _GenerationConfig(_Wire):
    """Sampling, output and structured-output controls.

    Attributes:
        temperature: Sampling temperature requested by the caller. At least 0, at most 2.
        top_p: Probability mass retained for nucleus sampling. At least 0, at most 1.
        top_k: Number of candidates retained before sampling. At least 0.
        candidate_count: Number of alternatives to generate. At least 1.
        max_output_tokens: Upper bound on generated tokens. Above 0.
        stop_sequences: Caller-supplied sequences that terminate generation.
        response_mime_type: Requested MIME type for the answer. Maximum length 128.
        response_schema: Schema constraining the returned value.
        response_json_schema: JSON Schema for generated output.
        response_modalities: Kinds of output requested by the caller.
        presence_penalty: Adjustment for tokens already present in the output. At least -2, at most
            2.
        frequency_penalty: Adjustment based on how often tokens have occurred. At least -2, at most
            2.
        seed: Optional sampling seed.
        response_logprobs: Whether to return output token probabilities.
        logprobs: Number of alternative log probabilities requested per token.
        thinking_config: Provider settings for generating reasoning.
        media_resolution: Resolution requested for media inputs. Maximum length 64.
        speech_config: Speech synthesis settings.
        image_config: Image generation controls.
        audio_timestamp: Whether audio output should carry timestamps.
        enable_enhanced_civic_answers: Provider flag for enhanced civic answers.
        audio_transcription_config: Audio transcription settings.
    """

    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, validation_alias=_names("topP", "top_p"), ge=0, le=1)
    top_k: int | None = Field(default=None, validation_alias=_names("topK", "top_k"), ge=0)
    candidate_count: int | None = Field(
        default=None, validation_alias=_names("candidateCount", "candidate_count"), ge=1
    )
    max_output_tokens: int | None = Field(
        default=None, validation_alias=_names("maxOutputTokens", "max_output_tokens"), gt=0
    )
    stop_sequences: tuple[str, ...] | None = Field(
        default=None, validation_alias=_names("stopSequences", "stop_sequences")
    )
    response_mime_type: str | None = Field(
        default=None,
        validation_alias=_names("responseMimeType", "response_mime_type"),
        max_length=128,
    )
    response_schema: JsonObject | None = Field(
        default=None, validation_alias=_names("responseSchema", "response_schema")
    )
    response_json_schema: JsonObject | None = Field(
        default=None, validation_alias=_names("responseJsonSchema", "response_json_schema")
    )
    response_modalities: tuple[str, ...] | None = Field(
        default=None, validation_alias=_names("responseModalities", "response_modalities")
    )
    presence_penalty: float | None = Field(
        default=None, validation_alias=_names("presencePenalty", "presence_penalty"), ge=-2, le=2
    )
    frequency_penalty: float | None = Field(
        default=None, validation_alias=_names("frequencyPenalty", "frequency_penalty"), ge=-2, le=2
    )
    seed: int | None = None
    response_logprobs: bool | None = Field(
        default=None, validation_alias=_names("responseLogprobs", "response_logprobs")
    )
    logprobs: int | None = None
    thinking_config: _ThinkingConfig | None = Field(
        default=None, validation_alias=_names("thinkingConfig", "thinking_config")
    )
    media_resolution: str | None = Field(
        default=None, validation_alias=_names("mediaResolution", "media_resolution"), max_length=64
    )
    speech_config: JsonObject | None = Field(
        default=None, validation_alias=_names("speechConfig", "speech_config")
    )
    image_config: JsonObject | None = Field(
        default=None, validation_alias=_names("imageConfig", "image_config")
    )
    audio_timestamp: bool | None = Field(
        default=None, validation_alias=_names("audioTimestamp", "audio_timestamp")
    )
    enable_enhanced_civic_answers: bool | None = Field(
        default=None,
        validation_alias=_names("enableEnhancedCivicAnswers", "enable_enhanced_civic_answers"),
    )
    audio_transcription_config: JsonObject | None = Field(
        default=None,
        validation_alias=_names("audioTranscriptionConfig", "audio_transcription_config"),
    )


class _GenerateContentRequest(_Wire):
    """Closed gateway ``generateContent`` request profile.

    Attributes:
        contents: Input turns in conversation order. Minimum length 1.
        system_instruction: Instructions applied before user content.
        tools: Definitions of tools available to the assistant.
        tool_config: Tool invocation settings.
        generation_config: Sampling, output and thinking controls.
        safety_settings: Safety filters requested by the caller.
        cached_content: Name of cached content to reuse.
        labels: Labels supplied for request attribution.
        service_tier: Requested processing and billing tier. Maximum length 64.
        store: Persistence interface for gateway authority.
        continuation_token: Opaque token used to resume a prior interaction.
        provider: Caller preferences for upstream routing.
        gateway: Serving configuration for this model.
    """

    contents: tuple[_Content, ...] = Field(min_length=1)
    system_instruction: _Content | None = Field(
        default=None, validation_alias=_names("systemInstruction", "system_instruction")
    )
    tools: tuple[_Tool, ...] | None = None
    tool_config: _ToolConfig | None = Field(
        default=None, validation_alias=_names("toolConfig", "tool_config")
    )
    generation_config: _GenerationConfig | None = Field(
        default=None, validation_alias=_names("generationConfig", "generation_config")
    )
    safety_settings: tuple[JsonObject, ...] | None = Field(
        default=None, validation_alias=_names("safetySettings", "safety_settings")
    )
    cached_content: str | None = Field(
        default=None, validation_alias=_names("cachedContent", "cached_content")
    )
    labels: JsonObject | None = None
    service_tier: str | None = Field(
        default=None, validation_alias=_names("serviceTier", "service_tier"), max_length=64
    )
    store: bool | None = None
    continuation_token: str | None = Field(
        default=None, validation_alias=_names("continuationToken", "continuation_token")
    )
    provider: ProviderRoutingPreferences | None = None
    gateway: GatewayRequestPolicy | None = None


class _CountTokensRequest(_Wire):
    """The ``countTokens`` body: the prompt alone, or a whole wrapped request.

    Attributes:
        contents: Input turns in conversation order. Minimum length 1.
        generate_content_request: Complete generation request wrapped for token counting.
    """

    contents: tuple[_Content, ...] | None = Field(default=None, min_length=1)
    generate_content_request: _GenerateContentRequest | None = Field(
        default=None,
        validation_alias=_names("generateContentRequest", "generate_content_request"),
    )
