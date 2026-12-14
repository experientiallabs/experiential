"""Shared OpenAI wire validation, message and media part schemas."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from exp.common.core.artifacts import JsonObject
from exp.common.models.content import (
    MAXIMUM_AUDIO_BASE64_BYTES,
    MAXIMUM_DOCUMENT_BASE64_BYTES,
    MAXIMUM_DOCUMENT_NAME_CHARACTERS,
    MAXIMUM_IMAGE_BASE64_BYTES,
    MAXIMUM_VIDEO_BASE64_BYTES,
    ImageDetail,
    ImageMediaType,
)
from exp.common.models.model import MAXIMUM_TOOL_CALL_ID_CHARACTERS
from exp.runtime.gateway.reasoning_carrier import MAXIMUM_REASONING_CARRIER_BYTES
from exp.runtime.openai_protocol import litellm_carriers as _litellm
from exp.runtime.openai_protocol.cache_control import EphemeralCacheControl
from exp.runtime.openai_protocol.custom_tool_wire import ChatCustomToolCall
from exp.runtime.openai_protocol.custom_tool_wire import EchoedItemStatus as _EchoedItemStatus
from exp.runtime.openai_protocol.reasoning_replay import ReasoningDetail
from exp.runtime.openai_protocol.tool_call_extra_content import (
    ThoughtSignature,
    ToolCallExtraContent,
)


class _WireModel(BaseModel):
    """Strict private OpenAI wire model used only after official shape validation."""

    model_config = ConfigDict(extra="forbid")


class _TextPart(_WireModel):
    """One supported text-only content part.

    Echoed output_text annotations and probabilities are accepted as typed
    objects, then stripped from provider history; the text remains unchanged.

    Attributes:
        type: Required Chat or Responses text-part discriminator.
        text: Required visible text, preserved verbatim.
        annotations: Optional echoed annotation objects with nonempty type names.
        logprobs: Optional echoed token-probability objects, omitted from provider history.
    """

    type: Literal["text", "input_text", "output_text"]
    text: str
    annotations: tuple[JsonObject, ...] | None = None
    logprobs: tuple[JsonObject, ...] | None = None

    @field_validator("annotations")
    @classmethod
    def _require_typed_annotations(
        cls, value: tuple[JsonObject, ...] | None
    ) -> tuple[JsonObject, ...] | None:
        """Require each echoed annotation to be a typed object."""
        for annotation in value or ():
            if not isinstance(annotation.get("type"), str) or not annotation["type"]:
                raise ValueError("each annotation must carry a non-empty type")
        return value


_MAXIMUM_IMAGE_URL_CHARACTERS = MAXIMUM_IMAGE_BASE64_BYTES + 128
"""Room for the largest inline image plus its ``data:`` URL preamble."""


class _ChatImageUrl(_WireModel):
    """Chat Completions image reference: a remote URL or a base64 data URL.

    Copilot includes ``media_type`` as a MIME hint for uploaded images. It
    is validated and discarded: the URL or its embedded data-URL media type
    defines the image, so the hint never rewrites content or replay identity.

    Attributes:
        url: Remote location of the media, when supplied by URL. Minimum length 1.
        detail: Requested image detail level.
        media_type: MIME type used to interpret the content.
    """

    url: str = Field(min_length=1, max_length=_MAXIMUM_IMAGE_URL_CHARACTERS)
    detail: ImageDetail | None = None
    media_type: ImageMediaType | None = None


class _ChatImagePart(_WireModel):
    """One Chat Completions ``image_url`` content part.

    Attributes:
        type: Fixed discriminator 'image_url'.
        image_url: Image location and detail settings.
    """

    type: Literal["image_url"]
    image_url: _ChatImageUrl


_MAXIMUM_FILE_ID_CHARACTERS = 512
"""Longest OpenAI Files handle accepted on the wire."""


_MAXIMUM_FORMAT_DESCRIPTION_CHARACTERS = 65_536
"""Structured-output format description bound on both OpenAI surfaces."""


class _ResponsesImagePart(_WireModel):
    """Responses ``input_image`` with exactly one ``image_url`` or uploaded ``file_id``.

    Attributes:
        type: Fixed discriminator 'input_image'.
        image_url: Image location and detail settings. Minimum length 1.
        detail: Requested image detail level.
        file_id: Identifier used to retrieve the stored file. Minimum length 1.
    """

    type: Literal["input_image"]
    image_url: str | None = Field(
        default=None, min_length=1, max_length=_MAXIMUM_IMAGE_URL_CHARACTERS
    )
    detail: ImageDetail | None = None
    file_id: str | None = Field(default=None, min_length=1, max_length=_MAXIMUM_FILE_ID_CHARACTERS)

    @model_validator(mode="after")
    def _require_one_carrier(self) -> _ResponsesImagePart:
        """Require exactly one of ``image_url`` or ``file_id``."""
        if (self.image_url is None) == (self.file_id is None):
            raise ValueError("input_image needs exactly one of image_url or file_id")
        return self


_MAXIMUM_VIDEO_URL_CHARACTERS = MAXIMUM_VIDEO_BASE64_BYTES + 128
"""Room for the largest inline video plus its ``data:`` URL preamble."""


class _ChatVideoUrl(_WireModel):
    """Chat Completions video reference: a remote URL or a base64 data URL.

    Attributes:
        url: Remote location of the media, when supplied by URL. Minimum length 1.
    """

    url: str = Field(min_length=1, max_length=_MAXIMUM_VIDEO_URL_CHARACTERS)


class _ChatVideoPart(_WireModel):
    """One Chat Completions ``video_url`` content part.

    This is the OpenAI-compatible shape OpenRouter and Fireworks document.
    The Responses surface defines no video part, so none is accepted there.

    Attributes:
        type: Fixed discriminator 'video_url'.
        video_url: Video location accepted by the provider.
    """

    type: Literal["video_url"]
    video_url: _ChatVideoUrl


class _ChatInputAudio(_WireModel):
    """Chat Completions ``input_audio`` payload: base64 bytes plus a format name.

    The format is validated as free text here so the decoder can name the
    exact field when a value outside ``wav``/``mp3`` is refused.

    Attributes:
        data: Inline base64-encoded media bytes. Minimum length 1, maximum length
            MAXIMUM_AUDIO_BASE64_BYTES.
        format: Encoding of the supplied audio. Minimum length 1, maximum length 16.
    """

    data: str = Field(min_length=1, max_length=MAXIMUM_AUDIO_BASE64_BYTES)
    format: str = Field(min_length=1, max_length=16)


class _ChatAudioPart(_WireModel):
    """One Chat Completions ``input_audio`` content part.

    The Responses surface's official request schema defines no audio part on
    an input message and the live Responses API refuses audio input, so the
    part is decoded on the Chat surface only.

    Attributes:
        type: Fixed discriminator 'input_audio'.
        input_audio: Encoded audio and its format.
    """

    type: Literal["input_audio"]
    input_audio: _ChatInputAudio


_MAXIMUM_FILE_DATA_CHARACTERS = MAXIMUM_DOCUMENT_BASE64_BYTES + 128
"""Room for the largest inline document plus its ``data:`` URL preamble."""


class _ChatFile(_WireModel):
    """Chat Completions ``file`` payload: inline ``file_data`` or a ``file_id``.

    Exactly one of the inline bytes or the OpenAI Files handle is present;
    the optional filename accompanies either.

    Attributes:
        file_data: Inline document data. Minimum length 1.
        filename: Name of the supplied document.
        file_id: Identifier used to retrieve the stored file. Minimum length 1.
    """

    file_data: str | None = Field(
        default=None, min_length=1, max_length=_MAXIMUM_FILE_DATA_CHARACTERS
    )
    filename: str | None = Field(default=None, max_length=MAXIMUM_DOCUMENT_NAME_CHARACTERS)
    file_id: str | None = Field(default=None, min_length=1, max_length=_MAXIMUM_FILE_ID_CHARACTERS)

    @model_validator(mode="after")
    def _require_one_carrier(self) -> _ChatFile:
        """Require exactly one of ``file_data`` or ``file_id``."""
        if (self.file_data is None) == (self.file_id is None):
            raise ValueError("file needs exactly one of file_data or file_id")
        return self


class _ChatFilePart(_WireModel):
    """One Chat Completions ``file`` content part.

    Attributes:
        type: Fixed discriminator 'file'.
        file: Document content or reference.
    """

    type: Literal["file"]
    file: _ChatFile


class _ResponsesFilePart(_WireModel):
    """One Responses ``input_file`` content part.

    Exactly one of inline ``file_data``, a remote ``file_url``, or the
    ``file_id`` of a file the caller already uploaded to OpenAI Files is
    present.

    Attributes:
        type: Fixed discriminator 'input_file'.
        file_data: Inline document data. Minimum length 1.
        file_url: Location from which to fetch the document. Minimum length 1, maximum length 8192.
        filename: Name of the supplied document.
        file_id: Identifier used to retrieve the stored file. Minimum length 1.
    """

    type: Literal["input_file"]
    file_data: str | None = Field(
        default=None, min_length=1, max_length=_MAXIMUM_FILE_DATA_CHARACTERS
    )
    file_url: str | None = Field(default=None, min_length=1, max_length=8_192)
    filename: str | None = Field(default=None, max_length=MAXIMUM_DOCUMENT_NAME_CHARACTERS)
    file_id: str | None = Field(default=None, min_length=1, max_length=_MAXIMUM_FILE_ID_CHARACTERS)

    @model_validator(mode="after")
    def _require_one_carrier(self) -> _ResponsesFilePart:
        """Require exactly one of ``file_data``, ``file_url``, or ``file_id``."""
        carriers = sum(value is not None for value in (self.file_data, self.file_url, self.file_id))
        if carriers != 1:
            raise ValueError("input_file needs exactly one of file_data, file_url, or file_id")
        return self


_ContentPart = Annotated[
    _TextPart
    | _ChatImagePart
    | _ResponsesImagePart
    | _ChatVideoPart
    | _ChatAudioPart
    | _ChatFilePart
    | _ResponsesFilePart,
    Field(discriminator="type"),
]
"""One accepted content part on either OpenAI-style request surface."""


class _FunctionCall(_WireModel):
    """Function name and raw JSON argument string.

    Attributes:
        name: Tool name as declared on the request. Minimum length 1, maximum length 256.
        arguments: Serialized JSON arguments for this invocation. Maximum length 4000000.
    """

    name: str = Field(min_length=1, max_length=256)
    arguments: str = Field(max_length=4_000_000)


class _AssistantToolCall(_WireModel):
    """One assistant function call retained in request history.

    OpenCode-style callers attach an Anthropic ``cache_control`` to the last
    content part of recent messages; when that part is a tool call the hint
    lands inside this entry, so the supported ephemeral form is accepted and
    carried for the one wire that can honor it. ``extra_content`` carries
    Gemini's thought signature back with the call it was issued for;
    ``thought_signature`` is the same signature as some Gemini bridges spell
    it, directly on the call (see ``tool_call_extra_content``).

    Attributes:
        id: Identifier carried on the provider item. Minimum length 1.
        type: Fixed discriminator 'function'.
        function: Function declaration or invocation carried by this item.
        cache_control: Cache directive attached to the associated content.
        extra_content: Provider extensions attached to the call.
        thought_signature: Opaque signature retained when replaying a signed turn.
        index: Streaming delta ordinal, validated and dropped. Accumulators that assemble an
            assistant message from ``tool_calls`` stream deltas keep the delta's ``index`` on the
            finished call and replay it with the message; OpenAI ignores it on a request (2,069
            rejections across 99 organizations in the 7 days to 2026-09-15). It orders nothing
            here: the array position already does.
    """

    id: str = Field(min_length=1, max_length=MAXIMUM_TOOL_CALL_ID_CHARACTERS)
    type: Literal["function"] = "function"
    function: _FunctionCall
    cache_control: EphemeralCacheControl | None = None
    extra_content: ToolCallExtraContent | None = None
    thought_signature: ThoughtSignature | None = None
    index: int | None = Field(default=None, ge=0)

    @field_validator("thought_signature")
    @classmethod
    def _require_one_signature(cls, value: str | None, info: ValidationInfo) -> str | None:
        """Refuse a call whose two signature spellings name different signatures."""
        extra = info.data.get("extra_content")
        if value is not None and extra is not None and extra.google is not None:
            if extra.google.thought_signature != value:
                raise ValueError(
                    "the call carries two different thought signatures; send the one "
                    "Gemini returned, as 'extra_content.google.thought_signature' or "
                    "'thought_signature'"
                )
        return value


class _Message(_WireModel):
    """One OpenAI message with its content parts and assistant tool history.

    Assistant messages returned by this gateway (and by official OpenAI SDK
    clients) carry `refusal`, `annotations`, `audio`, and `function_call`
    keys even when they are empty. Callers echo those messages back verbatim
    on tool-call continuations, so the empty forms are accepted here; only a
    populated value is rejected as unsupported. A populated legacy
    ``function_call`` (and a ``role: "function"`` result) never reaches this
    model: :mod:`exp.runtime.openai_protocol.legacy_functions` rewrites both to
    ``tool_calls`` and a ``tool`` message first.

    LiteLLM's ``Message.model_dump()`` adds ``provider_specific_fields``,
    ``thinking_blocks``, ``reasoning_items``, and ``images`` to every
    assistant message, and agent loops that keep the message object echo the
    whole dump each turn. ``provider_specific_fields`` (any object) and
    ``thinking_blocks`` / ``reasoning_items`` (LiteLLM's documented shapes, see
    ``litellm_carriers``) are accepted, never forwarded, and disclosed as
    dropped when populated; ``images`` is accepted only empty.

    Attributes:
        role: Participant that contributed this message.
        content: Text or ordered content blocks sent by the participant.
        tool_calls: Tool invocations in assistant order.
        tool_call_id: Identifier joining a tool call to its result. Minimum length 1.
        name: Tool function name on a ``role: "tool"`` message. The legacy ``role: "function"``
            attribution many agent frameworks (hermes-agent among them) still send on every tool
            result; the provider serves it (probed live 2026-09-05, api.openai.com), and the field
            is baked into caller history, so rejecting it wedges whole sessions. It round-trips
            verbatim on OpenAI-family wires and drops with disclosure elsewhere. Other roles keep
            the named rejection.
        refusal: Refusal slot, required to be null.
        annotations: Provider annotations associated with this content.
        audio: Audio history slot, required to be null.
        function_call: Legacy function call slot, required to be null.
        provider_specific_fields: Additional message fields specific to the provider.
        thinking_blocks: Thinking blocks preserved in source order.
        reasoning_items: Reasoning items associated with this turn.
        images: Empty image list accepted on a replayed turn.
        reasoning_content: Provider reasoning text associated with this turn.
        reasoning: OpenRouter's plaintext reasoning on a replayed assistant turn. OpenRouter
            returns the model's reasoning as ``message.reasoning`` and documents passing it back on
            the next turn; the gateway folds it onto the same plaintext replay path as
            ``reasoning_content`` (:mod:`exp.runtime.openai_protocol.reasoning_replay`).
        reasoning_details: OpenRouter's structured reasoning blocks on a replayed assistant turn.
    """

    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | tuple[_ContentPart, ...] | None = None
    tool_calls: tuple[_AssistantToolCall | ChatCustomToolCall, ...] | None = None
    tool_call_id: str | None = Field(
        default=None, min_length=1, max_length=MAXIMUM_TOOL_CALL_ID_CHARACTERS
    )
    name: str | None = Field(default=None, min_length=1, max_length=256)
    refusal: None = None
    annotations: tuple[JsonObject, ...] | None = None
    audio: None = None
    function_call: None = None
    provider_specific_fields: JsonObject | None = None
    thinking_blocks: tuple[_litellm.LiteLLMThinkingBlockItem, ...] | None = None
    reasoning_items: tuple[_litellm.LiteLLMReasoningItem, ...] | None = None
    images: tuple[()] | None = None
    reasoning_content: str | None = Field(
        default=None,
        max_length=MAXIMUM_REASONING_CARRIER_BYTES,
    )
    reasoning: str | None = Field(default=None, max_length=MAXIMUM_REASONING_CARRIER_BYTES)
    reasoning_details: tuple[ReasoningDetail, ...] | None = None

    @property
    def image_capable_parts(self) -> tuple[_ContentPart, ...]:
        """Return this message's structured content parts, empty for plain text."""
        return () if self.content is None or isinstance(self.content, str) else self.content

    @property
    def history_tool_calls(self) -> tuple[_AssistantToolCall | ChatCustomToolCall, ...]:
        """Return retained assistant tool calls, treating a null list as empty."""
        return self.tool_calls or ()

    @model_validator(mode="after")
    def _require_role_fields(self) -> _Message:
        """Require tool linkage and assistant calls on their legal roles."""
        if (
            self.role == "assistant"
            and self.content is None
            and not self.history_tool_calls
            and self.reasoning_content is None
            and self.reasoning is None
            and not self.reasoning_details
        ):
            # A reasoning-only assistant turn is a shape the gateway itself
            # returns (an exposed rung's length-cut thinking turn: content null,
            # plaintext reasoning_content) and the provider accepts back.
            raise ValueError("assistant messages need content, tool calls, or reasoning_content")
        if self.role == "tool" and self.tool_call_id is None:
            raise ValueError("tool messages require tool_call_id")
        if self.role != "tool" and self.tool_call_id is not None:
            raise ValueError("tool_call_id is valid only for tool messages")
        if self.role != "tool" and self.name is not None:
            raise ValueError("name is valid only for tool messages")
        if self.role != "assistant" and self.history_tool_calls:
            raise ValueError("tool_calls are valid only for assistant messages")
        if self.role != "assistant" and (
            self.reasoning_content is not None
            or self.reasoning is not None
            or self.reasoning_details is not None
            or self.thinking_blocks
            or self.reasoning_items
        ):
            raise ValueError(
                "reasoning_content, reasoning, reasoning_details, thinking_blocks, and "
                "reasoning_items are valid only for assistant messages"
            )
        # User input, tool screenshots, and generated assistant images retain their parts.
        media = {type(part) for part in self.image_capable_parts} - {_TextPart}
        if media and self.role not in ("user", "tool", "assistant"):
            raise ValueError(
                "media parts are valid only for user messages "
                "(tool and assistant messages may carry image parts beside their text)"
            )
        if self.role in ("tool", "assistant") and media - {_ChatImagePart, _ResponsesImagePart}:
            raise ValueError(f"{self.role} messages carry only text and image parts")
        call_ids = tuple(call.id for call in self.history_tool_calls)
        if len(call_ids) != len(set(call_ids)):
            raise ValueError("assistant tool call IDs must be unique")
        return self


class _ResponseMessage(_Message):
    """Responses message item with its optional official discriminator.

    ``id``, ``status``, and ``phase`` are all independently optional: real
    Codex traffic mints ids on its own developer and user input messages and
    echoes assistant output items with id and phase but WITHOUT status
    (captured live 2026-08-29). Non-assistant identity is accepted and
    dropped; assistant identity is retained for replay.

    Attributes:
        type: Fixed discriminator 'message'.
        id: Identifier carried on the provider item. Minimum length 1, maximum length 256.
        status: Provider item lifecycle state retained for replay.
        phase: Phase of the assistant response.
    """

    type: Literal["message"] = "message"
    id: str | None = Field(default=None, min_length=1, max_length=256)
    status: _EchoedItemStatus | None = None
    phase: Literal["commentary", "final_answer"] | None = None

    @model_validator(mode="after")
    def _require_output_identity_pair(self) -> _ResponseMessage:
        """Bind output lifecycle markers without constraining official input status."""
        if self.role == "assistant" and self.status is not None and self.id is None:
            raise ValueError("Responses output message status requires an item id")
        if self.phase is not None and self.id is None:
            raise ValueError("Responses output message phase requires output identity")
        return self
