# Copyright (c) 2026 Experiential Labs. All rights reserved.

"""Realistic worst-case token estimation for one physical gateway attempt.

The planning ``(input, output)`` token bound a single dispatch can consume, per
API surface. It is what :func:`exp.runtime.gateway.budgets.maximum_attempt_cost_nano_usd`
prices, and what the platform's free-tier and token-rate-limit windows reserve
in flight (released to the settled truth on finish). The input half counts the
prompt the provider actually reads with a real BPE tokenizer and adds explicit
headroom; it is an estimate with documented margins, not an upper bound, and
settlement always replaces it with the provider's exact usage. Lives in its
own module so ``budgets`` stays under the repo's hand-authored line ceiling.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import assert_never

from pydantic import JsonValue

from exp.common.models.content import (
    AudioContentPart,
    DocumentContentPart,
    ImageContentPart,
    TextContentPart,
    VideoContentPart,
)
from exp.common.models.gateway_catalog import ExactModelDeployment
from exp.common.models.model import ModelMessage
from exp.runtime.gateway.audio_contracts import (
    AUDIO_INPUT_TOKEN_SLACK,
    TRANSCRIPTION_AUDIO_TOKENS_PER_SECOND,
    SpeechRequest,
    TranscriptionRequest,
)
from exp.runtime.gateway.contracts import GatewayRequest
from exp.runtime.gateway.decisions_contracts import DecisionRequest
from exp.runtime.gateway.embeddings_contracts import EmbeddingsRequest, ServingRequest
from exp.runtime.gateway.images_contracts import ImagesRequest
from exp.runtime.gateway.json_object import JSON_OBJECT_SYSTEM_INSTRUCTION
from exp.runtime.gateway.replay_identity import shared_provider_replay_authority
from exp.runtime.gateway.reservation_tokenizer import reservation_token_bound
from exp.runtime.gateway.video.contracts import VideoRequest
from exp.runtime.models.providers.generation_parameter_validation import require_output_bound

INPUT_TOKEN_HEADROOM_PERCENT = 15
"""Multiplicative margin on the counted prompt.

Covers tokenizer drift between the counting BPE and the dispatched model
plus provider-side prompt framing this module does not render (tool-schema
rendering, role separators, cache breakpoints). The estimate is a planning
number: an over-run on one attempt is charged at settlement, so the margin
only needs to keep typical requests from leaking past caps, never to bound
adversarial content.
"""

MESSAGE_FRAMING_TOKENS = 4
"""Role, separator, and priming tokens providers wrap around each message."""

TOOL_FRAMING_TOKENS = 12
"""Per-definition wrapper tokens when a provider renders a tool schema."""

TOOLS_PRESENT_TOKENS = 400
"""Fixed tool-use system prompt a provider injects when any tool is declared
(Anthropic's is documented in the 260 to 400 token range; OpenAI's namespace
preamble is smaller and covered by the same allowance)."""

IMAGE_TOKENS = 2_048
"""Planning tokens per image regardless of carrier: at or above the largest
published per-image charge (Anthropic caps at about 1,600; OpenAI high-detail
tiling and patch-multiplier models stay under this figure)."""

DOCUMENT_TOKENS = 16_384
"""Planning tokens for a document the gateway cannot size (a URL or handle)."""

DOCUMENT_BYTES_PER_TOKEN = 32
"""Decoded PDF bytes per planning token for inline documents: a text page
(tens of kilobytes) lands near its real few-thousand-token charge and a
scanned page (hundreds of kilobytes) over-reserves rather than under."""

DOCUMENT_TOKENS_FLOOR = 2_048
"""Smallest inline-document reservation (one dense page)."""

VIDEO_TOKENS = 32_768
"""Planning tokens for a video the gateway cannot size (a URL or handle):
about two minutes at Gemini's published per-second rate."""

VIDEO_BYTES_PER_TOKEN = 128
"""Decoded video bytes per planning token for inline clips."""

VIDEO_TOKENS_FLOOR = 4_096
"""Smallest inline-video reservation."""

AUDIO_BYTES_PER_TOKEN = 256
"""Decoded audio bytes per planning token for inline clips (about four times
the published per-second rate on compressed audio)."""

AUDIO_TOKENS_FLOOR = 1_024
"""Smallest inline-audio reservation."""

OPAQUE_BYTES_PER_TOKEN = 4
"""Decoded bytes per token for opaque provider carriers (encrypted reasoning,
signatures, sealed content). Their base64 text would tokenize at about 1.5
bytes per token, several times what the provider charges once it decrypts
the carrier back into prose, so the decoded length stands in for the prose.
"""

OPAQUE_MINIMUM_CHARACTERS = 256
"""Shortest string treated as an opaque base64 carrier; anything shorter is
counted as text (a long identifier costs a few extra tokens, never fewer)."""

_OPAQUE_BASE64 = re.compile(r"[A-Za-z0-9+/_=-]{256,}")


def worst_case_attempt_tokens(
    request: ServingRequest,
    deployment: ExactModelDeployment,
) -> tuple[int, int]:
    """Planning ``(input, output)`` tokens for one call.

    Embeddings and image requests consume no completion output, so they reserve
    their estimated input and zero output; a completion reserves its estimated
    input (prompt, tools, media, replayed carriers) and its clamped max output.
    Decisions reserve their own per-question input and output allowances.
    """
    return worst_case_input_tokens(request), worst_case_output_tokens(request, deployment)


class PromptTokenMemo:
    """One request's tokenized prompt, kept so a second count reuses the tokenizer pass.

    Admission counts the public prompt for the Messages start frame and the
    first reservation counts the provider prompt; both walks join the same
    text whenever the two requests carry the same prompt. The memo keeps the
    last joined text with its bound, and a count whose joined text is equal
    (one string comparison) takes the remembered bound instead of
    tokenizing again. Unequal text is tokenized afresh and remembered, so
    the result is always exactly what an uncached count returns. The pair is
    swapped as one reference, so a count racing another thread at worst
    tokenizes again.
    """

    def __init__(self) -> None:
        """Start with nothing tokenized."""
        self._last: tuple[str, int] | None = None
        self._walk: tuple[tuple[object, ...], _PromptCounter] | None = None

    def counter(self, request: GatewayRequest) -> _PromptCounter:
        """Return :func:`_prompt_counter` of ``request``, walking an equal prompt once.

        The public and provider requests share their message and tool tuples
        and, unless shaping changed a provider setting, an equal replay
        envelope (whose carrier lists are one shared walk), so the reservation
        reuses the admission's walk. The key holds every input the walk reads.
        """
        key = (
            request.messages,
            request.tools,
            request.json_object_output,
            request.structured_text,
            shared_provider_replay_authority(request),
        )
        last = self._walk
        if (
            last is not None
            and last[0][0] is key[0]
            and last[0][1] is key[1]
            and last[0][2:] == key[2:]
        ):
            return last[1]
        counter = _prompt_counter(request)
        self._walk = (key, counter)
        return counter

    def bound(self, text: str) -> int:
        """Return :func:`reservation_token_bound` of ``text``, tokenizing at most once per text."""
        last = self._last
        if last is not None and last[0] == text:
            return last[1]
        tokens = reservation_token_bound(text)
        self._last = (text, tokens)
        return tokens

    def reservation(self, request: ServingRequest) -> int:
        """Return :func:`worst_case_input_tokens` of ``request``, then release the remembered text.

        The reservation is the last count that can reuse the admission's pass,
        so the joined copy of a long prompt is not kept for the request's life.
        """
        tokens = worst_case_input_tokens(request, self)
        self._last = None
        self._walk = None
        return tokens


def worst_case_input_tokens(request: ServingRequest, memo: PromptTokenMemo | None = None) -> int:
    """Realistic input tokens for one request, with explicit headroom.

    Deployment-independent, and the only expensive half of the estimate (it
    walks and tokenizes the whole prompt once), so a ladder walk computes it
    once and pairs it with each candidate's cheap output clamp. The result is
    the tokenized prompt text plus per-message and per-tool framing, media
    planning constants, and decoded-length proxies for opaque carriers, all
    scaled by :data:`INPUT_TOKEN_HEADROOM_PERCENT`. Decisions instead use their
    byte-based per-question reservation, which already includes protocol overhead.
    ``memo`` reuses a tokenizer pass over the same prompt text (see
    :class:`PromptTokenMemo`); the result is identical with or without it.
    """
    if isinstance(request, DecisionRequest):
        return request.input_token_reservation
    return _counter(request, memo).total(memo)


def counted_input_tokens(request: ServingRequest, memo: PromptTokenMemo | None = None) -> int:
    """The counted prompt for one request, before any headroom.

    The same walk as :func:`worst_case_input_tokens` without the reservation
    scaling: the figure a caller is shown as its input count (the Messages
    ``message_start`` placeholder for an OpenAI-wire upstream, the
    ``count_tokens`` answer). It is the gateway's own tokenizer estimate,
    never a provider report, and it never reaches the ledger: the reservation
    keeps its headroom and settlement keeps the provider's meters. Decisions
    expose their byte-based planning count here, never a provider usage report.
    ``memo`` is the same optional tokenizer-pass reuse as for the reservation.
    """
    return _counter(request, memo).counted(memo)


def _counter(request: ServingRequest, memo: PromptTokenMemo | None) -> _PromptCounter:
    """Walk ``request``'s prompt, through ``memo`` for a completion request."""
    if memo is not None and isinstance(request, GatewayRequest):
        return memo.counter(request)
    return _prompt_counter(request)


def _prompt_counter(request: ServingRequest) -> _PromptCounter:
    """Walk one request's prompt into a counter, once."""
    counter = _PromptCounter()
    match request:
        case DecisionRequest():
            counter.fixed(request.input_token_reservation)
        case EmbeddingsRequest():
            for item in request.inputs:
                if isinstance(item, str):
                    counter.text(item)
                else:
                    counter.fixed(len(item))
        case ImagesRequest() | VideoRequest():
            counter.text(request.prompt)
        case SpeechRequest():
            # Audio rungs enforce this count as a settle ceiling, so text is
            # bounded by its UTF-8 length (no byte-level tokenizer emits more
            # tokens than bytes), never by the planning tokenizer's estimate.
            counter.fixed(_utf8_length(request.input))
            if request.instructions is not None:
                counter.fixed(_utf8_length(request.instructions))
            counter.fixed(AUDIO_INPUT_TOKEN_SLACK)
        case TranscriptionRequest():
            # The provider meters the audio as input tokens at a fixed rate per
            # second, beside the optional prompt's text (bounded as for speech).
            counter.fixed(_utf8_length(request.prompt or ""))
            counter.fixed(request.maximum_audio_seconds * TRANSCRIPTION_AUDIO_TOKENS_PER_SECOND)
            counter.fixed(AUDIO_INPUT_TOKEN_SLACK)
        case GatewayRequest():
            _count_completion_prompt(request, counter)
        case _:  # pragma: no cover - exhaustive over the ServingRequest union.
            assert_never(request)
    return counter


def _utf8_length(text: str) -> int:
    """Upper bound on the tokens any byte-level tokenizer reads from ``text``."""
    return len(text.encode())


def _count_completion_prompt(request: GatewayRequest, counter: _PromptCounter) -> None:
    """Feed everything a provider reads for one chat/responses call to ``counter``."""
    for message in request.messages:
        counter.fixed(MESSAGE_FRAMING_TOKENS)
        if message.content is not None:
            counter.text(message.content)
        if message.tool_call_id is not None:
            counter.text(message.tool_call_id)
        for call in message.tool_calls:
            counter.text(call.call_id)
            counter.text(call.name)
            # A retained verbatim argument string is what the provider re-reads;
            # its parsed twin would count the same payload twice.
            if call.raw_arguments is None:
                counter.json(call.arguments)
        for part in message.content_parts:
            _count_content_part(part, counter)
    if request.tools:
        counter.fixed(TOOLS_PRESENT_TOKENS)
    for tool in request.tools:
        counter.fixed(TOOL_FRAMING_TOKENS)
        counter.text(tool.name)
        if tool.description is not None:
            counter.text(tool.description)
        counter.json(tool.parameters)
    if request.json_object_output:
        # Every wire receives the object instruction, including native JSON
        # modes whose provider requires JSON to be named in the input.
        counter.fixed(MESSAGE_FRAMING_TOKENS)
        counter.text(JSON_OBJECT_SYSTEM_INSTRUCTION)
    if request.structured_text is not None:
        counter.text(request.structured_text.name)
        if request.structured_text.description is not None:
            counter.text(request.structured_text.description)
        counter.json(request.structured_text.json_schema)
    # Excluded provider carriers (replayed reasoning, native items, verbatim
    # configs, retained raw arguments) are provider-read input the plain
    # message fields miss; the replay envelope holds exactly that set.
    replay_envelope = shared_provider_replay_authority(request)
    if replay_envelope is not None:
        counter.json(replay_envelope)


def media_input_tokens(messages: Iterable[ModelMessage]) -> int:
    """Planning tokens for the media parts of ``messages``, without headroom.

    Text parts add nothing: they already flatten into the message content.
    """
    counter = _PromptCounter()
    for message in messages:
        for part in message.content_parts:
            _count_content_part(part, counter)
    return counter.counted()


def _count_content_part(
    part: TextContentPart
    | ImageContentPart
    | VideoContentPart
    | AudioContentPart
    | DocumentContentPart,
    counter: _PromptCounter,
) -> None:
    """Include multimodal parts in the request token estimate.

    Add one multimodal part's planning tokens (text parts already flatten
    into the message content, so they add nothing here).
    """
    match part:
        case TextContentPart():
            return
        case ImageContentPart():
            counter.fixed(IMAGE_TOKENS)
        case DocumentContentPart():
            if part.name is not None:
                counter.text(part.name)
            if part.data is None:
                counter.fixed(DOCUMENT_TOKENS)
            else:
                counter.fixed(
                    max(
                        DOCUMENT_TOKENS_FLOOR,
                        _decoded_length(part.data) // DOCUMENT_BYTES_PER_TOKEN,
                    )
                )
        case VideoContentPart():
            if part.data is None:
                counter.fixed(VIDEO_TOKENS)
            else:
                counter.fixed(
                    max(VIDEO_TOKENS_FLOOR, _decoded_length(part.data) // VIDEO_BYTES_PER_TOKEN)
                )
        case AudioContentPart():
            counter.fixed(
                max(AUDIO_TOKENS_FLOOR, _decoded_length(part.data) // AUDIO_BYTES_PER_TOKEN)
            )
        case _:  # pragma: no cover - exhaustive over the content-part union.
            assert_never(part)


def _decoded_length(base64_text: str) -> int:
    """Return the byte length a standard base64 string decodes to."""
    padding = len(base64_text) - len(base64_text.rstrip("="))
    return (len(base64_text) * 3) // 4 - padding


class _PromptCounter:
    """Accumulates one request's prompt into a single tokenizer pass.

    Text chunks are joined and encoded exactly once in :meth:`total`; fixed
    planning tokens and opaque-carrier proxies are summed alongside so the
    tokenizer never sees a multi-kilobyte base64 blob it would over-count.
    """

    def __init__(self) -> None:
        """Start an empty prompt."""
        self._chunks: list[str] = []
        self._fixed = 0
        self._opaque_bytes = 0

    def fixed(self, tokens: int) -> None:
        """Add a planning constant."""
        self._fixed += tokens

    def text(self, text: str) -> None:
        """Add prose the provider tokenizes as-is."""
        if text:
            self._chunks.append(text)

    def json(self, value: JsonValue) -> None:
        """Add a JSON payload the provider renders into the prompt.

        Keys and scalars are tokenized as compact JSON, since that is how
        schemas, arguments, and native items reach the model. Long base64
        runs (encrypted reasoning, signatures, inline media inside native
        items) are lifted out first and counted by decoded length.
        """
        scrubbed = self._scrub(value)
        self._chunks.append(json.dumps(scrubbed, ensure_ascii=False, separators=(",", ":")))

    def _scrub(self, value: JsonValue) -> JsonValue:
        """Return ``value`` with opaque carriers replaced by empty strings."""
        if isinstance(value, str):
            if len(value) >= OPAQUE_MINIMUM_CHARACTERS and _OPAQUE_BASE64.fullmatch(value):
                self._opaque_bytes += _decoded_length(value)
                return ""
            return value
        if isinstance(value, dict):
            return {key: self._scrub(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._scrub(item) for item in value]
        return value

    def counted(self, memo: PromptTokenMemo | None = None) -> int:
        """Tokenize the gathered prompt once, without headroom.

        The tokenizer reads at most a bounded window of the prompt; text past
        it is bounded by its UTF-8 length (never fewer than its BPE tokens), so
        an oversized prompt over-reserves rather than holding a bridge thread.
        A ``memo`` that already tokenized this exact text returns its bound.
        """
        counted = 0
        if self._chunks:
            text = "\n".join(self._chunks)
            counted = reservation_token_bound(text) if memo is None else memo.bound(text)
        return counted + self._fixed + self._opaque_bytes // OPAQUE_BYTES_PER_TOKEN

    def total(self, memo: PromptTokenMemo | None = None) -> int:
        """The counted prompt scaled by the reservation headroom."""
        return (self.counted(memo) * (100 + INPUT_TOKEN_HEADROOM_PERCENT) + 99) // 100


def worst_case_output_tokens(
    request: ServingRequest,
    deployment: ExactModelDeployment,
) -> int:
    """Worst-case output tokens one deployment could emit for this request."""
    match request:
        case EmbeddingsRequest() | ImagesRequest() | VideoRequest():
            return 0
        case SpeechRequest() | TranscriptionRequest():
            capabilities = deployment.capabilities
            maximum = None if capabilities is None else capabilities.maximum_output_tokens
            # A token lane without a ceiling is never admitted (billing_mode);
            # a unit lane bills characters or seconds, so its token bound is moot.
            return maximum or 0
        case DecisionRequest():
            return request.output_token_reservation
        case GatewayRequest():
            capabilities = deployment.capabilities
            return require_output_bound(
                request,
                capabilities.maximum_output_tokens if capabilities is not None else None,
                capabilities.context_window_tokens if capabilities is not None else None,
            )
        case _:  # pragma: no cover - exhaustive over the ServingRequest union.
            assert_never(request)
