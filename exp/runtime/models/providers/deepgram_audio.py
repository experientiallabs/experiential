"""Deepgram request translation for the gateway's OpenAI audio surfaces.

Callers speak the OpenAI audio wire (``/v1/audio/speech`` and
``/v1/audio/transcriptions``); a Deepgram rung is dispatched on Deepgram's own
wire. This module is the whole translation, kept pure so admission can build
each rung's endpoint and body, or name the field that rung cannot honor:

- Speech posts ``{"text": ...}`` as JSON to ``/speak?model=...`` plus the
  output encoding in the query, and answers with the audio bytes. A lane serves
  one Aura model family (``aura-2``); the caller's ``voice`` picks the voice,
  which Deepgram addresses as the model ``aura-2-<voice>-<language>``.
- Transcription posts the raw audio bytes (``Content-Type`` is the upload's
  own type) to ``/listen?model=...&smart_format=true``; the data plane renders
  the caller's response format from Deepgram's one JSON answer and bills its
  ``metadata.duration``.

A request field the Deepgram wire cannot carry is refused on that field rather
than silently dropped. Voices resolve only against Deepgram's published Aura-2
voice list: Deepgram answers an unknown voice model with a permissions error,
which must never reach a provider as a credential failure.
"""

from __future__ import annotations

import re
from urllib.parse import urlencode

from exp.common.core.artifacts import JsonObject
from exp.runtime.gateway.audio_contracts import SpeechRequest, TranscriptionRequest
from exp.runtime.openai_protocol.errors import OpenAIProtocolError, unsupported_field

DEEPGRAM_BASE_URL = "https://api.deepgram.com/v1"
"""Deepgram API root; ``/speak`` and ``/listen`` hang below it."""

DEEPGRAM_AUDIO_DIALECT = "deepgram_audio"
"""Wire dialect naming a Deepgram audio rung to admission and the data plane."""

DEEPGRAM_SPEECH_MODEL = "aura-2"
"""The one model family a Deepgram speech lane serves; ``voice`` picks the voice."""

DEEPGRAM_AURA_2_VOICES: dict[str, tuple[str, ...]] = {
    "en": (
        "amalthea",
        "andromeda",
        "apollo",
        "arcas",
        "aries",
        "asteria",
        "athena",
        "atlas",
        "aurora",
        "callista",
        "cora",
        "cordelia",
        "delia",
        "draco",
        "electra",
        "harmonia",
        "helena",
        "hera",
        "hermes",
        "hyperion",
        "iris",
        "janus",
        "juno",
        "jupiter",
        "luna",
        "mars",
        "minerva",
        "neptune",
        "odysseus",
        "ophelia",
        "orion",
        "orpheus",
        "pandora",
        "phoebe",
        "pluto",
        "saturn",
        "selene",
        "thalia",
        "theia",
        "vesta",
        "zeus",
    ),
    "es": (
        "agustina",
        "alvaro",
        "antonia",
        "aquila",
        "carina",
        "celeste",
        "diana",
        "estrella",
        "gloria",
        "javier",
        "leon",
        "luciano",
        "nestor",
        "olivia",
        "selena",
        "silvia",
        "sirio",
        "valentina",
        "valerio",
    ),
    "de": ("aurelia", "elara", "fabian", "julius", "kara", "lara", "viktoria"),
    "fr": ("agathe", "hector"),
    "it": ("cesare", "cinzia", "demetra", "dionisio", "elio", "flavio", "livia", "maia", "melia"),
    "ja": ("ama", "ebisu", "fujin", "izanami", "uzume"),
    "nl": ("beatrix", "cornelia", "daphne", "hestia", "lars", "leda", "rhea", "roman", "sander"),
}
"""Deepgram's Aura-2 voices by language (``GET /v1/models``, 92 voices). Each
voice name is unique across languages, so a bare name resolves exactly."""

_VOICE_LANGUAGE: dict[str, str] = {
    name: language for language, names in DEEPGRAM_AURA_2_VOICES.items() for name in names
}
"""Each Aura-2 voice name mapped to its one language."""

DEEPGRAM_OPENAI_VOICES: dict[str, str] = {
    "alloy": "thalia",  # Clear, confident American feminine voice.
    "echo": "arcas",  # Natural, smooth American masculine voice.
    "fable": "draco",  # Warm British masculine storyteller.
    "onyx": "zeus",  # Deep, trustworthy American masculine voice.
    "nova": "luna",  # Friendly, natural young American feminine voice.
    "shimmer": "athena",  # Calm, smooth American feminine voice.
}
"""The classic OpenAI voice names mapped onto English Aura-2 voices, so an
OpenAI SDK caller's voice works on a Deepgram rung unchanged."""

DEEPGRAM_SPEED_LANGUAGES = frozenset({"en", "es"})
"""Languages whose Aura-2 voices accept ``speed`` (Deepgram TTS voice controls)."""

MINIMUM_DEEPGRAM_SPEED, MAXIMUM_DEEPGRAM_SPEED = 0.7, 1.5
"""The speech speed range Aura-2 accepts."""

MAXIMUM_DEEPGRAM_SPEECH_CHARACTERS = 2_000
"""The longest text one Deepgram ``/speak`` request accepts."""

DEEPGRAM_OUTPUT_FORMATS: dict[str, str] = {
    "mp3": "encoding=mp3",
    "opus": "encoding=opus&container=ogg",
    "aac": "encoding=aac",
    "flac": "encoding=flac",
    "wav": "encoding=linear16&container=wav",
    "pcm": "encoding=linear16&container=none&sample_rate=24000",
}
"""Each OpenAI speech format as Deepgram's output query: Ogg Opus, and raw PCM
as headerless 24 kHz 16-bit little-endian, exactly the OpenAI formats."""

_FULL_VOICE = re.compile(r"^aura-2-([a-z]+)-([a-z]{2})$")
"""A full Deepgram Aura-2 voice model id (``aura-2-thalia-en``)."""

_NAME_LANGUAGE = re.compile(r"^([a-z]+)-([a-z]{2})$")
"""A voice named with its language (``thalia-en``)."""

_LANGUAGE = re.compile(r"^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*$")
"""A BCP-47 style language tag, the only shape forwarded into the listen query."""

_MULTILINGUAL = "multi"
"""Deepgram's code-switching language, billed above the monolingual rate."""


def _english_only(model_id: str) -> bool:
    """Whether a Deepgram model is a domain variant, which transcribes English only.

    Only the general Nova models (``nova-3``, ``nova-3-general``, ``nova-2``,
    ``nova-2-general``) take other languages; every domain model
    (``nova-3-medical``, ``nova-2-meeting``, ...) is English.
    """
    family, _, domain = model_id.partition("-")
    if family != "nova":
        return False
    _generation, _, domain = domain.partition("-")
    return domain not in {"", "general"}


def _refusal(param: str, message: str) -> OpenAIProtocolError:
    """Build one field-specific 400 for a request a Deepgram rung cannot serve."""
    return unsupported_field(param, capability=True, message=message)


def deepgram_voice_model(model_id: str, voice: str) -> str | None:
    """Resolve a caller's voice to one Aura-2 voice model, or None when it names none.

    Args:
        model_id: The lane's served model family (``aura-2``).
        voice: A voice name (``thalia``), a name with its language
            (``thalia-en``), a full voice model id (``aura-2-thalia-en``), or
            a classic OpenAI voice name.

    Returns:
        The Deepgram voice model (``aura-2-thalia-en``), or None when the voice
        is not a published voice of the lane's family.
    """
    if model_id != DEEPGRAM_SPEECH_MODEL:
        return None
    key = voice.strip().lower()
    key = DEEPGRAM_OPENAI_VOICES.get(key, key)
    match = _FULL_VOICE.fullmatch(key) or _NAME_LANGUAGE.fullmatch(key)
    name, language = (match.group(1), match.group(2)) if match else (key, None)
    known = _VOICE_LANGUAGE.get(name)
    if known is None or (language is not None and language != known):
        return None
    return f"aura-2-{name}-{known}"


def deepgram_speech_target(
    speech_url: str, model_id: str, request: SpeechRequest
) -> tuple[str, JsonObject] | OpenAIProtocolError:
    """Build one Deepgram rung's speech endpoint and JSON body.

    Args:
        speech_url: The connection's ``/speak`` endpoint.
        model_id: Served Aura model family (``aura-2``).
        request: Canonical speech request.

    Returns:
        The full endpoint (voice model, output encoding, and any speed in the
        query) and the JSON body, or the field-specific 400 naming what this
        rung cannot honor.
    """
    if not isinstance(request.voice, str):
        return _refusal("voice", "This model takes a Deepgram voice name, not a custom voice.")
    if len(request.input) > MAXIMUM_DEEPGRAM_SPEECH_CHARACTERS:
        return _refusal(
            "input",
            f"This model speaks at most {MAXIMUM_DEEPGRAM_SPEECH_CHARACTERS} characters "
            "per request.",
        )
    voice_model = deepgram_voice_model(model_id, request.voice)
    if voice_model is None:
        return _refusal(
            "voice",
            "This model takes a Deepgram Aura-2 voice name (for example thalia or "
            "aura-2-thalia-en) or one of alloy, echo, fable, onyx, nova, or shimmer.",
        )
    if request.instructions is not None:
        return _refusal("instructions", "This model does not take delivery instructions.")
    query = f"model={voice_model}&{DEEPGRAM_OUTPUT_FORMATS[request.response_format or 'mp3']}"
    if request.speed is not None:
        if voice_model.rsplit("-", 1)[1] not in DEEPGRAM_SPEED_LANGUAGES:
            return _refusal("speed", "This voice does not take a speaking speed.")
        if not MINIMUM_DEEPGRAM_SPEED <= request.speed <= MAXIMUM_DEEPGRAM_SPEED:
            return _refusal(
                "speed",
                f"This model speaks at a speed from {MINIMUM_DEEPGRAM_SPEED} to "
                f"{MAXIMUM_DEEPGRAM_SPEED}.",
            )
        query += f"&speed={request.speed:g}"
    return f"{speech_url.rstrip('/')}?{query}", {"text": request.input}


def deepgram_transcription_url(
    transcriptions_url: str, model_id: str, request: TranscriptionRequest
) -> str | OpenAIProtocolError:
    """Build one Deepgram rung's pre-recorded ``/listen`` endpoint.

    The audio itself is the request body (the data plane posts the upload's
    bytes under its own content type). Smart formatting is always on, so the
    transcript carries punctuation and capitalization like the OpenAI models,
    and paragraphs are requested so its sentences become the ``verbose_json``
    segments. A domain model (``nova-3-medical``) is refused any language but
    English.
    Deepgram answers one JSON shape for every caller format (the data plane
    renders ``json``, ``text``, and ``verbose_json`` from it).

    Args:
        transcriptions_url: The connection's ``/listen`` endpoint.
        model_id: Served Deepgram model (``nova-3``, ``nova-2-meeting``).
        request: Canonical transcription request.

    Returns:
        The full endpoint, or the field-specific 400 naming what this rung
        cannot honor.
    """
    if request.prompt is not None:
        return _refusal("prompt", "This model does not take a transcription prompt.")
    if request.temperature is not None:
        return _refusal("temperature", "This model does not take a sampling temperature.")
    query: dict[str, str] = {"model": model_id, "smart_format": "true", "paragraphs": "true"}
    if request.language is not None:
        language = request.language
        if language.lower() == _MULTILINGUAL or not _LANGUAGE.fullmatch(language):
            return _refusal("language", "This model takes one ISO-639-1 or BCP-47 language code.")
        if _english_only(model_id) and language.lower().split("-", 1)[0] != "en":
            return _refusal("language", f"The Deepgram model {model_id} transcribes English only.")
        query["language"] = language
    return f"{transcriptions_url.rstrip('/')}?{urlencode(query)}"
