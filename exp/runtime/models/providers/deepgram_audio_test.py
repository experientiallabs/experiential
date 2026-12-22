"""Tests for translating OpenAI audio requests onto Deepgram's wire."""

from urllib.parse import parse_qs, urlsplit

import pytest

from exp.runtime.gateway.audio_contracts import SpeechRequest, TranscriptionRequest
from exp.runtime.models.providers.deepgram_audio import (
    DEEPGRAM_AURA_2_VOICES,
    DEEPGRAM_OPENAI_VOICES,
    deepgram_speech_target,
    deepgram_transcription_url,
    deepgram_voice_model,
)
from exp.runtime.openai_protocol.errors import OpenAIProtocolError

_SPEAK = "https://api.deepgram.com/v1/speak"
_LISTEN = "https://api.deepgram.com/v1/listen"
_SHA = "a" * 64


def _upload(**overrides: object) -> TranscriptionRequest:
    """Build one valid transcription request with field overrides."""
    fields: dict[str, object] = {
        "audio_bytes": 64_000,
        "audio_filename": "clip.wav",
        "audio_sha256": _SHA,
        "audio_duration_milli": 2_000,
    }
    fields.update(overrides)
    return TranscriptionRequest.model_validate(fields)


def _query(url: str) -> dict[str, list[str]]:
    """Parse one endpoint's query."""
    return parse_qs(urlsplit(url).query)


def test_the_voice_table_is_deepgrams_published_aura_2_set() -> None:
    """92 voices, each name in exactly one language; every OpenAI name maps to an English one."""
    names = [name for voices in DEEPGRAM_AURA_2_VOICES.values() for name in voices]
    assert len(names) == len(set(names)) == 92
    assert set(DEEPGRAM_OPENAI_VOICES) == {"alloy", "echo", "fable", "onyx", "nova", "shimmer"}
    assert set(DEEPGRAM_OPENAI_VOICES.values()) <= set(DEEPGRAM_AURA_2_VOICES["en"])


@pytest.mark.parametrize(
    ("voice", "model"),
    [
        ("thalia", "aura-2-thalia-en"),
        ("Thalia", "aura-2-thalia-en"),
        ("celeste-es", "aura-2-celeste-es"),
        ("aura-2-izanami-ja", "aura-2-izanami-ja"),
        ("onyx", "aura-2-zeus-en"),
        ("thalia-es", None),
        ("aura-2-nobody-en", None),
        ("aura-thalia-en", None),
        ("coral", None),
    ],
)
def test_voices_resolve_only_to_published_aura_2_voices(voice: str, model: str | None) -> None:
    """A bare name, a name with its language, or a full id resolves; anything else is None."""
    assert deepgram_voice_model("aura-2", voice) == model


def test_a_lane_outside_the_aura_2_family_resolves_no_voice() -> None:
    """Voices are Aura-2's: another served model id never yields a voice model."""
    assert deepgram_voice_model("aura-2-thalia-en", "thalia") is None


def test_speech_target_renders_voice_format_and_speed() -> None:
    """The voice model, encoding, and speed ride the query; the body is the text only."""
    request = SpeechRequest(input="Hello", voice="fable", response_format="pcm", speed=1.25)
    target = deepgram_speech_target(_SPEAK, "aura-2", request)
    assert not isinstance(target, OpenAIProtocolError)
    url, body = target
    assert url.startswith(f"{_SPEAK}?")
    assert _query(url) == {
        "model": ["aura-2-draco-en"],
        "encoding": ["linear16"],
        "container": ["none"],
        "sample_rate": ["24000"],
        "speed": ["1.25"],
    }
    assert body == {"text": "Hello"}
    default = deepgram_speech_target(_SPEAK, "aura-2", SpeechRequest(input="Hi", voice="alloy"))
    assert not isinstance(default, OpenAIProtocolError)
    assert _query(default[0]) == {"model": ["aura-2-thalia-en"], "encoding": ["mp3"]}


@pytest.mark.parametrize(
    ("response_format", "query"),
    [
        ("opus", {"encoding": ["opus"], "container": ["ogg"]}),
        ("aac", {"encoding": ["aac"]}),
        ("flac", {"encoding": ["flac"]}),
        ("wav", {"encoding": ["linear16"], "container": ["wav"]}),
    ],
)
def test_every_openai_format_maps_to_a_deepgram_encoding(
    response_format: str, query: dict[str, list[str]]
) -> None:
    """Deepgram produces every OpenAI speech format."""
    request = SpeechRequest.model_validate(
        {"input": "Hi", "voice": "luna", "response_format": response_format}
    )
    target = deepgram_speech_target(_SPEAK, "aura-2", request)
    assert not isinstance(target, OpenAIProtocolError)
    assert _query(target[0]) == {"model": ["aura-2-luna-en"], **query}


@pytest.mark.parametrize(
    ("fields", "param"),
    [
        ({"voice": "coral"}, "voice"),
        ({"voice": {"id": "voice_1234"}}, "voice"),
        ({"speed": 0.5}, "speed"),
        ({"speed": 2.0}, "speed"),
        ({"voice": "julius", "speed": 1.1}, "speed"),
        ({"instructions": "calm"}, "instructions"),
        ({"voice": {"id": "thalia"}}, "voice"),
        ({"input": "a" * 2_001}, "input"),
    ],
)
def test_speech_options_deepgram_cannot_carry_are_refused(
    fields: dict[str, object], param: str
) -> None:
    """Each unsupported option names its own field (speed is English and Spanish only)."""
    request = SpeechRequest.model_validate({"input": "Hi", "voice": "alloy", **fields})
    refused = deepgram_speech_target(_SPEAK, "aura-2", request)
    assert isinstance(refused, OpenAIProtocolError)
    assert (refused.status_code, refused.detail.param) == (400, param)


def test_transcription_url_carries_model_formatting_and_language() -> None:
    """The model, smart formatting, and any language ride the query; nothing else."""
    url = deepgram_transcription_url(_LISTEN, "nova-2-meeting", _upload(language="en-US"))
    assert isinstance(url, str)
    assert url.startswith(f"{_LISTEN}?")
    assert _query(url) == {
        "model": ["nova-2-meeting"],
        "smart_format": ["true"],
        "paragraphs": ["true"],
        "language": ["en-US"],
    }
    verbose = _upload(response_format="verbose_json", timestamp_granularities=("word", "segment"))
    bare = deepgram_transcription_url(_LISTEN, "nova-3", verbose)
    assert isinstance(bare, str)
    assert _query(bare) == {"model": ["nova-3"], "smart_format": ["true"], "paragraphs": ["true"]}
    general = deepgram_transcription_url(_LISTEN, "nova-2", _upload(language="es"))
    assert isinstance(general, str)
    assert _query(general)["language"] == ["es"]


@pytest.mark.parametrize(
    ("fields", "param"),
    [
        ({"prompt": "names"}, "prompt"),
        ({"temperature": 0.2}, "temperature"),
        ({"language": "multi"}, "language"),
        ({"language": "en&x=1"}, "language"),
    ],
)
def test_transcription_options_deepgram_cannot_carry_are_refused(
    fields: dict[str, object], param: str
) -> None:
    """A prompt, temperature, multilingual mode, or a malformed language is refused."""
    refused = deepgram_transcription_url(_LISTEN, "nova-3", _upload(**fields))
    assert isinstance(refused, OpenAIProtocolError)
    assert (refused.status_code, refused.detail.param) == (400, param)


@pytest.mark.parametrize("model", ["nova-3-medical", "nova-2-meeting", "nova-2-phonecall"])
def test_a_domain_model_is_refused_a_language_other_than_english(model: str) -> None:
    """Deepgram's domain models transcribe English only."""
    english = deepgram_transcription_url(_LISTEN, model, _upload(language="en-US"))
    assert isinstance(english, str)
    refused = deepgram_transcription_url(_LISTEN, model, _upload(language="es"))
    assert isinstance(refused, OpenAIProtocolError)
    assert (refused.status_code, refused.detail.param) == (400, "language")
