"""Tests for the audio-only Deepgram connection client."""

from typing import cast

import pytest

from exp.common.auth.env_names import CANONICAL_API_KEY_ENV
from exp.common.models import BillingSource, ModelRequest, ModelSnapshot
from exp.runtime.models.providers.deepgram import DeepgramClient
from exp.runtime.models.providers.deepgram_audio import DEEPGRAM_AUDIO_DIALECT
from exp.runtime.models.providers.errors import ProviderCapabilityError
from exp.runtime.models.registry import SUPPORTED_PROVIDERS


def _client() -> DeepgramClient:
    """Build one client against a loopback base URL."""
    return DeepgramClient(
        model=ModelSnapshot(
            billing_source=BillingSource.HOST_MANAGED,
            provider="deepgram",
            model_id="nova-3",
            capabilities_sha256="a" * 64,
            connection_sha256="b" * 64,
        ),
        api_key="key-canary",
        base_url="http://127.0.0.1:9/v1/",
    )


def test_wire_profile_names_speak_listen_and_the_token_scheme() -> None:
    """The profile carries Deepgram's endpoints and its ``Token`` authorization."""
    profile = _client().gateway_wire_profile()
    assert profile.dialect == DEEPGRAM_AUDIO_DIALECT
    assert profile.speech_url == "http://127.0.0.1:9/v1/speak"
    assert profile.transcriptions_url == "http://127.0.0.1:9/v1/listen"
    assert dict(profile.headers) == {"authorization": "Token key-canary"}
    assert profile.model_id == "nova-3"
    assert "key-canary" not in repr(profile)


def test_completion_is_refused_and_the_provider_is_registered() -> None:
    """Deepgram serves no chat; the runtime registry can construct it from its key variable."""
    with pytest.raises(ProviderCapabilityError):
        _client().complete(cast(ModelRequest, None))
    assert "deepgram" in SUPPORTED_PROVIDERS
    assert CANONICAL_API_KEY_ENV["deepgram"] == "DEEPGRAM_API_KEY"
