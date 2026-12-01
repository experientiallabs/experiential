"""Deepgram connection: speech and transcription on Deepgram's own wire.

Deepgram serves no chat or embeddings; a connection exists only so the
gateway's audio surfaces can dispatch to it. The client therefore describes
its wire for the native data plane (the ``Authorization: Token`` header and the
``/speak`` and ``/listen`` endpoints) and refuses completion. Request
translation lives in :mod:`exp.runtime.models.providers.deepgram_audio`.
"""

from __future__ import annotations

from exp.common.core.artifacts import JsonObject
from exp.common.models import ModelRequest, ModelResponse
from exp.runtime.models.providers.base import GatewayWireProfile, ProviderHttpClient
from exp.runtime.models.providers.deepgram_audio import DEEPGRAM_AUDIO_DIALECT
from exp.runtime.models.providers.errors import ProviderCapabilityError


class DeepgramClient(ProviderHttpClient):
    """One Deepgram connection serving only the gateway's audio surfaces."""

    def complete(self, request: ModelRequest) -> ModelResponse:
        """Refuse completion: Deepgram is an audio-only provider.

        Args:
            request: The completion request, never served.

        Raises:
            ProviderCapabilityError: Always; chat has no Deepgram wire.
        """
        del request
        raise ProviderCapabilityError(capability="chat_completion")

    def gateway_wire_profile(self) -> GatewayWireProfile:
        """Return the Deepgram audio wire for the native data plane.

        ``url`` names the speech endpoint only because the profile requires
        one; no chat dispatch can reach it (admission routes only audio
        surfaces to this dialect). Admission renders each request's full
        endpoint (voice model, encoding, language) from these two endpoints.
        """
        speech_url = f"{self._base_url}/speak"
        return GatewayWireProfile(
            dialect=DEEPGRAM_AUDIO_DIALECT,
            url=speech_url,
            speech_url=speech_url,
            transcriptions_url=f"{self._base_url}/listen",
            headers=self._headers(),
            model_id=self._model.model_id,
            timeout_seconds=self._timeout_seconds,
        )

    def _headers(self) -> dict[str, str]:
        """Deepgram authenticates an API key as ``Authorization: Token <key>``."""
        return {"authorization": f"Token {self._api_key}"}

    def _completion_path(self) -> str:
        """No completion route exists; see :meth:`complete`."""
        raise ProviderCapabilityError(capability="chat_completion")

    def _build_request(self, request: ModelRequest) -> JsonObject:
        """No completion body exists; see :meth:`complete`."""
        del request
        raise ProviderCapabilityError(capability="chat_completion")

    def _parse_response(self, payload: JsonObject, *, latency_seconds: float) -> ModelResponse:
        """No completion answer exists; see :meth:`complete`."""
        del payload, latency_seconds
        raise ProviderCapabilityError(capability="chat_completion")
