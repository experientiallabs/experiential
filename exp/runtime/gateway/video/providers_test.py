"""Shared video wire profiles, scripted transports and contract tests."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable

import httpx

from exp.runtime.gateway.video.providers import video_dialect
from exp.runtime.models.providers.base import GatewayWireProfile

_VEO = GatewayWireProfile(
    dialect="gemini_generate_content",
    url="https://generativelanguage.googleapis.com/v1beta/models/veo:streamGenerateContent",
    videos_url="https://generativelanguage.googleapis.com/v1beta/models/veo:predictLongRunning",
    headers={"x-goog-api-key": "secret"},
    model_id="veo-3.1-fast-generate-preview",
)
_XAI = GatewayWireProfile(
    dialect="openai_compatible",
    url="https://api.x.ai/v1/chat/completions",
    videos_url="https://api.x.ai/v1/videos/generations",
    headers={"authorization": "Bearer secret"},
    model_id="grok-imagine-video",
)

Handler = Callable[[httpx.Request], httpx.Response]


def _http(handler: Handler) -> Callable[[], httpx.Client]:
    """Build an HTTP factory over one scripted handler."""
    return lambda: httpx.Client(transport=httpx.MockTransport(handler))


def _answer(status: int, payload: object) -> Handler:
    """A handler answering every request with one JSON response."""
    return lambda request: httpx.Response(status, json=payload)


def test_video_dialect_reads_the_profile() -> None:
    """Gemini and xAI-origin profiles speak a video dialect; others do not."""
    assert video_dialect(_VEO) == "veo"
    assert video_dialect(_XAI) == "xai_videos"
    no_video = GatewayWireProfile(dialect="openai_compatible", url="https://x/v1/chat/completions")
    assert video_dialect(no_video) is None


def test_video_contracts_and_engine_load_without_video_implementations() -> None:
    """Import contracts before the engine in a fresh interpreter to expose hidden dependencies."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys

import exp.runtime.gateway.video.output
import exp.runtime.gateway.video.providers
import exp.runtime.gateway.video.store

implementations = {
    "exp.runtime.gateway.video.memory_output",
    "exp.runtime.gateway.video.provider_http",
    "exp.runtime.gateway.video.registry",
    "exp.runtime.gateway.video.sqlite_store",
    "exp.runtime.gateway.video.veo",
    "exp.runtime.gateway.video.xai",
}
loaded = (implementations | {
    "exp.runtime.gateway.public_egress",
    "exp.runtime.gateway.video.engine",
    "exp.runtime.models.providers",
}).intersection(sys.modules)
assert not loaded, sorted(loaded)

import exp.runtime.gateway.video.engine

loaded = implementations.intersection(sys.modules)
assert not loaded, sorted(loaded)
""",
        ],
        check=True,
        timeout=30,
    )
