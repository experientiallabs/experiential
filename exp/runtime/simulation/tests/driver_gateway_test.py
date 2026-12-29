"""Check what the task driver reads after the native gateway rewrites a provider reply."""

import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from exp.common.models import ModelCapabilities
from exp.runtime.gateway.lifecycle_test import _configured_gateway
from exp.runtime.gateway.tests.launch_test import _provider_frame, _ServedGateway, _unused_port
from exp.runtime.simulation.driver import Gateway, Json


@pytest.mark.parametrize(
    ("delta", "finish_reason", "content"),
    [
        ({"content": "ok"}, "stop", "ok"),
        ({"refusal": "I can't help."}, "stop", "I can't help."),
        ({}, "stop", None),
        ({}, "content_filter", None),
        ({}, "safety", None),
        ({}, "content_filtered", None),
        ({}, "sensitive", None),
    ],
)
def test_only_text_the_provider_sent_becomes_an_answer(
    served_reply: dict[str, dict[str, str]],
    delta: dict[str, str],
    finish_reason: str,
    content: Json,
) -> None:
    """A filtered reply reaches the driver looking empty, so it must not become an answer."""
    served_reply.update(delta=delta, end={"finish_reason": finish_reason})
    reply = Gateway()({"model": "coding", "messages": [{"role": "user", "content": "hi"}]})
    assert reply["content"] == content


@pytest.fixture
def served_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[dict[str, dict[str, str]]]:
    """Serve a native gateway over a fake provider and yield the reply it will stream.

    Args:
        tmp_path: Root of the gateway configuration.
        monkeypatch: Scopes the provider and gateway settings to one test.

    Yields:
        A mapping the test fills with the provider's `delta` and closing `end` fields.
    """
    reply: dict[str, dict[str, str]] = {}

    class Provider(BaseHTTPRequestHandler):
        """An OpenAI-compatible upstream streaming the configured reply."""

        def do_POST(self) -> None:  # noqa: N802
            """Stream one delta, its finish reason and usage."""
            self.rfile.read(int(self.headers["content-length"]))
            delta = {"role": "assistant", **reply["delta"]}
            frames = (
                _provider_frame({"choices": [{"index": 0, "delta": delta}]})
                + _provider_frame({"choices": [{"index": 0, "delta": {}, **reply["end"]}]})
                + _provider_frame(
                    {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 1}}
                )
                + b"data: [DONE]\n\n"
            )
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", str(len(frames)))
            self.end_headers()
            self.wfile.write(frames)

        def log_message(self, format: str, *args: object) -> None:
            """Stay quiet."""

    provider = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    threading.Thread(target=provider.serve_forever, daemon=True).start()
    monkeypatch.setenv("TEST_PROVIDER_KEY", "synthetic-provider-key")
    _, key = _configured_gateway(
        tmp_path,
        base_url=f"http://127.0.0.1:{provider.server_port}/v1",
        capabilities=ModelCapabilities(maximum_output_tokens=1024),
    )
    gateway = _ServedGateway(tmp_path, _unused_port())
    gateway.start()
    monkeypatch.delenv("EXPLABS_EVALUATION_GATEWAY_URL", raising=False)
    monkeypatch.setenv("EXPLABS_GATEWAY_BASE_URL", f"http://127.0.0.1:{gateway.port}/v1")
    monkeypatch.setenv("EXPLABS_API_KEY", key)
    try:
        yield reply
    finally:
        gateway.stop()
        provider.shutdown()
