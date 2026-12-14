"""Image delivery and conversation recovery through the served gateway."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast

import httpx
import pytest

from exp.common.core.artifacts import JsonObject
from exp.common.models import GatewayDeploymentCapabilities, ModelCapabilities
from exp.runtime.gateway.lifecycle_test import _configured_gateway
from exp.runtime.gateway.tests.launch_test import (
    _LoopbackProvider,
    _provider_frame,
    _ServedGateway,
    _unused_port,
)
from exp.runtime.openai_protocol.history_media import placeholder_text

_PNG_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)


@pytest.mark.parametrize("stream", [False, True])
def test_text_only_route_refuses_current_images_before_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    """A question with a new image receives a located 400 even alongside an older image."""

    class Provider(_LoopbackProvider):
        """Count any dispatch to the text-only endpoint."""

        calls = 0

    provider = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=provider.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("TEST_PROVIDER_KEY", "synthetic-provider-key")
    _manager, raw_key = _configured_gateway(
        tmp_path, base_url=f"http://127.0.0.1:{provider.server_port}/v1"
    )
    gateway = _ServedGateway(tmp_path, _unused_port())
    try:
        gateway.start()
        with httpx.Client(
            base_url=f"http://127.0.0.1:{gateway.port}",
            headers={"Authorization": f"Bearer {raw_key}"},
            timeout=10,
        ) as client:
            for endpoint, field, image, question in (
                (
                    "/v1/chat/completions",
                    "messages",
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{_PNG_BASE64}"},
                    },
                    {"type": "text", "text": "What is this?"},
                ),
                (
                    "/v1/responses",
                    "input",
                    {"type": "input_image", "image_url": "https://example.test/image.png"},
                    {"type": "input_text", "text": "What is this?"},
                ),
            ):
                response = client.post(
                    endpoint,
                    json={
                        "model": "coding",
                        "stream": stream,
                        field: [
                            {"role": "user", "content": [image]},
                            {"role": "assistant", "content": "Please send another."},
                            {"role": "user", "content": [image, question]},
                        ],
                    },
                )
                assert response.status_code == 400, response.text
                error = response.json()["error"]
                assert error["code"] == "unsupported_capability"
                assert error["param"] == field
                assert "Message 3 of 3" in error["message"]
                assert "image-capable model" in error["message"]
                assert Provider.calls == 0
    finally:
        gateway.stop()
        provider.shutdown()
        provider.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("stream", [False, True])
def test_rejected_opencode_image_allows_text_followup_on_a_text_only_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    """Serve text follow-ups after rejecting a tool image folded into a user message.

    Drive a local gateway and synthetic provider through rejection and two recovery
    turns. Verify placeholder disclosure, preserved tool history, and absence of image
    data upstream, while an image-only request remains refused on the text-only route.

    Args:
        tmp_path: Isolated gateway configuration and storage directory.
        monkeypatch: Fixture providing the synthetic provider credential.
        stream: Whether the caller requests SSE or a buffered response.
    """
    received: list[JsonObject] = []

    class Provider(BaseHTTPRequestHandler):
        """Record provider input and return a bounded text response."""

        def do_POST(self) -> None:  # noqa: N802
            """Capture the provider payload before completing its stream."""
            received.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            frames = (
                _provider_frame(
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": "We can continue."},
                                "finish_reason": "stop",
                            }
                        ]
                    }
                )
                + _provider_frame(
                    {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}
                )
                + b"data: [DONE]\n\n"
            )
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", str(len(frames)))
            self.end_headers()
            self.wfile.write(frames)

        def log_message(self, format: str, *args: object) -> None:
            """Keep synthetic traffic out of test logs."""
            del format, args

    provider = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=provider.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("TEST_PROVIDER_KEY", "synthetic-provider-key")
    _manager, raw_key = _configured_gateway(
        tmp_path, base_url=f"http://127.0.0.1:{provider.server_port}/v1"
    )
    gateway = _ServedGateway(tmp_path, _unused_port())
    messages: list[JsonObject] = [
        {"role": "user", "content": "Read the generated file, then continue the task."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_image",
                    "type": "function",
                    "function": {"name": "read", "arguments": '{"path":"pixel.svg"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_image", "content": "Image read successfully"},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/svg+xml;base64,PHN2Zy8+"}}
            ],
        },
    ]
    try:
        gateway.start()
        with httpx.Client(
            base_url=f"http://127.0.0.1:{gateway.port}",
            headers={"Authorization": f"Bearer {raw_key}"},
            timeout=10,
        ) as client:
            refused = client.post(
                "/v1/chat/completions",
                json={"model": "coding", "stream": stream, "messages": messages},
            )
            assert refused.status_code == 400, refused.text
            assert received == []

            # An unservable image in history can be replaced, but this turn's
            # valid PNG still needs a route that can see it.
            current = {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Try this instead."},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{_PNG_BASE64}"},
                    },
                ],
            }
            mixed = client.post(
                "/v1/chat/completions",
                json={"model": "coding", "stream": stream, "messages": [*messages, current]},
            )
            assert mixed.status_code == 400, mixed.text
            assert mixed.json()["error"]["code"] == "unsupported_capability"
            assert "Message 5 of 5" in mixed.json()["error"]["message"]
            assert received == []

            messages.append({"role": "user", "content": "Continue without the image."})
            for turn in range(2):
                response = client.post(
                    "/v1/chat/completions",
                    json={"model": "coding", "stream": stream, "messages": messages},
                )
                assert response.status_code == 200, response.text
                assert "We can continue." in response.text
                envelopes = (
                    [
                        json.loads(line[6:])
                        for line in response.iter_lines()
                        if line.startswith("data: ") and line != "data: [DONE]"
                    ]
                    if stream
                    else [response.json()]
                )
                assert any(
                    "messages.content.image->placeholder(unsupported_media_type)"
                    in envelope.get("x-experiential-ignored-parameters", [])
                    for envelope in envelopes
                )
                sent = cast(list[JsonObject], received[turn]["messages"])
                assert sent[2] == messages[2]
                assert sent[3]["content"] == placeholder_text("image", "unsupported_media_type")
                assert sent[-1] == messages[-1]
                assert "image_url" not in json.dumps(received[turn])
                messages.extend(
                    [
                        {"role": "assistant", "content": "We can continue."},
                        {"role": "user", "content": "Keep going."},
                    ]
                )

            image_only = client.post(
                "/v1/chat/completions",
                json={
                    "model": "coding",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{_PNG_BASE64}"},
                                }
                            ],
                        }
                    ],
                },
            )
            assert image_only.status_code == 400, image_only.text
            assert image_only.json()["error"]["code"] == "unsupported_capability"
            assert len(received) == 2
    finally:
        gateway.stop()
        provider.shutdown()
        provider.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "url",
    ["https://example.test/attachment", f"data:image/png;base64,{_PNG_BASE64}"],
    ids=["remote", "inline"],
)
def test_copilot_image_mime_hint_serves_without_leaking_to_the_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stream: bool, url: str
) -> None:
    """The reported fourth-message image reaches a vision route without its client hint."""
    received: list[JsonObject] = []

    class Provider(BaseHTTPRequestHandler):
        """Capture the image request and return a finite completion with usage."""

        def do_POST(self) -> None:  # noqa: N802
            """Record the provider-bound payload before returning an answer."""
            received.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            frames = (
                _provider_frame(
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": "A screenshot."},
                                "finish_reason": "stop",
                            }
                        ]
                    }
                )
                + _provider_frame(
                    {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}
                )
                + b"data: [DONE]\n\n"
            )
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", str(len(frames)))
            self.end_headers()
            self.wfile.write(frames)

        def log_message(self, format: str, *args: object) -> None:
            """Keep synthetic request traffic out of test logs."""
            del format, args

    provider = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=provider.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("TEST_PROVIDER_KEY", "synthetic-provider-key")
    _manager, raw_key = _configured_gateway(
        tmp_path,
        base_url=f"http://127.0.0.1:{provider.server_port}/v1",
        provider="azure",
        api_version="2024-10-21",
        gateway_capabilities=GatewayDeploymentCapabilities(
            supports_streaming=True, supports_image_input=True, supports_image_url_input=True
        ),
    )
    gateway = _ServedGateway(tmp_path, _unused_port())
    try:
        gateway.start()
        response = httpx.post(
            f"http://127.0.0.1:{gateway.port}/v1/chat/completions",
            headers={"Authorization": f"Bearer {raw_key}"},
            json={
                "model": "coding",
                "stream": stream,
                "messages": [
                    {"role": "system", "content": "Help with screenshots."},
                    {"role": "user", "content": "Hello."},
                    {"role": "assistant", "content": "Send the screenshot."},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": url,
                                    "detail": "high",
                                    "media_type": "image/png",
                                },
                            },
                            {"type": "text", "text": "What is this?"},
                        ],
                    },
                ],
            },
            timeout=10,
        )
        assert response.status_code == 200, response.text
        if stream:
            assert "A screenshot." in response.text
            assert response.text.endswith("data: [DONE]\n\n")
        else:
            assert response.json()["choices"][0]["message"]["content"] == "A screenshot."
        assert len(received) == 1
        messages = cast(list[JsonObject], received[0]["messages"])
        assert messages[3]["content"] == [
            {"type": "image_url", "image_url": {"url": url, "detail": "high"}},
            {"type": "text", "text": "What is this?"},
        ]
    finally:
        gateway.stop()
        provider.shutdown()
        provider.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("stream", [False, True])
def test_generated_image_is_delivered_by_served_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    """An image-only paid completion preserves its bytes and usage on both chat shapes."""
    received: list[JsonObject] = []
    image = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_PNG_BASE64}"}}

    class Provider(BaseHTTPRequestHandler):
        """Serve one synthetic image without any external provider spending."""

        def do_POST(self) -> None:  # noqa: N802
            """Return a complete raster image and provider token usage."""
            received.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            frames = (
                _provider_frame(
                    {
                        "choices": [
                            {"index": 0, "delta": {"images": [image]}, "finish_reason": "stop"}
                        ]
                    }
                )
                + _provider_frame(
                    {"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 100}}
                )
                + b"data: [DONE]\n\n"
            )
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", str(len(frames)))
            self.end_headers()
            self.wfile.write(frames)

        def log_message(self, format: str, *args: object) -> None:
            """Keep synthetic request traffic out of test logs."""
            del format, args

    provider = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=provider.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("TEST_PROVIDER_KEY", "synthetic-provider-key")
    _manager, raw_key = _configured_gateway(
        tmp_path,
        base_url=f"http://127.0.0.1:{provider.server_port}/v1",
        provider="azure",
        api_version="2024-10-21",
        capabilities=ModelCapabilities(maximum_output_tokens=128_000, emits_images=True),
        gateway_capabilities=GatewayDeploymentCapabilities(
            supports_streaming=True, supports_image_input=True, supports_image_url_input=True
        ),
    )
    gateway = _ServedGateway(tmp_path, _unused_port())
    try:
        gateway.start()
        response = httpx.post(
            f"http://127.0.0.1:{gateway.port}/v1/chat/completions",
            headers={"Authorization": f"Bearer {raw_key}"},
            json={
                "model": "coding",
                "stream": stream,
                "stream_options": {"include_usage": True} if stream else None,
                "messages": [{"role": "user", "content": "Draw a cat"}],
            },
            timeout=20,
        )
        assert response.status_code == 200, response.text
        assert len(received) == 1
        if stream:
            frames = [
                json.loads(line[6:])
                for line in response.text.splitlines()
                if line.startswith("data: ") and line != "data: [DONE]"
            ]
            assert any(
                frame.get("choices") and frame["choices"][0]["delta"].get("images") == [image]
                for frame in frames
            )
            assert any(
                frame.get("usage", {}).get("completion_tokens") == 100
                for frame in frames
                if frame.get("usage")
            )
            assert response.text.endswith("data: [DONE]\n\n")
        else:
            assert response.json()["choices"][0]["message"]["images"] == [image]
            assert response.json()["usage"]["completion_tokens"] == 100
        follow_up = httpx.post(
            f"http://127.0.0.1:{gateway.port}/v1/chat/completions",
            headers={"Authorization": f"Bearer {raw_key}"},
            json={
                "model": "coding",
                "messages": [
                    {"role": "assistant", "content": [image]},
                    {"role": "user", "content": "Make it blue"},
                ],
            },
            timeout=20,
        )
        assert follow_up.status_code == 200, follow_up.text
        assert len(received) == 2
        replayed = received[1]["messages"]
        assert isinstance(replayed, list)
        assert replayed[0] == {"role": "assistant", "content": [image]}
    finally:
        gateway.stop()
        provider.shutdown()
        provider.server_close()
        thread.join(timeout=5)
