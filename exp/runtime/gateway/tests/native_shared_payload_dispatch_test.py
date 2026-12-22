"""Rungs that share one admitted payload each send exactly that payload's bytes upstream.

The served native engine admits a Messages and a Chat Completions request on a
pool whose Anthropic rungs (two credentials) and OpenAI-compatible rungs (two
credentials) each share one payload in the admission reply. Every upstream
refuses as overloaded, so the waterfall dials rung after rung. Each body an
upstream receives must equal, member for member and in order, the payload a
reference admission with no reuse built for that same rung.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast

import httpx
import pytest

from exp.common.core.artifacts import JsonObject
from exp.runtime.gateway.lifecycle import load_gateway_components
from exp.runtime.gateway.native_bridge import NativeControlPlane
from exp.runtime.gateway.tests.native_admission_equivalence_test import (
    _chat_history_body,
    _claude_code_body,
    admit_inline,
    configure_pool,
    pool_environment,
    reference_admission,
)

pytest.importorskip("exp_gateway_native")

_HOST = "127.0.0.1"
_PROVIDERS = ("anthropic", "anthropic", "openai-compatible", "openai-compatible")

_DRIVER_SOURCE = textwrap.dedent(
    '''
    """Serve the native engine with the Anthropic origin pointed at the local mock."""

    import json
    import socket
    import sys
    from pathlib import Path

    import exp_gateway_native
    import exp.runtime.models.registry as model_registry
    from exp.runtime.gateway.lifecycle import load_gateway_components
    from exp.runtime.gateway.native_bridge import NativeControlPlane
    from exp.runtime.models.providers.anthropic import AnthropicClient


    def main() -> None:
        """Compose the control plane, announce the port, and serve."""
        config = json.loads(sys.argv[1])
        model_registry._HTTP_PROVIDERS = {
            **model_registry._HTTP_PROVIDERS,
            "anthropic": (AnthropicClient, config["anthropic_base_url"]),
        }
        components = load_gateway_components(
            Path(config["root"]), environment=config["environment"]
        )
        control = NativeControlPlane(components, request_timeout_seconds=30.0)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        sys.stdout.write(json.dumps({"port": port}) + "\\n")
        sys.stdout.flush()
        exp_gateway_native.serve(
            control,
            json.dumps(
                {
                    "host": "127.0.0.1",
                    "port": port,
                    "max_active_requests": 4,
                    "request_timeout_seconds": 30.0,
                    "graceful_timeout_seconds": 2.0,
                }
            ),
        )


    if __name__ == "__main__":
        main()
    '''
).strip()


class _OverloadedUpstream(BaseHTTPRequestHandler):
    """Record every dispatched body by credential, then refuse it as overloaded."""

    received: list[tuple[str, bytes]] = []
    lock = threading.Lock()

    def do_POST(self) -> None:  # noqa: N802 - the stdlib handler's name.
        """Record the credential and exact body; answer the provider's overload."""
        body = self.rfile.read(int(self.headers.get("content-length", "0")))
        credential = self.headers.get("x-api-key") or self.headers.get("authorization", "")
        with self.lock:
            self.received.append((credential.removeprefix("Bearer "), body))
        anthropic = self.path.endswith("/messages")
        payload = (
            {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
            if anthropic
            else {"error": {"message": "overloaded", "type": "server_error"}}
        )
        encoded = json.dumps(payload).encode()
        self.send_response(529 if anthropic else 503)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - stdlib name.
        """Stay quiet."""


@dataclass(frozen=True)
class _Engine:
    """A live engine over the shared-payload pool.

    Attributes:
        port: The engine's loopback port.
        raw_key: The key granted the pool's alias.
        root: The gateway root it serves.
    """

    port: int
    raw_key: str
    root: Path


@pytest.fixture(scope="module", name="engine")
def _engine(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Engine]:
    """Serve one engine subprocess whose every upstream is the overloaded mock.

    Yields:
        The live engine.
    """
    root = tmp_path_factory.mktemp("shared-payload-root")
    upstream = ThreadingHTTPServer((_HOST, 0), _OverloadedUpstream)
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    mock = f"http://{_HOST}:{upstream.server_address[1]}"
    raw_key = configure_pool(root, _PROVIDERS, compatible_base_url=f"{mock}/v1")
    driver = root / "driver.py"
    driver.write_text(_DRIVER_SOURCE + "\n")
    config = {
        "root": str(root),
        "anthropic_base_url": mock,
        "environment": pool_environment(len(_PROVIDERS)),
    }
    stderr_log = root / "stderr.log"
    stderr = stderr_log.open("wb")
    process = subprocess.Popen(  # noqa: S603 - the interpreter runs our generated driver.
        [sys.executable, str(driver), json.dumps(config)],
        stdout=subprocess.PIPE,
        stderr=stderr,
        env=dict(os.environ),
        text=True,
    )
    try:
        assert process.stdout is not None
        port = int(json.loads(process.stdout.readline())["port"])
        deadline = time.monotonic() + 30
        while True:
            try:
                if httpx.get(f"http://{_HOST}:{port}/health/live", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            assert process.poll() is None, stderr_log.read_text()
            assert time.monotonic() < deadline, "engine never became live"
            time.sleep(0.05)
        yield _Engine(port=port, raw_key=raw_key, root=root)
    finally:
        process.send_signal(signal.SIGTERM)
        process.wait(timeout=20)
        stderr.close()
        upstream.shutdown()
        upstream.server_close()
        thread.join(timeout=5)


def _ordered(text: bytes | str) -> object:
    """Parse JSON keeping member order, so equality also compares the order sent."""
    return json.loads(text, object_pairs_hook=list)


def _reference_payloads(
    root: Path, raw_key: str, body: str, surface: str, monkeypatch: pytest.MonkeyPatch
) -> dict[str, object]:
    """Build every rung's payload with no reuse, keyed by the rung's credential."""
    control = NativeControlPlane(
        load_gateway_components(root, environment=pool_environment(len(_PROVIDERS)))
    )
    with reference_admission(monkeypatch):
        reply = json.loads(admit_inline(control, raw_key, body, surface))
    control.abandon(json.dumps({"request_id": reply["request_id"]}))
    payloads: dict[str, object] = {}
    for entry in cast("list[JsonObject]", reply["route"]):
        index = int(str(entry["deployment_id"]).removeprefix("rung"))
        payloads[f"secret-{index}"] = _ordered(json.dumps(entry["upstream_payload"]))
    return payloads


@pytest.mark.parametrize(
    ("path", "surface", "body", "headers"),
    [
        (
            "/v1/messages",
            "messages",
            _claude_code_body(),
            {"anthropic-version": "2023-06-01", "anthropic-beta": "context-1m-2025-08-07"},
        ),
        ("/v1/chat/completions", "chat", _chat_history_body(), {}),
    ],
    ids=["messages", "chat"],
)
def test_every_rung_sends_its_own_payload_bytes(
    engine: _Engine,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    surface: str,
    body: str,
    headers: dict[str, str],
) -> None:
    """Failover across rungs sharing one payload sends each rung's exact payload."""
    with _OverloadedUpstream.lock:
        _OverloadedUpstream.received.clear()
    response = httpx.post(
        f"http://{_HOST}:{engine.port}{path}",
        content=body.encode(),
        headers={
            "content-type": "application/json",
            "x-api-key": engine.raw_key,
            "authorization": f"Bearer {engine.raw_key}",
            **headers,
        },
        timeout=60,
    )
    assert response.status_code >= 500, response.text
    with _OverloadedUpstream.lock:
        received = list(_OverloadedUpstream.received)
    references = _reference_payloads(engine.root, engine.raw_key, body, surface, monkeypatch)
    credentials = {credential for credential, _body in received}
    # Every rung dialed, both rungs of each shared pair included.
    assert credentials == set(references), credentials
    for credential, sent in received:
        assert _ordered(sent) == references[credential], credential
