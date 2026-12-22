"""End-to-end Deepgram speech and transcription through the served native engine.

One native serving subprocess (the driver from ``native_messages_test``) serves
a root with a chat alias (``coding``, unused here) and two Deepgram aliases on a
``deepgram`` connection pointed at a loopback mock of Deepgram's API:
``dg-voice`` (Aura-2 speech billed per character) and ``dg-nova`` (Nova-3
transcription billed per metered second). Callers use the OpenAI audio wire;
the tests check that the gateway speaks Deepgram's wire upstream (path, query,
``Authorization: Token``, JSON body, and the raw audio body under the upload's
own content type) and read the money back from the ledger.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import sqlite3
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx
import openai
import pytest

from exp.common.core.artifacts import JsonObject
from exp.common.models import (
    BilledUnitKind,
    ConnectionConfig,
    GatewayDeploymentCapabilities,
    GatewayTokenPrices,
    GatewayUnitPrices,
    ModelCapabilities,
)
from exp.runtime.gateway.catalog_authority import upsert_connection, upsert_singleton_deployment
from exp.runtime.gateway.lifecycle_test import _configured_gateway
from exp.runtime.gateway.management import GatewayManagement
from exp.runtime.gateway.tests.native_audio_test import _wav
from exp.runtime.gateway.tests.native_messages_test import (
    _DRIVER_SOURCE,
    _HOST,
    _REQUEST_TIMEOUT_SECONDS,
    _ServingEngine,
)

pytest.importorskip("exp_gateway_native")

_MP3 = b"ID3\x04deepgram-frames"
_KEY = "provider-secret-canary"  # The shared driver forwards only TEST_PROVIDER_KEY.
_CHARACTER_RATE = 30_000  # $0.030 per thousand characters (Aura-2).
_SECOND_RATE = 71_667  # $0.0043 per minute (Nova-3 pre-recorded), rounded up per second.
_ALIASES = ["coding", "dg-nova", "dg-voice"]
_WAV_HEADER_BYTES = 44
_STALL = "stall until the caller hangs up"


@dataclass
class _Record:
    """What the gateway sent the mock Deepgram API for one call.

    Attributes:
        route: ``speech`` or ``transcription``.
        path: The request path.
        query: The parsed query string.
        authorization: The ``Authorization`` header as sent.
        content_type: The request body's content type.
        body: The JSON body of a speech call.
        audio: The raw body of a transcription call.
    """

    route: str
    path: str
    query: dict[str, list[str]]
    authorization: str | None
    content_type: str | None
    body: JsonObject = field(default_factory=dict)
    audio: bytes = b""


class _Deepgram(BaseHTTPRequestHandler):
    """Loopback mock of Deepgram's ``/speak`` and pre-recorded ``/listen`` routes."""

    records: list[_Record] = []
    lock = threading.Lock()
    stall_started = threading.Event()
    release_stalls = threading.Event()

    def _answer(self, status: int, body: bytes, content_type: str) -> None:
        """Send one raw response with an explicit content type and length."""
        self.send_response(status)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler contract.
        """Answer one canned speech or transcription response."""
        raw = self.rfile.read(int(self.headers.get("content-length", "0")))
        target = urlsplit(self.path)
        record = _Record(
            route="",
            path=target.path,
            query=parse_qs(target.query),
            authorization=self.headers.get("authorization"),
            content_type=self.headers.get("content-type"),
        )
        if target.path == "/v1/speak":
            record.route = "speech"
            record.body = json.loads(raw)
            with self.lock:
                self.records.append(record)
            if record.body.get("text") == _STALL:
                # Hold the answer until the caller hangs up (or the test ends).
                self.stall_started.set()
                self.release_stalls.wait(timeout=20.0)
            try:
                self._answer(200, _MP3, "audio/mpeg")
            except (BrokenPipeError, ConnectionResetError):
                pass  # The gateway closed the provider connection on cancellation.
        elif target.path == "/v1/listen":
            record.route = "transcription"
            record.audio = raw
            with self.lock:
                self.records.append(record)
            self._answer(200, json.dumps(_listen_answer(raw)).encode(), "application/json")
        else:
            self._answer(404, b'{"err_code": "NOT_FOUND"}', "application/json")

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - stdlib name.
        """Keep the test output quiet."""
        del format, args


def _listen_answer(audio: bytes) -> JsonObject:
    """Deepgram's pre-recorded answer metering the uploaded WAV's duration."""
    # 16 kHz mono 16-bit is 32,000 bytes per second.
    seconds = (len(audio) - _WAV_HEADER_BYTES) / 32_000
    words = [
        {"word": "hello", "start": 0.0, "end": 0.4, "confidence": 0.9, "punctuated_word": "Hello"},
        {
            "word": "world",
            "start": 0.45,
            "end": 0.9,
            "confidence": 0.9,
            "punctuated_word": "world.",
        },
    ]
    return {
        "metadata": {"request_id": "loopback", "duration": seconds, "channels": 1},
        "results": {
            "channels": [
                {
                    "alternatives": [
                        {"transcript": "Hello world.", "confidence": 0.9, "words": words}
                    ]
                }
            ]
        },
    }


def _seed(
    manager: GatewayManagement,
    root: Path,
    alias: str,
    model: str,
    *,
    gateway_capabilities: GatewayDeploymentCapabilities,
    prices: GatewayTokenPrices,
) -> None:
    """Register one Deepgram deployment and grant its alias."""
    normalized, snapshot, _changed = upsert_singleton_deployment(
        root,
        deployment_alias=alias,
        connection_name="deepgram-main",
        provider_model=model,
        exact_model_id=f"{alias}-exact",
        revision=None,
        capabilities=ModelCapabilities(),
        gateway_capabilities=gateway_capabilities,
        prices=prices,
        pricing_source=None,
        replace=False,
    )
    manager.activate_direct_alias(
        alias_id=alias,
        alias_name=alias,
        revision_id=f"revision-{alias}",
        pool_id=alias,
        snapshot_ref=f"catalog-snapshots/{snapshot.name}",
        catalog_sha256=normalized.identity_sha256(),
    )
    manager.add_grant(identity_id="default", alias_id=alias)


@pytest.fixture(scope="module", name="engine")
def _engine(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_ServingEngine]:
    """Serve one native engine over a root with two Deepgram audio aliases."""
    root = tmp_path_factory.mktemp("native-deepgram-root")
    with _Deepgram.lock:
        _Deepgram.records.clear()
    upstream = ThreadingHTTPServer((_HOST, 0), _Deepgram)
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()
    base_url = f"http://{_HOST}:{upstream.server_address[1]}/v1"
    manager, raw_key = _configured_gateway(root, base_url=base_url)
    upsert_connection(
        root,
        name="deepgram-main",
        connection=ConnectionConfig(
            provider="deepgram", base_url=base_url, api_key_env="TEST_PROVIDER_KEY"
        ),
        replace=False,
    )
    _seed(
        manager,
        root,
        "dg-voice",
        "aura-2",
        gateway_capabilities=GatewayDeploymentCapabilities(supports_speech=True),
        prices=GatewayTokenPrices(
            units=GatewayUnitPrices(kind=BilledUnitKind.CHARACTER, rates={"": _CHARACTER_RATE})
        ),
    )
    _seed(
        manager,
        root,
        "dg-nova",
        "nova-3",
        gateway_capabilities=GatewayDeploymentCapabilities(supports_transcription=True),
        prices=GatewayTokenPrices(
            units=GatewayUnitPrices(kind=BilledUnitKind.AUDIO_SECOND, rates={"": _SECOND_RATE})
        ),
    )
    driver = root / "native_deepgram_driver.py"
    driver.write_text(_DRIVER_SOURCE + "\n")
    config = json.dumps({"root": str(root), "request_timeout_seconds": _REQUEST_TIMEOUT_SECONDS})
    stderr_log = root / "driver-stderr.log"
    environment = dict(os.environ)
    environment["TEST_PROVIDER_KEY"] = _KEY
    stderr_sink = stderr_log.open("wb")
    process = subprocess.Popen(  # noqa: S603 - the interpreter runs our generated driver.
        [sys.executable, str(driver), config],
        stdout=subprocess.PIPE,
        stderr=stderr_sink,
        env=environment,
        text=True,
    )
    try:
        announced_ports: list[int] = []

        def _collect_announcements() -> None:
            """Collect the driver's announced ports from its stdout."""
            assert process.stdout is not None
            for line in process.stdout:
                announced_ports.append(int(json.loads(line)["port"]))

        threading.Thread(target=_collect_announcements, daemon=True).start()
        live_deadline = time.monotonic() + 30
        port = 0
        while True:
            if announced_ports:
                port = announced_ports[-1]
                try:
                    models = httpx.get(
                        f"http://{_HOST}:{port}/v1/models",
                        headers={"authorization": f"Bearer {raw_key}"},
                        timeout=2.0,
                    )
                    if (
                        models.status_code == 200
                        and sorted(item["id"] for item in models.json()["data"]) == _ALIASES
                    ):
                        break
                except (httpx.HTTPError, ValueError, KeyError, TypeError):
                    pass
            assert process.poll() is None, f"driver died: {stderr_log.read_text()}"
            assert time.monotonic() < live_deadline, "native engine never became live"
            time.sleep(0.05)
        yield _ServingEngine(port=port, raw_key=raw_key, root=root)
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
        exit_code = process.wait(timeout=20)
        stderr_sink.close()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=5)
        assert exit_code == 0, f"driver exited {exit_code}: {stderr_log.read_text()}"


def _cost(engine: _ServingEngine) -> int:
    """Read the ledger's known attributed cost in nano-USD."""
    totals = httpx.get(f"{engine.base}/usage.json", timeout=5.0).json()["totals"]
    cost = totals["known_estimated_cost_nano_usd"]
    assert isinstance(cost, int)
    return cost


def _last(route: str) -> _Record:
    """Return the most recent mock call recorded for one route."""
    with _Deepgram.lock:
        return next(record for record in reversed(_Deepgram.records) if record.route == route)


def _client(engine: _ServingEngine) -> openai.OpenAI:
    """Build an official OpenAI client pointed at the served engine."""
    return openai.OpenAI(base_url=f"{engine.base}/v1", api_key=engine.raw_key)


def test_openai_speech_reaches_deepgram_wire_and_bills_characters(
    engine: _ServingEngine,
) -> None:
    """An OpenAI voice name, format, and speed reach Deepgram's query; the body is the text."""
    before = _cost(engine)
    text = "Hello from Deepgram."
    raw = _client(engine).audio.speech.with_raw_response.create(
        model="dg-voice", input=text, voice="alloy", response_format="opus", speed=1.1
    )
    assert raw.content == _MP3
    assert raw.headers["content-type"] == "audio/mpeg"
    upstream = _last("speech")
    assert upstream.path == "/v1/speak"
    assert upstream.query == {
        "model": ["aura-2-thalia-en"],
        "encoding": ["opus"],
        "container": ["ogg"],
        "speed": ["1.1"],
    }
    assert upstream.authorization == f"Token {_KEY}"
    assert upstream.body == {"text": text}
    assert _cost(engine) == before + len(text) * _CHARACTER_RATE


def test_an_aura_2_voice_name_resolves_to_its_language(engine: _ServingEngine) -> None:
    """A bare Aura-2 voice name addresses its voice model, mp3 by default."""
    _client(engine).audio.speech.create(model="dg-voice", input="Hola", voice="celeste")
    upstream = _last("speech")
    assert upstream.query == {"model": ["aura-2-celeste-es"], "encoding": ["mp3"]}


@pytest.mark.parametrize(
    ("extra", "param"),
    [
        ({"voice": "nobody"}, "voice"),
        ({"speed": 2.0}, "speed"),
        ({"voice": "fabian", "speed": 1.1}, "speed"),
        ({"instructions": "whisper it"}, "instructions"),
    ],
)
def test_options_deepgram_cannot_honor_are_refused_on_their_field(
    engine: _ServingEngine, extra: JsonObject, param: str
) -> None:
    """A voice, speed, or instruction Deepgram cannot carry is a 400, unbilled and unsent."""
    before = _cost(engine)
    with _Deepgram.lock:
        calls = len(_Deepgram.records)
    body: JsonObject = {"model": "dg-voice", "input": "Hi", "voice": "alloy", **extra}
    response = httpx.post(
        f"{engine.base}/v1/audio/speech",
        headers={"authorization": f"Bearer {engine.raw_key}"},
        json=body,
        timeout=10.0,
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == param
    with _Deepgram.lock:
        assert len(_Deepgram.records) == calls
    assert _cost(engine) == before


def test_transcription_posts_raw_audio_and_bills_metadata_duration(
    engine: _ServingEngine,
) -> None:
    """The audio is the body under its own type; the model and language ride the query."""
    before = _cost(engine)
    audio = _wav(2.0)
    transcript = _client(engine).audio.transcriptions.create(
        model="dg-nova", file=("clip.wav", audio, "audio/wav"), language="en"
    )
    assert transcript.text == "Hello world."
    upstream = _last("transcription")
    assert upstream.path == "/v1/listen"
    assert upstream.query == {
        "model": ["nova-3"],
        "smart_format": ["true"],
        "paragraphs": ["true"],
        "language": ["en"],
    }
    assert upstream.authorization == f"Token {_KEY}"
    assert upstream.content_type == "audio/wav"
    assert upstream.audio == audio
    assert _cost(engine) == before + 2 * _SECOND_RATE


def test_transcription_renders_text_and_verbose_json(engine: _ServingEngine) -> None:
    """``text`` and ``verbose_json`` are rendered from Deepgram's one answer shape."""
    auth = {"authorization": f"Bearer {engine.raw_key}"}
    files = {"file": ("clip.wav", _wav(1.0), "audio/wav")}
    text = httpx.post(
        f"{engine.base}/v1/audio/transcriptions",
        headers=auth,
        data={"model": "dg-nova", "response_format": "text"},
        files=files,
        timeout=10.0,
    )
    assert text.status_code == 200
    assert text.text == "Hello world."
    assert _last("transcription").query == {
        "model": ["nova-3"],
        "smart_format": ["true"],
        "paragraphs": ["true"],
    }
    verbose = httpx.post(
        f"{engine.base}/v1/audio/transcriptions",
        headers=auth,
        data={
            "model": "dg-nova",
            "response_format": "verbose_json",
            "timestamp_granularities[]": "word",
        },
        files=files,
        timeout=10.0,
    )
    assert verbose.status_code == 200
    rendered = verbose.json()
    assert rendered["task"] == "transcribe"
    assert rendered["language"] == "en"  # Deepgram's default when none is named.
    assert rendered["duration"] == 1.0
    assert [segment["text"] for segment in rendered["segments"]] == ["Hello world."]
    assert [word["word"] for word in rendered["words"]] == ["Hello", "world."]


@pytest.mark.parametrize(
    ("data", "param"),
    [({"prompt": "names: Ada"}, "prompt"), ({"language": "multi"}, "language")],
)
def test_transcription_options_deepgram_cannot_honor_are_refused(
    engine: _ServingEngine, data: dict[str, str], param: str
) -> None:
    """A keyterm-style prompt or the multilingual mode is refused on its field, unsent."""
    with _Deepgram.lock:
        calls = len(_Deepgram.records)
    response = httpx.post(
        f"{engine.base}/v1/audio/transcriptions",
        headers={"authorization": f"Bearer {engine.raw_key}"},
        data={"model": "dg-nova", **data},
        files={"file": ("clip.wav", _wav(0.5), "audio/wav")},
        timeout=10.0,
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == param
    with _Deepgram.lock:
        assert len(_Deepgram.records) == calls


def test_chat_on_a_deepgram_alias_is_refused_unbilled(engine: _ServingEngine) -> None:
    """Deepgram serves no chat: a completion naming its alias is a 4xx, never dispatched."""
    before = _cost(engine)
    with _Deepgram.lock:
        calls = len(_Deepgram.records)
    response = httpx.post(
        f"{engine.base}/v1/chat/completions",
        headers={"authorization": f"Bearer {engine.raw_key}"},
        json={"model": "dg-voice", "messages": [{"role": "user", "content": "hi"}]},
        timeout=10.0,
    )
    assert 400 <= response.status_code < 500, response.text
    with _Deepgram.lock:
        assert len(_Deepgram.records) == calls
    assert _cost(engine) == before


def test_a_caller_disconnect_cancels_the_deepgram_attempt(engine: _ServingEngine) -> None:
    """A hard socket close mid-dispatch settles the request and attempt as cancelled."""
    database = GatewayManagement(engine.root).database_path
    with sqlite3.connect(database) as connection:
        before = {row[0] for row in connection.execute("SELECT request_id FROM gateway_requests")}
    _Deepgram.stall_started.clear()
    _Deepgram.release_stalls.clear()
    encoded = json.dumps({"model": "dg-voice", "input": _STALL, "voice": "thalia"}).encode()
    try:
        with socket.create_connection((_HOST, engine.port), timeout=3.0) as client:
            client.sendall(
                (
                    "POST /v1/audio/speech HTTP/1.1\r\n"
                    f"Host: {_HOST}:{engine.port}\r\n"
                    f"Authorization: Bearer {engine.raw_key}\r\n"
                    "Content-Type: application/json\r\n"
                    f"Content-Length: {len(encoded)}\r\n\r\n"
                ).encode()
                + encoded
            )
            assert _Deepgram.stall_started.wait(timeout=5.0)
            client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        deadline = time.monotonic() + 5.0
        while True:
            with sqlite3.connect(database) as connection:
                rows = [
                    (
                        request_id,
                        state,
                        [
                            attempt[0]
                            for attempt in connection.execute(
                                "SELECT state FROM gateway_attempts WHERE request_id = ?",
                                (request_id,),
                            )
                        ],
                    )
                    for request_id, state in connection.execute(
                        "SELECT request_id, terminal_state FROM gateway_requests"
                    )
                    if request_id not in before
                ]
            if rows and rows[0][1] is not None:
                break
            assert time.monotonic() < deadline, rows
            time.sleep(0.05)
        [(_request_id, state, attempts)] = rows
        assert state == "cancelled"
        assert attempts == ["cancelled"]
    finally:
        _Deepgram.release_stalls.set()
