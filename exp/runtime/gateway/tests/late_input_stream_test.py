"""Late input decisions stop real streaming sockets without extending first-token wait."""

from __future__ import annotations

import json
import selectors
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import exp_gateway_native
import httpx
import pytest

from exp.common.core.artifacts import JsonObject
from exp.common.models import BillingSource
from exp.runtime.gateway.contracts import AuthorizationSnapshot
from exp.runtime.gateway.guardrails.classifiers import ClassifierRegistry
from exp.runtime.gateway.guardrails.client import DirectClassifierClient
from exp.runtime.gateway.guardrails.contracts import GuardrailPolicy
from exp.runtime.gateway.guardrails.enforcement import GuardrailEngine
from exp.runtime.gateway.guardrails.store import MappingGuardrailStore
from exp.runtime.gateway.guardrails.store_test import _authorization
from exp.runtime.gateway.lifecycle import load_gateway_components
from exp.runtime.gateway.lifecycle_test import _configured_gateway
from exp.runtime.gateway.native_bridge import NativeControlPlane
from exp.runtime.gateway.native_capture import (
    CaptureConfiguration,
    CaptureController,
    CaptureRecord,
)
from exp.runtime.gateway.tests.guardrail_policy_integrity_test import _body
from exp.runtime.gateway.tests.mandatory_guardrails_paths_test import _serving
from exp.runtime.gateway.tests.native_waterfall_test import _content_chunk, _terminal_frames
from exp.runtime.gateway.tests.parallel_input_guardrails_test import _Classifier, _engine


@contextmanager
def _quiet_provider(finish: threading.Event, disconnected: threading.Event) -> Iterator[str]:
    """Emit one token, then observe transport closure while producing no further tokens."""

    class Provider(BaseHTTPRequestHandler):
        """Serve a synthetic stream whose tail is controlled by the test."""

        def do_POST(self) -> None:  # noqa: N802 - HTTP method.
            """Keep the upstream socket quiet so a block must wake the native reader."""
            self.rfile.read(int(self.headers["content-length"]))
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            try:
                self.wfile.write(_content_chunk("prefix-before-decision"))
                self.wfile.flush()
                with selectors.DefaultSelector() as poller:
                    poller.register(self.connection, selectors.EVENT_READ)
                    while not finish.is_set():
                        if poller.select(0.02) and not self.connection.recv(1):
                            disconnected.set()
                            return
                self.wfile.write(
                    _content_chunk("tail-after-decision")
                    + _terminal_frames(prompt_tokens=80, completion_tokens=5)
                )
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                disconnected.set()

        def log_message(self, format: str, *args: object) -> None:
            """Keep synthetic HTTP traffic out of diagnostic logs."""
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        finish.set()
        server.shutdown()
        server.server_close()
        thread.join(5)


def _stream_body(surface: str) -> tuple[str, JsonObject]:
    """Address each supported streaming wire format with the same synthetic input."""
    if surface == "google":
        return "/v1beta/models/coding:streamGenerateContent?alt=sse", {
            "contents": [{"role": "user", "parts": [{"text": "synthetic prompt"}]}],
            "generationConfig": {"maxOutputTokens": 100},
        }
    return _body(surface, True)


def _capture_application(_authorization: AuthorizationSnapshot) -> str:
    """Authorize local capture for the synthetic test identity."""
    return "capture-fixture"


def _stream_engine(classifier: _Classifier, *, wait_ms: int, timeout_ms: int) -> GuardrailEngine:
    """Keep the classifier's total budget while opting into late streaming enforcement."""
    template = _engine(classifier, timeout_ms=timeout_ms)
    source = template.policies_for(_authorization())[0]
    template.close()
    policy = GuardrailPolicy.model_validate(
        {
            **source.model_dump(),
            "fail_open": True,
            "input_max_wait_ms": wait_ms,
            "input_streaming_timeout_ms": timeout_ms,
            "organization_id": None,
            "identity_id": None,
        }
    )
    return GuardrailEngine(
        store=MappingGuardrailStore((policy,)),
        client=DirectClassifierClient(ClassifierRegistry({"criminal": classifier})),
        monotonic=time.monotonic,
    )


@pytest.mark.parametrize(
    "surface,outcome,wait_ms,timeout_ms",
    [
        (surface, outcome, 100, 1000)
        for surface in ("chat", "responses", "messages", "google")
        for outcome in ("block", "allow", "timeout", "complete", "disconnect")
    ]
    + [("chat", outcome, 500, 5000) for outcome in ("block", "timeout")]
    + [(surface, "block-keyed", 100, 1000) for surface in ("chat", "responses")]
    + [
        (surface, "block-capture", 100, 1000)
        for surface in ("chat", "responses", "messages", "google")
    ]
    + [("responses", "block-no-store", 100, 1000)],
)
def test_late_input_decision_owns_stream_lifetime(
    tmp_path: Path, surface: str, outcome: str, wait_ms: int, timeout_ms: int
) -> None:
    """After releasing a prefix, block cancels quiet upstream; allow and timeout retain it."""
    keyed = outcome == "block-keyed"
    capture_enabled = outcome == "block-capture"
    store = outcome != "block-no-store"
    if outcome.startswith("block-"):
        outcome = "block"
    classifier = _Classifier("block" if outcome in ("block", "timeout") else "allow")
    engine = _stream_engine(classifier, wait_ms=wait_ms, timeout_ms=timeout_ms)
    captures: list[str] = []
    collector = (
        exp_gateway_native.CaptureCollector(
            CaptureConfiguration(settlement_required=False).model_dump_json(), captures.append
        )
        if capture_enabled
        else None
    )
    finish, disconnected = threading.Event(), threading.Event()
    with _quiet_provider(finish, disconnected) as base:
        _, key = _configured_gateway(
            tmp_path, base_url=base, billing_source=BillingSource.HOST_MANAGED
        )
        components = load_gateway_components(tmp_path, environment={"TEST_PROVIDER_KEY": "fixture"})
        control = NativeControlPlane(
            components,
            guardrails=engine,
            capture=(
                CaptureController(collector, application_for=_capture_application)
                if collector is not None
                else None
            ),
        )
        try:
            with _serving(control, capture=collector) as url, httpx.Client(timeout=8) as client:
                path, body = _stream_body(surface)
                headers = {"authorization": f"Bearer {key}"}
                if keyed:
                    headers["Idempotency-Key"] = "synthetic-late-block"
                if surface == "responses":
                    body["store"] = store
                started = time.monotonic()
                with client.stream("POST", url + path, headers=headers, json=body) as response:
                    assert response.status_code == 200, response.read()
                    lines = response.iter_lines()
                    prefix: list[str] = []
                    for line in lines:
                        prefix.append(line)
                        if "prefix-before-decision" in line:
                            break
                    assert "prefix-before-decision" in "\n".join(prefix)
                    assert wait_ms / 1000 * 0.8 <= time.monotonic() - started < wait_ms / 1000 + 0.7
                    assert not classifier.cancelled.is_set()
                    decision_started = time.monotonic()
                    if outcome == "disconnect":
                        response.close()
                        assert disconnected.wait(1)
                        assert classifier.cancelled.wait(1)
                        return
                    if outcome == "timeout":
                        assert classifier.cancelled.wait(timeout_ms / 1000 + 0.5)
                        assert time.monotonic() - started < timeout_ms / 1000 + 0.3
                        assert not disconnected.is_set()
                    elif outcome != "complete":
                        classifier.release.set()
                    if outcome != "block":
                        finish.set()
                    tail = "\n".join(lines)
                    if outcome == "block":
                        assert time.monotonic() - decision_started < 1
                        assert disconnected.wait(1)
                        assert "tail-after-decision" not in tail
                        assert "blocked" in tail or "content_filter" in tail, tail
                    else:
                        assert "tail-after-decision" in tail, tail
                        assert "content_filter" not in tail
                expected = "failed" if outcome == "block" else "completed"
                deadline = time.monotonic() + 2
                while True:
                    with sqlite3.connect(components.ledger.database_path) as db:
                        requests = db.execute(
                            "select terminal_state from gateway_requests"
                        ).fetchall()
                    if requests == [(expected,)] or time.monotonic() >= deadline:
                        break
                    time.sleep(0.01)
                assert requests == [(expected,)]
                assert len(classifier.requests) == 1
                if keyed:
                    replay = client.post(url + path, headers=headers, json=body)
                    assert replay.status_code == 200, replay.text
                    assert "prefix-before-decision" in replay.text
                    assert (
                        "invalid_prompt" if surface == "responses" else "content_filter"
                    ) in replay.text
                    assert "tail-after-decision" not in replay.text
                    assert len(classifier.requests) == 1
                if outcome == "block":
                    with sqlite3.connect(components.ledger.database_path) as db:
                        assert db.execute(
                            "select budget_settled_nano_usd from gateway_attempts"
                        ).fetchall() == [(0,)]
                    if surface == "responses":
                        created = next(
                            json.loads(line[6:])
                            for line in prefix
                            if line.startswith("data: ") and '"response.created"' in line
                        )
                        continued = client.post(
                            url + path,
                            headers={"authorization": f"Bearer {key}"},
                            json={
                                "model": "coding",
                                "input": "please",
                                "previous_response_id": created["response"]["id"],
                            },
                        )
                        assert continued.status_code == 400, continued.text
                        code = "content_filter" if store else "previous_response_not_found"
                        assert continued.json()["error"]["code"] == code
                        if store:
                            history = classifier.requests[-1].model_dump_json()
                            assert "synthetic prompt" in history and "please" in history
                            assert "prefix-before-decision" not in history
                if outcome == "complete":
                    assert classifier.cancelled.wait(1)
        finally:
            finish.set()
            classifier.release.set()
            engine.close(timeout_seconds=2)
            components.write_ledger.close()
            if collector is not None:
                assert collector.close(2)
    if capture_enabled:
        assert captures
        for raw in captures:
            captured = CaptureRecord.model_validate_json(raw)
            assert captured.response is None
            assert "prefix-before-decision" not in raw
            assert "tail-after-decision" not in raw
