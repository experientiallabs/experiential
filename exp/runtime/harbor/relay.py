"""Trial-scoped chat transport with pinned models and private actor evidence.

The sandbox gets a short-lived random token. Its only authority is a bounded
number of calls to this trial's two aliases. Gateway credentials stay with
the host. Simulator requests contain private grading state and are never
copied into actor evidence.
"""

from __future__ import annotations

import json
import secrets
import socketserver
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from exp.common.core.artifacts import JsonObject, canonical_json_bytes, redact_recorded_json
from exp.common.traces.ingest.json_strict import reject_duplicate_json_keys
from exp.runtime.harbor.contracts import Trial
from exp.runtime.models.gateway import GatewaySession, GatewaySettings
from exp.runtime.models.spend_ceiling import observed_token_usage

_MAX_BYTES = 8 * 1024 * 1024


def _same_turn(recorded: JsonObject, replayed: JsonObject) -> bool:
    """Allow a driver to omit the gateway's null refusal on assistant turns."""
    if recorded == replayed:
        return True
    if recorded.get("role") != "assistant":
        return False
    return {"refusal": None, **recorded} == {"refusal": None, **replayed}


class TrialRelay:
    """One serial admission boundary that records the visible side of a trial."""

    def __init__(self, trial: Trial, session: GatewaySession, settings: GatewaySettings) -> None:
        """Limit work to the approved model aliases, snapshots and episode size."""
        if (
            settings.fingerprint != trial.gateway_revision
            or session.fingerprint != settings.fingerprint
        ):
            raise ValueError("Use the planned gateway settings for this trial.")
        self.trial = trial
        self.session = session
        self.settings = settings
        self.token = secrets.token_urlsafe(32)
        self.actor_calls = 0
        self.simulator_calls = 0
        self.cost = 0.0
        self.inputs = 0
        self.outputs = 0
        self.messages: tuple[JsonObject, ...] = ()
        self.stop_reason: str | None = None
        self.partial = False
        self.failure: Exception | None = None

    def _record_actor(self, body: JsonObject, response: JsonObject) -> None:
        """Capture observed messages including tool results, withholding redacted evidence."""
        usage = observed_token_usage(response)
        if usage:
            self.inputs += usage[0]
            self.outputs += usage[1]
        choices = response.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            self.partial = True
            return
        message = choices[0].get("message")
        history = body["messages"]
        if not isinstance(message, dict) or not isinstance(history, list):
            self.partial = True
            return
        reason = choices[0].get("finish_reason")
        self.stop_reason = (
            reason if reason in ("stop", "tool_calls", "length", "content_filter") else None
        )
        if self.stop_reason not in ("stop", "tool_calls"):
            self.partial = True
        cleaned, count = redact_recorded_json([*history, message])
        if (
            count
            or not isinstance(cleaned, list)
            or len(canonical_json_bytes(cleaned)) > _MAX_BYTES // 2
        ):
            self.partial = True
            self.messages = ()
            return
        ordered = tuple(m for m in cleaned if isinstance(m, dict))
        replay = zip(self.messages, ordered, strict=False)
        if (
            len(ordered) != len(cleaned)
            or len(history) < len(self.messages)
            or not all(_same_turn(old, new) for old, new in replay)
        ):
            self.partial = True
        self.messages = ordered

    def complete(self, body: JsonObject) -> tuple[JsonObject, str, str]:
        """Authorize one request and return only the bounded gateway response."""
        if self.failure:
            raise ValueError("Trial stopped after a gateway failure.")
        sim = self.trial.task.simulator
        alias = body.get("model")
        if self.trial.agent == "terminus-2" and alias == f"openai/{self.trial.model}":
            body["model"] = alias = self.trial.model
        if not isinstance(alias, str):
            raise ValueError("A trial must name a model.")
        if sim and "response_format" in body:
            if alias != sim or self.simulator_calls >= self.trial.task.actions + 1:
                raise ValueError("Simulator scope exceeded.")
            self.simulator_calls += 1
            actor = False
        else:
            if alias != self.trial.model or self.actor_calls >= self.trial.max_turns:
                raise ValueError("Actor scope exceeded.")
            self.actor_calls += 1
            actor = True
        revision = self.settings.require(alias, "chat").identity
        response = self.session.complete_chat(alias, body)
        if self.session.last_charge_usd is None:
            raise ValueError("Unresolved gateway spend. Reconcile before resuming.")
        self.cost += self.session.last_charge_usd
        if actor:
            self._record_actor(body, response)
        return response, alias, revision


@contextmanager
def serve_trial(relay: TrialRelay, socket_path: Path | None = None) -> Iterator[str]:
    """Serve an expiring per-trial endpoint over a private socket or host loopback.

    Args:
        relay: One request-scoped ledger and evidence collector.
        socket_path: Docker-mounted Unix socket, or None for a host-side agent.

    Yields:
        The only permitted endpoint for this trial, revoked on exit.
    """

    class Handler(BaseHTTPRequestHandler):
        """Accept bounded non-streaming Chat requests without logging secrets."""

        def setup(self) -> None:
            """Prevent idle connections from blocking teardown."""
            self.request.settimeout(5)
            super().setup()

        def log_message(self, format: str, *args: object) -> None:
            """Keep request and response details out of shared logs."""

        def do_POST(self) -> None:
            """Validate the request before any inference can be submitted."""
            if self.path != "/v1/chat/completions" or not secrets.compare_digest(
                self.headers.get("Authorization", "").encode(), f"Bearer {relay.token}".encode()
            ):
                self.send_error(403)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= _MAX_BYTES:
                    raise ValueError("Invalid request length.")
                body = json.loads(
                    self.rfile.read(size), object_pairs_hook=reject_duplicate_json_keys
                )
                if not isinstance(body, dict):
                    raise ValueError("Expected a chat request.")
                canonical_json_bytes(body)
            except (ValueError, RecursionError, OSError):
                self.send_error(400)
                return
            try:
                result, alias, revision = relay.complete(body)
                payload = canonical_json_bytes(result)
            except Exception as exc:  # noqa: BLE001 - surface the failure on the owning thread
                relay.failure = exc
                self.send_error(502)
                return
            self.send_response(200)
            self.send_header("x-gateway-alias", alias)
            self.send_header("x-gateway-alias-revision", revision)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server: socketserver.BaseServer
    if socket_path is None:
        local = HTTPServer(("127.0.0.1", 0), Handler)
        url = f"http://127.0.0.1:{local.server_port}/v1"
        server = local
    else:
        server = socketserver.UnixStreamServer(str(socket_path), Handler)
        socket_path.chmod(0o600)
        url = "http://127.0.0.1:8031/v1"
    with server:
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            yield url
        finally:
            server.shutdown()
            thread.join()
    if relay.failure is not None:
        raise relay.failure
