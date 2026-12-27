"""Trial-scoped chat transport with pinned models and private actor evidence.

The sandbox gets a short-lived random token. Its only authority is a bounded
number of calls to the trial's approved aliases. Gateway credentials stay with
the host. Simulator requests contain private grading state and are never
copied into actor evidence.
"""

from __future__ import annotations

import json
import secrets
import socketserver
import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from pydantic import JsonValue

from exp.common.core.artifacts import (
    JsonObject,
    canonical_json_bytes,
    redact_recorded_json,
    sha256_json,
)
from exp.common.traces.ingest.json_strict import reject_duplicate_json_keys
from exp.runtime.gateway.reservation_tokenizer import reservation_token_bound
from exp.runtime.harbor.contracts import Trial, TrialGrade
from exp.runtime.models.gateway import (
    GatewayModel,
    GatewayOutcomeUnknown,
    GatewaySession,
    GatewaySettings,
)
from exp.runtime.models.spend_ceiling import observed_token_usage
from exp.runtime.simulation.driver import Episode, Record, grade_response

_MAX_BYTES = 8 * 1024 * 1024


def _grade_event(body: JsonObject) -> tuple[JsonObject, str | None] | None:
    """Read only the terminal rubric and a recognized episode stop from the current event."""
    history = body.get("messages")
    if not isinstance(history, list) or not history or not isinstance(history[-1], dict):
        return None
    last = history[-1]
    text = last.get("content")
    if last.get("role") != "user" or not isinstance(text, str):
        return None
    try:
        event = json.loads(text, object_pairs_hook=reject_duplicate_json_keys)
    except (ValueError, RecursionError):
        return None
    if not isinstance(event, dict) or event.get("operation") != "grade":
        return None
    rubric = event.get("rubric")
    if not isinstance(rubric, dict):
        raise ValueError("Missing trial rubric. Verify the exported task.")
    stop = event.get("stop")
    return rubric, stop if stop in ("maximum_turns", "maximum_actions", "completed") else None


def _grade_format(rubric: JsonObject) -> JsonObject:
    """Require a flat verdict map and keep the private explanation outside it."""
    checks = rubric.get("checks")
    if not isinstance(checks, list) or not checks:
        raise ValueError("Invalid trial checks. Verify the exported rubric.")
    results: JsonObject = {}
    supporting_only = True
    for check in checks:
        if not isinstance(check, dict):
            raise ValueError("Malformed trial check. Verify the exported rubric.")
        key = check.get("check_id")
        if not isinstance(key, str) or not key or key in results:
            raise ValueError("Expected unique check IDs. Verify the exported rubric.")
        results[key] = {"type": ["boolean", "null"]}
        supporting_only &= check.get("role") == "supporting"
    # Large key sets can exceed provider schema budgets. Keep their existing
    # JSON contract in the grading event and verify the complete map locally.
    if len(results) > 64 or sum(len(k.encode()) for k in results) > 4096:
        return {"type": "json_object"}
    properties: JsonObject = {
        "results": {
            "type": "object",
            "properties": results,
            "required": list(results),
            "additionalProperties": False,
        },
        "reason": {"type": "string"},
    }
    if supporting_only:
        properties["overall"] = {"type": ["boolean", "null"]}
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "trial_grade",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


class GradeCapacityError(ValueError):
    """The authorized verdict request cannot fit before dispatch to the judge."""


def _grade_request(body: JsonObject, rubric: JsonObject, model: GatewayModel) -> JsonObject:
    """Reserve room for all verdicts and refuse an oversized request before dispatch."""
    request: JsonObject = {**body, "response_format": _grade_format(rubric)}
    checks = rubric["checks"]
    assert isinstance(checks, list)
    results = {c["check_id"]: False for c in checks if isinstance(c, dict)}
    reply = {"results": results, "reason": "", "overall": False}
    encoded_reply = canonical_json_bytes(reply)
    encoded_request = canonical_json_bytes(request)
    if max(len(encoded_request), len(encoded_reply)) > _MAX_BYTES:
        raise GradeCapacityError(
            "Grading exceeds the relay size limit. Reduce the private context or rubric."
        )
    tokens = reservation_token_bound(encoded_reply.decode())
    available = model.context_tokens - reservation_token_bound(encoded_request.decode()) - 256
    limit = min(available, model.max_output_tokens)
    if limit < tokens:
        raise GradeCapacityError(
            "Judge capacity cannot fit the rubric and findings. Choose a larger judge."
        )
    request["max_completion_tokens"] = limit
    return request


def check_grade_capacity(task: Record, alias: str, model: GatewayModel) -> None:
    """Check the fixed private context, reference, format and findings without dispatch."""

    def offline(body: Record, *, revision: str | None = None) -> Record:
        """Planning must never dispatch a private message."""
        raise RuntimeError("A grading preview cannot execute an episode.")

    rubric = task.get("rubric")
    if not isinstance(rubric, dict):
        raise ValueError("Missing rubric. Restore the verified export.")
    try:
        episode = Episode(task, offline, judge_model=alias, judge_revision=model.identity)
        preview = episode.grading_preview()
    except KeyError:
        raise ValueError("Incomplete episode definition. Restore the verified export.") from None
    _grade_request(preview, rubric, model)


class TrialRelay:
    """One serial admission boundary that records the visible side of a trial."""

    def __init__(self, trial: Trial, session: GatewaySession, settings: GatewaySettings) -> None:
        """Limit work to the approved model aliases, snapshots and episode size."""
        if (
            settings.fingerprint != trial.gateway_revision
            or session.fingerprint != settings.fingerprint
        ):
            raise ValueError("Use the planned gateway settings for this trial.")
        trial.require_simulator_pin()
        if trial.task.simulator and (
            settings.require(trial.task.simulator, "chat").identity != trial.simulator_revision
        ):
            raise ValueError("Simulator revision changed. Restore the approved gateway settings.")
        if trial.judge_model and (
            settings.require(trial.judge_model, "chat").identity != trial.judge_revision
        ):
            raise ValueError("Judge revision changed. Restore the approved gateway settings.")
        self.trial = trial
        self.session = session
        self.settings = settings
        self.token = secrets.token_urlsafe(32)
        self.actor_calls = 0
        self.simulator_calls = 0
        self._grading_started = False
        self.cost = 0.0
        self.inputs = 0
        self.outputs = 0
        self.messages: tuple[JsonObject, ...] = ()
        self.stop_reason: str | None = None
        self.episode_stop: str | None = None
        self.role = "actor"
        self.error_code: str | None = None
        self.partial = False
        self.failure: Exception | None = None
        self.grade: TrialGrade | None = None

    def _record_simulation(self, rubric: JsonObject | None, choice: JsonObject) -> None:
        """Recognize malformed observations or grades without exporting private content."""
        self.error_code = f"{self.role}_invalid_response"
        try:
            message = choice.get("message")
            content = message.get("content") if isinstance(message, dict) else None
            if choice.get("finish_reason") not in ("stop", "tool_calls") or not isinstance(
                content, str
            ):
                return
            raw = json.loads(content, object_pairs_hook=reject_duplicate_json_keys)
            if not isinstance(raw, dict):
                return
            if rubric is None:
                if "observation" in raw:
                    self.error_code = None
                return
            assert self.trial.judge_model
            self.grade = TrialGrade.from_episode(
                grade_response(
                    rubric,
                    raw,
                    judge_model=self.trial.judge_model,
                    judge_revision=self.trial.judge_revision,
                )
            )
            self.error_code = None
        except (ValueError, RecursionError):
            return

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
            # Never promote a truncated completion to a final answer.
            self._record_visible(history)
            return
        if self.trial.agent == "portable":
            # The portable actor sees only these fields on its next turn.
            visible: JsonObject = {"role": message.get("role"), "content": message.get("content")}
            if message.get("tool_calls"):
                visible["tool_calls"] = message["tool_calls"]
            message = visible
        self._record_visible([*history, message])

    def _record_visible(self, messages: list[JsonValue]) -> None:
        """Retain only a safe, contiguous actor-visible prefix."""
        cleaned, count = redact_recorded_json(messages)
        if (
            count
            or not isinstance(cleaned, list)
            or len(canonical_json_bytes(cleaned)) > _MAX_BYTES // 2
        ):
            self.partial = True
            self.messages = ()
            return
        ordered = tuple(m for m in cleaned if isinstance(m, dict))
        if len(ordered) != len(cleaned) or ordered[: len(self.messages)] != self.messages:
            self.partial = True
        self.messages = ordered

    def complete(self, body: JsonObject) -> tuple[JsonObject, str, str]:
        """Authorize one request and return only the bounded gateway response."""
        if self.failure:
            raise ValueError("Trial stopped after a gateway failure.")
        if self._grading_started:
            raise ValueError("Trial already graded. Start a fresh attempt.")
        sim = self.trial.task.simulator
        alias = body.get("model")
        if self.trial.agent == "terminus-2" and alias == f"openai/{self.trial.model}":
            body["model"] = alias = self.trial.model
        if not isinstance(alias, str):
            raise ValueError("A trial must name a model.")
        rubric = None
        if sim and "response_format" in body:
            event = _grade_event(body)
            if event is not None:
                rubric, self.episode_stop = event
                if alias != self.trial.judge_model:
                    raise ValueError("Use the authorized judge for the terminal operation.")
                if self.trial.rubric_sha256 and sha256_json(rubric) != self.trial.rubric_sha256:
                    raise ValueError("Judge rubric differs from the approved task.")
                body = _grade_request(body, rubric, self.settings.require(alias, "chat"))
                self._grading_started = True
            else:
                if alias != sim or self.simulator_calls >= self.trial.task.actions:
                    raise ValueError("Simulator scope exceeded.")
                self.simulator_calls += 1
            actor = False
        else:
            if alias != self.trial.model or self.actor_calls >= self.trial.max_turns:
                raise ValueError("Actor scope exceeded.")
            self.actor_calls += 1
            actor = True
        self.role = "actor" if actor else "grader" if rubric is not None else "simulator"
        revision = self.settings.require(alias, "chat").identity
        response = self.session.complete_chat(alias, body)
        if self.session.last_charge_usd is None:
            raise GatewayOutcomeUnknown("Unresolved gateway spend. Reconcile before resuming.")
        self.cost += self.session.last_charge_usd
        choices = response.get("choices")
        choice = choices[0] if isinstance(choices, list) and len(choices) == 1 else None
        finish = choice.get("finish_reason") if isinstance(choice, dict) else None
        self.error_code = None
        if finish == "length":
            self.error_code = f"{self.role}_output_limit"
        elif finish not in ("stop", "tool_calls"):
            self.error_code = f"{self.role}_invalid_response"
        if actor:
            self._record_actor(body, response)
        elif self.error_code is None and isinstance(choice, dict):
            self._record_simulation(rubric, choice)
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

        def handle_one_request(self) -> None:
            """Allow the verifier to exit while its last provider call finishes settling."""
            with suppress(BrokenPipeError, ConnectionResetError):
                super().handle_one_request()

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
                if relay.failure is None:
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
