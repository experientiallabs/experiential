"""Metered chat and native decisions over the Experiential gateway boundary."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from exp.common.core.artifacts import JsonObject, sha256_json
from exp.common.project import ProjectConfig, ProjectStore
from exp.runtime.models.gateway import (
    GatewayAdmissionRefused,
    GatewayCallError,
    GatewayCompletionLimit,
    GatewayModel,
    GatewayOutcomeUnknown,
    GatewayResponseRejected,
    GatewaySession,
    GatewaySettings,
    read_gateway_spend,
    rejected_gateway_response,
)
from exp.runtime.models.providers.admitted_transport import AdmittedJsonTransport
from exp.runtime.transport.contracts import JsonHttpResponse, ProviderTransportError
from exp.runtime.transport.scripted import ScriptedJsonTransport


@pytest.fixture
def settings() -> GatewaySettings:
    """Use pinned revisions at operator-declared maximum input and output rates."""
    return GatewaySettings(
        key_env="TEST_GATEWAY_KEY",
        models={
            "general": GatewayModel(
                kind="chat",
                identity="revision-a",
                context_tokens=65536,
                max_output_tokens=8192,
                input_usd_per_million=1.0,
                output_usd_per_million=2.0,
            ),
            "decision": GatewayModel(
                kind="decision",
                identity="revision-b",
                context_tokens=65536,
                max_output_tokens=2048,
                input_usd_per_million=2.0,
                output_usd_per_million=0.0,
            ),
        },
    )


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ProjectStore:
    """Isolate artifact receipts and simulated gateway credentials from the caller."""
    store = ProjectStore(tmp_path, "metered")
    store.initialize(ProjectConfig(project_id="metered"))
    monkeypatch.setenv("TEST_GATEWAY_KEY", "virtual-key-for-this-test")
    return store


def _chat() -> JsonHttpResponse:
    """Build a complete, billed chat response."""
    return JsonHttpResponse(
        status_code=200,
        body={
            "model": "general",
            "choices": [{"message": {"content": '{"result":"ok"}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10},
        },
    )


def _decision(answers: JsonObject) -> JsonHttpResponse:
    """Return a SystemOne response with admissible token counts."""
    return JsonHttpResponse(
        status_code=200,
        body={
            "model": "decision",
            "answers": answers,
            "usage": {"input_tokens": 100, "output_tokens": 2},
        },
    )


@pytest.mark.parametrize(
    "url",
    [
        "http://outside.example/v1",
        "https://user:password@outside.example/v1",
        "https://outside.example/v1?key=placeholder",
        "https://outside.example/v1#other",
        "http://127.0.0.1/v1/../v1",
        "https://example.invalid/v1/token",
    ],
)
def test_credentials_restricted_to_clean_gateway_urls(url: str) -> None:
    """Reject requests to remote cleartext and URLs with hidden path, auth or parameters."""
    with pytest.raises(ValidationError):
        GatewaySettings(base_url=url)


def test_preflight_needs_no_key_or_dispatch(
    settings: GatewaySettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unknown capability, unpinned identity and absent prices fail closed."""
    monkeypatch.delenv(settings.key_env, raising=False)
    model = settings.require("general", "chat")
    assert (
        settings.fingerprint
        == GatewaySettings.model_validate_json(settings.model_dump_json()).fingerprint
    )
    assert model.bound_usd(input_bytes=1024, max_tokens=512) == pytest.approx(0.003072)
    assert model.bound_usd() > model.bound_usd(input_bytes=1024, max_tokens=512)
    decision = settings.require("decision", "decision")
    assert decision.bound_usd(4) == pytest.approx(decision.bound_usd() * 4)
    with pytest.raises(ValueError, match="questions per call"):
        decision.bound_usd(33)
    for alias in ("absent", "decision"):
        with pytest.raises(GatewayCallError, match="pinned"):
            settings.require(alias, "chat")
    for field in ("identity", "input_usd_per_million", "output_usd_per_million"):
        with pytest.raises(ValidationError):
            GatewayModel.model_validate(model.model_dump(exclude={field}))


def test_seeded_chat_freezes_sampling_only_when_requested(
    project: ProjectStore, settings: GatewaySettings, tmp_path: Path
) -> None:
    """A replay probe pins temperature and seed without changing ordinary requests."""
    transport = ScriptedJsonTransport([_chat(), _chat(), _chat()])
    with GatewaySession(
        settings,
        ledger=tmp_path / "spend.db",
        max_usd=1,
        artifacts=project.artifacts,
        transport=transport,
    ) as session:
        session.chat("general", "Respond", {}, seed=0)
        session.chat("general", "Respond", {})
        session.chat("general", "Respond", {}, seed=0, reasoning_effort="high")
    seeded, ordinary, thinking = transport.requests
    assert thinking.payload == {**ordinary.payload, "seed": 0, "reasoning_effort": "high"}
    assert seeded.payload == {**ordinary.payload, "seed": 0, "temperature": 0}
    assert "seed" not in ordinary.payload and "temperature" not in ordinary.payload


def test_metered_calls_preserve_wire_and_recover_spend(
    project: ProjectStore,
    settings: GatewaySettings,
    tmp_path: Path,
) -> None:
    """Verify revision-specific payloads, exact question ordering, costs and credential safety."""
    transport = ScriptedJsonTransport(
        [
            _chat(),
            _decision(
                {"second": {"type": "noul", "noul": 0.7}, "first": {"type": "noul", "noul": 0}}
            ),
        ]
    )
    path = tmp_path / "spend.db"
    assert read_gateway_spend(path) is None
    with GatewaySession(
        settings, ledger=path, max_usd=1, artifacts=project.artifacts, transport=transport
    ) as session:
        assert (
            session.chat("general", "Return JSON", {"vendor": "test"}, max_tokens=300)
            == '{"result":"ok"}'
        )
        assert session.decide(
            "decision", {"state": "visible"}, {"first": "First?", "second": "Second?"}
        ) == {"first": 0.0, "second": 0.7}
        summary = session.summary()
        assert session.fingerprint == settings.fingerprint
        assert {row.role for row in summary.roles} == {"general", "decision"}
        assert summary.accounted_usd == pytest.approx(0.000320)
        assert summary.accounted_usd == summary.settled_usd
    assert read_gateway_spend(path) == summary
    assert len(transport.requests) == 2
    first, second = transport.requests
    assert first.url.endswith("/v1/chat/completions")
    assert first.payload["max_completion_tokens"] == 300
    assert first.headers["Authorization"] == "Bearer virtual-key-for-this-test"
    assert second.url.endswith("/v1/systemone")
    assert second.payload == {
        "model": "decision",
        "state": {"state": "visible"},
        "questions": {
            "first": {"type": "noul", "instructions": "First?"},
            "second": {"type": "noul", "instructions": "Second?"},
        },
    }
    for name in project.artifacts.list_ids():
        assert b"virtual-key-for-this-test" not in project.artifacts.read_bytes(
            name, "receipt.json"
        )
    assert b"virtual-key-for-this-test" not in path.read_bytes()
    with GatewaySession(
        settings, ledger=path, max_usd=1, artifacts=project.artifacts, transport=transport
    ) as resumed:
        assert resumed.summary().accounted_usd == summary.accounted_usd


@pytest.mark.parametrize(
    ("content", "reasoning_tokens", "reasoning_only"),
    [("partial", 6, False), (None, 10, True), (None, 8, False)],
)
def test_metered_length_stop(
    project: ProjectStore,
    settings: GatewaySettings,
    tmp_path: Path,
    content: str | None,
    reasoning_tokens: int,
    reasoning_only: bool,
) -> None:
    """Only an entire budget spent reasoning without content is a reasoning-only stop."""
    response = JsonHttpResponse(
        status_code=200,
        body={
            "model": "general",
            "choices": [{"message": {"content": content}, "finish_reason": "length"}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 10,
                "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
            },
        },
    )
    with GatewaySession(
        settings,
        ledger=tmp_path / "spend.db",
        max_usd=1,
        artifacts=project.artifacts,
        transport=ScriptedJsonTransport([response]),
    ) as session:
        with pytest.raises(GatewayCompletionLimit) as stop:
            session.chat("general", "Answer", {}, max_tokens=10)
        assert stop.value.reasoning_only is reasoning_only
        assert session.last_charge_usd == pytest.approx(0.000120)
        assert session.summary().settled_usd == session.last_charge_usd
        assert session.summary().unknown_usd == 0


def test_rejected_metered_response_retains_only_digest(
    project: ProjectStore, settings: GatewaySettings, tmp_path: Path
) -> None:
    """A rejected paid response keeps settled usage without persisting its contents."""
    response = JsonHttpResponse(
        status_code=200, body={**_chat().body, "api_key": "rejection-canary"}
    )
    path = tmp_path / "spend.db"
    with GatewaySession(
        settings,
        ledger=path,
        max_usd=1,
        artifacts=project.artifacts,
        transport=ScriptedJsonTransport([response]),
    ) as session:
        with pytest.raises(GatewayResponseRejected) as rejected:
            session.chat("general", "Answer", {})
        assert "rejection-canary" not in str(rejected.value)
        assert session.last_charge_usd == pytest.approx(0.000120)
        summary = session.summary()
        assert summary.settled_usd == session.last_charge_usd
        assert summary.unknown_usd == 0
    assert read_gateway_spend(path) == summary
    assert b"rejection-canary" not in path.read_bytes()
    receipts = {
        name: project.artifacts.read_bytes(name, "receipt.json")
        for name in project.artifacts.list_ids()
    }
    assert all(b"rejection-canary" not in raw for raw in receipts.values())
    (receipt,) = (raw for name, raw in receipts.items() if name.endswith("-rejected"))
    assert sha256_json(response.body).encode() in receipt
    assert b'"billing":"settled"' in receipt and b'"response_body"' not in receipt


def test_response_schema_labels_are_not_credential_values(
    project: ProjectStore, settings: GatewaySettings, tmp_path: Path
) -> None:
    """Admit declared output field names while rejecting unredacted literal defaults."""
    field: JsonObject = {"type": "string"}
    output: JsonObject = {
        "type": "json_schema",
        "json_schema": {
            "name": "result",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"api_key": field},
                "required": ["api_key"],
            },
        },
    }
    transport = ScriptedJsonTransport([_chat()])
    with GatewaySession(
        settings,
        ledger=tmp_path / "spend.db",
        max_usd=1,
        artifacts=project.artifacts,
        transport=transport,
    ) as session:
        session.chat("general", "Answer", {}, response_format=output)
        assert transport.requests[0].payload["response_format"] == output
        field["default"] = "unredacted"
        with pytest.raises(ValueError, match="Unsafe recorded"):
            session.chat("general", "Answer", {}, response_format=output)
        assert len(transport.requests) == 1


def test_no_traffic_on_unknown_model_or_exhausted_budget(
    project: ProjectStore,
    settings: GatewaySettings,
    tmp_path: Path,
) -> None:
    """Validate the model before reserving money and refuse a bound above the cap."""
    transport = ScriptedJsonTransport([])
    path = tmp_path / "spend.db"
    with GatewaySession(
        settings, ledger=path, max_usd=0, artifacts=project.artifacts, transport=transport
    ) as session:
        with pytest.raises(GatewayCallError, match="pinned"):
            session.chat("bad", "Ask", {})
        with pytest.raises(GatewayCallError, match="ceiling"):
            session.chat("general", "Ask", {})
        assert session.summary().ceiling_usd == 0
        assert session.summary().accounted_usd == 0
        assert not transport.requests


@pytest.mark.parametrize("bad", [None, True, 1.5, "yes", -1.0])
def test_decision_repair_charged_and_bounded(
    project: ProjectStore,
    settings: GatewaySettings,
    tmp_path: Path,
    bad: object,
) -> None:
    """Send exactly one paid repair on a completed but malformed answer."""
    answers: JsonObject = json.loads(json.dumps({"q": {"type": "noul", "noul": bad}}))
    transport = ScriptedJsonTransport(
        [_decision(answers), _decision({"q": {"type": "noul", "noul": 1}})]
    )
    with GatewaySession(
        settings,
        ledger=tmp_path / "spend.db",
        max_usd=1,
        artifacts=project.artifacts,
        transport=transport,
    ) as session:
        assert session.decide("decision", "hello", {"q": "Is this a greeting?"}) == {"q": 1.0}
        assert session.summary().roles[0].attempts == 2
        assert session.summary().settled_usd == pytest.approx(0.0004)
        assert len(transport.requests) == 2


def test_no_third_call_for_missing_question(
    project: ProjectStore,
    settings: GatewaySettings,
    tmp_path: Path,
) -> None:
    """A missing decision stays incomplete when the one permitted repair fails."""
    transport = ScriptedJsonTransport([_decision({}), _decision({})])
    with GatewaySession(
        settings,
        ledger=tmp_path / "spend.db",
        max_usd=1,
        artifacts=project.artifacts,
        transport=transport,
    ) as session:
        with pytest.raises(GatewayCallError, match="IDs differ"):
            session.decide("decision", "hello", {"q": "Is this a greeting?"})
        assert session.summary().roles[0].attempts == 2


def test_unknown_outcome_preserves_spend_and_never_redials(
    project: ProjectStore,
    settings: GatewaySettings,
    tmp_path: Path,
) -> None:
    """A timeout after dispatch leaves a reservation even when the caller resumes."""
    transport = ScriptedJsonTransport([ProviderTransportError("simulated timeout"), _chat()])
    path = tmp_path / "spend.db"
    with GatewaySession(
        settings, ledger=path, max_usd=1, artifacts=project.artifacts, transport=transport
    ) as session:
        with pytest.raises(GatewayOutcomeUnknown):
            session.chat("general", "Answer", {})
        summary = session.summary()
        assert summary.unknown_usd == summary.accounted_usd > 0
        assert len(transport.requests) == 1
    assert read_gateway_spend(path) == summary


@pytest.mark.parametrize(
    "response",
    [
        JsonHttpResponse(status_code=500, body={"error": {"message": "private canary"}}),
        JsonHttpResponse(status_code=200, body={"model": "general"}),
        JsonHttpResponse(status_code=200, body={**_chat().body, "model": "other"}),
    ],
)
def test_missing_receipts_cannot_settle_a_paid_call(
    project: ProjectStore, settings: GatewaySettings, tmp_path: Path, response: JsonHttpResponse
) -> None:
    """Preserve missing usage and unidentified gateway responses as unresolved spend."""
    transport = ScriptedJsonTransport([response])
    path = tmp_path / "spend.db"
    with GatewaySession(
        settings, ledger=path, max_usd=1, artifacts=project.artifacts, transport=transport
    ) as session:
        with pytest.raises(GatewayOutcomeUnknown) as exc:
            session.chat("general", "Answer", {})
        assert "canary" not in str(exc.value)
        assert session.summary().settled_usd == 0
        assert session.summary().unknown_usd > 0
        assert len(transport.requests) == 1


def test_certified_unbilled_refusal_can_resume(
    project: ProjectStore, settings: GatewaySettings, tmp_path: Path
) -> None:
    """A certified refusal retries the same request and settles only the completion."""
    refusal = JsonHttpResponse(
        status_code=429, body={"api_key": "refusal-canary"}, known_unbilled=True
    )
    transport = ScriptedJsonTransport([refusal, _chat()])
    with GatewaySession(
        settings,
        ledger=tmp_path / "spend.db",
        max_usd=1,
        artifacts=project.artifacts,
        transport=transport,
    ) as session:
        assert session.chat("general", "Answer", {}) == '{"result":"ok"}'
        assert len(transport.requests) == 2
        assert transport.requests[0] == transport.requests[1]
        assert transport.timeouts[1] < transport.timeouts[0]
        assert session.summary().accounted_usd == pytest.approx(0.000120)
        assert session.summary().roles[0].attempts == 2


def test_unaffordable_wait_defers_without_dispatch(
    project: ProjectStore, settings: GatewaySettings, tmp_path: Path
) -> None:
    """An alias on cooldown respects the original deadline across callers."""
    refusal = JsonHttpResponse(429, {}, retry_after_seconds=30, known_unbilled=True)
    transport = ScriptedJsonTransport([refusal, _chat()])
    with GatewaySession(
        settings.model_copy(update={"timeout_seconds": 1}),
        ledger=tmp_path / "spend.db",
        max_usd=1,
        artifacts=project.artifacts,
        transport=transport,
    ) as session:
        for _ in range(2):
            with pytest.raises(GatewayAdmissionRefused, match="429") as caught:
                session.chat("general", "Answer", {})
            assert not isinstance(caught.value, GatewayOutcomeUnknown)
        assert len(transport.requests) == 1
        assert session.summary().accounted_usd == 0


@pytest.mark.parametrize(
    ("endpoint", "status", "marker", "body", "certified"),
    [
        ("https://api.experientiallabs.ai/v1", 429, "true", b"{}", True),
        ("https://api.experientiallabs.ai:443/v1", 429, "true", b"", True),
        ("https://api.experientiallabs.ai/v1", 429, None, b"{}", False),
        ("https://api.experientiallabs.ai/v1", 429, "false", b"{}", False),
        ("https://api.experientiallabs.ai/v1", 503, "true", b"{}", False),
        ("https://api.experientiallabs.ai:444/v1", 429, "true", b"{}", False),
        ("https://api.experientiallabs.ai.example.org/v1", 429, "true", b"{}", False),
        ("http://127.0.0.1:8000/v1", 429, "true", b"", False),
    ],
)
def test_gateway_admission_receipts_on_the_http_wire(
    project: ProjectStore,
    settings: GatewaySettings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str,
    status: int,
    marker: str | None,
    body: bytes,
    certified: bool,
) -> None:
    """Only an authenticated official 429 receipt releases the durable reservation."""
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        """Intercept the HTTP call below origin, receipt and ledger handling."""
        requests.append(request)
        assert request.headers["Authorization"] == "Bearer virtual-key-for-this-test"
        headers = {"x-gateway-admission-refused": marker} if marker else {}
        return httpx.Response(status, content=body, headers=headers)

    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", httpx.MockTransport(respond).handle_request
    )
    gateway = settings.model_copy(update={"base_url": endpoint})
    ledger = tmp_path / "spend.db"
    with GatewaySession(gateway, ledger=ledger, max_usd=1, artifacts=project.artifacts) as session:
        with pytest.raises(GatewayCallError) as error:
            session.chat("general", "Answer", {})
    assert len(requests) == (3 if certified else 1)
    summary = read_gateway_spend(ledger)
    assert summary is not None and summary.settled_usd == 0
    if certified:
        assert not isinstance(error.value, GatewayOutcomeUnknown)
        assert "429" in str(error.value) and summary.accounted_usd == 0
    else:
        assert isinstance(error.value, GatewayOutcomeUnknown)
        assert summary.unknown_usd == summary.accounted_usd > 0


def test_credential_is_checked_only_when_executing(
    project: ProjectStore,
    settings: GatewaySettings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preflight can describe the call without a key, but execution needs one."""
    monkeypatch.delenv(settings.key_env)
    path = tmp_path / "spend.db"
    with pytest.raises(GatewayCallError, match=settings.key_env):
        GatewaySession(settings, ledger=path, max_usd=1, artifacts=project.artifacts)
    assert not path.exists()


@pytest.mark.parametrize("pin", ["other-revision", None])
def test_wire_requires_alias_revision(
    project: ProjectStore,
    settings: GatewaySettings,
    tmp_path: Path,
    pin: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A live adapter verifies gateway receipts before accepting content for reuse."""

    def respond(request: httpx.Request) -> httpx.Response:
        """Return valid chat with an incorrect or missing serving revision."""
        headers = {"x-gateway-alias": "general"}
        if pin is not None:
            headers["x-gateway-alias-revision"] = pin
        return httpx.Response(200, json=_chat().body, headers=headers)

    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", httpx.MockTransport(respond).handle_request
    )
    with GatewaySession(
        settings, ledger=tmp_path / "spend.db", max_usd=1, artifacts=project.artifacts
    ) as session:
        with pytest.raises(GatewayOutcomeUnknown, match="revision"):
            session.chat("general", "Answer", {})
        assert session.summary().unknown_usd > 0


def test_read_only_spend_rejects_foreign_ledger(tmp_path: Path) -> None:
    """Use dry-run budget information only when its SQLite contract is current."""
    path = tmp_path / "foreign.db"
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA user_version=99")
    with pytest.raises(ValueError, match="version"):
        read_gateway_spend(path)


def test_embedding_alias_returns_ordered_unit_vectors_and_charges_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A successful embedding receipt only needs input-token accounting."""
    settings = GatewaySettings(
        models={
            "tools": GatewayModel(
                identity="tool-rev",
                kind="embedding",
                context_tokens=8192,
                max_output_tokens=0,
                input_usd_per_million=1.0,
                output_usd_per_million=0.0,
            )
        }
    )
    monkeypatch.setenv(settings.key_env, "fixture")
    transport = ScriptedJsonTransport(
        [
            JsonHttpResponse(
                status_code=200,
                body={
                    "model": "tools",
                    "data": [{"index": 1, "embedding": [0, 4]}, {"index": 0, "embedding": [3, 0]}],
                    "usage": {"prompt_tokens": 9, "total_tokens": 9},
                },
            )
        ]
    )
    with GatewaySession(
        settings,
        ledger=tmp_path / "spend.db",
        max_usd=1,
        artifacts=ProjectStore(tmp_path, "test").artifacts,
        transport=transport,
    ) as gateway:
        assert [v.values for v in gateway.embed("tools", ("one", "two"))] == [
            (1.0, 0.0),
            (0.0, 1.0),
        ]
        assert gateway.summary().settled_usd == pytest.approx(9e-6)
    assert transport.requests[0].url.endswith("/v1/embeddings")


@pytest.mark.parametrize(
    ("status", "code", "timeout"),
    [(503, "deadline_exceeded", True), (504, "other", True), (503, "other", False)],
)
def test_gateway_deadline_preserves_ambiguous_charge(
    project: ProjectStore,
    settings: GatewaySettings,
    tmp_path: Path,
    status: int,
    code: str,
    timeout: bool,
) -> None:
    """Expose a safe timeout signal without retrying or disclosing the gateway body."""
    transport = ScriptedJsonTransport(
        [JsonHttpResponse(status, {"error": {"code": code, "message": "sensitive details"}})]
    )
    with GatewaySession(
        settings,
        ledger=tmp_path / "spend.db",
        max_usd=1,
        artifacts=project.artifacts,
        transport=transport,
    ) as session:
        with pytest.raises(GatewayOutcomeUnknown) as exc:
            session.complete_chat("general", {"model": "general", "messages": []})
        assert exc.value.timed_out is timeout
        assert "sensitive details" not in str(exc.value)
        assert session.summary().unknown_usd > 0
        assert len(transport.requests) == 1


def test_admitted_deadline_remains_a_gateway_timeout(
    project: ProjectStore,
    settings: GatewaySettings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expiry during admission occurs outside the HTTP response wrapper."""

    def expired(
        self: AdmittedJsonTransport,
        url: str,
        *,
        headers: Mapping[str, str],
        payload: JsonObject,
        timeout_seconds: float,
    ) -> JsonHttpResponse:
        """Report expiry while reserving a request slot."""
        raise TimeoutError("admission deadline")

    monkeypatch.setattr(AdmittedJsonTransport, "post", expired)
    with GatewaySession(
        settings,
        ledger=tmp_path / "budget",
        max_usd=1,
        artifacts=project.artifacts,
        transport=ScriptedJsonTransport(),
    ) as session:
        with pytest.raises(GatewayOutcomeUnknown) as exc:
            session.complete_chat("general", {"model": "general", "messages": []})
        assert exc.value.timed_out


@pytest.mark.parametrize("alias", ["tools", "decision"])
def test_settled_non_chat_rejection_preserves_the_charge(
    project: ProjectStore, settings: GatewaySettings, tmp_path: Path, alias: str
) -> None:
    """Usage and rejection receipts are definitive for embedding and decision calls too."""
    settings.models["tools"] = GatewayModel(
        identity="tool-rev",
        kind="embedding",
        context_tokens=8192,
        max_output_tokens=0,
        input_usd_per_million=1.0,
        output_usd_per_million=0.0,
    )
    response = JsonHttpResponse(
        status_code=200,
        body={
            "model": alias,
            "api_key": "reject-this-field",
            "usage": (
                {"prompt_tokens": 100, "total_tokens": 100}
                if alias == "tools"
                else {"input_tokens": 100, "output_tokens": 2}
            ),
        },
    )
    transport = ScriptedJsonTransport([response])
    with GatewaySession(
        settings,
        ledger=tmp_path / "spend.db",
        max_usd=1,
        artifacts=project.artifacts,
        transport=transport,
    ) as session:
        with pytest.raises(GatewayResponseRejected):
            if alias == "tools":
                session.embed(alias, ("example",))
            else:
                session.decide(alias, "test", {"c": "Complete?"})
        assert len(transport.requests) == 1
        assert session.last_charge_usd == pytest.approx(0.0001 if alias == "tools" else 0.0002)
        assert session.summary().settled_usd == session.last_charge_usd
        assert session.summary().unknown_usd == 0
    (receipt,) = (
        project.artifacts.read_bytes(k, "receipt.json")
        for k in project.artifacts.list_ids()
        if k.endswith("-rejected")
    )
    assert sha256_json(response.body).encode() in receipt and b"reject-this-field" not in receipt


@pytest.mark.parametrize("valid", [True, False])
def test_host_rejection_requires_matching_usage(
    project: ProjectStore, settings: GatewaySettings, tmp_path: Path, *, valid: bool
) -> None:
    """A host can discard content and still account for one verified paid response."""
    response = _chat()
    response.body["api_key"] = "rejection-canary"
    if not valid:
        del response.body["usage"]
        with pytest.raises(GatewayOutcomeUnknown):
            rejected_gateway_response(response, alias="general", embedding=False)
        return
    with pytest.raises(GatewayOutcomeUnknown):
        rejected_gateway_response(response, alias="decision", embedding=False)
    safe = rejected_gateway_response(response, alias="general", embedding=False)
    assert safe.body == {
        "model": "general",
        "usage": {"prompt_tokens": 100, "completion_tokens": 10},
    }
    assert safe.rejected_body_sha256 == sha256_json(response.body)
    with GatewaySession(
        settings,
        ledger=tmp_path / "spend.db",
        max_usd=1,
        artifacts=project.artifacts,
        transport=ScriptedJsonTransport([safe]),
    ) as session:
        with pytest.raises(GatewayResponseRejected):
            session.chat("general", "Answer", {})
        assert session.summary().settled_usd == pytest.approx(0.000120)
        assert session.summary().unknown_usd == 0
    receipts = [
        project.artifacts.read_bytes(i, "receipt.json") for i in project.artifacts.list_ids()
    ]
    assert all(b"rejection-canary" not in row for row in receipts)
    assert any(sha256_json(response.body).encode() in row for row in receipts)


@pytest.mark.parametrize("status", [429, 502, 503, 504])
def test_uncertain_http_failure_preserves_attempt(
    project: ProjectStore, settings: GatewaySettings, tmp_path: Path, status: int
) -> None:
    """An ambiguous failure keeps its reservation and exposes only safe metadata."""
    wire = ScriptedJsonTransport(
        [JsonHttpResponse(status, {"error": {"message": "private"}}), _chat()]
    )
    with GatewaySession(
        settings,
        ledger=tmp_path / "spend.db",
        max_usd=1,
        artifacts=project.artifacts,
        transport=wire,
    ) as session:
        with pytest.raises(GatewayOutcomeUnknown) as error:
            session.chat("general", "Answer", {})
        assert len(wire.requests) == 1
        assert session.summary().unknown_usd > 0
        assert error.value.failure_kind == f"http_{status}"
        assert f"provider-attempt-{error.value.attempt_id}-failure" in project.artifacts.list_ids()
        assert "private" not in str(error.value)


@pytest.mark.parametrize("expire_at", [1, 2, 4], ids=["before-slot", "after-slot", "after-intent"])
def test_expired_retry_before_dispatch_is_resumable(
    project: ProjectStore,
    settings: GatewaySettings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    expire_at: int,
) -> None:
    """Expire before admission, after the slot or after intent without buying a retry."""
    transport = ScriptedJsonTransport([JsonHttpResponse(429, {}, known_unbilled=True), _chat()])
    calls = 0

    def clock() -> datetime:
        """Expire the second attempt only, after the certified refusal has settled."""
        nonlocal calls
        calls += 1
        return datetime.now(UTC) + timedelta(days=int(calls == expire_at))

    def start_retry(*args: object, **kwargs: object) -> float:
        """Start the test clock when the original response has settled."""
        monkeypatch.setattr("exp.runtime.models.providers.admitted_transport._utc_now", clock)
        return 0.0

    monkeypatch.setattr("exp.runtime.models.gateway.retry_delay_seconds", start_retry)
    with GatewaySession(
        settings,
        ledger=tmp_path / "budget",
        max_usd=1,
        artifacts=project.artifacts,
        transport=transport,
    ) as session:
        with pytest.raises(GatewayAdmissionRefused):
            session.chat("general", "Answer", {})
        assert len(transport.requests) == 1
        assert session.summary().unknown_usd == session.summary().accounted_usd == 0
        assert session.chat("general", "Answer", {}) == '{"result":"ok"}'
        assert len(transport.requests) == 2
