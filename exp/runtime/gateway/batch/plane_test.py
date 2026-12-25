"""Control-plane envelope tests: auth, shapes, and error status mapping."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from typing import NoReturn

import pytest

from exp.runtime.gateway.batch.engine import BatchEngine
from exp.runtime.gateway.batch.engine_test import (
    MemoryCatalog,
    MemoryFiles,
    MemoryLedger,
    MemorySecrets,
    MemoryStore,
    _chat_line,
)
from exp.runtime.gateway.batch.plane import BatchControlPlane
from exp.runtime.gateway.batch.registry import default_batch_clients
from exp.runtime.gateway.store_errors import InvalidVirtualKeyError
from exp.runtime.openai_protocol.errors import OpenAIProtocolError


class MemoryControl:
    """GatewayControlStore double accepting exactly one key."""

    def authenticate_key(self, *, raw_key: str) -> None:
        """Accept only the fixture keys; a lookup outage is a distinct failure."""
        if raw_key == "xpl_outage":
            raise RuntimeError("store unreachable")
        if raw_key not in {"xpl_good", "xpl_allowlist", "xpl_host_5xx", "xpl_grant_outage"}:
            raise InvalidVirtualKeyError("unknown key")

    def authenticated_identity(self, *, raw_key: str) -> tuple[str, str]:
        """Return the fixture identity; two keys carry a host's own typed refusal."""
        if raw_key == "xpl_allowlist":
            raise OpenAIProtocolError(
                status_code=403,
                code="model_allowlist_surface_unsupported",
                message="Keys limited to selected models cannot use files or batches.",
            )
        if raw_key == "xpl_host_5xx":
            raise OpenAIProtocolError(
                status_code=503,
                code="gateway_unavailable",
                message="try again",
                error_type="api_error",
            )
        return ("org_a", "id_a")

    def authorize_request(self, **_: object) -> NoReturn:
        """Unused by the batch plane."""
        raise NotImplementedError

    def __init__(self, *, grants: dict[str, tuple[str, ...]] | None = None) -> None:
        """Optionally configure per-key model-alias grants."""
        self._grants = (
            grants if grants is not None else {"xpl_good": ("gpt-oss-120b-batch", "kimi-k3-batch")}
        )

    def granted_aliases(self, *, raw_key: str) -> tuple[str, ...]:
        """Return granted model aliases for the caller key."""
        if raw_key == "xpl_grant_outage":
            raise RuntimeError("grant lookup unreachable")
        return self._grants.get(raw_key, ())

    def granted_alias_authorities(self, **_: object) -> NoReturn:
        """Unused by the batch plane."""
        raise NotImplementedError


def _plane(*, control: MemoryControl | None = None) -> BatchControlPlane:
    """Compose one plane over fresh in-memory seams."""
    engine = BatchEngine(
        store=MemoryStore(),
        files=MemoryFiles(),
        catalog=MemoryCatalog(),
        ledger=MemoryLedger(),
        secrets_resolver=MemorySecrets(),
        clients=default_batch_clients(),
    )
    return BatchControlPlane(engine=engine, control=control or MemoryControl())


def _call(plane: BatchControlPlane, method: str, **payload: object) -> tuple[int, dict]:
    """Invoke one plane method and split its envelope."""
    rendered = getattr(plane, method)(json.dumps({"bearer_key": "xpl_good", **payload}))
    parsed = json.loads(rendered)
    return parsed["status"], parsed["body"]


def test_invalid_key_maps_to_the_uniform_401() -> None:
    """A bad or missing bearer key produces the synchronous lane's 401 envelope."""
    plane = _plane()
    for argument in ({"bearer_key": "xpl_bad"}, {"bearer_key": ""}, {}):
        parsed = json.loads(plane.batch_list(json.dumps(argument)))
        assert parsed["status"] == 401, argument
        assert parsed["body"]["error"] == {
            "message": parsed["body"]["error"]["message"],
            "type": "authentication_error",
            "code": "invalid_key",
        }


def test_key_lookup_outage_is_an_internal_error_not_a_key_verdict() -> None:
    """A failing control store answers 500, never 401: the key was not judged."""
    parsed = json.loads(_plane().batch_list(json.dumps({"bearer_key": "xpl_outage"})))
    assert parsed["status"] == 500
    assert parsed["body"]["error"] == {
        "message": "the gateway request failed",
        "type": "api_error",
        "code": "internal_error",
    }


@pytest.mark.parametrize(
    ("failure", "status", "code"),
    [(InvalidVirtualKeyError, 401, "invalid_key"), (RuntimeError, 500, "internal_error")],
)
def test_identity_failure_after_authentication_uses_the_store_contract(
    monkeypatch: pytest.MonkeyPatch, failure: type[Exception], status: int, code: str
) -> None:
    """Distinguish revocation after successful authentication from a failed identity read."""

    def fail_lookup(self: MemoryControl, *, raw_key: str) -> NoReturn:
        """Fail only the second lookup for an initially valid key."""
        assert raw_key == "xpl_good"
        raise failure("private store diagnostic")

    monkeypatch.setattr(MemoryControl, "authenticated_identity", fail_lookup)
    observed, body = _call(_plane(), "batch_list")
    assert observed == status
    assert body["error"]["code"] == code
    assert "private store diagnostic" not in body["error"]["message"]


def test_a_hosts_typed_key_refusal_answers_as_written_not_as_an_outage() -> None:
    """Preserve a host's 403 for files and batches and sanitize a failed host lookup."""
    plane = _plane()
    for method, payload in (("batch_list", {}), ("file_retrieve", {"file_id": "file_x"})):
        argument = json.dumps({"bearer_key": "xpl_allowlist", **payload})
        parsed = json.loads(getattr(plane, method)(argument))
        assert parsed["status"] == 403, method
        assert parsed["body"]["error"] == {
            "message": "Keys limited to selected models cannot use files or batches.",
            "type": "invalid_request_error",
            "code": "model_allowlist_surface_unsupported",
        }
    # A host 5xx is still the internal error, never a verdict on the key.
    parsed = json.loads(plane.batch_list(json.dumps({"bearer_key": "xpl_host_5xx"})))
    assert parsed["status"] == 500
    assert parsed["body"]["error"]["code"] == "internal_error"


def test_file_roundtrip_and_batch_lifecycle_through_the_plane() -> None:
    """Upload, submit, retrieve, and list all shape OpenAI-compatible objects."""
    plane = _plane()
    content = "\n".join([_chat_line("a"), _chat_line("b")]).encode("utf-8")
    status, file_object = _call(
        plane,
        "file_create",
        filename="input.jsonl",
        purpose="batch",
        content_b64=base64.b64encode(content).decode("ascii"),
    )
    assert status == 200 and file_object["object"] == "file"
    status, batch_object = _call(
        plane,
        "batch_create",
        input_file_id=file_object["id"],
        endpoint="/v1/chat/completions",
        metadata={"job": "nightly"},
    )
    assert status == 200
    assert batch_object["object"] == "batch"
    assert batch_object["status"] == "validating"
    assert batch_object["request_counts"]["total"] == 2
    status, fetched = _call(plane, "batch_retrieve", batch_id=batch_object["id"])
    assert status == 200 and fetched["id"] == batch_object["id"]
    status, listing = _call(plane, "batch_list")
    assert status == 200 and len(listing["data"]) == 1
    status, roundtrip = _call(plane, "file_content", file_id=file_object["id"])
    assert status == 200
    assert base64.b64decode(roundtrip["content_b64"]) == content


def test_batch_list_paginates_with_a_truthful_has_more() -> None:
    """limit=1 over three jobs walks three pages; has_more turns false on the last."""
    plane = _plane()
    created: list[str] = []
    for custom_id in ("a", "b", "c"):
        content = _chat_line(custom_id).encode("utf-8")
        _, file_object = _call(
            plane,
            "file_create",
            filename="input.jsonl",
            purpose="batch",
            content_b64=base64.b64encode(content).decode("ascii"),
        )
        _, batch_object = _call(
            plane,
            "batch_create",
            input_file_id=file_object["id"],
            endpoint="/v1/chat/completions",
        )
        created.append(batch_object["id"])
    pages: list[tuple[list[str], bool]] = []
    after: str | None = None
    for _ in range(4):
        payload: dict[str, str | int] = {"limit": 1}
        if after is not None:
            payload["after"] = after
        status, listing = _call(plane, "batch_list", **payload)
        assert status == 200 and listing["object"] == "list"
        ids = [item["id"] for item in listing["data"]]
        if not ids:
            break
        assert listing["first_id"] == ids[0] and listing["last_id"] == ids[-1]
        pages.append((ids, listing["has_more"]))
        after = listing["last_id"]
    assert [ids for ids, _ in pages] == [[created[2]], [created[1]], [created[0]]]
    assert [has_more for _, has_more in pages] == [True, True, False]
    status, everything = _call(plane, "batch_list", limit=10)
    assert status == 200
    assert [item["id"] for item in everything["data"]] == list(reversed(created))
    assert everything["has_more"] is False
    status, empty = _call(plane, "batch_list", after=created[0])
    assert status == 200 and empty["data"] == [] and empty["has_more"] is False
    assert empty["first_id"] is None and empty["last_id"] is None


def test_submit_rejection_maps_to_the_openai_error_envelope() -> None:
    """A validation refusal renders status 400 with the message."""
    plane = _plane()
    status, body = _call(
        plane, "batch_create", input_file_id="file_missing", endpoint="/v1/chat/completions"
    )
    assert status == 400
    assert body["error"]["type"] == "invalid_request_error"
    assert "does not exist" in body["error"]["message"]


def test_malformed_payloads_and_bad_base64_are_client_errors() -> None:
    """Envelope parsing failures never raise; they render 400s."""
    plane = _plane()
    parsed = json.loads(plane.batch_retrieve("not json"))
    assert parsed["status"] == 400
    status, body = _call(plane, "file_create", purpose="batch", content_b64="@@@")
    assert status == 400 and "base64" in body["error"]["message"]


def test_unknown_ids_map_to_404() -> None:
    """Missing files and batches produce not_found envelopes."""
    plane = _plane()
    for method, key in (("batch_retrieve", "batch_id"), ("file_retrieve", "file_id")):
        status, body = _call(plane, method, **{key: "missing"})
        assert status == 404 and body["error"]["code"] == "not_found"


@pytest.mark.parametrize(
    ("method", "engine_call"),
    [
        ("file_create", "upload_file"),
        ("file_retrieve", "file_metadata"),
        ("file_content", "file_content"),
        ("batch_create", "submit"),
        ("batch_retrieve", "retrieve"),
        ("batch_list", "list_jobs"),
        ("batch_cancel", "cancel"),
    ],
)
def test_an_unclassified_fault_is_logged_and_answered_as_a_500_envelope(
    method: str,
    engine_call: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A non-BatchSubmitError is one error line plus the 500 envelope, never a raise.

    The line names the type and raising frame, never the message.
    """
    plane = _plane()
    secret = "caller-content-canary"

    def fault(*_: object, **__: object) -> NoReturn:
        """Stand in for an engine call that fails outside the batch contract."""
        raise RuntimeError(secret)

    monkeypatch.setattr(plane._engine, engine_call, fault)  # noqa: SLF001
    payload = {"purpose": "batch", "content_b64": base64.b64encode(b"{}").decode()}
    with caplog.at_level(logging.ERROR, logger="exp.runtime.gateway.batch.plane"):
        status, body = _call(plane, method, **payload)
    assert status == 500
    assert body["error"]["code"] == "internal_error"
    assert body["error"]["type"] == "api_error"
    [record] = caplog.records
    assert record.getMessage().startswith(f"batch {method} answered an unclassified RuntimeError")
    assert "in fault" in record.getMessage()
    assert secret not in caplog.text
    assert secret not in json.dumps(body)


def test_a_cancelled_provider_cancel_is_answered_as_a_500_envelope(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A provider cancel ending in CancelledError answers the envelope instead of escaping."""
    plane = _plane()

    async def cancelled(*_: object, **__: object) -> NoReturn:
        """Stand in for a provider cancel that ends in cancellation."""
        raise asyncio.CancelledError

    monkeypatch.setattr(plane._engine, "cancel", cancelled)  # noqa: SLF001
    with caplog.at_level(logging.ERROR, logger="exp.runtime.gateway.batch.plane"):
        status, body = _call(plane, "batch_cancel", batch_id="batch_1")
    assert status == 500
    assert body["error"]["code"] == "internal_error"
    [record] = caplog.records
    assert record.getMessage().startswith(
        "batch batch_cancel answered an unclassified CancelledError"
    )


def test_batch_create_rejects_ungranted_models_and_empty_grants() -> None:
    """A caller can submit only models granted to its key; empty grants reject all lines."""
    plane = _plane(control=MemoryControl(grants={"xpl_good": ("gpt-oss-120b-batch",)}))
    denied_content = _chat_line("a", model="kimi-k3-batch").encode("utf-8")
    _, file_obj = _call(
        plane,
        "file_create",
        filename="denied.jsonl",
        purpose="batch",
        content_b64=base64.b64encode(denied_content).decode("ascii"),
    )
    status, body = _call(
        plane,
        "batch_create",
        input_file_id=file_obj["id"],
        endpoint="/v1/chat/completions",
    )
    assert status == 400
    assert "not granted" in body["error"]["message"]

    mixed_content = "\n".join(
        [
            _chat_line("allowed", model="gpt-oss-120b-batch"),
            _chat_line("denied", model="kimi-k3-batch"),
        ]
    ).encode("utf-8")
    _, mixed_file = _call(
        plane,
        "file_create",
        filename="mixed.jsonl",
        purpose="batch",
        content_b64=base64.b64encode(mixed_content).decode("ascii"),
    )
    status, batch_obj = _call(
        plane,
        "batch_create",
        input_file_id=mixed_file["id"],
        endpoint="/v1/chat/completions",
    )
    assert status == 200
    assert batch_obj["request_counts"]["total"] == 1
    stored_job = plane._engine.retrieve(organization_id="org_a", batch_id=batch_obj["id"])  # noqa: SLF001
    assert stored_job is not None
    assert [line.custom_id for line in stored_job.lines] == ["allowed"]
    assert [(err.custom_id, err.code) for err in stored_job.line_errors] == [
        ("denied", "model_not_granted")
    ]

    empty_plane = _plane(control=MemoryControl(grants={"xpl_good": ()}))
    allowed_content = _chat_line("a", model="gpt-oss-120b-batch").encode("utf-8")
    _, empty_file = _call(
        empty_plane,
        "file_create",
        filename="empty_grants.jsonl",
        purpose="batch",
        content_b64=base64.b64encode(allowed_content).decode("ascii"),
    )
    status, body = _call(
        empty_plane,
        "batch_create",
        input_file_id=empty_file["id"],
        endpoint="/v1/chat/completions",
    )
    assert status == 400
    assert "not granted" in body["error"]["message"]


@pytest.mark.parametrize("name", ["m" * 5_000, "\U000e0001" * 5_000])
def test_an_overlong_ungranted_model_rejects_only_its_own_line(name: str) -> None:
    """The refusal quotes a bounded part of the name, so the valid line still submits."""
    plane = _plane()
    content = "\n".join(
        [_chat_line("allowed", model="gpt-oss-120b-batch"), _chat_line("long", model=name)]
    ).encode("utf-8")
    _, file_obj = _call(
        plane,
        "file_create",
        filename="long.jsonl",
        purpose="batch",
        content_b64=base64.b64encode(content).decode("ascii"),
    )
    status, batch_obj = _call(
        plane,
        "batch_create",
        input_file_id=file_obj["id"],
        endpoint="/v1/chat/completions",
    )
    assert status == 200
    stored_job = plane._engine.retrieve(organization_id="org_a", batch_id=batch_obj["id"])  # noqa: SLF001
    assert stored_job is not None
    assert [line.custom_id for line in stored_job.lines] == ["allowed"]
    [error] = stored_job.line_errors
    assert (error.custom_id, error.code) == ("long", "model_not_granted")
    assert "... is not granted to this key" in error.message
    assert "ask the gateway operator to grant" in error.message


def test_batch_create_fails_closed_when_grant_lookup_errors() -> None:
    """A failing granted_aliases lookup returns 500 internal_error and never submits."""
    plane = _plane()
    argument = json.dumps(
        {
            "bearer_key": "xpl_grant_outage",
            "input_file_id": "file_1",
            "endpoint": "/v1/chat/completions",
        }
    )
    parsed = json.loads(plane.batch_create(argument))
    assert parsed["status"] == 500
    assert parsed["body"]["error"]["code"] == "internal_error"
    message = parsed["body"]["error"]["message"]
    assert "Retry the request" in message
    assert "ask the gateway operator" in message
