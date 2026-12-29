"""Serve real PDF files through the native gateway and inspect the provider request."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from exp.common.core.artifacts import JsonObject
from exp.common.models import GatewayDeploymentCapabilities
from exp.runtime.gateway import pdf_text
from exp.runtime.gateway.lifecycle import load_gateway_components
from exp.runtime.gateway.lifecycle_test import _configured_gateway
from exp.runtime.gateway.native_bridge import NativeControlPlane
from exp.runtime.gateway.pdf_text_worker_test import _pdf
from exp.runtime.gateway.tests.guardrail_policy_integrity_test import _provider
from exp.runtime.gateway.tests.mandatory_guardrails_paths_test import _RetrievedGuard, _serving
from exp.runtime.gateway.tests.native_json_object_test import _provider_response
from exp.runtime.gateway.tests.web_search_backend_fixture_test import StaticWebSearchBackend

_needs_reader = pytest.mark.skipif(sys.platform != "linux", reason="Linux-only PDF reader")


def _chat(data: str, *, stream: bool = False) -> JsonObject:
    """Place a caller PDF between two distinct instructions."""
    return {
        "model": "coding",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Read this:"},
                    {
                        "type": "file",
                        "file": {
                            "filename": "memo.pdf",
                            "file_data": f"data:application/pdf;base64,{data}",
                        },
                    },
                    {"type": "text", "text": "Which city?"},
                ],
            }
        ],
        "stream": stream,
    }


@pytest.fixture
def search() -> StaticWebSearchBackend:
    """Record search queries without contacting a search service."""
    return StaticWebSearchBackend(())


@pytest.fixture
def served(
    tmp_path: Path,
    request: pytest.FixtureRequest,
    search: StaticWebSearchBackend,
) -> Iterator[tuple[httpx.Client, list[bytes]]]:
    """Serve a gateway with either a document-capable or a text-only upstream."""
    mode = getattr(request, "param", "text")
    with _provider(_provider_response("openai-compatible")) as (base_url, received):
        _, raw_key = _configured_gateway(
            tmp_path,
            base_url=base_url,
            gateway_capabilities=GatewayDeploymentCapabilities(
                supports_streaming=True, supports_pdf_input=mode == "native"
            ),
        )
        components = load_gateway_components(
            tmp_path, environment={"TEST_PROVIDER_KEY": "synthetic"}
        )
        guard = _RetrievedGuard() if mode == "guarded" else None
        control = NativeControlPlane(components, guardrails=guard, web_search=search)
        try:
            with (
                _serving(control) as url,
                httpx.Client(
                    base_url=f"{url}/v1/",
                    headers={"Authorization": f"Bearer {raw_key}"},
                    timeout=15,
                ) as client,
            ):
                yield client, received
        finally:
            components.write_ledger.close()
            if guard is not None:
                guard.close()


@_needs_reader
def test_chat_keeps_pdf_text_in_place_and_discloses_conversion(
    served: tuple[httpx.Client, list[bytes]],
) -> None:
    """Check both Chat response modes and the actual upstream content."""
    client, received = served
    data = _pdf("Plan 4381", "Visit Oslo")
    for stream in (False, True):
        response = client.post("chat/completions", json=_chat(data, stream=stream))
        assert response.status_code == 200, response.text
        assert "messages.content.document->text" in response.text
        messages = json.loads(received[-1])["messages"]
        assert isinstance(messages, list) and len(messages) == 1
        message = messages[0]
        assert isinstance(message, dict) and message["role"] == "user"
        content = message["content"]
        assert isinstance(content, str)
        assert content.startswith("Read this:") and content.endswith("Which city?")
        assert content.index("memo.pdf") < content.index("Plan 4381") < content.index("Visit Oslo")
        assert data.encode() not in received[-1]


@pytest.mark.parametrize("served", ["native"], indirect=True)
def test_native_pdf_stays_a_file(served: tuple[httpx.Client, list[bytes]]) -> None:
    """Do not parse, reject or alter the bytes of native PDFs, even scans."""
    client, received = served
    data = _pdf("")
    response = client.post("chat/completions", json=_chat(data))
    assert response.status_code == 200, response.text
    assert "document->text" not in response.text
    assert f"data:application/pdf;base64,{data}" in received[0].decode()


def test_web_search_gets_only_the_question_while_the_model_receives_the_text(
    served: tuple[httpx.Client, list[bytes]],
    search: StaticWebSearchBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A document cannot become a query or crowd out a trailing question."""
    client, received = served
    preamble = "Private document text. " * 50
    monkeypatch.setattr(pdf_text, "_extract", lambda documents, deadline: [preamble])
    file = {"type": "file", "file": {"filename": "memo.pdf", "file_data": _pdf("Memo")}}
    for ask in (True, False):
        content = [file]
        if ask:
            content.append({"type": "text", "text": "Which city?"})
        response = client.post(
            "chat/completions",
            json={
                "model": "coding",
                "messages": [
                    {"role": "user", "content": "Earlier question"},
                    {"role": "assistant", "content": "Earlier answer"},
                    {"role": "user", "content": content},
                ],
                "web_search_options": {},
            },
        )
        assert response.status_code == 200, response.text
        assert search.queries == ["Which city?"]
        assert preamble.encode() in received[-1]
        assert preamble not in response.text


def test_unreadable_pdf_never_sends_just_the_question(
    served: tuple[httpx.Client, list[bytes]],
) -> None:
    """Bad, encrypted, empty or partially unreadable documents never reach the model."""
    client, received = served
    for data in ("JVBERi0xLjcK", _pdf(""), _pdf("Oslo", ""), _pdf("Oslo", encrypted=True)):
        response = client.post("chat/completions", json=_chat(data))
        assert response.status_code == 400, response.text
        assert response.json()["error"]["param"] == "messages"
        assert "PDF" in response.json()["error"]["message"]
        assert data not in response.text
    assert not received


@pytest.mark.parametrize("served", ["guarded"], indirect=True)
@_needs_reader
def test_input_policy_sees_extracted_text_before_inference(
    served: tuple[httpx.Client, list[bytes]],
) -> None:
    """A marker inside the compressed stream triggers the configured input check."""
    client, received = served
    response = client.post("chat/completions", json=_chat(_pdf("withhold-marker")))
    assert response.status_code == 400, response.text
    assert "guardrail" in response.text.lower()
    assert not received


@_needs_reader
def test_responses_multiple_pdfs_preserve_order_and_remote_files_require_native_input(
    served: tuple[httpx.Client, list[bytes]],
) -> None:
    """Exercise Responses with two user documents followed by a remote reference."""
    client, received = served
    documents = [
        {"type": "input_file", "filename": "plan.pdf", "file_data": _pdf(text)}
        for text in ("Tuesday", "Friday")
    ]
    message = {"role": "user", "content": documents}
    body = {"model": "coding", "store": False, "input": [message]}
    response = client.post("responses", json=body)
    assert response.status_code == 200, response.text
    assert "messages.content.document->text" in response.text
    assert received[0].index(b"Tuesday") < received[0].index(b"Friday")
    documents.append({"type": "input_file", "file_url": "https://example.test/data.pdf"})
    refused = client.post("responses", json=body)
    assert refused.status_code == 400, refused.text
    assert refused.json()["error"]["param"] == "input"
    assert len(received) == 1
