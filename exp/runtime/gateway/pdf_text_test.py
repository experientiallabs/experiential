"""Exercise route eligibility, budget checks and provider-ready PDF text."""

from __future__ import annotations

import subprocess
import sys
import time
from importlib.metadata import distribution
from pathlib import Path
from unittest.mock import patch

import pytest

from exp.common.models import GatewayDeploymentCapabilities, GatewayDeploymentMetadata
from exp.common.models.content import DocumentContentPart, ImageContentPart, TextContentPart
from exp.runtime.gateway import pdf_text
from exp.runtime.gateway.contracts import GatewayApiSurface, GatewayMessage, GatewayRequest
from exp.runtime.gateway.native_admission import prepare_route_requests
from exp.runtime.gateway.native_admission_test import _deployment, _mixed_route, _wires
from exp.runtime.gateway.pdf_text import expand_inline_pdfs
from exp.runtime.gateway.pdf_text_worker_test import _pdf
from exp.runtime.gateway.prompt_size import prompt_text_bytes
from exp.runtime.models.providers.errors import ProviderCapabilityError
from exp.runtime.openai_protocol.errors import OpenAIProtocolError


def _request() -> GatewayRequest:
    """Build a user message with a marked document and another attachment."""
    doc = DocumentContentPart(data=_pdf("Museum"), cache_control={"type": "ephemeral"})
    return GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(
            GatewayMessage(
                role="user",
                content="See",
                content_parts=(
                    TextContentPart(text="See"),
                    doc,
                    ImageContentPart(url="https://example.test/a.png"),
                ),
            ),
        ),
    )


def test_native_route_wins_without_parsing() -> None:
    """Any eligible PDF-capable provider keeps the file intact before capability ranking."""
    native = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(
            supports_pdf_input=True,
            supports_image_input=True,
            supports_image_url_input=True,
            supports_streaming=True,
        )
    )
    route = _mixed_route(
        "maximize_availability", (_deployment("text"), _deployment("pdf", gateway=native))
    )
    request = _request()
    assert expand_inline_pdfs(route, _wires(), request, deadline=0) is request


def test_pdf_and_image_on_different_providers_use_the_image_route() -> None:
    """A PDF-only route cannot handle a photo. Route the photo and extracted text together."""
    image = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(
            supports_streaming=True, supports_image_input=True, supports_image_url_input=True
        )
    )
    pdf = GatewayDeploymentMetadata(
        capabilities=GatewayDeploymentCapabilities(supports_streaming=True, supports_pdf_input=True)
    )
    route = _mixed_route(
        "maximize_availability",
        (_deployment("photo", gateway=image), _deployment("pdf", gateway=pdf)),
    )
    request = _request()
    wires = _wires()
    with patch.object(pdf_text, "_extract", return_value=["Museum"]) as extract:
        expanded = expand_inline_pdfs(route, wires, request, deadline=1)
        extract.assert_called_once()
    selected, _, _, upstream, _ = prepare_route_requests(route, wires, expanded)
    assert selected.deployment.deployment_id == "photo"
    assert upstream.images == request.images and not upstream.documents
    assert "Museum" in (upstream.messages[0].content or "")


def test_expansion_preserves_non_pdf_parts_and_prompt_accounting() -> None:
    """Retain image order, cache markers and the original request used for replay."""
    route = _mixed_route("maximize_availability")
    request = _request()
    with patch.object(pdf_text, "_extract", return_value=["Museum"]):
        expanded = expand_inline_pdfs(route, _wires(), request, deadline=time.monotonic() + 10)
    assert len(request.documents) == 1 and not expanded.documents
    assert expanded.images == request.images
    message = expanded.messages[0]
    assert message.content_parts[2] == request.images[0]
    assert "Museum" in (message.content or "")
    assert message.provider_text_blocks[1]["cache_control"] == {"type": "ephemeral"}
    assert prompt_text_bytes(expanded) > prompt_text_bytes(request)
    assert GatewayMessage.model_validate(message.model_dump()).content == message.content


def test_limits_and_timeouts_never_authorize_a_partial_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not spawn over budget, and release the bounded slot even on a timeout."""
    route = _mixed_route("maximize_availability")
    request = _request()
    deadline = time.monotonic() + 10
    monkeypatch.setattr(sys, "platform", "linux")
    with patch.object(pdf_text.subprocess, "run") as run:
        with monkeypatch.context() as limited:
            limited.setattr(pdf_text, "_MAX_BYTES", 1)
            with pytest.raises(ProviderCapabilityError, match="PDF"):
                expand_inline_pdfs(route, _wires(), request, deadline=deadline)
        with pytest.raises(OpenAIProtocolError) as unavailable:
            expand_inline_pdfs(route, _wires(), request, deadline=0)
        assert unavailable.value.status_code == 503
        run.assert_not_called()
        run.side_effect = subprocess.TimeoutExpired("extract", 1)
        for _ in range(3):
            with pytest.raises(ProviderCapabilityError, match="PDF"):
                expand_inline_pdfs(route, _wires(), request, deadline=deadline)
        assert run.call_count == 3
        assert run.call_args.kwargs["env"] == {}
        assert run.call_args.kwargs["stderr"] == subprocess.DEVNULL
        assert run.call_args.kwargs["timeout"] <= 4
        argv = run.call_args.args[0]
        assert "-I" in argv and "-S" in argv
        assert Path(argv[-1]) == distribution("pypdf").locate_file("")


def test_without_enforced_memory_limit_refuse_before_spawning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On unsupported platforms decline extraction without reading the PDF."""
    monkeypatch.setattr(sys, "platform", "darwin")
    with patch.object(pdf_text.subprocess, "run") as run:
        with pytest.raises(ProviderCapabilityError, match="Linux"):
            pdf_text._extract([_pdf("Museum")], time.monotonic() + 10)
        run.assert_not_called()


@pytest.mark.skipif(sys.platform != "linux", reason="requires an enforced address-space limit")
def test_isolated_worker_uses_only_the_explicit_package_path() -> None:
    """Even with Python site initialization off, the installed parser is usable."""
    assert pdf_text._extract([_pdf("One", "Two")], time.monotonic() + 10) == ["One\n\nTwo"]
