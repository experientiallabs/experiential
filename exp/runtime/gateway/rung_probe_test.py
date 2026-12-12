"""Tests for rung probing and its per-admission reuse of equal rungs' work."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from exp.common.core.artifacts import JsonObject
from exp.common.models import ModelCapabilities
from exp.common.models.catalog import GatewayDeploymentCapabilities
from exp.runtime.gateway import rung_probe
from exp.runtime.gateway.contracts import GatewayApiSurface, GatewayMessage, GatewayRequest
from exp.runtime.gateway.native_image_output import image_aware_stream_payload
from exp.runtime.gateway.rung_probe import AdmissionMemo, wire_semantics
from exp.runtime.models.providers.base import GatewayWireProfile
from exp.runtime.models.providers.errors import ProviderCapabilityError
from exp.runtime.models.providers.generation_parameter_validation import bounded_output_request

_ANTHROPIC = GatewayWireProfile(
    dialect="anthropic_messages",
    url="https://api.anthropic.com/v1/messages",
    headers={"x-api-key": "first"},
    model_id="claude",
)
_CHAT = GatewayWireProfile(
    dialect="openai_compatible",
    url="https://chat.test/v1/chat/completions",
    headers={"authorization": "Bearer first"},
    model_id="glm",
)
_CAPABILITIES = ModelCapabilities(maximum_output_tokens=8_192)


def _request(text: str = "Summarize the file.") -> GatewayRequest:
    """Build one streamed Messages request with history."""
    return GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(
            GatewayMessage(role="user", content=text),
            GatewayMessage(role="assistant", content="Reading it."),
            GatewayMessage(role="user", content="Go on."),
        ),
        maximum_output_tokens=1_024,
        stream=True,
        include_usage=True,
    )


def test_wire_semantics_clears_only_the_credential_fields() -> None:
    """Two keys for one model compare equal; any wire fact keeps them apart."""
    other_key = replace(_ANTHROPIC, headers={"x-api-key": "second"})
    assert wire_semantics(_ANTHROPIC) == wire_semantics(other_key)
    assert wire_semantics(_ANTHROPIC).headers == {}
    assert wire_semantics(_ANTHROPIC).url == _ANTHROPIC.url
    assert wire_semantics(replace(_ANTHROPIC, model_id="claude-2")) != wire_semantics(_ANTHROPIC)
    bare = replace(_ANTHROPIC, headers={})
    assert wire_semantics(bare) is bare


def test_rungs_that_differ_only_by_credential_share_one_build() -> None:
    """The second key's rung gets the first rung's payload object, equal to its own build."""
    memo = AdmissionMemo()
    request = _request()
    second = replace(_ANTHROPIC, headers={"x-api-key": "second"})
    first_payload = memo.stream_payload(_ANTHROPIC, request, _CAPABILITIES, "anthropic")
    second_payload = memo.stream_payload(second, request, _CAPABILITIES, "anthropic")
    assert second_payload is first_payload
    assert memo.builds == 1
    alone = image_aware_stream_payload(second, request, _CAPABILITIES, "anthropic")
    assert json.dumps(second_payload) == json.dumps(alone)


@pytest.mark.parametrize(
    ("profile", "request_text", "capabilities", "provider"),
    [
        (replace(_ANTHROPIC, model_id="claude-2"), None, _CAPABILITIES, "anthropic"),
        (_CHAT, None, _CAPABILITIES, "openai-compatible"),
        (_ANTHROPIC, "Summarize the file.", _CAPABILITIES, "anthropic"),
        (_ANTHROPIC, None, ModelCapabilities(maximum_output_tokens=4_096), "anthropic"),
        (_ANTHROPIC, None, _CAPABILITIES, "bedrock"),
    ],
)
def test_any_other_input_builds_its_own_payload(
    profile: GatewayWireProfile,
    request_text: str | None,
    capabilities: ModelCapabilities,
    provider: str,
) -> None:
    """A different wire, request object (even an equal one), capability or provider rebuilds."""
    memo = AdmissionMemo()
    request = _request()
    first = memo.stream_payload(_ANTHROPIC, request, _CAPABILITIES, "anthropic")
    other_request = request if request_text is None else _request(request_text)
    second = memo.stream_payload(profile, other_request, capabilities, provider)
    assert second is not first
    assert memo.builds == 2
    alone = image_aware_stream_payload(profile, other_request, capabilities, provider)
    assert json.dumps(second) == json.dumps(alone)


def test_a_refused_build_is_never_remembered(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every rung that cannot build raises its own exception again."""
    calls: list[str] = []

    def refuse(*_args: object) -> None:
        """Refuse every build."""
        calls.append("build")
        raise ProviderCapabilityError(capability="image_output")

    monkeypatch.setattr(rung_probe, "image_aware_stream_payload", refuse)
    memo = AdmissionMemo()
    request = _request()
    for _ in range(2):
        with pytest.raises(ProviderCapabilityError):
            memo.stream_payload(_ANTHROPIC, request, _CAPABILITIES, "anthropic")
    assert calls == ["build", "build"]
    assert memo.payloads == []


def test_preflight_runs_once_per_inputs_and_refuses_every_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A passed preflight is reused for equal inputs; a refusal is checked afresh."""
    calls: list[bool] = []
    original = rung_probe.preflight_gateway_request

    def counted(
        request: GatewayRequest,
        capabilities: GatewayDeploymentCapabilities,
        *,
        model_capabilities: ModelCapabilities | None,
        public_stream: bool | None,
        route_provider: str,
        emulated_capabilities: frozenset[str],
    ) -> None:
        """Count real preflight runs."""
        calls.append(capabilities.supports_streaming)
        original(
            request,
            capabilities,
            model_capabilities=model_capabilities,
            public_stream=public_stream,
            route_provider=route_provider,
            emulated_capabilities=emulated_capabilities,
        )

    monkeypatch.setattr(rung_probe, "preflight_gateway_request", counted)
    memo = AdmissionMemo()
    request = _request()

    def check(streaming: bool, public_stream: bool = True) -> None:
        """Preflight the shared request on one declared streaming capability."""
        memo.preflight(
            request,
            GatewayDeploymentCapabilities(supports_streaming=streaming),
            model_capabilities=_CAPABILITIES,
            public_stream=public_stream,
            route_provider="anthropic",
            emulated_capabilities=frozenset(),
        )

    check(True)
    check(True)
    check(True, public_stream=False)
    for _ in range(2):
        with pytest.raises(ProviderCapabilityError):
            check(False)
    assert calls == [True, True, False, False]


def test_rungs_that_shape_one_request_alike_share_the_copy_and_the_build() -> None:
    """An uncapped request bounded per rung still shares one payload across equal rungs."""
    memo = AdmissionMemo()
    source = _request().model_copy(update={"maximum_output_tokens": None})
    second = replace(_ANTHROPIC, headers={"x-api-key": "second"})
    payloads: list[JsonObject] = []
    for profile in (_ANTHROPIC, second):
        bounded, _bound = bounded_output_request(
            profile, source, model_maximum_output_tokens=_CAPABILITIES.maximum_output_tokens
        )
        assert bounded is not source  # the bound copies the request on every rung
        shaped = memo.shaped_request(source, bounded)
        payloads.append(memo.stream_payload(profile, shaped, _CAPABILITIES, "anthropic"))
    assert payloads[0] is payloads[1]
    assert memo.builds == 1
    smaller = source.model_copy(update={"maximum_output_tokens": 16})
    assert memo.shaped_request(source, smaller) is smaller  # a different shape stays its own
    assert memo.shaped_request(source, source) is source
