"""Native Responses translation: once per admission, identical to translating every pass."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import pytest

from exp.common.core.artifacts import JsonObject
from exp.common.models.catalog import GatewayDeploymentCapabilities, GatewayDeploymentMetadata
from exp.common.models.gateway_catalog import ExactModelDeployment
from exp.common.models.model import ModelCapabilities
from exp.runtime.gateway.contracts import (
    AuthorizationSnapshot,
    DirectTarget,
    GatewayApiSurface,
    GatewayMessage,
    GatewayRequest,
)
from exp.runtime.gateway.execution_snapshot import ExecutionSnapshot
from exp.runtime.gateway.native_admission import prepare_route_requests
from exp.runtime.gateway.native_dispatch import NativeWireClient
from exp.runtime.gateway.routing import GatewayRoute
from exp.runtime.models.providers import native_translation
from exp.runtime.models.providers.base import GatewayWireProfile
from exp.runtime.models.providers.codex_tools import NativeToolMapping
from exp.runtime.models.providers.native_translation import (
    MEMO_ENV,
    admission_scope,
)
from exp.runtime.models.providers.streaming_requests import route_generation_parameter_requests

CHAT = GatewayWireProfile(dialect="openai_compatible", url="https://chat.test")


def _history_request(pairs: int = 50) -> GatewayRequest:
    """A Responses request replaying ``pairs`` custom tool calls and their outputs."""
    messages: list[GatewayMessage] = [GatewayMessage(role="user", content="go")]
    for index in range(pairs):
        call: JsonObject = {
            "type": "custom_tool_call",
            "id": f"ctc_{index}",
            "call_id": f"call_{index}",
            "name": "exec",
            "input": f"step {index}",
        }
        output: JsonObject = {
            "type": "custom_tool_call_output",
            "call_id": f"call_{index}",
            "output": "done\n" * 20,
        }
        messages += [
            GatewayMessage(role="assistant", provider_native_item=call),
            GatewayMessage(role="tool", provider_native_item=output),
        ]
    return GatewayRequest(
        surface=GatewayApiSurface.RESPONSES,
        messages=tuple(messages),
        stream=True,
        include_usage=True,
    )


@pytest.fixture
def conversions(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count calls of the history conversion the translation runs."""
    calls: list[int] = []
    real = native_translation.convert_native_history

    def counting(
        messages: Sequence[GatewayMessage], mapping: NativeToolMapping, *, tool_search_name: str
    ) -> tuple[tuple[GatewayMessage, ...], list[str]]:
        """Count one conversion and run the real one."""
        calls.append(1)
        return real(messages, mapping, tool_search_name=tool_search_name)

    monkeypatch.setattr(native_translation, "convert_native_history", counting)
    return calls


def _shape(request: GatewayRequest) -> tuple[GatewayRequest, GatewayRequest]:
    """One shaping pass over a two-rung chat route."""
    return route_generation_parameter_requests((CHAT, CHAT), request)


def test_a_scope_translates_once_and_matches_a_fresh_translation(conversions: list[int]) -> None:
    """Four passes inside one admission convert once and give exactly the unscoped result."""
    request = _history_request()
    fresh = _shape(request)
    assert len(conversions) == 1
    with admission_scope():
        reused = [_shape(request) for _ in range(4)]
    assert len(conversions) == 2
    for public, provider in reused:
        assert public == fresh[0]
        assert provider == fresh[1]


def test_outside_a_scope_every_pass_translates(conversions: list[int]) -> None:
    """No admission, no reuse: the behavior before the memo."""
    request = _history_request()
    for _ in range(3):
        _shape(request)
    assert len(conversions) == 3


def test_the_switch_turns_the_reuse_off(
    conversions: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """``EXP_GATEWAY_NATIVE_TRANSLATION_MEMO=0`` translates on every pass even in a scope."""
    monkeypatch.setenv(MEMO_ENV, "0")
    request = _history_request()
    with admission_scope():
        for _ in range(3):
            _shape(request)
    assert len(conversions) == 3


def test_a_different_request_is_never_served_from_the_slot(conversions: list[int]) -> None:
    """Equal content in a new object translates again (identity, never equality)."""
    first, second = _history_request(), _history_request()
    with admission_scope():
        assert _shape(first)[1] == _shape(second)[1]
    assert len(conversions) == 2


def test_a_coerced_copy_of_the_request_reuses_the_translation(conversions: list[int]) -> None:
    """A model_copy that changes a non-translation field keeps the same history objects."""
    request = _history_request()
    with admission_scope():
        _shape(request)
        _shape(request.model_copy(update={"temperature": 0.2}))
    assert len(conversions) == 1


def test_the_slot_is_empty_once_the_outermost_scope_ends() -> None:
    """Nested scopes keep the entry until the outer one exits; then no history is held."""
    request = _history_request()
    with admission_scope():
        with admission_scope():
            _shape(request)
        assert native_translation._SLOT.entry is not None  # noqa: SLF001 - the bound under test
    assert native_translation._SLOT.entry is None  # noqa: SLF001 - the bound under test
    assert native_translation._SLOT.depth == 0  # noqa: SLF001 - the bound under test


def test_the_slot_is_empty_after_a_scope_that_raised() -> None:
    """A refusal inside the admission still releases the history."""
    request = _history_request()
    with pytest.raises(RuntimeError), admission_scope():
        _shape(request)
        message = "refused"
        raise RuntimeError(message)
    assert native_translation._SLOT.entry is None  # noqa: SLF001 - the bound under test


def test_each_pass_gets_its_own_reverse_map(conversions: list[int]) -> None:
    """A replayed translation never shares a mutable reverse map between passes."""
    request = _history_request()
    with admission_scope():
        first = _shape(request)[1].native_tool_translation
        second = _shape(request)[1].native_tool_translation
    assert first == second
    assert first is not second
    assert len(conversions) == 1


def _deployment(deployment_id: str) -> ExactModelDeployment:
    """One chat-wire deployment of a three-rung route."""
    return ExactModelDeployment(
        deployment_id=deployment_id,
        source_alias=deployment_id,
        exact_model_id="exact-one",
        connection=f"connection-{deployment_id}",
        provider="openai-compatible",
        provider_model="provider-model",
        connection_sha256="b" * 64,
        capabilities_sha256="c" * 64,
        capabilities=ModelCapabilities(maximum_output_tokens=128_000, supports_tools=True),
        gateway=GatewayDeploymentMetadata(
            capabilities=GatewayDeploymentCapabilities(
                supports_streaming=True, supports_streaming_tool_arguments=True
            )
        ),
    )


def _route(rungs: int) -> GatewayRoute:
    """A Responses route over ``rungs`` chat-wire deployments."""
    deployments = tuple(_deployment(f"rung-{index}") for index in range(rungs))
    authorization = AuthorizationSnapshot(
        request_id="request-one",
        organization_id="organization-one",
        identity_id="identity-one",
        virtual_key_id="key-one",
        alias="public-model",
        alias_revision_id="revision-one",
        target=DirectTarget(pool_id="pool-one"),
        surface=GatewayApiSurface.RESPONSES,
        catalog_sha256="a" * 64,
        canonical_request_sha256="d" * 64,
        deadline_monotonic=1.0,
    )
    return GatewayRoute(
        snapshot=ExecutionSnapshot(
            authorization=authorization,
            exact_model_id="exact-one",
            pool_id="pool-one",
            deployment_ids=tuple(item.deployment_id for item in deployments),
            failover_mode="maximize_availability",
        ),
        deployment=deployments[0],
        fallback_deployments=deployments[1:],
        route_reason="direct",
    )


@pytest.mark.parametrize("memo", ["1", "0"])
def test_admission_over_three_chat_rungs_converts_the_history_once(
    conversions: list[int], monkeypatch: pytest.MonkeyPatch, memo: str
) -> None:
    """Ranking three rungs and shaping the route used to convert four times; now once."""
    monkeypatch.setenv(MEMO_ENV, memo)
    client = cast("NativeWireClient", object())
    wires = ((CHAT, client),) * 3
    request = _history_request()
    _route_out, _wires, public, provider, _disclosures = prepare_route_requests(
        _route(3), wires, request
    )
    if memo == "1":
        assert len(conversions) == 1
    else:
        assert len(conversions) >= 4
    assert provider.messages[1].tool_calls[0].name == "exec"
    assert native_translation._SLOT.entry is None  # noqa: SLF001 - released after admission
    assert public.surface is GatewayApiSurface.RESPONSES
