"""Tests for leading an auto-mode safeguards request with Anthropic-direct rungs."""

from __future__ import annotations

from typing import cast

import pytest

from exp.common.core.artifacts import JsonObject
from exp.common.models.catalog import GatewayDeploymentCapabilities, GatewayDeploymentMetadata
from exp.common.models.gateway_catalog import ExactModelDeployment, FailoverMode
from exp.common.models.model import ModelCapabilities
from exp.runtime.gateway.contracts import (
    AuthorizationSnapshot,
    DirectTarget,
    GatewayApiSurface,
    GatewayMessage,
    GatewayRequest,
)
from exp.runtime.gateway.execution_snapshot import ExecutionSnapshot
from exp.runtime.gateway.routing import GatewayRoute
from exp.runtime.gateway.safeguards_affinity import (
    SAFEGUARDS_FIRST_DISCLOSURE,
    SAFEGUARDS_UNFORWARDED_DISCLOSURE,
    lead,
)
from exp.runtime.gateway.sticky_affinity import AffinityPlacement

URLS = {
    "novita": "https://api.novita.ai/openai/v1/chat/completions",
    "anthropic": "https://api.anthropic.com/v1/messages",
    "byok": "https://api.anthropic.com/v1/messages",
    "bedrock": "https://bedrock-runtime.us-east-1.amazonaws.com/model/claude/converse-stream",
    "proxy": "https://claude-proxy.example.com/v1/messages",
}


def _deployment(deployment_id: str) -> ExactModelDeployment:
    return ExactModelDeployment(
        deployment_id=deployment_id,
        source_alias=deployment_id,
        exact_model_id="exact-one",
        connection=f"connection-{deployment_id}",
        provider=deployment_id.split("-")[0],
        provider_model="claude-sonnet",
        connection_sha256="b" * 64,
        capabilities_sha256="c" * 64,
        capabilities=ModelCapabilities(maximum_output_tokens=128_000),
        gateway=GatewayDeploymentMetadata(
            capabilities=GatewayDeploymentCapabilities(supports_streaming=True)
        ),
    )


def _route(*deployment_ids: str) -> GatewayRoute:
    deployments = tuple(_deployment(item) for item in deployment_ids)
    authorization = AuthorizationSnapshot(
        request_id="request-one",
        organization_id="organization-one",
        identity_id="identity-one",
        virtual_key_id="key-one",
        alias="claude-sonnet",
        alias_revision_id="revision-one",
        target=DirectTarget(pool_id="pool-one"),
        surface=GatewayApiSurface.MESSAGES,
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
            failover_mode=cast(FailoverMode, "maximize_availability"),
        ),
        deployment=deployments[0],
        fallback_deployments=deployments[1:],
        route_reason="model_chain",
    )


def _request(*, safeguards: bool, preferences: JsonObject | None = None) -> GatewayRequest:
    return GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="rm -rf build/"),),
        safeguards=({"type": "dangerous_tool_use"},) if safeguards else None,
        provider_preferences=preferences,
    )


def _urls(route: GatewayRoute) -> tuple[str, ...]:
    return tuple(URLS[deployment.deployment_id.split("-")[0]] for deployment in route.deployments)


def _ids(route: GatewayRoute) -> list[str]:
    return [deployment.deployment_id for deployment in route.deployments]


def test_a_safeguards_request_serves_on_anthropic_even_with_novita_configured_first() -> None:
    route = _route("novita-0", "bedrock-1", "anthropic-2", "byok-3")
    wires = ("w-novita", "w-bedrock", "w-anthropic", "w-byok")
    sticky = AffinityPlacement(sticky_preferred=True, sticky_deployment_id="novita-0")
    led, led_wires, placement = lead(route, wires, _urls(route), _request(safeguards=True), sticky)
    # Anthropic-direct rungs (house and BYOK) lead; every other rung stays as a
    # fallback in its configured relative order.
    assert _ids(led) == ["anthropic-2", "byok-3", "novita-0", "bedrock-1"]
    assert led_wires == ("w-anthropic", "w-byok", "w-novita", "w-bedrock")
    assert led.snapshot.deployment_ids == ("anthropic-2", "byok-3", "novita-0", "bedrock-1")
    assert led.fallback_reason == SAFEGUARDS_FIRST_DISCLOSURE
    assert placement == AffinityPlacement(sticky_preferred=False, sticky_deployment_id="novita-0")


def test_a_request_without_safeguards_keeps_novita_first() -> None:
    route = _route("novita-0", "anthropic-1")
    wires = ("w-novita", "w-anthropic")
    placement = AffinityPlacement(sticky_preferred=True, sticky_deployment_id="novita-0")
    led, led_wires, kept = lead(route, wires, _urls(route), _request(safeguards=False), placement)
    assert led is route
    assert led_wires is wires
    assert kept is placement
    assert _ids(led) == ["novita-0", "anthropic-1"]


def test_an_already_anthropic_first_route_is_unchanged() -> None:
    route = _route("anthropic-0", "novita-1")
    wires = ("w-anthropic", "w-novita")
    placement = AffinityPlacement(sticky_preferred=True, sticky_deployment_id="anthropic-0")
    led, led_wires, kept = lead(route, wires, _urls(route), _request(safeguards=True), placement)
    assert led is route
    assert led_wires is wires
    assert kept is placement


def test_a_compatible_anthropic_wire_host_is_not_promoted() -> None:
    route = _route("novita-0", "proxy-1", "anthropic-2")
    led, _wires, _placement = lead(
        route,
        ("a", "b", "c"),
        _urls(route),
        _request(safeguards=True),
        AffinityPlacement(),
    )
    assert _ids(led) == ["anthropic-2", "novita-0", "proxy-1"]


def test_a_route_with_no_forwarding_rung_is_recorded_not_silent(
    caplog: pytest.LogCaptureFixture,
) -> None:
    route = _route("novita-0", "bedrock-1")
    wires = ("w-novita", "w-bedrock")
    with caplog.at_level("WARNING"):
        led, led_wires, _placement = lead(
            route, wires, _urls(route), _request(safeguards=True), AffinityPlacement()
        )
    assert _ids(led) == ["novita-0", "bedrock-1"]
    assert led_wires == wires
    assert led.fallback_reason == SAFEGUARDS_UNFORWARDED_DISCLOSURE
    assert "drops auto-mode safeguards" in caplog.text


def test_caller_provider_order_wins_and_is_recorded() -> None:
    route = _route("novita-0", "anthropic-1")
    led, _wires, _placement = lead(
        route,
        ("a", "b"),
        _urls(route),
        _request(safeguards=True, preferences={"order": ["novita"]}),
        AffinityPlacement(),
    )
    assert _ids(led) == ["novita-0", "anthropic-1"]
    assert led.fallback_reason == SAFEGUARDS_UNFORWARDED_DISCLOSURE


def test_a_failover_only_anthropic_rung_is_never_promoted_to_a_first_dial() -> None:
    route = _route("novita-0", "anthropic-1")
    conditional = route.fallback_deployments[0]
    gateway = conditional.gateway.model_copy(
        update={
            "capabilities": conditional.gateway.capabilities.model_copy(
                update={"failover_only_on": ("throttled",)}
            )
        }
    )
    route = route.model_copy(
        update={"fallback_deployments": (conditional.model_copy(update={"gateway": gateway}),)}
    )
    led, _wires, _placement = lead(
        route, ("a", "b"), _urls(route), _request(safeguards=True), AffinityPlacement()
    )
    assert _ids(led) == ["novita-0", "anthropic-1"]
