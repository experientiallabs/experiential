"""Tests for leading an auto-mode safeguards request with Anthropic-direct rungs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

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
from exp.runtime.gateway.native_admission import select_single_route_before_search
from exp.runtime.gateway.provider_preferences import apply_provider_preferences
from exp.runtime.gateway.request_policy import GatewayRequestPolicy, GatewayRoutingPolicy
from exp.runtime.gateway.routing import GatewayRoute
from exp.runtime.gateway.safeguards_affinity import (
    SAFEGUARDS_FIRST_DISCLOSURE,
    SAFEGUARDS_UNFORWARDED_DISCLOSURE,
    lead,
    order,
)
from exp.runtime.gateway.sticky_affinity import AffinityPlacement

URLS = {
    "novita": "https://api.novita.ai/openai/v1/chat/completions",
    "anthropic": "https://api.anthropic.com/v1/messages",
    "byok": "https://api.anthropic.com/v1/messages",
    "bedrock": "https://bedrock-runtime.us-east-1.amazonaws.com/model/claude/converse-stream",
    "proxy": "https://claude-proxy.example.com/v1/messages",
}


@dataclass(frozen=True)
class _Profile:
    """Stand-in wire profile: the upstream URL and dialect admission reads.

    Attributes:
        url: Full upstream endpoint URL; Anthropic's own origin forwards safeguards.
        dialect: Wire dialect name, default ``"anthropic_messages"``.
    """

    url: str
    dialect: str = "anthropic_messages"


def _deployment(deployment_id: str, *, failover_only: bool = False) -> ExactModelDeployment:
    """Build one Claude deployment whose provider is the id's prefix."""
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
            capabilities=GatewayDeploymentCapabilities(
                supports_streaming=True,
                failover_only_on=("throttled",) if failover_only else None,
            )
        ),
    )


def _route(*deployment_ids: str, failover_only: frozenset[str] = frozenset()) -> GatewayRoute:
    """Build a single-stage Messages route over ``deployment_ids`` in order."""
    deployments = tuple(
        _deployment(item, failover_only=item in failover_only) for item in deployment_ids
    )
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


def _request(
    *,
    safeguards: bool,
    preferences: JsonObject | None = None,
    allow_fallbacks: bool = True,
) -> GatewayRequest:
    """Build a Messages request, optionally with auto-mode safeguards."""
    return GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="rm -rf build/"),),
        safeguards=({"type": "dangerous_tool_use"},) if safeguards else None,
        provider_preferences=preferences,
        gateway=None
        if allow_fallbacks
        else GatewayRequestPolicy(routing=GatewayRoutingPolicy(allow_fallbacks=False)),
    )


def _wires(route: GatewayRoute) -> tuple[tuple[_Profile, str], ...]:
    """Resolve each rung to a stand-in profile and a named client."""
    return tuple(
        (_Profile(URLS[item.deployment_id.split("-")[0]]), f"w-{item.deployment_id}")
        for item in route.deployments
    )


def _ids(route: GatewayRoute) -> list[str]:
    """Return the route's deployment ids in dispatch order."""
    return [deployment.deployment_id for deployment in route.deployments]


def test_a_safeguards_request_serves_on_anthropic_even_with_novita_configured_first() -> None:
    """Anthropic-direct rungs lead; every other rung stays a fallback in configured order."""
    route = _route("novita-0", "bedrock-1", "anthropic-2", "byok-3")
    sticky = AffinityPlacement(sticky_preferred=True, sticky_deployment_id="novita-0")
    led, led_wires, placement = lead(route, _wires(route), _request(safeguards=True), sticky, None)
    assert _ids(led) == ["anthropic-2", "byok-3", "novita-0", "bedrock-1"]
    assert [client for _profile, client in led_wires] == [
        "w-anthropic-2",
        "w-byok-3",
        "w-novita-0",
        "w-bedrock-1",
    ]
    assert led.snapshot.deployment_ids == ("anthropic-2", "byok-3", "novita-0", "bedrock-1")
    assert led.fallback_reason == SAFEGUARDS_FIRST_DISCLOSURE
    assert placement == AffinityPlacement(sticky_preferred=False, sticky_deployment_id="novita-0")


def test_a_request_without_safeguards_keeps_novita_first() -> None:
    """Without safeguards the configured Novita-first order is untouched."""
    route = _route("novita-0", "anthropic-1")
    wires = _wires(route)
    placement = AffinityPlacement(sticky_preferred=True, sticky_deployment_id="novita-0")
    led, led_wires, kept = lead(route, wires, _request(safeguards=False), placement, None)
    assert led is route
    assert led_wires is wires
    assert kept is placement
    assert _ids(led) == ["novita-0", "anthropic-1"]


def test_an_already_anthropic_first_route_is_unchanged() -> None:
    """A route Anthropic already leads keeps its identity and placement."""
    route = _route("anthropic-0", "novita-1")
    wires = _wires(route)
    placement = AffinityPlacement(sticky_preferred=True, sticky_deployment_id="anthropic-0")
    led, led_wires, kept = lead(route, wires, _request(safeguards=True), placement, None)
    assert led is route
    assert led_wires is wires
    assert kept is placement


def test_a_compatible_anthropic_wire_host_is_not_promoted() -> None:
    """Only Anthropic's own origin forwards safeguards, so a proxy stays behind."""
    route = _route("novita-0", "proxy-1", "anthropic-2")
    led, _wires_out, _placement = lead(
        route, _wires(route), _request(safeguards=True), AffinityPlacement(), None
    )
    assert _ids(led) == ["anthropic-2", "novita-0", "proxy-1"]


def test_a_route_with_no_forwarding_rung_is_recorded_not_silent(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """No Anthropic-direct rung: the order is kept and the drop is disclosed and logged."""
    route = _route("novita-0", "bedrock-1")
    wires = _wires(route)
    with caplog.at_level("WARNING"):
        led, led_wires, _placement = lead(
            route, wires, _request(safeguards=True), AffinityPlacement(), None
        )
    assert _ids(led) == ["novita-0", "bedrock-1"]
    assert led_wires == wires
    assert led.fallback_reason == SAFEGUARDS_UNFORWARDED_DISCLOSURE
    assert "drops auto-mode safeguards" in caplog.text


@pytest.mark.parametrize(
    ("caller_order", "first", "unforwarded"),
    [(["novita"], "novita-0", True), (["anthropic"], "anthropic-1", False)],
)
def test_the_unforwarded_disclosure_judges_the_final_caller_order(
    caller_order: list[str], first: str, unforwarded: bool
) -> None:
    """Caller ``provider.order`` wins, and the disclosure follows the order it produces."""
    route = _route("novita-0", "anthropic-1")
    request = _request(safeguards=True, preferences=cast(JsonObject, {"order": caller_order}))
    led, _wires_out, _placement = lead(route, _wires(route), request, AffinityPlacement(), None)
    assert _ids(led)[0] == first
    assert (SAFEGUARDS_UNFORWARDED_DISCLOSURE in (led.fallback_reason or "")) is unforwarded


def test_a_failover_only_anthropic_rung_is_never_promoted_to_a_first_dial() -> None:
    """A conditional Anthropic rung stays put, and the Novita first dial is recorded."""
    route = _route("novita-0", "anthropic-1", failover_only=frozenset({"anthropic-1"}))
    led, _wires_out, _placement = lead(
        route, _wires(route), _request(safeguards=True), AffinityPlacement(), None
    )
    assert _ids(led) == ["novita-0", "anthropic-1"]
    assert led.fallback_reason == SAFEGUARDS_UNFORWARDED_DISCLOSURE


def test_a_leading_failover_only_anthropic_rung_does_not_hide_the_novita_first_dial() -> None:
    """The judged rung is the first first-dial-eligible one, not depth zero."""
    route = _route("anthropic-0", "novita-1", failover_only=frozenset({"anthropic-0"}))
    led, _wires_out, _placement = lead(
        route, _wires(route), _request(safeguards=True), AffinityPlacement(), None
    )
    assert _ids(led) == ["anthropic-0", "novita-1"]
    assert led.fallback_reason == SAFEGUARDS_UNFORWARDED_DISCLOSURE


def test_order_alone_never_judges_the_route() -> None:
    """The no-fallback preselection reorders without recording a disclosure twice."""
    route = _route("novita-0", "bedrock-1")
    wires = _wires(route)
    led, led_wires, placement = order(route, wires, _request(safeguards=True), None)
    assert led is route
    assert led_wires is wires
    assert placement is None


def test_no_fallback_selection_keeps_the_anthropic_rung(monkeypatch: pytest.MonkeyPatch) -> None:
    """``allow_fallbacks: false`` narrows to Anthropic, not the Novita rung configured first."""

    def prepare(
        route: GatewayRoute, wires: tuple, request: GatewayRequest, *_args: object
    ) -> tuple:
        """Pass the route through capability filtering unchanged."""
        return route, wires, request, request, ()

    def prefer(route: GatewayRoute, wires: tuple, _prepared: object) -> tuple:
        """Keep the cache-capability ranking out of this test."""
        return route, wires

    def affinity(route: GatewayRoute, wires: tuple, _prepared: object, **_kwargs: object) -> tuple:
        """Keep sticky placement out of this test."""
        return route, wires, AffinityPlacement()

    module = "exp.runtime.gateway.native_admission"
    monkeypatch.setattr(f"{module}.prepare_route_requests", prepare)
    monkeypatch.setattr(f"{module}._prefer_cache_capable_rungs", prefer)
    monkeypatch.setattr(f"{module}._affinity_ordered_rungs", affinity)
    route = _route("novita-0", "anthropic-1")
    request = _request(safeguards=True, allow_fallbacks=False)
    selected, selected_wires, _placement = select_single_route_before_search(
        route,
        cast(Any, _wires(route)),
        request,
        accounting=cast(Any, None),
        authorization=route.snapshot.authorization,
        continuation=None,
    )
    assert _ids(selected) == ["anthropic-1"]
    assert [client for _profile, client in selected_wires] == ["w-anthropic-1"]


def test_provider_allow_fallbacks_false_on_novita_first_is_recorded_unforwarded() -> None:
    """A caller's single-rung ``provider.allow_fallbacks: false`` keeps Novita and is disclosed."""
    route = _route("novita-0", "anthropic-1")
    request = _request(safeguards=True, preferences=cast(JsonObject, {"allow_fallbacks": False}))
    narrowed = apply_provider_preferences(route, request)
    assert _ids(narrowed) == ["novita-0"]
    led, _wires_out, _placement = lead(
        narrowed, _wires(narrowed), request, AffinityPlacement(), None
    )
    assert _ids(led) == ["novita-0"]
    assert SAFEGUARDS_UNFORWARDED_DISCLOSURE in (led.fallback_reason or "")
