"""Tests for native route selection and wire construction."""

from __future__ import annotations

from pathlib import Path

import pytest

from exp.common.models.catalog import GatewayDeploymentMetadata
from exp.common.models.gateway_catalog import ExactModelDeployment
from exp.runtime.gateway import attempt_tokens
from exp.runtime.gateway.attempt_tokens import PromptTokenMemo
from exp.runtime.gateway.contracts import (
    AuthorizationSnapshot,
    DirectTarget,
    GatewayApiSurface,
    GatewayMessage,
    GatewayRequest,
)
from exp.runtime.gateway.execution_snapshot import ExecutionSnapshot
from exp.runtime.gateway.native_execution import (
    InflightRequest,
    deployment_wire_entry,
    reorder_route_deployments,
    select_route_deployments,
)
from exp.runtime.gateway.routing import GatewayRoute
from exp.runtime.models.providers.base import GatewayWireProfile


def _deployment(deployment_id: str) -> ExactModelDeployment:
    """Build one exact deployment for route-narrowing tests."""
    return ExactModelDeployment(
        deployment_id=deployment_id,
        source_alias=deployment_id,
        exact_model_id="exact-one",
        connection=f"connection-{deployment_id}",
        provider="openai-compatible",
        provider_model="provider-model",
        connection_sha256="b" * 64,
        capabilities_sha256="c" * 64,
        gateway=GatewayDeploymentMetadata(),
    )


def _route() -> GatewayRoute:
    """Build a three-rung exact-model route."""
    deployments = tuple(_deployment(name) for name in ("one", "two", "three"))
    authorization = AuthorizationSnapshot(
        request_id="request-one",
        organization_id="organization-one",
        identity_id="identity-one",
        virtual_key_id="key-one",
        alias="public-model",
        alias_revision_id="revision-one",
        target=DirectTarget(pool_id="pool-one"),
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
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
        ),
        deployment=deployments[0],
        fallback_deployments=deployments[1:],
        route_reason="direct",
    )


def test_route_narrowing_and_reordering_keep_the_reasoning_pin() -> None:
    """A narrowed or reordered pinned route still knows which rung sealed the reasoning.

    The pin survives dead-rung narrowing and affinity reordering so every
    surviving non-issuing rung still requires the strip and is still recorded
    as ``reasoning_continuation_failover``, even when narrowing removed the
    issuing rung itself.
    """
    pinned = _route().model_copy(
        update={
            "route_reason": "reasoning_continuation",
            "reasoning_pinned_deployment_id": "one",
        }
    )
    narrowed = select_route_deployments(pinned, (1, 2))
    assert narrowed.reasoning_pinned_deployment_id == "one"
    assert all(narrowed.requires_reasoning_strip(item) for item in narrowed.deployments)
    assert narrowed.attempt_route_reason(narrowed.deployment) == "reasoning_continuation_failover"
    reordered = reorder_route_deployments(pinned, (2, 0, 1))
    assert reordered.reasoning_pinned_deployment_id == "one"
    assert reordered.requires_reasoning_strip(reordered.deployment) is True
    assert reordered.requires_reasoning_strip(reordered.deployments[1]) is False
    assert reordered.attempt_route_reason(reordered.deployments[1]) == "reasoning_continuation"


def test_select_route_deployments_rebinds_the_execution_snapshot() -> None:
    """Accounting and wire order name exactly the compatible deployment subset."""
    selected = select_route_deployments(_route(), (1, 2))

    assert tuple(item.deployment_id for item in selected.deployments) == ("two", "three")
    assert selected.snapshot.deployment_ids == ("two", "three")


@pytest.mark.parametrize("indexes", ((), (1, 0), (0, 0), (3,)))
def test_select_route_deployments_rejects_invalid_indexes(indexes: tuple[int, ...]) -> None:
    """An invalid compatibility selection cannot corrupt waterfall accounting."""
    with pytest.raises(ValueError):
        select_route_deployments(_route(), indexes)


def test_dialectless_provider_alias_is_excluded_not_a_startup_blocker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dialectless alias is excluded (UNAVAILABLE); the worker serves the rest.

    Every currently supported provider implements a native dialect, so the
    "no native dialect implementation" branch is exercised by patching a real
    client's ``gateway_wire_profile`` back to the unimplemented base behavior.
    Under the per-alias fail-safe build such an alias no longer aborts worker
    startup: it is marked UNAVAILABLE and the build serves every other alias, so
    the fleet-level ``native_serving_blockers`` diagnostic comes back clean.
    """
    from exp.common.models import (
        GatewayDeploymentCapabilities,
        GatewayTokenPrices,
        ModelCapabilities,
    )
    from exp.runtime.gateway.catalog_authority import (
        ConnectionConfig,
        upsert_connection,
        upsert_singleton_deployment,
    )
    from exp.runtime.gateway.lifecycle import load_gateway_components
    from exp.runtime.gateway.lifecycle_test import _configured_gateway
    from exp.runtime.gateway.native_execution import native_serving_blockers
    from exp.runtime.models.providers.errors import ProviderCapabilityError
    from exp.runtime.models.providers.gemini import GeminiClient

    def _no_native_dialect(self: GeminiClient) -> object:
        """Simulate a provider client with no supported native dialect."""
        del self
        raise ProviderCapabilityError(capability="native_data_plane")

    monkeypatch.setattr(GeminiClient, "gateway_wire_profile", _no_native_dialect)

    manager, _raw_key = _configured_gateway(tmp_path)
    upsert_connection(
        tmp_path,
        name="gemini-main",
        connection=ConnectionConfig(provider="gemini", api_key_env="TEST_GEMINI_KEY"),
        replace=False,
    )
    normalized, snapshot, _changed = upsert_singleton_deployment(
        tmp_path,
        deployment_alias="escalated",
        connection_name="gemini-main",
        provider_model="gemini-model-exact",
        exact_model_id="gemini-revision-exact",
        revision=None,
        capabilities=ModelCapabilities(),
        gateway_capabilities=GatewayDeploymentCapabilities(supports_streaming=True),
        prices=GatewayTokenPrices(),
        pricing_source=None,
        replace=False,
    )
    manager.activate_direct_alias(
        alias_id="escalated",
        alias_name="escalated",
        revision_id="revision-escalated",
        pool_id="escalated",
        snapshot_ref=f"catalog-snapshots/{snapshot.name}",
        catalog_sha256=normalized.identity_sha256(),
    )
    manager.add_grant(identity_id="default", alias_id="escalated")
    components = load_gateway_components(
        tmp_path,
        environment={
            "TEST_PROVIDER_KEY": "provider-secret-canary",
            "TEST_GEMINI_KEY": "gemini-secret-canary",
        },
    )
    # The dialectless alias is excluded at build, so the served generation has no
    # blockers and the worker binds.
    assert native_serving_blockers(components) == ()
    unavailable = dict(components.unavailable_aliases)
    assert "escalated" in unavailable
    assert "gemini" in unavailable["escalated"]
    assert "native dialect" in unavailable["escalated"]
    # The other granted alias still loads and serves.
    served = {alias for alias, _revision, _digest in components.reloader.state.authorities}
    assert "coding" in served
    assert "escalated" not in served


def test_reasoning_wire_contract_conflict_excludes_the_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An alias whose reasoning metadata the provider profile cannot carry is excluded.

    The build rejects the invalid reasoning wire contract per-alias (UNAVAILABLE)
    instead of aborting the worker, so a servable alias still serves.
    """
    from dataclasses import replace

    from exp.common.models import (
        GatewayDeploymentCapabilities,
        GatewayTokenPrices,
        ModelCapabilities,
    )
    from exp.runtime.gateway.catalog_authority import (
        ConnectionConfig,
        upsert_connection,
        upsert_singleton_deployment,
    )
    from exp.runtime.gateway.lifecycle import load_gateway_components
    from exp.runtime.gateway.lifecycle_test import _configured_gateway
    from exp.runtime.gateway.native_execution import native_serving_blockers
    from exp.runtime.models.providers.gemini import GeminiClient

    original_wire_profile = GeminiClient.gateway_wire_profile

    def _profile_without_reasoning(self: GeminiClient) -> GatewayWireProfile:
        """Return a valid profile that contradicts the authored reasoning contract."""
        return replace(
            original_wire_profile(self),
            supports_reasoning=False,
            reasoning_wire_format="none",
        )

    monkeypatch.setattr(GeminiClient, "gateway_wire_profile", _profile_without_reasoning)

    manager, _raw_key = _configured_gateway(tmp_path)
    upsert_connection(
        tmp_path,
        name="gemini-main",
        connection=ConnectionConfig(provider="gemini", api_key_env="TEST_GEMINI_KEY"),
        replace=False,
    )
    normalized, snapshot, _changed = upsert_singleton_deployment(
        tmp_path,
        deployment_alias="reasoning",
        connection_name="gemini-main",
        provider_model="gemini-model-exact",
        exact_model_id="gemini-revision-exact",
        revision=None,
        capabilities=ModelCapabilities(supports_reasoning=True),
        gateway_capabilities=GatewayDeploymentCapabilities(
            supports_streaming=True,
            supported_reasoning_efforts=("medium",),
            reasoning_default_effort="medium",
            reasoning_effort_required=True,
        ),
        prices=GatewayTokenPrices(),
        pricing_source=None,
        replace=False,
    )
    manager.activate_direct_alias(
        alias_id="reasoning",
        alias_name="reasoning",
        revision_id="revision-reasoning",
        pool_id="reasoning",
        snapshot_ref=f"catalog-snapshots/{snapshot.name}",
        catalog_sha256=normalized.identity_sha256(),
    )
    manager.add_grant(identity_id="default", alias_id="reasoning")
    components = load_gateway_components(
        tmp_path,
        environment={
            "TEST_PROVIDER_KEY": "provider-secret-canary",
            "TEST_GEMINI_KEY": "gemini-secret-canary",
        },
    )

    # Excluded at build (UNAVAILABLE), not a fleet-wide startup blocker.
    assert native_serving_blockers(components) == ()
    unavailable = dict(components.unavailable_aliases)
    assert "reasoning" in unavailable
    assert "invalid reasoning wire contract" in unavailable["reasoning"]
    served = {alias for alias, _revision, _digest in components.reloader.state.authorities}
    assert "coding" in served
    assert "reasoning" not in served


def test_route_reorder_permutes_dispatch_order_and_rejects_non_permutations() -> None:
    """Reordering changes dispatch order over exactly the same deployments."""
    from exp.runtime.gateway.native_execution import reorder_route_deployments

    route = _route()
    unchanged = reorder_route_deployments(route, (0, 1, 2))
    assert unchanged is route
    rotated = reorder_route_deployments(route, (2, 0, 1))
    assert rotated.deployment.deployment_id == "three"
    assert tuple(item.deployment_id for item in rotated.fallback_deployments) == ("one", "two")
    assert rotated.snapshot.deployment_ids == ("three", "one", "two")
    assert rotated.route_reason == route.route_reason
    with pytest.raises(ValueError, match="permutation"):
        reorder_route_deployments(route, (0, 1))
    with pytest.raises(ValueError, match="permutation"):
        reorder_route_deployments(route, (0, 1, 1))


def test_cache_marker_predicate_sees_every_marker_carrier() -> None:
    """Each cache-marker position makes the request marker-carrying."""
    from exp.common.models.model import ToolCall
    from exp.runtime.gateway.contracts import GatewayMessage, GatewayToolDefinition
    from exp.runtime.models.providers.cache_policy import request_carries_cache_markers

    def request(**updates: object) -> GatewayRequest:
        """Build a Messages request with the chosen cache marker."""
        base = GatewayRequest(
            surface=GatewayApiSurface.MESSAGES,
            messages=(GatewayMessage(role="user", content="hi"),),
        )
        return base.model_copy(update=updates)

    assert request_carries_cache_markers(request()) is False
    assert request_carries_cache_markers(request(provider_cache_control={"type": "ephemeral"}))
    assert request_carries_cache_markers(
        request(
            tools=(
                GatewayToolDefinition(
                    name="bash",
                    parameters={"type": "object"},
                    cache_control={"type": "ephemeral"},
                ),
            )
        )
    )
    marked_text = GatewayMessage(
        role="user",
        content="hi",
        provider_text_blocks=(
            {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}},
        ),
    )
    assert request_carries_cache_markers(request(messages=(marked_text,)))
    marked_tool_result = GatewayMessage(
        role="tool",
        content="ok",
        tool_call_id="call-1",
        cache_control={"type": "ephemeral"},
    )
    assert request_carries_cache_markers(request(messages=(marked_tool_result,)))
    marked_call = GatewayMessage(
        role="assistant",
        tool_calls=(
            ToolCall(
                call_id="call-1",
                name="bash",
                arguments={},
                cache_control={"type": "ephemeral"},
            ),
        ),
    )
    assert request_carries_cache_markers(request(messages=(marked_call,)))


def test_wire_entry_carries_emulated_stop_sequences_for_the_data_plane() -> None:
    """A Responses rung's entry names the caller's exact stop sequences; others carry none."""
    route = _route()
    profile = GatewayWireProfile(dialect="openai_responses", url="https://provider.test")

    entry = deployment_wire_entry(
        route,
        route.deployment,
        profile,
        {"model": "gpt-5.6-luna"},
        stop_sequences=("</severity>", "</block>"),
    )
    assert entry["stop_sequences"] == ["</severity>", "</block>"]
    assert entry["dialect"] == "openai_responses"

    default = deployment_wire_entry(route, route.deployment, profile, {"model": "gpt-5.6-luna"})
    assert default["stop_sequences"] == []


def test_wire_entry_carries_the_rungs_failover_only_on_tokens() -> None:
    """A failover-only rung's entry lists its tokens; an unrestricted rung carries null."""
    route = _route()
    profile = GatewayWireProfile(dialect="openai_responses", url="https://provider.test")
    assert deployment_wire_entry(route, route.deployment, profile, {})["failover_only_on"] is None
    restricted = route.deployment.model_copy(
        update={
            "gateway": route.deployment.gateway.model_copy(
                update={
                    "capabilities": route.deployment.gateway.capabilities.model_copy(
                        update={"failover_only_on": ("refusal:cyber_policy", "throttled")}
                    )
                }
            )
        }
    )
    assert deployment_wire_entry(route, restricted, profile, {})["failover_only_on"] == [
        "refusal:cyber_policy",
        "throttled",
    ]


def test_wire_entry_names_customer_managed_billing_for_the_data_plane() -> None:
    """A BYOK rung's entry says so, so the data plane re-owns credential failures."""
    route = _route()
    byok = GatewayWireProfile(
        dialect="openai_responses", url="https://provider.test", billing_customer_managed=True
    )
    house = GatewayWireProfile(dialect="openai_responses", url="https://provider.test")
    assert deployment_wire_entry(route, route.deployment, byok, {})["billing_customer_managed"]
    assert not deployment_wire_entry(route, route.deployment, house, {})["billing_customer_managed"]


def test_wire_entry_names_each_rungs_content_filter_upstream() -> None:
    """Each compatible rung sends its own connection as the data plane's ``upstream``."""
    route = _route()
    profile = GatewayWireProfile(dialect="openai_compatible", url="https://provider.test")
    upstreams = [
        deployment_wire_entry(route, deployment, profile, {})["upstream"]
        for deployment in route.deployments
    ]
    assert upstreams == [
        "openai-compatible/connection-one",
        "openai-compatible/connection-two",
        "openai-compatible/connection-three",
    ]


def test_wire_entry_names_a_tenant_origin_for_the_data_plane() -> None:
    """A tenant origin's entry says so, so the data plane answers it opaquely."""
    route = _route()
    tenant = GatewayWireProfile(
        dialect="openai_compatible", url="https://tenant.example.test", tenant_origin=True
    )
    house = GatewayWireProfile(dialect="openai_compatible", url="https://provider.test")
    assert deployment_wire_entry(route, route.deployment, tenant, {})["tenant_origin"] is True
    assert deployment_wire_entry(route, route.deployment, house, {})["tenant_origin"] is False


def test_wire_entry_marks_openrouter_gemini_cache_writes_within_reads() -> None:
    """Only an OpenRouter Chat rung dispatching a Google model reports writes inside reads."""
    route = _route()
    deployment = route.deployment.model_copy(update={"provider": "openrouter"})

    def flag(dialect: str, model_id: str, rung: ExactModelDeployment = deployment) -> object:
        """Return the wire entry's cache accounting flag for one rung shape."""
        profile = GatewayWireProfile(
            dialect=dialect, url="https://provider.test", model_id=model_id
        )
        return deployment_wire_entry(route, rung, profile, {})["cache_writes_within_reads"]

    assert flag("openai_compatible", "google/gemini-3.1-flash-lite") is True
    assert flag("openai_compatible", "anthropic/claude-opus-5") is False
    assert flag("openai_responses", "google/gemini-3.1-flash-lite") is False
    assert flag("openai_compatible", "google/gemini-3.1-flash-lite", route.deployment) is False


def test_wire_entry_carries_the_tool_call_serialization_flag() -> None:
    """A rung emulating parallel_tool_calls=false tells the data plane to serialize."""
    route = _route()
    profile = GatewayWireProfile(dialect="gemini_generate_content", url="https://provider.test")
    assert deployment_wire_entry(route, route.deployment, profile, {}, serialize_tool_calls=True)[
        "serialize_tool_calls"
    ]
    assert not deployment_wire_entry(route, route.deployment, profile, {})["serialize_tool_calls"]


def test_wire_entry_carries_the_throttle_redial_budget() -> None:
    """The admission-time redial budget rides the wire entry; unauthored rungs carry zero."""
    route = _route()
    profile = GatewayWireProfile(dialect="openai_responses", url="https://provider.test")
    assert (
        deployment_wire_entry(route, route.deployment, profile, {})["throttle_redial_budget"] == 0
    )
    assert (
        deployment_wire_entry(route, route.deployment, profile, {}, throttle_redial_budget=3)[
            "throttle_redial_budget"
        ]
        == 3
    )


def test_route_narrowing_and_reordering_keep_the_zdr_constraint_flags() -> None:
    """The snapshot's constrained ids survive every route rebuild the admission does."""
    route = _route()
    flagged = route.model_copy(
        update={
            "snapshot": route.snapshot.model_copy(
                update={"zdr_constrained_deployment_ids": ("two",)}
            )
        }
    )

    narrowed = select_route_deployments(flagged, (1, 2))
    reordered = reorder_route_deployments(flagged, (2, 0, 1))

    assert narrowed.snapshot.zdr_constrained_deployment_ids == ("two",)
    assert reordered.snapshot.zdr_constrained_deployment_ids == ("two",)
    assert route.snapshot.zdr_constrained_deployment_ids == ()


def test_wire_entry_names_public_providers_only_on_a_labelled_route() -> None:
    """An unlabelled route keeps today's entry; a labelled one names every rung."""
    route = _route()
    profile = GatewayWireProfile(dialect="openai_compatible", url="https://provider.test")
    assert "public_provider" not in deployment_wire_entry(route, route.deployment, profile, {})
    labelled = route.model_copy(
        update={
            "snapshot": ExecutionSnapshot.model_validate(
                {
                    **route.snapshot.model_dump(),
                    "public_providers": {"one": "example_cloud"},
                }
            )
        }
    )
    one, two = labelled.deployment, labelled.fallback_deployments[0]
    assert deployment_wire_entry(labelled, one, profile, {})["public_provider"] == "example_cloud"
    # An unnamed rung of a labelled route answers with no provider header.
    assert deployment_wire_entry(labelled, two, profile, {})["public_provider"] == ""
    assert deployment_wire_entry(labelled, one, profile, {})["provider"] == one.provider
    narrowed = select_route_deployments(labelled, (0, 1))
    assert narrowed.snapshot.public_providers == {"one": "example_cloud"}


def test_wire_entry_carries_the_codex_native_tool_translation_map() -> None:
    """A translated Codex request carries the inversion map to the data plane."""
    route = _route()
    profile = GatewayWireProfile(dialect="openai_compatible", url="https://provider.test")
    mapping = {"multi_agent_v1__close_agent": ("close_agent", "multi_agent_v1", False)}
    entry = deployment_wire_entry(
        route, route.deployment, profile, {}, native_tool_translation=mapping
    )
    # Tuples serialize to JSON arrays for the Rust `(String, Option<String>, bool)`.
    assert entry["native_tool_translation"] == {
        "multi_agent_v1__close_agent": ["close_agent", "multi_agent_v1", False]
    }
    assert (
        deployment_wire_entry(route, route.deployment, profile, {})["native_tool_translation"] == {}
    )


def test_input_reservation_is_tokenized_once_per_request_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failover and redial attempts reuse the count; a replaced request recounts once."""
    calls: list[GatewayRequest] = []
    real = attempt_tokens.worst_case_input_tokens

    def counting(request: GatewayRequest, memo: PromptTokenMemo | None = None) -> int:
        """Record every tokenizer pass."""
        calls.append(request)
        return real(request, memo)

    monkeypatch.setattr(attempt_tokens, "worst_case_input_tokens", counting)
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="hello " * 100),),
    )
    entry = InflightRequest(
        authorization=_route().snapshot.authorization,
        route=_route(),
        request=request,
        deadline_monotonic=1.0,
    )
    first = entry.reserved_input_tokens()
    assert [entry.reserved_input_tokens() for _ in range(3)] == [first] * 3
    assert len(calls) == 1
    entry.request = request.model_copy(
        update={"messages": (GatewayMessage(role="user", content="hi"),)}
    )
    assert entry.reserved_input_tokens() < first
    assert entry.reserved_input_tokens() < first
    assert len(calls) == 2
