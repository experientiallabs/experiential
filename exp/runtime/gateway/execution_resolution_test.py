"""Tests for wire-profile capability intersection and deployment identity checks."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

import pytest

from exp.common.models import (
    BilledUnitKind,
    BillingSource,
    GatewayUnitPrices,
    ModelCapabilities,
    ModelSnapshot,
)
from exp.common.models.catalog import (
    GatewayDeploymentCapabilities,
    GatewayDeploymentMetadata,
    GatewayServiceTierPrices,
    GatewayTokenPrices,
)
from exp.common.models.gateway_catalog import ExactModelDeployment
from exp.runtime.gateway import execution_resolution, native_execution
from exp.runtime.gateway.execution_resolution import (
    GatewayWireContractError,
    _require_deployment_identity,
    _resolved_wire_profile,
)
from exp.runtime.models.providers.base import GatewayWireProfile
from exp.runtime.models.registry import ModelClient, ResolvedModel


def test_alias_servability_export_retains_the_same_function() -> None:
    """The public native execution import delegates to the exact wire-resolution owner."""
    assert native_execution.alias_native_blockers is execution_resolution.alias_native_blockers


def _snapshot() -> ModelSnapshot:
    """Build one frozen identity fixture for a resolved deployment."""
    return ModelSnapshot(
        billing_source=BillingSource.CUSTOMER_MANAGED,
        provider="openai-compatible",
        model_id="provider-model",
        revision=None,
        capabilities_sha256="a" * 64,
        connection_sha256="b" * 64,
    )


def _deployment(
    capabilities: ModelCapabilities | None,
    gateway_capabilities: GatewayDeploymentCapabilities | None = None,
) -> ExactModelDeployment:
    """Build one exact deployment carrying the given catalog capability contract."""
    return ExactModelDeployment(
        deployment_id="primary",
        source_alias="primary",
        exact_model_id="exact-one",
        connection="connection-primary",
        provider="openai-compatible",
        provider_model="provider-model",
        connection_sha256="b" * 64,
        capabilities_sha256="a" * 64,
        capabilities=capabilities,
        gateway=GatewayDeploymentMetadata(
            capabilities=gateway_capabilities or GatewayDeploymentCapabilities(),
            prices=GatewayTokenPrices(),
            pricing_source="test",
        ),
    )


class _NativeClient:
    """Minimal structural NativeWireClient returning one fixed wire profile."""

    def __init__(self, profile: GatewayWireProfile) -> None:
        """Store the profile handed back by every ``gateway_wire_profile`` call."""
        self._profile = profile

    def gateway_wire_profile(self) -> GatewayWireProfile:
        """Return the stored wire profile."""
        return self._profile


class _StreamOnlyClient:
    """A client without a native wire profile, as legacy injected clients were."""


def _resolved(
    client: object,
    capabilities: ModelCapabilities,
) -> ResolvedModel:
    """Bind one client and capability contract into a resolved model."""
    return ResolvedModel(
        alias="primary",
        snapshot=_snapshot(),
        capabilities=capabilities,
        client=cast(ModelClient, client),
        embedding_client=None,
    )


def test_profile_ranges_intersect_with_the_catalog_contract() -> None:
    """Catalog limits tighten the client profile without widening any range."""
    profile = GatewayWireProfile(
        dialect="openai_compatible",
        url="https://example.test/v1/chat/completions",
        maximum_output_tokens=4096,
    )
    capabilities = ModelCapabilities(
        minimum_temperature=0.5,
        maximum_temperature=1.5,
        maximum_output_tokens=128,
        chat_max_tokens_field="max_completion_tokens",
    )

    resolved = _resolved_wire_profile(
        _deployment(capabilities),
        _resolved(_NativeClient(profile), capabilities),
    )

    assert resolved.minimum_temperature == 0.5
    assert resolved.maximum_temperature == 1.5
    assert resolved.maximum_output_tokens == 128
    assert resolved.token_limit_key == "max_completion_tokens"
    assert resolved.model_id == "provider-model"


def test_profile_resolution_carries_the_declared_output_floor() -> None:
    """Carry the output token floor into the resolved wire profile.

    The catalog's ``minimum_output_tokens`` lane fact reaches the wire
    profile untouched (a client profile cannot know it: one relay wire serves
    floored and unfloored models), and an undeclared lane carries none.
    """
    profile = GatewayWireProfile(
        dialect="openai_compatible", url="https://example.test/v1/chat/completions"
    )
    capabilities = ModelCapabilities()

    floored = _resolved_wire_profile(
        _deployment(capabilities, GatewayDeploymentCapabilities(minimum_output_tokens=16)),
        _resolved(_NativeClient(profile), capabilities),
    )
    assert floored.minimum_output_tokens == 16

    undeclared = _resolved_wire_profile(
        _deployment(capabilities), _resolved(_NativeClient(profile), capabilities)
    )
    assert undeclared.minimum_output_tokens is None


def test_profile_resolution_applies_exact_gateway_reasoning_values() -> None:
    """Deployment metadata replaces a family guess with provider-published values."""
    capabilities = ModelCapabilities(
        supports_reasoning=True,
        reasoning_effort="max",
    )
    profile = GatewayWireProfile(
        dialect="openai_compatible",
        url="https://example.test/v1/chat/completions",
        supports_reasoning=True,
        reasoning_wire_format="reasoning",
        reasoning_effort="max",
    )
    gateway_capabilities = GatewayDeploymentCapabilities(
        supported_reasoning_efforts=("low", "high", "max"),
        reasoning_default_effort="high",
        reasoning_effort_required=True,
    )

    resolved = _resolved_wire_profile(
        _deployment(capabilities, gateway_capabilities),
        _resolved(_NativeClient(profile), capabilities),
    )

    assert resolved.supported_reasoning_efforts == ("low", "high", "max")
    assert resolved.reasoning_effort == "high"
    assert resolved.reasoning_effort_required is True


def test_profile_resolution_rejects_provider_reasoning_contract_conflict() -> None:
    """A provider profile cannot silently weaken frozen gateway reasoning metadata."""
    capabilities = ModelCapabilities(supports_reasoning=True)
    profile = GatewayWireProfile(
        dialect="openai_compatible",
        url="https://example.test/v1/chat/completions",
    )
    gateway_capabilities = GatewayDeploymentCapabilities(
        supported_reasoning_efforts=("medium",),
        reasoning_default_effort="medium",
        reasoning_effort_required=True,
    )

    with pytest.raises(GatewayWireContractError, match="reasoning metadata conflicts"):
        _resolved_wire_profile(
            _deployment(capabilities, gateway_capabilities),
            _resolved(_NativeClient(profile), capabilities),
        )


def test_profile_resolution_requires_a_native_wire_client() -> None:
    """A resolved client without a native profile fails before any dispatch."""
    capabilities = ModelCapabilities()

    with pytest.raises(TypeError, match="native wire profile"):
        _resolved_wire_profile(
            _deployment(capabilities),
            _resolved(_StreamOnlyClient(), capabilities),
        )


def test_identity_check_accepts_the_matching_deployment() -> None:
    """A resolution that matches the frozen deployment passes silently."""
    capabilities = ModelCapabilities()
    profile = GatewayWireProfile(dialect="openai_compatible", url="https://example.test")

    _require_deployment_identity(
        _deployment(None),
        _resolved(_NativeClient(profile), capabilities),
    )


def test_identity_check_rejects_a_drifted_provider() -> None:
    """A provider drift between catalog and runtime fails closed."""
    capabilities = ModelCapabilities()
    profile = GatewayWireProfile(dialect="openai_compatible", url="https://example.test")
    deployment = _deployment(None).model_copy(update={"provider": "openai"})

    with pytest.raises(ValueError, match="frozen gateway deployment"):
        _require_deployment_identity(
            deployment,
            _resolved(_NativeClient(profile), capabilities),
        )


def test_profile_resolution_binds_the_deployment_billing_source() -> None:
    """The wire profile learns whether its rung dispatches BYOK credentials.

    Tier forwarding (service_tier) keys on this flag: the caller pays the
    provider directly only on customer-managed rungs.
    """
    base = GatewayWireProfile(dialect="openai_compatible", url="https://provider.test")
    byok = _resolved_wire_profile(
        _deployment(None), _resolved(_NativeClient(base), ModelCapabilities())
    )
    assert byok.billing_customer_managed is True

    hosted = _deployment(None).model_copy(update={"billing_source": BillingSource.HOST_MANAGED})
    house = _resolved_wire_profile(hosted, _resolved(_NativeClient(base), ModelCapabilities()))
    assert house.billing_customer_managed is False
    # A house rung stays untiered by default, so service_tier is not forwarded.
    assert house.service_tier_pricing_enabled is False
    assert house.forwards_service_tier is False


def test_profile_resolution_binds_the_runtime_tenant_origin() -> None:
    """The wire profile carries the resolved connection's tenant-origin policy."""
    base = GatewayWireProfile(dialect="openai_compatible", url="https://tenant.example.test")
    resolved = _resolved(_NativeClient(base), ModelCapabilities())
    plain = _resolved_wire_profile(_deployment(None), resolved)
    assert plain.tenant_origin is False
    tenant = _resolved_wire_profile(_deployment(None), replace(resolved, tenant_origin=True))
    assert tenant.tenant_origin is True


def test_profile_resolution_forwards_service_tier_on_a_tier_priced_house_lane() -> None:
    """Forward an explicitly priced processing tier.

    A host-funded rung whose model carries a per-tier pass-through CARD
    forwards that tier even though the caller does not pay the provider
    directly; settlement bills the requested tier at the card's cost. The card
    set is per-tier: a flex-carded lane forwards flex, not priority.
    """
    base = GatewayWireProfile(dialect="openai_compatible", url="https://provider.test")
    hosted = _deployment(None).model_copy(update={"billing_source": BillingSource.HOST_MANAGED})
    # Author a flex-only card on the deployment's gateway prices.
    flex_carded = hosted.model_copy(
        update={
            "gateway": hosted.gateway.model_copy(
                update={
                    "prices": GatewayTokenPrices(
                        input_nano_usd_per_million_tokens=1_000_000,
                        output_nano_usd_per_million_tokens=4_000_000,
                        flex=GatewayServiceTierPrices(
                            input_nano_usd_per_million_tokens=500_000,
                            output_nano_usd_per_million_tokens=2_000_000,
                        ),
                    )
                }
            )
        }
    )
    tiered = _resolved_wire_profile(
        flex_carded,
        _resolved(_NativeClient(base), ModelCapabilities(service_tier_pricing_enabled=True)),
    )
    assert tiered.billing_customer_managed is False
    assert tiered.service_tier_pricing_enabled is True
    assert tiered.forwards_service_tier is True
    # The card set is wired from the deployment prices, and forwarding is
    # per-tier: flex bills (card present), priority strips (no card).
    assert tiered.service_tier_cards == frozenset({"flex"})
    assert tiered.forwards_tier("flex") is True
    assert tiered.forwards_tier("priority") is False


def test_audio_claims_without_an_endpoint_or_a_billable_meter_block_the_alias() -> None:
    """A claimed audio surface the wire cannot carry or the card cannot bill is named at startup."""
    claims = GatewayDeploymentCapabilities(supports_speech=True, supports_transcription=True)
    bare = GatewayWireProfile(dialect="openai_compatible", url="https://example.test/v1/chat")
    served = GatewayWireProfile(
        dialect="openai_compatible",
        url="https://example.test/v1/chat",
        speech_url="https://example.test/v1/audio/speech",
        transcriptions_url="https://example.test/v1/audio/transcriptions",
    )
    unpriced = _deployment(None, claims)
    assert execution_resolution._audio_claim_blockers(unpriced, bare) == (  # noqa: SLF001
        "deployment 'primary' claims speech without a speech endpoint",
        "deployment 'primary' claims transcription without a transcription endpoint",
    )
    assert execution_resolution._audio_claim_blockers(unpriced, served) == (  # noqa: SLF001
        "deployment 'primary' claims speech without a single billable meter",
        "deployment 'primary' claims transcription without a single billable meter",
    )
    priced = unpriced.model_copy(
        update={
            "capabilities": ModelCapabilities(maximum_output_tokens=2_000),
            "gateway": unpriced.gateway.model_copy(
                update={
                    "prices": GatewayTokenPrices(
                        input_nano_usd_per_million_tokens=1,
                        output_nano_usd_per_million_tokens=1,
                    )
                }
            ),
        }
    )
    assert execution_resolution._audio_claim_blockers(priced, served) == ()  # noqa: SLF001
    unclaimed = _deployment(None)
    assert execution_resolution._audio_claim_blockers(unclaimed, bare) == ()  # noqa: SLF001


@pytest.mark.parametrize(
    ("dialect", "name"), [("elevenlabs_audio", "ElevenLabs"), ("deepgram_audio", "Deepgram")]
)
def test_a_unit_only_audio_claim_must_bill_a_unit_card(dialect: str, name: str) -> None:
    """ElevenLabs and Deepgram report no token usage, so a token-priced rung is blocked."""
    claims = GatewayDeploymentCapabilities(supports_speech=True)
    unit_only = GatewayWireProfile(
        dialect=dialect,
        url="https://example.test/v1/speak",
        speech_url="https://example.test/v1/speak",
        model_id="aura-2",
    )
    tokens = _deployment(None, claims).model_copy(
        update={"capabilities": ModelCapabilities(maximum_output_tokens=2_000)}
    )
    tokens = tokens.model_copy(
        update={
            "gateway": tokens.gateway.model_copy(
                update={
                    "prices": GatewayTokenPrices(
                        input_nano_usd_per_million_tokens=1,
                        output_nano_usd_per_million_tokens=1,
                    )
                }
            )
        }
    )
    assert execution_resolution._audio_claim_blockers(tokens, unit_only) == (  # noqa: SLF001
        f"deployment 'primary' claims speech on {name} without a unit card",
    )
    units = tokens.model_copy(
        update={
            "gateway": tokens.gateway.model_copy(
                update={
                    "prices": GatewayTokenPrices(
                        units=GatewayUnitPrices(kind=BilledUnitKind.CHARACTER, rates={"": 40_000})
                    )
                }
            )
        }
    )
    assert execution_resolution._audio_claim_blockers(units, unit_only) == ()  # noqa: SLF001


def test_a_deepgram_surface_claim_must_match_its_model() -> None:
    """Deepgram speech serves only ``aura-2``; transcription never serves an Aura model."""
    units = GatewayTokenPrices(
        units=GatewayUnitPrices(kind=BilledUnitKind.CHARACTER, rates={"": 30_000})
    )

    def blockers(model_id: str, claims: GatewayDeploymentCapabilities) -> tuple[str, ...]:
        """Judge one unit-priced Deepgram deployment serving ``model_id``."""
        deployment = _deployment(None, claims)
        deployment = deployment.model_copy(
            update={"gateway": deployment.gateway.model_copy(update={"prices": units})}
        )
        profile = GatewayWireProfile(
            dialect="deepgram_audio",
            url="https://example.test/v1/speak",
            speech_url="https://example.test/v1/speak",
            transcriptions_url="https://example.test/v1/listen",
            model_id=model_id,
        )
        return execution_resolution._audio_claim_blockers(deployment, profile)  # noqa: SLF001

    speech = GatewayDeploymentCapabilities(supports_speech=True)
    transcription = GatewayDeploymentCapabilities(supports_transcription=True)
    assert blockers("aura-2", speech) == ()
    assert blockers("nova-3", speech) == (
        "deployment 'primary' claims speech on Deepgram model 'nova-3'; "
        "Deepgram speech serves 'aura-2'",
    )
    assert blockers("aura-2", transcription)[-1] == (
        "deployment 'primary' claims transcription on Deepgram speech model 'aura-2'"
    )
