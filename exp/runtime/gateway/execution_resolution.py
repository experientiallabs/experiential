"""Intersect resolved provider wire profiles with the frozen catalog capability contract."""

from __future__ import annotations

from dataclasses import replace

from exp.common.models.catalog_prices import BilledUnitKind
from exp.common.models.gateway_catalog import ExactModelDeployment, NormalizedGatewayCatalog
from exp.common.models.model import BillingSource
from exp.runtime.gateway.audio_billing import AudioSurface, billing_mode
from exp.runtime.gateway.video.providers import video_dialect
from exp.runtime.models import ResolvedModel, RuntimeModelCatalog
from exp.runtime.models.providers.base import GatewayWireProfile
from exp.runtime.models.providers.deepgram_audio import (
    DEEPGRAM_AUDIO_DIALECT,
    DEEPGRAM_SPEECH_MODEL,
)
from exp.runtime.models.providers.elevenlabs_audio import ELEVENLABS_AUDIO_DIALECT
from exp.runtime.models.providers.errors import ProviderCapabilityError
from exp.runtime.models.providers.protocol import NativeWireClient


class GatewayWireContractError(ValueError):
    """A resolved provider profile contradicts the frozen gateway contract."""


def _resolved_wire_profile(
    deployment: ExactModelDeployment,
    runtime_model: ResolvedModel,
) -> GatewayWireProfile:
    """Return the client's native wire profile bounded by the frozen catalog contract.

    Args:
        deployment: Frozen certified deployment from the authorized catalog.
        runtime_model: Runtime resolution of the deployment's source alias.

    Returns:
        The client's wire profile with every generation-parameter range
        intersected against the deployment's catalog capabilities.

    Raises:
        GatewayWireContractError: Catalog reasoning metadata contradicts the
            resolved model or provider wire profile.
        TypeError: The resolved client exposes no native wire profile.
    """
    capabilities = runtime_model.capabilities
    gateway_capabilities = deployment.gateway.capabilities
    if isinstance(runtime_model.client, NativeWireClient):
        profile = runtime_model.client.gateway_wire_profile()
        if gateway_capabilities.declares_reasoning_contract and (
            not capabilities.supports_reasoning or not profile.supports_reasoning
        ):
            raise GatewayWireContractError(
                "gateway reasoning metadata conflicts with the resolved provider wire profile"
            )
        output_limits = tuple(
            limit
            for limit in (
                profile.maximum_output_tokens,
                capabilities.maximum_output_tokens,
            )
            if limit is not None
        )
        return replace(
            profile,
            credential_receipt=runtime_model.credential_receipt
            if not profile.signs_request_body
            else None,
            model_id=profile.model_id or runtime_model.snapshot.model_id,
            supports_responses_logprobs=(
                gateway_capabilities.supports_responses_logprobs
                and profile.dialect == "openai_responses"
            ),
            billing_customer_managed=(deployment.billing_source == BillingSource.CUSTOMER_MANAGED),
            tenant_origin=runtime_model.tenant_origin,
            service_tier_pricing_enabled=capabilities.service_tier_pricing_enabled,
            service_tier_cards=frozenset(
                tier
                for tier in ("flex", "priority")
                if deployment.gateway.prices.service_tier(tier) is not None
            ),
            minimum_temperature=(
                max(profile.minimum_temperature, capabilities.minimum_temperature)
                if capabilities.minimum_temperature is not None
                else profile.minimum_temperature
            ),
            maximum_temperature=(
                min(profile.maximum_temperature, capabilities.maximum_temperature)
                if capabilities.maximum_temperature is not None
                else profile.maximum_temperature
            ),
            minimum_top_p=(
                max(profile.minimum_top_p, capabilities.minimum_top_p)
                if capabilities.minimum_top_p is not None
                else profile.minimum_top_p
            ),
            maximum_top_p=(
                min(profile.maximum_top_p, capabilities.maximum_top_p)
                if capabilities.maximum_top_p is not None
                else profile.maximum_top_p
            ),
            minimum_top_k=(
                capabilities.minimum_top_k
                if capabilities.minimum_top_k is not None
                else profile.minimum_top_k
            ),
            maximum_top_k=(
                min(profile.maximum_top_k, capabilities.maximum_top_k)
                if profile.maximum_top_k is not None and capabilities.maximum_top_k is not None
                else capabilities.maximum_top_k
                if capabilities.maximum_top_k is not None
                else profile.maximum_top_k
            ),
            sampling_requires_reasoning_none=capabilities.sampling_requires_reasoning_none,
            logprobs_reasoning_efforts=gateway_capabilities.logprobs_reasoning_efforts,
            supported_reasoning_efforts=(
                gateway_capabilities.supported_reasoning_efforts
                or profile.supported_reasoning_efforts
            ),
            reasoning_effort=(
                gateway_capabilities.reasoning_default_effort or profile.reasoning_effort
            ),
            reasoning_effort_required=(
                gateway_capabilities.reasoning_effort_required or profile.reasoning_effort_required
            ),
            # A non-reasoning wire never carries the declaration (it has no
            # thinking to keep on); the field cannot invalidate the profile.
            reasoning_mandatory=profile.supports_reasoning
            and (gateway_capabilities.reasoning_mandatory or profile.reasoning_mandatory),
            token_limit_key=capabilities.chat_max_tokens_field or profile.token_limit_key,
            maximum_output_tokens=min(output_limits) if output_limits else None,
            # The provider's output-token floor is a catalog lane fact the
            # client profile cannot know (a relay serves floored and unfloored
            # models on one wire); the deployment declaration is the only
            # source, so it is carried, never intersected.
            minimum_output_tokens=gateway_capabilities.minimum_output_tokens,
        )
    raise TypeError(
        f"provider {deployment.provider!r} resolved to a client without a native wire profile"
    )


def _require_deployment_identity(
    deployment: ExactModelDeployment,
    resolved: ResolvedModel,
) -> None:
    """Fail before accounting or network work when runtime identity drifts."""
    if (
        resolved.alias != deployment.source_alias
        or resolved.snapshot.provider != deployment.provider
        or deployment.provider_model not in {resolved.snapshot.model_id, resolved.served_model_id}
        or resolved.snapshot.revision != deployment.revision
        or resolved.snapshot.connection_sha256 != deployment.connection_sha256
        or resolved.snapshot.billing_source != deployment.billing_source
        or (
            deployment.capabilities is not None and resolved.capabilities != deployment.capabilities
        )
    ):
        raise ValueError("resolved runtime client differs from the frozen gateway deployment")


def alias_native_blockers(
    alias: str,
    normalized: NormalizedGatewayCatalog,
    runtime_catalog: RuntimeModelCatalog,
) -> tuple[str, ...]:
    """Name why the native engine cannot serve one alias, or ``()`` if it can.

    Every deployment reachable from the alias's catalog snapshot (direct pools
    and project candidates alike) must resolve to a provider client with a
    native wire dialect and a valid wire contract, since no other engine exists
    to serve the request. This is the per-alias servability check the catalog
    build runs so a structurally unservable alias is excluded (marked
    UNAVAILABLE) rather than aborting the whole build; the same check names the
    fleet-level startup blockers.

    Args:
        alias: Public alias name, used only for the returned reason text.
        normalized: The alias's normalized catalog snapshot.
        runtime_catalog: The frozen runtime catalog for the alias's revision.

    Returns:
        Display-safe reasons the alias cannot be served natively, deduplicated,
        or an empty tuple when every deployment resolves to a native wire.
    """
    reasons: list[str] = []
    for deployment in normalized.deployments:
        try:
            resolved = runtime_catalog.resolve(deployment.source_alias)
        except Exception:  # noqa: BLE001 - name the deployment, not the internals.
            reasons.append(f"deployment {deployment.deployment_id!r} does not resolve")
            continue
        client = resolved.client
        if not isinstance(client, NativeWireClient):
            reasons.append(f"provider {deployment.provider!r} has no native wire profile")
            continue
        try:
            profile = _resolved_wire_profile(deployment, resolved)
        except ProviderCapabilityError as exc:
            if exc.capability != "native_data_plane":
                raise
            reasons.append(f"provider {deployment.provider!r} has no native dialect implementation")
        except GatewayWireContractError:
            reasons.append(
                f"deployment {deployment.deployment_id!r} has an invalid reasoning wire contract"
            )
        else:
            reasons.extend(_audio_claim_blockers(deployment, profile))
            reasons.extend(_video_claim_blockers(deployment, profile))
    return tuple(dict.fromkeys(reasons))


_UNIT_ONLY_AUDIO_DIALECTS: dict[str, str] = {
    ELEVENLABS_AUDIO_DIALECT: "ElevenLabs",
    DEEPGRAM_AUDIO_DIALECT: "Deepgram",
}
"""Audio wires that report no token usage, by the provider name a blocker shows."""


def _audio_claim_blockers(
    deployment: ExactModelDeployment, profile: GatewayWireProfile
) -> tuple[str, ...]:
    """Name each audio surface a deployment claims but cannot serve or bill.

    A claimed surface without its endpoint, or whose price card names no
    single valid meter (``audio_billing.billing_mode``), could only fail after
    a request was durably accepted, so the alias is excluded at startup
    instead. An ElevenLabs or Deepgram rung must bill a unit card (characters
    or audio seconds): neither wire reports token usage.
    """
    capabilities = deployment.gateway.capabilities
    claims: tuple[tuple[AudioSurface, bool, str | None], ...] = (
        ("speech", capabilities.supports_speech, profile.speech_url),
        ("transcription", capabilities.supports_transcription, profile.transcriptions_url),
    )
    reasons: list[str] = []
    for surface, claimed, url in claims:
        if not claimed:
            continue
        if url is None:
            reasons.append(
                f"deployment {deployment.deployment_id!r} claims {surface} without a "
                f"{surface} endpoint"
            )
        elif billing_mode(deployment, surface) is None:
            reasons.append(
                f"deployment {deployment.deployment_id!r} claims {surface} without a "
                "single billable meter"
            )
        elif (
            profile.dialect in _UNIT_ONLY_AUDIO_DIALECTS
            and billing_mode(deployment, surface) != "units"
        ):
            reasons.append(
                f"deployment {deployment.deployment_id!r} claims {surface} on "
                f"{_UNIT_ONLY_AUDIO_DIALECTS[profile.dialect]} without a unit card"
            )
    if profile.dialect == DEEPGRAM_AUDIO_DIALECT:
        reasons.extend(_deepgram_model_blockers(deployment, profile))
    return tuple(reasons)


def _deepgram_model_blockers(
    deployment: ExactModelDeployment, profile: GatewayWireProfile
) -> tuple[str, ...]:
    """Name a Deepgram surface claim its served model cannot answer.

    Deepgram's speech lanes serve the Aura-2 voice family (``aura-2``, a voice
    picked per request) and its transcription lanes a ``/listen`` model, so a
    claim on the other surface could only fail after acceptance.
    """
    capabilities = deployment.gateway.capabilities
    reasons: list[str] = []
    if capabilities.supports_speech and profile.model_id != DEEPGRAM_SPEECH_MODEL:
        reasons.append(
            f"deployment {deployment.deployment_id!r} claims speech on Deepgram model "
            f"{profile.model_id!r}; Deepgram speech serves {DEEPGRAM_SPEECH_MODEL!r}"
        )
    if capabilities.supports_transcription and profile.model_id.startswith("aura"):
        reasons.append(
            f"deployment {deployment.deployment_id!r} claims transcription on Deepgram "
            f"speech model {profile.model_id!r}"
        )
    return tuple(reasons)


def _video_claim_blockers(
    deployment: ExactModelDeployment, profile: GatewayWireProfile
) -> tuple[str, ...]:
    """Name why a deployment that claims video generation cannot serve or bill it.

    A claimed video surface needs a provider video job dialect (a Veo-capable
    Gemini connection or xAI's origin) and a ``video_second`` unit card: a job
    priced any other way could only fail after the request was accepted, so
    the alias is excluded at startup instead.
    """
    if not deployment.gateway.capabilities.supports_video_generation:
        return ()
    if video_dialect(profile) is None:
        return (
            f"deployment {deployment.deployment_id!r} claims video generation without a "
            "video job endpoint",
        )
    units = deployment.gateway.prices.units
    if units is None or units.kind != BilledUnitKind.VIDEO_SECOND:
        return (
            f"deployment {deployment.deployment_id!r} claims video generation without a "
            "video_second unit card",
        )
    return ()
