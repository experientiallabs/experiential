"""Dated, secret-free certification matrix for launch gateway provider adapters."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import Field, model_validator

from exp.common.core.artifacts import ContractModel, Sha256, sha256_json


class ProviderCapability(StrEnum):
    """Provider adapter behaviors tracked by the launch certification matrix."""

    TEXT_STREAM = "text_stream"
    TOOL_ARGUMENT_STREAM = "tool_argument_stream"
    USAGE = "usage"
    CANCELLATION = "cancellation"
    REFUSAL = "refusal"
    CREDENTIAL_GATED_LIVE = "credential_gated_live"


class ProviderCertificationResult(StrEnum):
    """Evidence level for one provider and capability cell."""

    PROVIDER_FIXTURE_PASS = "provider_fixture_pass"
    INHERITED_COMPATIBLE_FIXTURE_PASS = "inherited_compatible_fixture_pass"
    NOT_RUN_REQUIRES_CREDENTIALS = "not_run_requires_credentials"
    UNSUPPORTED = "unsupported"


class ProviderCertificationCell(ContractModel):
    """One dated provider-capability result with reviewable local evidence.

    Attributes:
        provider: Provider identifier selecting the protocol and credentials. Minimum length 1,
            maximum length 64.
        provider_api_surface: Upstream API exercised by the verification. Minimum length 1, maximum
            length 128.
        client_sdk: Client SDK used for the check. Minimum length 1, maximum length 64.
        gateway_api_surfaces: Public gateway surfaces covered by this observation. Minimum length
            1.
        capability: Specific provider feature covered by this check.
        result: Recorded outcome of the capability check.
        evaluated_at: Time the provider capability was evaluated.
        evidence: Supporting observation for the verdict. Minimum length 1.
        limitation: Known constraint on the verified behavior. Minimum length 1, maximum length
            512.
    """

    provider: str = Field(min_length=1, max_length=64)
    provider_api_surface: str = Field(min_length=1, max_length=128)
    client_sdk: str = Field(min_length=1, max_length=64)
    gateway_api_surfaces: tuple[str, ...] = Field(min_length=1)
    capability: ProviderCapability
    result: ProviderCertificationResult
    evaluated_at: datetime
    evidence: tuple[str, ...] = Field(min_length=1)
    limitation: str | None = Field(default=None, min_length=1, max_length=512)


def _audio_provider_cells(
    provider: str, name: str, provider_api_surface: str, evaluated_at: datetime
) -> tuple[ProviderCertificationCell, ...]:
    """Label one audio-only provider on the audio surfaces, using native HTTP and SQLite evidence.

    The provider's loopback suite drives speech and transcription on its own
    wire with exact unit settlement, refusals by field, and a refused chat
    call. It does not certify chat or tool streams, content refusals, or a
    live account.

    Args:
        provider: Runtime provider identifier (``elevenlabs``, ``deepgram``).
        name: The provider's display name in each limitation.
        provider_api_surface: The provider endpoints the suite drives.
        evaluated_at: When the suite last certified the cells.

    Returns:
        One cell per tracked capability.
    """
    evidence = (f"exp/runtime/gateway/tests/native_{provider}_test.py",)
    cells: list[ProviderCertificationCell] = []
    for capability in ProviderCapability:
        match capability:
            case ProviderCapability.USAGE | ProviderCapability.CANCELLATION:
                result = ProviderCertificationResult.PROVIDER_FIXTURE_PASS
                limitation = f"Native {name} HTTP against a loopback provider and real SQLite."
            case ProviderCapability.CREDENTIAL_GATED_LIVE:
                result = ProviderCertificationResult.NOT_RUN_REQUIRES_CREDENTIALS
                limitation = f"The deterministic lane does not call the live {name} API."
            case ProviderCapability.TEXT_STREAM | ProviderCapability.TOOL_ARGUMENT_STREAM:
                result = ProviderCertificationResult.UNSUPPORTED
                limitation = f"{name} serves buffered audio and transcripts, not chat streams."
            case ProviderCapability.REFUSAL:
                result = ProviderCertificationResult.UNSUPPORTED
                limitation = f"{name} has no certified content-refusal protocol."
        cells.append(
            ProviderCertificationCell(
                provider=provider,
                provider_api_surface=provider_api_surface,
                client_sdk=f"reqwest (native HTTP; no {name} SDK)",
                gateway_api_surfaces=("speech", "transcription"),
                capability=capability,
                result=result,
                evaluated_at=evaluated_at,
                evidence=evidence,
                limitation=limitation,
            )
        )
    return tuple(cells)


class ProviderCertificationMatrix(ContractModel):
    """Complete later-provider matrix that cannot omit an unsupported capability.

    Attributes:
        schema_version: Version of the serialized record format. Defaults to 1.
        cells: Capability observations grouped into this report.
    """

    schema_version: int = Field(default=1, frozen=True)
    cells: tuple[ProviderCertificationCell, ...]

    @model_validator(mode="after")
    def _require_complete_unique_matrix(self) -> ProviderCertificationMatrix:
        """Require exactly one result for every tracked provider-capability pair.

        Returns:
            The validated complete matrix.

        Raises:
            ValueError: A provider-capability pair repeats or is absent.
        """
        providers = {
            "anthropic",
            "azure",
            "bedrock",
            "deepgram",
            "elevenlabs",
            "gemini",
            "openai",
            "openai-compatible",
            "openrouter",
            "typesafe",
            "vertex",
        }
        expected = {
            (provider, capability) for provider in providers for capability in ProviderCapability
        }
        actual = {(cell.provider, cell.capability) for cell in self.cells}
        if len(actual) != len(self.cells):
            raise ValueError("provider certification cells must not repeat")
        if actual != expected:
            raise ValueError("provider certification matrix must label every tracked cell")
        return self

    def identity_sha256(self) -> Sha256:
        """Return the deterministic digest of the dated certification artifact."""
        return sha256_json(self)


_CERTIFIED_RESULTS = frozenset(
    {
        ProviderCertificationResult.PROVIDER_FIXTURE_PASS,
        ProviderCertificationResult.INHERITED_COMPATIBLE_FIXTURE_PASS,
    }
)


_EVALUATED_AT = datetime(2026, 8, 25, tzinfo=UTC)
_CLIENT_SDK = "openai==3.0.0"
_GATEWAY_API_SURFACES = ("chat.completions", "responses")
_PROVIDER_API_SURFACES = {
    "anthropic": "messages SSE",
    "azure": "chat.completions SSE",
    "bedrock": "ConverseStream EventStream",
    "gemini": "streamGenerateContent SSE",
    "openai": "responses SSE",
    "openai-compatible": "chat.completions SSE",
    "openrouter": "chat.completions SSE",
    "vertex": "streamGenerateContent SSE",
}
_GEMINI_EVIDENCE = ("exp/runtime/gateway/tests/native_dialect_parity_test.py",)
_VERTEX_EVIDENCE = (
    "exp/runtime/models/providers/vertex_test.py",
    "exp/runtime/gateway/tests/native_dialect_parity_test.py",
)
_BEDROCK_EVIDENCE = ("exp/runtime/gateway/tests/native_dialect_parity_test.py",)
_OPENAI_EVIDENCE = (
    "exp/runtime/models/providers/tests/native_test.py",
    "exp/runtime/gateway/tests/native_dialect_parity_test.py",
)
_ANTHROPIC_EVIDENCE = (
    "exp/runtime/models/providers/tests/native_test.py",
    "exp/runtime/gateway/native_bridge_test.py::"
    "test_rust_messages_sse_frames_match_the_committed_golden",
)
_OPENAI_COMPATIBLE_EVIDENCE = (
    "exp/runtime/models/providers/openai_compatible_test.py",
    "exp/runtime/gateway/tests/native_dialect_parity_test.py",
)
_COMPATIBLE_EVIDENCE = ("exp/runtime/gateway/tests/native_dialect_parity_test.py",)


def _cell(
    provider: str,
    capability: ProviderCapability,
    result: ProviderCertificationResult,
    evidence: tuple[str, ...],
    *,
    limitation: str | None = None,
) -> ProviderCertificationCell:
    """Build one consistently dated secret-free matrix cell.

    Args:
        provider: Stable gateway provider identifier.
        capability: Adapter behavior represented by this cell.
        result: Honest evidence level reached by the current tree.
        evidence: Repository paths containing deterministic verification.
        limitation: Optional explicit boundary on the claimed behavior.

    Returns:
        Typed certification cell.
    """
    return ProviderCertificationCell(
        provider=provider,
        provider_api_surface=_PROVIDER_API_SURFACES[provider],
        client_sdk=_CLIENT_SDK,
        gateway_api_surfaces=_GATEWAY_API_SURFACES,
        capability=capability,
        result=result,
        evaluated_at=_EVALUATED_AT,
        evidence=evidence,
        limitation=limitation,
    )


def _native_provider_cells(
    provider: str,
    evidence: tuple[str, ...],
) -> tuple[ProviderCertificationCell, ...]:
    """Return native provider fixture results plus the unrun live cell.

    Args:
        provider: Gemini, Vertex, or Bedrock provider identifier.
        evidence: Provider-specific deterministic fixture path.

    Returns:
        Complete capability cells for the native adapter.
    """
    cells: list[ProviderCertificationCell] = []
    for capability in ProviderCapability:
        if capability is ProviderCapability.CREDENTIAL_GATED_LIVE:
            cells.append(
                _cell(
                    provider,
                    capability,
                    ProviderCertificationResult.NOT_RUN_REQUIRES_CREDENTIALS,
                    evidence,
                    limitation="No provider credential was available in the deterministic lane.",
                )
            )
            continue
        if (
            provider in {"gemini", "vertex"}
            and capability is ProviderCapability.TOOL_ARGUMENT_STREAM
        ):
            cells.append(
                _cell(
                    provider,
                    capability,
                    ProviderCertificationResult.UNSUPPORTED,
                    evidence,
                    limitation=(
                        "Gemini supplies a structured complete function argument object, not "
                        "provider-byte incremental argument fragments."
                    ),
                )
            )
            continue
        cells.append(
            _cell(
                provider,
                capability,
                ProviderCertificationResult.PROVIDER_FIXTURE_PASS,
                evidence,
            )
        )
    return tuple(cells)


def _compatible_provider_cells(provider: str) -> tuple[ProviderCertificationCell, ...]:
    """Return inherited compatible-stream results without claiming a live run.

    Args:
        provider: Azure or OpenRouter provider identifier.

    Returns:
        Complete capability cells for the compatible adapter.
    """
    cells: list[ProviderCertificationCell] = []
    for capability in ProviderCapability:
        if capability is ProviderCapability.CREDENTIAL_GATED_LIVE:
            result = ProviderCertificationResult.NOT_RUN_REQUIRES_CREDENTIALS
            limitation = "No provider credential was available in the deterministic lane."
        else:
            result = ProviderCertificationResult.INHERITED_COMPATIBLE_FIXTURE_PASS
            limitation = "Behavior is inherited from the generic compatible adapter fixtures."
        cells.append(
            _cell(
                provider,
                capability,
                result,
                _COMPATIBLE_EVIDENCE,
                limitation=limitation,
            )
        )
    return tuple(cells)


def _launch_provider_cells(
    provider: str,
    evidence: tuple[str, ...],
) -> tuple[ProviderCertificationCell, ...]:
    """Return direct launch-provider fixture results plus the unrun live cell.

    Args:
        provider: OpenAI, Anthropic, or generic OpenAI-compatible identifier.
        evidence: Deterministic provider-specific fixture paths.

    Returns:
        Complete capability cells for the launch adapter.
    """
    cells: list[ProviderCertificationCell] = []
    for capability in ProviderCapability:
        if capability is ProviderCapability.CREDENTIAL_GATED_LIVE:
            result = ProviderCertificationResult.NOT_RUN_REQUIRES_CREDENTIALS
            limitation = "No provider credential was available in the deterministic lane."
        elif (
            provider == "openai-compatible"
            and capability is ProviderCapability.TOOL_ARGUMENT_STREAM
        ):
            result = ProviderCertificationResult.UNSUPPORTED
            limitation = (
                "A generic adapter fixture cannot certify streamed tool arguments for an "
                "arbitrary custom endpoint; deployments must declare that endpoint fact."
            )
        else:
            result = ProviderCertificationResult.PROVIDER_FIXTURE_PASS
            limitation = None
        cells.append(_cell(provider, capability, result, evidence, limitation=limitation))
    return tuple(cells)


def _decision_provider_cells() -> tuple[ProviderCertificationCell, ...]:
    """Label SystemOne separately from chat, using native HTTP and SQLite evidence.

    The fixture suite drives typed answers, exact usage, invalid responses, auth,
    independent calls, overload, disconnects, and deadlines without provider spend.
    It does not certify chat streams, content refusals, or a live TypeSafe account.
    """
    evidence = ("exp/runtime/gateway/tests/native_decisions_test.py",)
    cells: list[ProviderCertificationCell] = []
    for capability in ProviderCapability:
        match capability:
            case ProviderCapability.USAGE | ProviderCapability.CANCELLATION:
                result = ProviderCertificationResult.PROVIDER_FIXTURE_PASS
                limitation = "Native SystemOne HTTP against a loopback provider and real SQLite."
            case ProviderCapability.CREDENTIAL_GATED_LIVE:
                result = ProviderCertificationResult.NOT_RUN_REQUIRES_CREDENTIALS
                limitation = "The deterministic lane does not call the live TypeSafe provider."
            case ProviderCapability.TEXT_STREAM | ProviderCapability.TOOL_ARGUMENT_STREAM:
                result = ProviderCertificationResult.UNSUPPORTED
                limitation = "SystemOne returns buffered typed decisions, not chat or tool streams."
            case ProviderCapability.REFUSAL:
                result = ProviderCertificationResult.UNSUPPORTED
                limitation = "SystemOne has no certified content-refusal protocol."
        cells.append(
            ProviderCertificationCell(
                provider="typesafe",
                provider_api_surface="POST /v1/systemone JSON",
                client_sdk="reqwest (native HTTP; no decision SDK)",
                gateway_api_surfaces=("decisions",),
                capability=capability,
                result=result,
                evaluated_at=datetime(2026, 9, 16, tzinfo=UTC),
                evidence=evidence,
                limitation=limitation,
            )
        )
    return tuple(cells)


PROVIDER_CERTIFICATION_MATRIX = ProviderCertificationMatrix(
    cells=tuple(
        sorted(
            (
                *_launch_provider_cells("openai", _OPENAI_EVIDENCE),
                *_launch_provider_cells("anthropic", _ANTHROPIC_EVIDENCE),
                *_launch_provider_cells(
                    "openai-compatible",
                    _OPENAI_COMPATIBLE_EVIDENCE,
                ),
                *_native_provider_cells("gemini", _GEMINI_EVIDENCE),
                *_native_provider_cells("vertex", _VERTEX_EVIDENCE),
                *_native_provider_cells("bedrock", _BEDROCK_EVIDENCE),
                *_compatible_provider_cells("azure"),
                *_compatible_provider_cells("openrouter"),
                *_decision_provider_cells(),
                *_audio_provider_cells(
                    "elevenlabs",
                    "ElevenLabs",
                    "POST /v1/text-to-speech and /v1/speech-to-text",
                    datetime(2026, 10, 13, tzinfo=UTC),
                ),
                *_audio_provider_cells(
                    "deepgram",
                    "Deepgram",
                    "POST /v1/speak and /v1/listen",
                    datetime(2026, 11, 30, tzinfo=UTC),
                ),
            ),
            key=lambda cell: (cell.provider, cell.capability.value),
        )
    )
)


def provider_has_certified_capability(
    provider: str,
    capability: ProviderCapability,
) -> bool:
    """Return whether deterministic evidence certifies one provider behavior."""
    return any(
        cell.provider == provider
        and cell.capability is capability
        and cell.result in _CERTIFIED_RESULTS
        for cell in PROVIDER_CERTIFICATION_MATRIX.cells
    )
