"""Tests for model capability checks before provider setup."""

from __future__ import annotations

import pytest

from exp.common.models import (
    ModelCapabilities,
)
from exp.runtime.models.preflight import CapabilityRequirement, ModelCapabilityError
from exp.runtime.models.providers.transport import (
    ScriptedJsonTransport,
)
from exp.runtime.models.registry import (
    RuntimeModelCatalog,
)
from exp.runtime.models.registry_test import _catalog


def test_preflight_rejects_capability_before_reading_missing_credentials() -> None:
    """A known unsupported requirement fails locally and cannot trigger a paid request."""
    catalog = RuntimeModelCatalog(
        _catalog(provider="anthropic", capabilities=ModelCapabilities(supports_embeddings=False)),
        environment={},
        transport_factory=ScriptedJsonTransport,
    )

    with pytest.raises(ModelCapabilityError, match="declares no embedding support"):
        catalog.preflight(
            "fixture-model",
            CapabilityRequirement(requires_embeddings=True),
        )


def test_model_capability_snapshot_has_exact_limits_and_stays_permissive_when_absent() -> None:
    """Explicit declarations bound preflight while an undeclared model stays usable."""
    capabilities = ModelCapabilities(
        supports_tools=True,
        context_window_tokens=32_768,
        maximum_output_tokens=16_000,
    )
    catalog = RuntimeModelCatalog(
        _catalog(capabilities=capabilities),
        environment={"FIXTURE_API_KEY": "fixture-key"},
        transport_factory=ScriptedJsonTransport,
    )

    catalog.preflight(
        "fixture-model",
        CapabilityRequirement(
            requires_tools=True,
            minimum_context_window_tokens=32_768,
            minimum_output_tokens=16_000,
        ),
    )
    with pytest.raises(ModelCapabilityError, match="below required 16001"):
        catalog.preflight(
            "fixture-model",
            CapabilityRequirement(minimum_output_tokens=16_001),
        )
    with pytest.raises(ModelCapabilityError, match="below required 32769"):
        catalog.preflight(
            "fixture-model",
            CapabilityRequirement(minimum_context_window_tokens=32_769),
        )

    unknown = RuntimeModelCatalog(
        _catalog(capabilities=None),
        environment={"FIXTURE_API_KEY": "fixture-key"},
        transport_factory=ScriptedJsonTransport,
    )
    assert unknown.snapshot("fixture-model")[1] == ModelCapabilities()
    assert unknown.resolve("fixture-model").embedding_client is not None
    unknown.preflight("fixture-model", CapabilityRequirement(requires_tools=True))
    unknown.preflight(
        "fixture-model",
        CapabilityRequirement(minimum_context_window_tokens=1),
    )

    declared_unsupported = RuntimeModelCatalog(
        _catalog(capabilities=ModelCapabilities(supports_tools=False)),
        environment={"FIXTURE_API_KEY": "fixture-key"},
        transport_factory=ScriptedJsonTransport,
    )
    with pytest.raises(ModelCapabilityError, match="declares no tool call support"):
        declared_unsupported.preflight("fixture-model", CapabilityRequirement(requires_tools=True))
