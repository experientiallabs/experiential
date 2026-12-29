"""Validation of secret references and tenant records."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from exp.runtime.gateway import (
    OpaqueSecretReference,
    OpaqueSecretScheme,
    OrganizationRecord,
    ProviderConnectionRevision,
)


def test_domain_models_reject_ambiguous_secret_and_tenant_state() -> None:
    """Platform records require opaque references and tenant-owned identifiers."""
    reference = OpaqueSecretReference(
        scheme=OpaqueSecretScheme.ENVIRONMENT,
        reference="OPENAI_API_KEY",
    )
    revision = ProviderConnectionRevision(
        organization_id="org-one",
        connection_id="openai",
        revision_id="connection-revision-one",
        revision_number=1,
        provider="openai",
        secret_reference=reference,
        connection_sha256="a" * 64,
        created_at=datetime(2026, 8, 19, tzinfo=UTC),
    )
    organization = OrganizationRecord(
        organization_id="org-one",
        slug="one",
        display_name="One",
        active=True,
        created_at=datetime(2026, 8, 19, tzinfo=UTC),
        updated_at=datetime(2026, 8, 19, tzinfo=UTC),
    )

    assert revision.secret_reference is not None
    assert revision.secret_reference.reference == "OPENAI_API_KEY"
    assert organization.organization_id == revision.organization_id
    assert "OPENAI_API_KEY" in revision.model_dump_json()
    with pytest.raises(ValidationError):
        OpaqueSecretReference(scheme=OpaqueSecretScheme.ENVIRONMENT, reference="")


@pytest.mark.parametrize(
    "raw_value",
    [
        "exp_vk_0123456789ab_raw-secret",
        "sk-abcdefghijklmnopqrstuvwxyz",
        "SK-ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "vault/path\ninjected",
        "vault/path\x7f",
    ],
)
def test_opaque_secret_reference_rejects_raw_key_material(raw_value: str) -> None:
    """Opaque locators reject recognizable keys and control characters."""
    with pytest.raises(ValidationError):
        OpaqueSecretReference(
            scheme=OpaqueSecretScheme.EXTERNAL_STORE,
            reference=raw_value,
        )


def test_opaque_secret_reference_requires_scheme_specific_locator_syntax() -> None:
    """Each secret source accepts identifiers, not arbitrary credential strings."""
    assert (
        OpaqueSecretReference(
            scheme=OpaqueSecretScheme.EXTERNAL_STORE,
            reference="vault://team/openai",
        ).reference
        == "vault://team/openai"
    )
    assert (
        OpaqueSecretReference(
            scheme=OpaqueSecretScheme.PROVIDER_MANAGED,
            reference="aws-default-chain",
        ).reference
        == "aws-default-chain"
    )
    with pytest.raises(ValidationError, match="environment"):
        OpaqueSecretReference(
            scheme=OpaqueSecretScheme.ENVIRONMENT,
            reference="actual-secret-value",
        )
    with pytest.raises(ValidationError, match="locator URI"):
        OpaqueSecretReference(
            scheme=OpaqueSecretScheme.EXTERNAL_STORE,
            reference="actual-secret-value",
        )
