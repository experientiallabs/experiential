"""Tests for reusing compatible provider connections during interactive setup."""

from __future__ import annotations

from typing import Literal

import pytest

from exp.cli.providers import provider_picker
from exp.cli.providers.provider_picker_test import _LUNA, _FakeLister, _prepare
from exp.cli.shared.picker_test import ScriptedConsole
from exp.common.models import (
    DiscoveredModel,
    ProviderConnection,
)


def test_an_identical_configured_connection_is_reused_instead_of_duplicated() -> None:
    """Rerunning setup for a configured provider reuses that connection unchanged."""
    console = ScriptedConsole("")
    lister = _FakeLister({"openai": [(_LUNA,)]})
    existing = (
        ProviderConnection(name="primary", provider="openai", api_key_env="OPENAI_API_KEY"),
    )

    prepared = _prepare(
        console,
        providers=("openai",),
        lister=lister,
        environment={"OPENAI_API_KEY": "a"},
        existing_connections=existing,
    )

    assert prepared is not None
    endpoints, models = prepared
    assert endpoints[0].connection.name == "primary"
    assert endpoints[0].configured
    assert models[0].connection == "primary"
    assert "stored credential" not in console.output


def test_openai_compatible_reuses_a_configured_custom_env_name() -> None:
    """An existing compatible connection keeps its configured override name."""
    console = ScriptedConsole("https://models.example.test/v1\n")
    lister = _FakeLister(
        {
            "openai-compatible": [
                (
                    DiscoveredModel(
                        provider="openai-compatible",
                        model="internal-chat",
                        supports_completions=True,
                        supports_structured_output=True,
                        input_cost_per_million_tokens_usd=1.0,
                        output_cost_per_million_tokens_usd=2.0,
                    ),
                )
            ]
        }
    )
    existing = (
        ProviderConnection(
            name="acme",
            provider="openai-compatible",
            api_key_env="INTERNAL_API_KEY",
            base_url="https://models.example.test/v1",
        ),
    )

    prepared = _prepare(
        console,
        providers=("openai-compatible",),
        lister=lister,
        environment={"INTERNAL_API_KEY": "compat-secret"},
        existing_connections=existing,
    )

    assert prepared is not None
    endpoints, models = prepared
    assert endpoints[0].connection.name == "acme"
    assert endpoints[0].configured
    assert endpoints[0].connection.api_key_env == "INTERNAL_API_KEY"
    assert lister.requests[0].api_key == "compat-secret"
    assert models[0].connection == "acme"


def test_openai_compatible_does_not_reuse_when_multiple_accounts_share_an_endpoint() -> None:
    """Two compatible connections on one host stay distinct instead of reusing the first."""
    console = ScriptedConsole("https://models.example.test/v1\n")
    lister = _FakeLister(
        {
            "openai-compatible": [
                (
                    DiscoveredModel(
                        provider="openai-compatible",
                        model="internal-chat",
                        supports_completions=True,
                        supports_structured_output=True,
                        input_cost_per_million_tokens_usd=1.0,
                        output_cost_per_million_tokens_usd=2.0,
                    ),
                )
            ]
        }
    )
    existing = (
        ProviderConnection(
            name="acme",
            provider="openai-compatible",
            api_key_env="ACME_API_KEY",
            base_url="https://models.example.test/v1",
        ),
        ProviderConnection(
            name="acme-work",
            provider="openai-compatible",
            api_key_env="ACME_WORK_API_KEY",
            base_url="https://models.example.test/v1",
        ),
    )

    prepared = _prepare(
        console,
        providers=("openai-compatible",),
        lister=lister,
        environment={"OPENAI_COMPATIBLE_API_KEY": "compat-secret"},
        existing_connections=existing,
    )

    assert prepared is not None
    endpoints, models = prepared
    assert endpoints[0].connection.name == "openai-compatible"
    assert not endpoints[0].configured
    assert endpoints[0].connection.api_key_env == "OPENAI_COMPATIBLE_API_KEY"
    assert models[0].connection == "openai-compatible"


@pytest.mark.parametrize(
    ("configured_base_url", "configured_surface", "collected_base_url", "collected_surface"),
    [
        (
            "https://resource.openai.azure.com",
            None,
            "https://resource.openai.azure.com/",
            "openai_deployments",
        ),
        (
            "https://resource.services.ai.azure.com",
            "model_inference",
            "https://resource.services.ai.azure.com/MODELS",
            "model_inference",
        ),
    ],
)
def test_azure_reuses_identity_equivalent_connection_spellings(
    configured_base_url: str,
    configured_surface: Literal["openai_deployments", "model_inference"] | None,
    collected_base_url: str,
    collected_surface: Literal["openai_deployments", "model_inference"],
) -> None:
    """Setup reuses one credential locator across equivalent Azure endpoint spellings."""
    existing = ProviderConnection(
        name="azure-existing",
        provider="azure",
        api_key_env="AZURE_EXISTING_KEY",
        base_url=configured_base_url,
        api_version=("2024-05-01-preview" if collected_surface == "model_inference" else "v1"),
        azure_api_surface=configured_surface,
    )

    reused = provider_picker._reused_connection(
        (existing,),
        provider="azure",
        api_key_env="AZURE_EXISTING_KEY",
        base_url=collected_base_url,
        api_version=existing.api_version,
        azure_api_surface=collected_surface,
        region=None,
    )

    assert reused == existing


def test_bedrock_reuses_the_sole_explicit_pair_when_auth_is_not_reentered() -> None:
    """Rerunning setup keeps one existing explicit pair instead of adding ambient auth."""
    existing = (
        ProviderConnection(
            name="bedrock-production",
            provider="bedrock",
            api_key_env="AWS_SECRET_ACCESS_KEY",
            aws_access_key_id_env="AWS_ACCESS_KEY_ID",
            bedrock_auth_mode="access_key_pair",
            region="us-west-2",
        ),
    )
    prepared = _prepare(
        ScriptedConsole("us-west-2\n"),
        providers=("bedrock",),
        lister=_FakeLister({}),
        environment={},
        existing_connections=existing,
    )

    assert prepared is not None
    endpoints, _models = prepared
    assert endpoints[0].configured
    assert endpoints[0].connection == existing[0]


def test_bedrock_reuses_a_legacy_explicit_pair_without_a_stored_mode() -> None:
    """Legacy pair metadata compares as the canonical access-key-pair auth mode."""
    existing = (
        ProviderConnection(
            name="bedrock-production",
            provider="bedrock",
            api_key_env="AWS_SECRET_ACCESS_KEY",
            aws_access_key_id_env="AWS_ACCESS_KEY_ID",
            region="us-west-2",
        ),
    )
    prepared = _prepare(
        ScriptedConsole("us-west-2\n"),
        providers=("bedrock",),
        lister=_FakeLister({}),
        environment={
            "AWS_ACCESS_KEY_ID": "access-id",
            "AWS_SECRET_ACCESS_KEY": "secret-value",
        },
        existing_connections=existing,
    )

    assert prepared is not None
    endpoints, _models = prepared
    assert endpoints[0].configured
    assert endpoints[0].connection == existing[0]


def test_bedrock_sts_intent_never_reuses_an_explicit_pair() -> None:
    """A session token keeps setup on ambient auth instead of truncating STS."""
    existing = (
        ProviderConnection(
            name="bedrock-production",
            provider="bedrock",
            api_key_env="AWS_SECRET_ACCESS_KEY",
            aws_access_key_id_env="AWS_ACCESS_KEY_ID",
            bedrock_auth_mode="access_key_pair",
            region="us-west-2",
        ),
    )
    prepared = _prepare(
        ScriptedConsole("us-west-2\n"),
        providers=("bedrock",),
        lister=_FakeLister({}),
        environment={
            "AWS_ACCESS_KEY_ID": "temporary-access-id",
            "AWS_SECRET_ACCESS_KEY": "temporary-secret",
            "AWS_SESSION_TOKEN": "temporary-session-token",
        },
        existing_connections=existing,
    )

    assert prepared is not None
    endpoints, _models = prepared
    assert not endpoints[0].configured
    assert endpoints[0].connection == ProviderConnection(
        name="bedrock",
        provider="bedrock",
        region="us-west-2",
    )
