"""Model selection, role assignment, and summary screen tests."""

from __future__ import annotations

from dataclasses import replace

import pytest

from exp.cli.providers.model_picker import (
    GatewayModelSelection,
    _ask_role_reasoning_effort,
    build_result,
    configured_models,
    declare_model,
    model_selection,
    render_summary,
    select_gateway_model,
    select_models,
)
from exp.cli.providers.provider_picker import (
    AvailableModel,
    PreparedEndpoint,
    SetupCancelled,
    SetupSession,
)
from exp.cli.shared.picker_test import ScriptedConsole
from exp.common.models import (
    BillingSource,
    DiscoveredModel,
    ModelCapabilities,
    ModelRecord,
    PricingSource,
    ProviderConnection,
    resolve_discovered_model,
)

_OPENAI = ProviderConnection(name="openai", provider="openai", api_key_env="OPENAI_API_KEY")


def _endpoint(connection: ProviderConnection = _OPENAI) -> PreparedEndpoint:
    """Build one prepared endpoint whose credential never leaves the session.

    Args:
        connection: Connection the endpoint describes.

    Returns:
        The prepared endpoint with a session-only credential.
    """
    return PreparedEndpoint(connection=connection, api_key="secret-key", configured=False)


def _model(model: str, *, alias: str | None = None, provider: str = "openai") -> AvailableModel:
    """Build one configurable model from maintained provider metadata.

    Args:
        model: Provider-published model ID.
        alias: Explicit alias, defaulting to the model ID.
        provider: Provider kind publishing the model.

    Returns:
        The configurable model as discovery would resolve it.
    """
    resolved = resolve_discovered_model(DiscoveredModel(provider=provider, model=model))
    return AvailableModel(
        alias=alias or model,
        connection="openai",
        provider=provider,
        model=model,
        capabilities=resolved.capabilities,
        pricing_source=resolved.pricing_source,
        configured=False,
    )


_CHAT = _model("gpt-5.6-luna", alias="luna")
_OTHER_CHAT = _model("gpt-5.6-terra", alias="terra")
_EMBEDDER = _model("text-embedding-3-small", alias="embedder")


def _session(*models: AvailableModel, advanced_models: bool = False) -> SetupSession:
    """Build one setup session whose providers are already prepared.

    Args:
        models: Configurable models discovery produced.
        advanced_models: Whether the manual declaration row is offered.

    Returns:
        The session the model screens operate on.
    """
    return SetupSession(
        providers=("openai",),
        advanced_models=advanced_models,
        endpoints=(_endpoint(),),
        available=models,
    )


def test_model_screen_spans_providers_and_reports_roles_and_pricing_source() -> None:
    """One searchable screen lists every provider's models with their verified roles."""
    console = ScriptedConsole("1,3\n\n")
    session = _session(_CHAT, _OTHER_CHAT, _EMBEDDER)

    selected = select_models(session, console=console)

    assert selected == ("luna", "embedder")
    assert "luna openai" in console.output
    assert "embedder openai" in console.output


def test_model_screen_back_navigation_returns_to_provider_selection() -> None:
    """Going back from the model screen reselects providers without cancelling."""
    assert select_models(_session(_CHAT), console=ScriptedConsole("b\n")) is None


def test_effort_picker_rejects_stale_unsupported_default_and_preserves_native_max() -> None:
    """A saved ultra choice cannot survive when the selected deployment does not support it."""
    item = replace(
        _CHAT,
        model="deepseek-v4.1-flash",
        capabilities=ModelCapabilities(supports_reasoning=True, reasoning_effort="high"),
        supported_reasoning_efforts=("none", "low", "high", "max"),
    )
    console = ScriptedConsole("4\n")
    assert (
        _ask_role_reasoning_effort(
            (item,),
            alias=item.alias,
            role_name="world model",
            default="ultra",
            console=console,
        )
        == "max"
    )
    assert "ultra" not in console.output
    assert "minimal" not in console.output
    assert (
        _ask_role_reasoning_effort(
            (item,),
            alias=item.alias,
            role_name="world model",
            default="ultra",
            console=ScriptedConsole("\n"),
        )
        == "high"
    )


def test_model_screen_cancellation_ends_setup() -> None:
    """Cancelling the model screen cancels the whole session."""
    with pytest.raises(SetupCancelled):
        select_models(_session(_CHAT), console=ScriptedConsole("q\n"))


def test_gateway_model_screen_reuses_model_and_effort_picker_defaults() -> None:
    """Gateway model setup selects one shared model row and accepts its effort default."""
    console = ScriptedConsole("1\n\n")

    selected = select_gateway_model(_session(_CHAT), console=console)

    assert selected == GatewayModelSelection(model=_CHAT, reasoning_effort="medium")
    assert "Model effort (luna)" in console.output


def test_gateway_model_screen_keeps_manual_provider_model_inside_model_flow() -> None:
    """Azure and Bedrock deployment names stay inside the shared model-selection screen."""
    azure = ProviderConnection(
        name="azure",
        provider="azure",
        api_key_env="AZURE_OPENAI_API_KEY",
        base_url="https://resource.openai.azure.com",
        api_version="v1",
    )
    bedrock = ProviderConnection(name="bedrock", provider="bedrock", region="us-east-1")
    session = SetupSession(
        providers=("azure", "bedrock"),
        advanced_models=True,
        endpoints=(_endpoint(azure), _endpoint(bedrock)),
    )
    console = ScriptedConsole("1\n1\nmy-deployment\n")

    selected = select_gateway_model(session, console=console)

    assert selected is not None
    assert selected.model.provider == "azure"
    assert selected.model.model == "my-deployment"
    assert "Exact model ID" not in console.output


def test_the_setup_written_from_confirmed_answers_carries_verified_metadata() -> None:
    """The saved setup states exactly the discovered metadata."""
    chosen = (_CHAT, _EMBEDDER)
    result = build_result(
        chosen,
        endpoints=(_endpoint(),),
        known_existing_connections=(),
        known_existing_aliases=(),
    )

    setup = result
    assert [connection.name for connection in setup.connections] == ["openai"]
    assert [model.alias for model in setup.models] == ["luna", "embedder"]
    chat = setup.models[0]
    assert chat.model == "gpt-5.6-luna"
    assert chat.capabilities.supports_tools
    assert chat.capabilities.supports_structured_output
    assert chat.capabilities.context_window_tokens == 1_050_000
    assert chat.capabilities.input_cost_per_million_tokens_usd == 0.2
    assert chat.capabilities.cache_write_cost_per_million_tokens_usd == 0.25


def test_already_configured_models_are_not_written_again() -> None:
    """Rerunning setup avoids duplicating configured catalog entries."""
    configured = AvailableModel(
        alias="luna",
        connection="openai",
        provider="openai",
        model="gpt-5.6-luna",
        capabilities=_CHAT.capabilities,
        pricing_source=PricingSource.CONFIGURED,
        configured=True,
    )
    result = build_result(
        (configured, _EMBEDDER),
        endpoints=(_endpoint(),),
        known_existing_connections=("openai",),
        known_existing_aliases=("luna",),
    )

    assert [model.alias for model in result.models] == ["embedder"]
    assert result.known_existing_aliases == ("luna",)


def test_configured_catalog_entries_become_selectable_rows() -> None:
    """A configured alias with verified metadata is offered beside discovered models."""
    record = ModelRecord(
        billing_source=BillingSource.CUSTOMER_MANAGED,
        connection="openai",
        model="gpt-5.6-luna",
        capabilities=ModelCapabilities(
            supports_completions=True,
            supports_structured_output=True,
            input_cost_per_million_tokens_usd=1.0,
            output_cost_per_million_tokens_usd=6.0,
        ),
    )
    unusable = ModelRecord(
        billing_source=BillingSource.CUSTOMER_MANAGED, connection="openai", model="unknown-model"
    )

    rows = configured_models(
        {"luna": record, "mystery": unusable},
        connection_providers={"openai": "openai"},
    )

    assert record.capabilities is not None
    assert unusable.capabilities is None
    assert [row.alias for row in rows] == ["luna"]
    assert rows[0].configured
    assert rows[0].provider == "openai"


def test_manual_declaration_stays_behind_the_advanced_row() -> None:
    """A hand-declared model is only reachable from the explicit advanced row."""
    session = _session(_CHAT, advanced_models=True)
    console = ScriptedConsole("2\n\n1\nprivate-model\ny\nn\ny\ny\nn\nn\n2\n6\n0.5\n0.75\n\n\n")

    selected = select_models(session, console=console)

    assert selected is not None
    assert selected == ("private-model",)
    declared = session.manual[0]
    assert declared.alias == "private-model"
    assert declared.pricing_source is PricingSource.CONFIGURED
    assert declared.capabilities is not None
    assert declared.capabilities.supports_tools
    assert declared.capabilities.input_cost_per_million_tokens_usd == 2.0
    assert declared.capabilities.reasoning_effort is None


def test_manual_declaration_requires_a_prepared_connection() -> None:
    """Declaring a model by hand still needs a prepared provider connection."""
    console = ScriptedConsole("")

    assert declare_model(SetupSession(), console=console) is None
    assert "Prepare a provider connection first." in console.output


def test_summary_states_providers_and_models_without_credential_details() -> None:
    """One summary shows compact provider and model lines and never names credentials."""
    console = ScriptedConsole("")
    chosen = (_CHAT, _EMBEDDER)
    result = build_result(
        chosen,
        endpoints=(_endpoint(),),
        known_existing_connections=(),
        known_existing_aliases=(),
    )
    render_summary(result, endpoints=(_endpoint(),), console=console)

    printed = console.output
    assert "Configuration" in printed
    assert "openai" in printed
    assert "OPENAI_API_KEY" not in printed
    assert "luna" in printed and "embedder" in printed
    assert "secret-key" not in printed


def test_summary_lists_every_prepared_provider_by_name() -> None:
    """Every prepared connection is shown by provider name, with no credential wording."""
    console = ScriptedConsole("")
    bedrock = ProviderConnection(name="bedrock", provider="bedrock", region="us-east-1")
    chosen = (_CHAT, _EMBEDDER)
    result = build_result(
        chosen,
        endpoints=(_endpoint(), _endpoint(bedrock)),
        known_existing_connections=(),
        known_existing_aliases=(),
    )
    render_summary(
        result,
        endpoints=(_endpoint(), _endpoint(bedrock)),
        console=console,
    )

    assert "bedrock" in console.output
    assert "AWS credential chain" not in console.output


def test_a_connection_only_used_by_unselected_models_is_not_written() -> None:
    """Only connections behind selected models reach the catalog."""
    other = ProviderConnection(
        name="anthropic", provider="anthropic", api_key_env="ANTHROPIC_API_KEY"
    )
    chosen = (_CHAT, _EMBEDDER)
    result = build_result(
        chosen,
        endpoints=(_endpoint(), _endpoint(other)),
        known_existing_connections=(),
        known_existing_aliases=(),
    )

    assert [connection.name for connection in result.connections] == ["openai"]


def test_selected_models_keep_published_denials_in_the_catalog_record() -> None:
    """Saving a selected model retains explicit false flags for the next setup session."""
    item = replace(
        _CHAT,
        published=DiscoveredModel(
            provider=_CHAT.provider,
            model=_CHAT.model,
            supports_structured_output=False,
        ),
    )

    record = model_selection(item).catalog_record()

    assert record.discovery == item.published
    with pytest.raises(ValueError, match="same provider model"):
        ModelRecord.model_validate({**record.model_dump(), "model": "different-model"})


def test_duplicate_provider_model_names_receive_distinct_aliases() -> None:
    """Two providers publishing the same model ID still yield distinct saved aliases."""
    first = _model("gpt-5.6-luna", alias="gpt-5-6-luna")
    second = _model("gpt-5.6-luna", alias="gpt-5-6-luna-2", provider="openrouter")
    console = ScriptedConsole("1,2\n\n")

    selected = select_models(_session(first, second), console=console)

    assert selected == ("gpt-5-6-luna", "gpt-5-6-luna-2")
