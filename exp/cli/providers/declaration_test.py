"""Operator declaration tests for identity-only OpenAI-compatible models."""

from __future__ import annotations

from exp.cli.providers.declaration import (
    declare_role_metadata,
)
from exp.cli.providers.provider_picker import UNKNOWN_METADATA_LABEL, AvailableModel
from exp.cli.shared.picker_test import ScriptedConsole
from exp.common.models import (
    DiscoveredModel,
    ModelCapabilities,
    PricingSource,
    SetupRole,
    serves_role,
)


def _identity(
    model: str = "hosted-chat",
    *,
    published: DiscoveredModel | None = None,
    capabilities: ModelCapabilities | None = None,
    pricing_source: PricingSource = PricingSource.UNKNOWN,
) -> AvailableModel:
    """Build one OpenAI-compatible identity offered for role assignment.

    Args:
        model: Provider-side model ID.
        published: Optional listing metadata to confirm.
        capabilities: Optional capabilities already attached to the row.
        pricing_source: Provenance of any attached prices.

    Returns:
        A selectable setup row.
    """
    return AvailableModel(
        alias=model,
        connection="hosted",
        provider="openai-compatible",
        model=model,
        capabilities=capabilities,
        pricing_source=pricing_source,
        configured=False,
        published=published,
    )


def test_identity_only_rows_are_labeled_unknown_and_declarable() -> None:
    """An identity without proven metadata stays selectable and unnamed as capable."""
    item = _identity()

    assert item.detail() == f"openai-compatible, {UNKNOWN_METADATA_LABEL}"


def test_completion_declaration_asks_only_completion_prices() -> None:
    """Completion setup persists completion prices without inventing advanced fields."""
    console = ScriptedConsole("\n1.5\n2.5\n0\n0\n")

    declared = declare_role_metadata(_identity(), SetupRole.COMPLETION, console=console)

    assert declared is not None
    assert declared.pricing_source is PricingSource.CONFIGURED
    capabilities = declared.capabilities
    assert capabilities is not None
    assert capabilities.supports_completions is True
    assert capabilities.input_cost_per_million_tokens_usd == 1.5
    assert capabilities.output_cost_per_million_tokens_usd == 2.5
    assert capabilities.cached_input_cost_per_million_tokens_usd == 0
    assert capabilities.cache_write_cost_per_million_tokens_usd == 0
    assert capabilities.supports_tools is None
    assert capabilities.supports_structured_output is False
    assert capabilities.context_window_tokens is None
    assert capabilities.maximum_output_tokens is None
    assert serves_role(capabilities, SetupRole.COMPLETION)
    assert "Supports tools" not in console.output
    assert "Context window" not in console.output


def test_embedder_declaration_asks_only_embedding_support_and_input_price() -> None:
    """Embedder setup does not invent completion support or cache prices."""
    console = ScriptedConsole("\n0.02\n")

    declared = declare_role_metadata(_identity("hosted-embed"), SetupRole.EMBEDDER, console=console)

    assert declared is not None
    assert declared.capabilities is not None
    assert declared.capabilities.supports_embeddings is True
    assert declared.capabilities.supports_completions is None
    assert declared.capabilities.input_cost_per_million_tokens_usd == 0.02
    assert declared.capabilities.output_cost_per_million_tokens_usd is None
    assert serves_role(declared.capabilities, SetupRole.EMBEDDER)


def test_published_metadata_needs_no_capability_or_price_question() -> None:
    """Known metadata is reused directly without redundant prompts or price changes."""
    published = DiscoveredModel(
        provider="openai-compatible",
        model="hosted-chat",
        supports_completions=True,
        input_cost_per_million_tokens_usd=1.0,
        output_cost_per_million_tokens_usd=2.0,
        cached_input_cost_per_million_tokens_usd=0.1,
        cache_write_cost_per_million_tokens_usd=0.2,
    )
    console = ScriptedConsole("")

    declared = declare_role_metadata(
        _identity(published=published),
        SetupRole.COMPLETION,
        console=console,
    )

    assert declared is not None
    assert declared.capabilities is not None
    assert declared.capabilities.input_cost_per_million_tokens_usd == 1.0
    assert declared.capabilities.output_cost_per_million_tokens_usd == 2.0
    assert declared.capabilities.cached_input_cost_per_million_tokens_usd == 0.1
    assert declared.capabilities.cache_write_cost_per_million_tokens_usd == 0.2
    assert "Supports chat completions?" not in console.output
    assert "Use published" not in console.output


def test_partial_catalog_metadata_only_asks_for_missing_prices() -> None:
    """A missing price does not cause known chat, tools, reasoning, or limits to be lost."""
    published = DiscoveredModel(
        provider="openai-compatible",
        model="hosted-chat",
        supports_completions=True,
        supports_tools=True,
        supports_reasoning=True,
        reasoning_effort="high",
        context_window_tokens=128000,
        maximum_output_tokens=16000,
        input_cost_per_million_tokens_usd=1.0,
        output_cost_per_million_tokens_usd=2.0,
    )
    console = ScriptedConsole("0.1\n0.2\n")

    declared = declare_role_metadata(
        _identity(published=published), SetupRole.COMPLETION, console=console
    )

    assert declared is not None and declared.capabilities is not None
    assert declared.capabilities.supports_tools is True
    assert declared.capabilities.reasoning_effort == "high"
    assert declared.capabilities.context_window_tokens == 128000
    assert declared.capabilities.cached_input_cost_per_million_tokens_usd == 0.1
    assert "Supports chat completions?" not in console.output
    assert "Context window tokens" not in console.output


def test_catalog_denial_is_not_overridden_by_a_default_yes_prompt() -> None:
    """Selecting an embedding-only model cannot invent chat support with Enter."""
    console = ScriptedConsole("")
    item = _identity(
        published=DiscoveredModel(
            provider="openai-compatible", model="hosted-embed", supports_completions=False
        )
    )

    assert declare_role_metadata(item, SetupRole.COMPLETION, console=console) is None
    assert "does not support chat completions" in console.output
    assert "[y/n]" not in console.output


def test_declining_a_required_capability_keeps_the_model_unassigned() -> None:
    """Refusing a required protocol feature does not fabricate a passing declaration."""
    console = ScriptedConsole("n\n")

    declared = declare_role_metadata(_identity(), SetupRole.COMPLETION, console=console)

    assert declared is None
    assert "requires supports chat completions" in console.output.casefold()
