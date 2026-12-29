"""Interactive or JSON provider and model setup with one atomic catalog write."""

from __future__ import annotations

import os
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from pathlib import Path

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.prompt import Confirm

from exp.cli.providers.declaration import declare_role_metadata
from exp.cli.providers.model_picker import (
    available_models,
    build_result,
    configured_models,
    model_selection,
    render_summary,
    select_models,
)
from exp.cli.providers.provider_picker import (
    AvailableModel,
    SetupCancelled,
    SetupSession,
    explicit_provider_selection,
    prepare_providers,
    resolve_setup_providers,
    select_providers,
)
from exp.common.models import (
    ModelCatalog,
    ModelRecord,
    ProviderConnection,
    ProviderModelSelection,
    ProviderSetup,
    SetupRole,
    catalog_state_sha256,
    configure_provider_catalog,
    load_model_catalog,
)
from exp.common.models.setup import SETUP_PROVIDERS
from exp.runtime.models.providers import HttpProviderModelLister, ProviderModelLister


@dataclass(frozen=True)
class ProviderSetupOptions:
    """Provider names and structured catalog entries for setup.

    Attributes:
        providers: Providers explicitly selected for setup. Empty by default.
        connection_json: Explicit provider connection declarations as JSON. Empty by default.
        model_json: Explicit model declarations as JSON. Empty by default.
    """

    providers: tuple[str, ...] = ()
    connection_json: tuple[str, ...] = ()
    model_json: tuple[str, ...] = ()


def run_provider_setup(
    root: Path,
    options: ProviderSetupOptions,
    *,
    non_interactive: bool,
    replace: bool,
    console: Console,
    lister: ProviderModelLister | None = None,
) -> ModelCatalog:
    """Collect a complete catalog update before one conflict-checked atomic write.

    Args:
        root: Local ``.exp`` root.
        options: Structured connection and model inputs.
        non_interactive: Whether absent values must be reported instead of prompted.
        replace: Whether conflicting collected entries may replace unprotected catalog state.
        console: Rich console used for prompts, summaries, and guidance.
        lister: Provider listing seam, injected by tests so no live request is made.

    Returns:
        The complete catalog committed after final confirmation.

    Raises:
        typer.BadParameter: Structured input is invalid or incomplete.
        typer.Abort: Interactive collection is cancelled or reaches EOF.
    """
    path = root / "models.toml"
    starting_digest = catalog_state_sha256(path)
    existing = load_model_catalog(path) if path.exists() else None
    try:
        explicit_providers = resolve_setup_providers(options.providers)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None
    if non_interactive:
        try:
            setup = _noninteractive_setup(options, existing=existing)
        except (EOFError, KeyboardInterrupt):
            raise typer.Abort() from None
        return configure_provider_catalog(
            path,
            setup,
            replace=replace,
            expected_state_sha256=starting_digest,
        )
    result = _interactive_setup(
        existing_connections=existing_setup_connections(existing),
        existing_connection_providers=_existing_connection_providers(existing),
        existing_catalog_models={} if existing is None else existing.models,
        explicit_providers=explicit_providers,
        console=console,
        lister=lister if lister is not None else HttpProviderModelLister(),
        environment=os.environ,
    )
    if result is None:
        raise typer.Abort()
    return configure_provider_catalog(
        path, result, replace=replace, expected_state_sha256=starting_digest
    )


def _interactive_setup(
    *,
    existing_connections: tuple[ProviderConnection, ...],
    existing_connection_providers: Mapping[str, str],
    existing_catalog_models: Mapping[str, ModelRecord],
    explicit_providers: tuple[str, ...],
    console: Console,
    lister: ProviderModelLister,
    environment: MutableMapping[str, str],
) -> ProviderSetup | None:
    """Collect one complete catalog update from the provider and model picker.

    Args:
        existing_connections: Secret-free connections already configured in the catalog.
        existing_connection_providers: Exact provider kind for every persisted connection.
        existing_catalog_models: Exact record for every persisted model alias.
        explicit_providers: Validated ``--provider`` values that skip the opening list once.
        console: Terminal used for every screen.
        lister: Provider listing seam, injected by tests so no live request is made.
        environment: Process environment consulted and updated for pasted credentials.

    Returns:
        The confirmed setup, or ``None`` when the user cancelled or declined to save.
    """
    configured = configured_models(
        existing_catalog_models,
        connection_providers=existing_connection_providers,
    )
    session = SetupSession()
    skip_opening_list = bool(explicit_providers)
    if explicit_providers:
        session.providers, session.advanced_models = explicit_provider_selection(explicit_providers)
    try:
        while True:
            if skip_opening_list:
                skip_opening_list = False
            else:
                selection = select_providers(
                    session,
                    console=console,
                    environment=environment,
                    configured=bool(configured),
                )
                if selection is None:
                    return None
                session.providers, session.advanced_models = selection
            discovered: tuple[AvailableModel, ...] = ()
            session.endpoints = ()
            if session.providers:
                prepared = prepare_providers(
                    session,
                    existing_connections=existing_connections,
                    existing_aliases=tuple(sorted(existing_catalog_models)),
                    configured=configured,
                    console=console,
                    lister=lister,
                    environment=environment,
                )
                if prepared is None:
                    continue
                session.endpoints, discovered = prepared
            session.available = (*configured, *discovered)
            result = _collect_models(
                session,
                known_existing_connections=tuple(sorted(existing_connection_providers)),
                known_existing_aliases=tuple(sorted(existing_catalog_models)),
                console=console,
            )
            if result is not None:
                return result
    except SetupCancelled:
        console.print("Setup cancelled. Nothing was written.")
        return None


def _collect_models(
    session: SetupSession,
    *,
    known_existing_connections: tuple[str, ...],
    known_existing_aliases: tuple[str, ...],
    console: Console,
) -> ProviderSetup | None:
    """Select models and confirm the provider configuration.

    Args:
        session: Answers already collected in this setup session.
        known_existing_connections: Every connection name in the persisted catalog.
        known_existing_aliases: Every model alias in the persisted catalog.
        console: Terminal used for every screen.

    Returns:
        The confirmed result, or ``None`` when the user asked to change providers.

    Raises:
        SetupCancelled: The user cancelled setup or declined to save.
    """
    while True:
        selected = select_models(session, console=console)
        if selected is None:
            return None
        session.selected = selected
        pool = tuple(item for item in available_models(session) if item.alias in selected)
        chosen = _complete_selected_metadata(pool, console=console)
        if chosen is None:
            continue
        result = build_result(
            chosen,
            endpoints=session.endpoints,
            known_existing_connections=known_existing_connections,
            known_existing_aliases=known_existing_aliases,
        )
        render_summary(result, endpoints=session.endpoints, console=console)
        if not Confirm.ask("Save this configuration?", default=True, console=console):
            raise SetupCancelled
        return result


def _complete_selected_metadata(
    chosen: tuple[AvailableModel, ...], *, console: Console
) -> tuple[AvailableModel, ...] | None:
    """Collect missing capabilities and prices for selected new aliases."""
    complete = []
    for item in chosen:
        if not item.configured:
            try:
                model_selection(item)
            except ValueError:
                role = (
                    SetupRole.EMBEDDER
                    if (item.capabilities is not None and item.capabilities.supports_embeddings)
                    or (item.published is not None and item.published.supports_embeddings is True)
                    else SetupRole.COMPLETION
                )
                declared = declare_role_metadata(item, role, console=console)
                if declared is None:
                    return None
                item = declared
        complete.append(item)
    return tuple(complete)


def _noninteractive_setup(
    options: ProviderSetupOptions,
    *,
    existing: ModelCatalog | None,
) -> ProviderSetup:
    """Parse repeatable JSON objects and list every missing automation input.

    Args:
        options: Structured connection and model arguments.
        existing: Existing catalog whose compatible entries remain available.

    Returns:
        Complete validated setup ready for atomic catalog merge.

    Raises:
        typer.BadParameter: Any JSON record is invalid or required input is missing.
    """
    connections: list[ProviderConnection] = []
    models: list[ProviderModelSelection] = []
    errors: list[str] = []
    for position, payload in enumerate(options.connection_json, start=1):
        try:
            connections.append(ProviderConnection.model_validate_json(payload))
        except ValidationError as exc:
            errors.append(f"--connection-json #{position}: {exc.errors()[0]['msg']}")
    for position, payload in enumerate(options.model_json, start=1):
        try:
            models.append(ProviderModelSelection.model_validate_json(payload))
        except ValidationError as exc:
            errors.append(f"--model-json #{position}: {exc.errors()[0]['msg']}")
    existing_connection_names = tuple(sorted(_existing_connection_providers(existing)))
    existing_model_aliases = _existing_model_aliases(existing)
    available_connections = (*existing_connection_names, *(item.name for item in connections))
    available_models = (*existing_model_aliases, *(item.alias for item in models))
    missing = []
    if not available_connections:
        missing.append("at least one --connection-json")
    if not available_models:
        missing.append("at least one --model-json")
    if errors or missing:
        details = (*errors, *(f"missing {item}" for item in missing))
        raise typer.BadParameter(
            "noninteractive provider setup is incomplete: " + "; ".join(details)
        )
    return ProviderSetup(
        connections=_deduplicate_connections(connections),
        models=_deduplicate_models(models),
        known_existing_connections=existing_connection_names,
        known_existing_aliases=existing_model_aliases,
    )


def existing_setup_connections(existing: ModelCatalog | None) -> tuple[ProviderConnection, ...]:
    """Convert supported existing catalog connections into setup input records.

    Args:
        existing: Existing catalog, or ``None`` on first setup.

    Returns:
        Compatible secret-free connection records in deterministic order.
    """
    if existing is None:
        return ()
    return tuple(
        ProviderConnection(
            name=name,
            provider=connection.provider,
            api_key_env=connection.api_key_env,
            base_url=connection.base_url,
            api_version=connection.api_version,
            azure_api_surface=connection.azure_api_surface,
            region=connection.region,
            aws_access_key_id_env=connection.aws_access_key_id_env,
            bedrock_auth_mode=connection.bedrock_auth_mode,
            trusted_custom_origin=connection.trusted_custom_origin,
        )
        for name, connection in sorted(existing.connections.items())
        if connection.provider in SETUP_PROVIDERS
        and (connection.provider == "bedrock" or connection.api_key_env is not None)
    )


def _existing_model_aliases(existing: ModelCatalog | None) -> tuple[str, ...]:
    """Return every persisted model alias in deterministic order.

    Args:
        existing: Existing catalog, or ``None`` on first setup.

    Returns:
        Every exact alias already owned by the catalog.
    """
    if existing is None:
        return ()
    return tuple(sorted(existing.models))


def _existing_connection_providers(existing: ModelCatalog | None) -> dict[str, str]:
    """Return every persisted connection name and its exact provider kind.

    Args:
        existing: Existing catalog, or ``None`` on first setup.

    Returns:
        Provider kinds keyed by connection name in deterministic order.
    """
    if existing is None:
        return {}
    return {name: connection.provider for name, connection in sorted(existing.connections.items())}


def _deduplicate_connections(
    connections: list[ProviderConnection],
) -> tuple[ProviderConnection, ...]:
    """Keep one equal record per name and reject ambiguous collected duplicates.

    Args:
        connections: Collected provider connection records.

    Returns:
        Unique records sorted by connection name.

    Raises:
        typer.BadParameter: One name maps to unequal records.
    """
    by_name: dict[str, ProviderConnection] = {}
    for connection in connections:
        prior = by_name.get(connection.name)
        if prior is not None and prior != connection:
            raise typer.BadParameter(f"connection {connection.name!r} was supplied more than once")
        by_name[connection.name] = connection
    return tuple(by_name[name] for name in sorted(by_name))


def _deduplicate_models(
    models: list[ProviderModelSelection],
) -> tuple[ProviderModelSelection, ...]:
    """Keep one equal record per alias and reject ambiguous collected duplicates.

    Args:
        models: Collected explicit model selections.

    Returns:
        Unique records sorted by alias.

    Raises:
        typer.BadParameter: One alias maps to unequal records.
    """
    by_alias: dict[str, ProviderModelSelection] = {}
    for model in models:
        prior = by_alias.get(model.alias)
        if prior is not None and prior != model:
            raise typer.BadParameter(f"model alias {model.alias!r} was supplied more than once")
        by_alias[model.alias] = model
    return tuple(by_alias[alias] for alias in sorted(by_alias))
