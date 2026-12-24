"""Provider model selection, gateway reasoning effort and catalog summaries."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import get_args

from rich.console import Console

from exp.cli.providers.declaration import declare_model
from exp.cli.providers.provider_picker import (
    AvailableModel,
    PreparedEndpoint,
    SetupCancelled,
    SetupSession,
    ask_text,
)
from exp.cli.providers.reasoning import model_reasoning_efforts
from exp.cli.shared.picker import PickerAction, PickerOption, choose_many, choose_one
from exp.common.models import (
    ModelCapabilities,
    ModelRecord,
    PricingSource,
    ProviderModelSelection,
    ProviderSetup,
    ReasoningEffort,
    derive_model_alias,
    served_roles,
)

_MANUAL_MODEL_ROW = "declare-model-manually"
_REASONING_EFFORTS: tuple[ReasoningEffort, ...] = get_args(ReasoningEffort)


@dataclass(frozen=True)
class GatewayModelSelection:
    """One first-run gateway model and its optional reasoning-effort pin.

    Attributes:
        model: Model selected from the available catalog entries.
        reasoning_effort: Requested reasoning level when explicitly selected.
    """

    model: AvailableModel
    reasoning_effort: ReasoningEffort | None = None


def available_models(session: SetupSession) -> tuple[AvailableModel, ...]:
    """List every configurable model, including models declared by hand."""
    return (*session.available, *session.manual)


def _option(item: AvailableModel) -> PickerOption:
    """Present one configurable model as a selectable picker row."""
    return PickerOption(value=item.alias, label=item.label(), detail=item.detail())


def select_models(session: SetupSession, *, console: Console) -> tuple[str, ...] | None:
    """Show the multi-select model screen across every prepared provider.

    Args:
        session: Answers already collected in this setup session.
        console: Terminal used for the screen.

    Returns:
        Selected aliases, or ``None`` when the user asked to change providers.

    Raises:
        SetupCancelled: The user cancelled setup.
    """
    while True:
        available = available_models(session)
        options = [_option(item) for item in available]
        if session.advanced_models:
            options.append(
                PickerOption(
                    value=_MANUAL_MODEL_ROW,
                    label="Advanced: declare another model by hand",
                )
            )
        result = choose_many(
            console,
            title="Models to configure",
            options=options,
            preselected=session.selected,
        )
        if result.action is PickerAction.CANCEL:
            raise SetupCancelled
        if result.action is PickerAction.BACK:
            return None
        if _MANUAL_MODEL_ROW in result.values:
            session.selected = tuple(v for v in result.values if v != _MANUAL_MODEL_ROW)
            declared = declare_model(session, console=console)
            if declared is not None:
                session.manual.append(declared)
                session.selected = (*session.selected, declared.alias)
            continue
        return result.values


def select_gateway_model(
    session: SetupSession,
    *,
    console: Console,
) -> GatewayModelSelection | None:
    """Select one completion model and choose a reasoning effort for gateway setup.

    The gateway has one initial public alias, so it selects one completion model from the same
    provider/model rows used by provider setup. Azure and Bedrock keep their provider model entry
    behind the same model screen because those providers do not expose a safe listing endpoint.

    Args:
        session: Prepared provider endpoints and discovered model rows.
        console: Terminal used for the model and reasoning-effort screens.

    Returns:
        The selected model and effort, or ``None`` when the operator goes back to providers.

    Raises:
        SetupCancelled: The user cancelled setup.
    """
    while True:
        available = tuple(
            item
            for item in available_models(session)
            if item.capabilities is None or item.capabilities.supports_completions is not False
        )
        options = [_option(item) for item in available]
        if session.advanced_models:
            options.append(
                PickerOption(
                    value=_MANUAL_MODEL_ROW,
                    label="Add a provider model",
                    detail="Azure or Bedrock deployment",
                )
            )
        if not options:
            console.print(
                "[yellow]No completion model is available for the selected providers. "
                "Choose another provider.[/yellow]"
            )
            return None
        default = next(
            (alias for alias in session.selected if any(item.alias == alias for item in available)),
            None,
        )
        result = choose_one(
            console,
            title="Model",
            options=options,
            default=default,
        )
        if result.action is PickerAction.CANCEL:
            raise SetupCancelled
        if result.action is PickerAction.BACK:
            return None
        selected = result.values[0]
        if selected == _MANUAL_MODEL_ROW:
            declared = _declare_gateway_model(session, console=console)
            if declared is None:
                continue
            session.manual.append(declared)
            item = declared
        else:
            item = next(item for item in available if item.alias == selected)
        session.selected = (item.alias,)
        effort = _ask_role_reasoning_effort(
            (item,),
            alias=item.alias,
            role_name="model",
            default=(item.capabilities.reasoning_effort if item.capabilities is not None else None),
            console=console,
        )
        if isinstance(effort, _RoleEffortBack):
            continue
        return GatewayModelSelection(model=item, reasoning_effort=effort)


def _declare_gateway_model(
    session: SetupSession,
    *,
    console: Console,
) -> AvailableModel | None:
    """Add one minimally declared provider model for a gateway singleton.

    Args:
        session: Prepared provider endpoints and aliases already used in this session.
        console: Terminal used for the connection and provider-model pickers.

    Returns:
        The declared model, or ``None`` when the operator goes back.

    Raises:
        SetupCancelled: The user cancelled setup.
    """
    connections = [
        PickerOption(
            value=endpoint.connection.name,
            label=endpoint.connection.name,
            detail=endpoint.connection.provider,
        )
        for endpoint in session.endpoints
    ]
    if not connections:
        console.print("[yellow]Prepare a provider connection first.[/yellow]")
        return None
    chosen = choose_one(console, title="Provider connection", options=connections)
    if chosen.action is PickerAction.CANCEL:
        raise SetupCancelled
    if chosen.action is PickerAction.BACK:
        return None
    connection_name = chosen.values[0]
    endpoint = next(
        endpoint for endpoint in session.endpoints if endpoint.connection.name == connection_name
    )
    model = ask_text("Provider model", console=console)
    if not model:
        return None
    taken = frozenset(item.alias for item in available_models(session))
    return AvailableModel(
        alias=derive_model_alias(endpoint.connection.provider, model, taken),
        connection=connection_name,
        provider=endpoint.connection.provider,
        model=model,
        capabilities=ModelCapabilities(),
        pricing_source=PricingSource.UNKNOWN,
        configured=False,
    )


def _parse_reasoning_effort(value: str) -> ReasoningEffort | None:
    """Return the reasoning effort named by a picker value, or ``None`` for no pin."""
    return next((effort for effort in _REASONING_EFFORTS if effort == value), None)


class _RoleEffortBack:
    """Sentinel marking a back navigation from one role effort screen."""


_ROLE_EFFORT_BACK = _RoleEffortBack()


def _ask_role_reasoning_effort(
    chosen: tuple[AvailableModel, ...],
    *,
    alias: str,
    role_name: str,
    default: ReasoningEffort | None,
    console: Console,
) -> ReasoningEffort | None | _RoleEffortBack:
    """Choose the reasoning effort one completion role uses for its just-selected model.

    The screen appears only when the selected model has supported reasoning choices.
    Stale defaults outside that model's contract are never reused.

    Args:
        chosen: Models the user selected.
        alias: Model just assigned to the role.
        role_name: Readable role name shown in the screen title.
        default: Prior role effort accepted with an empty line.
        console: Terminal used for the screen.

    Returns:
        The chosen effort, ``None`` when the model carries no reasoning pin, or the back
        sentinel when the user asked to go back.

    Raises:
        SetupCancelled: The user cancelled setup.
    """
    item = next((entry for entry in chosen if entry.alias == alias), None)
    if item is None or item.capabilities is None:
        return None
    efforts = model_reasoning_efforts(item)
    if not efforts:
        return None
    result = choose_one(
        console,
        title=f"{role_name.capitalize()} effort ({alias})",
        options=[PickerOption(value=effort, label=effort) for effort in efforts],
        default=next(
            (
                effort
                for effort in (default, item.capabilities.reasoning_effort)
                if effort in efforts
            ),
            None,
        ),
    )
    if result.action is PickerAction.CANCEL:
        raise SetupCancelled
    if result.action is PickerAction.BACK:
        return _ROLE_EFFORT_BACK
    return _parse_reasoning_effort(result.values[0])


def build_result(
    chosen: tuple[AvailableModel, ...],
    *,
    endpoints: tuple[PreparedEndpoint, ...],
    known_existing_connections: tuple[str, ...],
    known_existing_aliases: tuple[str, ...],
) -> ProviderSetup:
    """Build the catalog update from confirmed models.

    Args:
        chosen: Models the user selected.
        endpoints: Prepared provider endpoints.
        known_existing_connections: Every connection name in the persisted catalog.
        known_existing_aliases: Every model alias in the persisted catalog.

    Returns:
        The setup to merge into the catalog.
    """
    configured_aliases = set(known_existing_aliases)
    used_connections = {item.connection for item in chosen}
    return ProviderSetup(
        connections=tuple(
            endpoint.connection
            for endpoint in endpoints
            if not endpoint.configured and endpoint.connection.name in used_connections
        ),
        models=tuple(
            model_selection(item) for item in chosen if item.alias not in configured_aliases
        ),
        known_existing_connections=known_existing_connections,
        known_existing_aliases=tuple(sorted(configured_aliases)),
    )


def model_selection(item: AvailableModel) -> ProviderModelSelection:
    """Convert one configurable model into its persisted setup selection."""
    capabilities = item.capabilities
    if capabilities is None:
        raise ValueError(f"new model alias {item.alias!r} needs explicit capabilities")
    return ProviderModelSelection(
        alias=item.alias,
        connection=item.connection,
        model=item.model,
        capabilities=capabilities,
        supported_reasoning_efforts=item.supported_reasoning_efforts,
        discovery=item.published,
    )


def configured_models(
    existing_models: Mapping[str, ModelRecord],
    *,
    connection_providers: Mapping[str, str],
) -> tuple[AvailableModel, ...]:
    """Present already-configured catalog aliases as selectable models.

    Args:
        existing_models: Exact model records keyed by every persisted alias.
        connection_providers: Exact provider kind keyed by every persisted connection name.

    Returns:
        Configurable records for aliases with usable metadata for provider selection.
    """
    records = []
    for alias, model in sorted(existing_models.items()):
        capabilities = model.capabilities
        if capabilities is None or not served_roles(capabilities):
            continue
        records.append(
            AvailableModel(
                alias=alias,
                connection=model.connection,
                provider=connection_providers[model.connection],
                model=model.model,
                capabilities=capabilities,
                pricing_source=PricingSource.CONFIGURED,
                configured=True,
                published=model.discovery,
                supported_reasoning_efforts=(
                    model.supported_reasoning_efforts
                    if model.supported_reasoning_efforts is not None
                    else model.gateway.capabilities.supported_reasoning_efforts
                    if model.gateway is not None
                    and model.gateway.capabilities.declares_reasoning_contract
                    else None
                ),
            )
        )
    return tuple(records)


def render_summary(
    result: ProviderSetup,
    *,
    endpoints: tuple[PreparedEndpoint, ...],
    console: Console,
) -> None:
    """Show the providers and model aliases about to be saved, one compact line each.

    Args:
        result: The setup about to be saved.
        endpoints: Prepared provider endpoints.
        console: Terminal receiving the summary.
    """
    console.print("[bold]Configuration[/bold]")
    for endpoint in endpoints:
        connection = endpoint.connection
        endpoint_text = f"  [dim]({connection.base_url})[/dim]" if connection.base_url else ""
        console.print(f"  [green]\u2713[/green] {connection.provider}{endpoint_text}")
    for model in result.models:
        console.print(f"  {model.alias} ({model.model})", markup=False)
