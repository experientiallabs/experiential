"""Resolve pinned direct aliases from a local Experiential gateway without credentials."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from pathlib import Path

from exp.common.models.catalog_prices import GatewayLongContextTier, GatewayTokenPrices
from exp.common.models.gateway_catalog import (
    ExactModelDeployment,
    read_pinned_normalized_snapshot,
)
from exp.common.models.token_cost import schedule_prices_complete
from exp.common.sqlite.connection import read_database_snapshot
from exp.runtime.gateway.decisions_contracts import DecisionRequest, NoulQuestion
from exp.runtime.gateway.management import GatewayManagement
from exp.runtime.gateway.management_views import GatewayAliasView
from exp.runtime.models.gateway import GatewayModel, GatewaySettings, ModelKind


class _ReadOnlyAliases(GatewayManagement):
    """Use the management alias projection without creating host locks or WAL sidecars."""

    def _rows(
        self, query: str, parameters: tuple[str, ...] | None = None
    ) -> tuple[sqlite3.Row, ...]:
        """Read committed alias metadata in a plan-only transaction."""
        with read_database_snapshot(self.database_path) as connection:
            values = (self.organization_id,) if parameters is None else parameters
            return tuple(connection.execute(query, values))


def _input_rate(prices: GatewayTokenPrices, context: int) -> float:
    """Bound ordinary, cache and applicable long-context input charges."""
    cards: list[GatewayTokenPrices | GatewayLongContextTier] = [prices]
    if prices.long_context and prices.long_context.input_threshold_tokens <= context:
        if prices.long_context.input_nano_usd_per_million_tokens is None:
            raise ValueError("Configure long-context input pricing or pin an upper bound.")
        cards.append(prices.long_context)
    inputs = max(
        rate
        for card in cards
        for rate in (
            card.input_nano_usd_per_million_tokens,
            card.cached_input_nano_usd_per_million_tokens,
            card.cache_creation_input_nano_usd_per_million_tokens,
            card.cache_creation_1h_input_nano_usd_per_million_tokens,
            card.cache_creation_12h_input_nano_usd_per_million_tokens,
        )
        if rate is not None
    )
    return inputs / 1e9


def _text_rates(prices: GatewayTokenPrices, context: int) -> tuple[float, float]:
    """Require complete ordinary tariffs and include higher long-context input/output rates."""
    if not schedule_prices_complete(prices, maximum_input_tokens=context):
        raise ValueError(
            "Incomplete gateway token pricing. Configure all text rates or provide "
            "explicit gateway revision and upper-bound prices."
        )
    cards: list[GatewayTokenPrices | GatewayLongContextTier] = [prices]
    if prices.long_context and prices.long_context.input_threshold_tokens <= context:
        cards.append(prices.long_context)
    outputs = max(
        rate
        for card in cards
        for rate in (
            card.output_nano_usd_per_million_tokens,
            card.reasoning_nano_usd_per_million_tokens,
        )
        if rate is not None
    )
    return _input_rate(prices, context), outputs / 1e9


def _pin(revision: str, deployment: ExactModelDeployment, kind: ModelKind) -> GatewayModel:
    """Translate authoritative capability and token prices for one direct deployment."""
    caps = deployment.capabilities
    protocols = deployment.gateway.capabilities
    prices = deployment.gateway.prices
    if not caps or not caps.context_window_tokens:
        raise ValueError("The gateway lacks a context limit. Pin the model capacity explicitly.")
    context = caps.context_window_tokens
    if kind == "embedding":
        if not caps.supports_embeddings or prices.input_nano_usd_per_million_tokens is None:
            raise ValueError("Select an embedding alias with explicit input pricing.")
        inputs = _input_rate(prices, context)
        outputs = 0.0
        output_limit = 0
    elif kind == "decision":
        if deployment.provider != "typesafe" or not protocols.supports_decisions:
            raise ValueError("Select a gateway alias serving native SystemOne decisions.")
        if (
            prices.input_nano_usd_per_million_tokens is None
            or prices.output_nano_usd_per_million_tokens != 0
        ):
            raise ValueError("Configure SystemOne input pricing and a zero output rate.")
        inputs = _input_rate(prices, context)
        outputs = 0.0
        output_limit = DecisionRequest(
            state="", questions={"q": NoulQuestion(instructions="Is the condition met?")}
        ).output_token_reservation
    else:
        if (
            caps.supports_completions is False
            or deployment.provider == "typesafe"
            or not protocols.supports_streaming
            or not caps.maximum_output_tokens
        ):
            raise ValueError("Select a chat gateway alias with a declared output limit.")
        inputs, outputs = _text_rates(prices, context)
        output_limit = caps.maximum_output_tokens
    return GatewayModel(
        identity=revision,
        kind=kind,
        context_tokens=context,
        max_output_tokens=output_limit,
        input_usd_per_million=inputs,
        output_usd_per_million=outputs,
    )


def _resolve_alias(state_dir: Path, alias: GatewayAliasView, kind: ModelKind) -> GatewayModel:
    """Require a verified snapshot and a single priced deployment behind the revision."""
    if (
        not alias.active
        or not alias.revision_id
        or alias.target_kind != "direct"
        or not alias.pool_id
        or not alias.snapshot_ref
        or not alias.catalog_sha256
    ):
        raise ValueError("Select an active direct gateway alias with a pinned snapshot.")
    snapshot = (state_dir / alias.snapshot_ref).resolve()
    if not snapshot.is_relative_to(state_dir.resolve()):
        raise ValueError("Gateway snapshot is outside gateway state. Repair the alias.")
    catalog = read_pinned_normalized_snapshot(snapshot.read_bytes(), alias.catalog_sha256)
    if catalog.model_chains or catalog.identity_sha256() != alias.catalog_sha256:
        raise ValueError("An exact current gateway snapshot is required. Reconfigure this alias.")
    pool = next((p for p in catalog.pools if p.pool_id == alias.pool_id), None)
    if pool is None or len(pool.deployment_ids) != 1:
        raise ValueError("Choose a single-deployment alias or supply explicit gateway model pins.")
    deployment = next(d for d in catalog.deployments if d.deployment_id == pool.deployment_ids[0])
    return _pin(alias.revision_id, deployment, kind)


def local_gateway_settings(
    root: Path, settings: GatewaySettings, aliases: Mapping[str, ModelKind]
) -> GatewaySettings:
    """Pin active local gateway aliases before credentials or model dispatch.

    Args:
        root: Local EXP root containing the corresponding gateway authority.
        settings: Loopback endpoint and credential locator with no supplied models.
        aliases: Every required alias and its expected wire capability.

    Returns:
        The same endpoint settings with exact validated alias revisions and prices.

    Raises:
        ValueError: The authority is missing, inconsistent or insufficiently priced,
            or the requested gateway uses another host.
    """
    if settings.models or not settings.loopback or not aliases:
        raise ValueError("Use a loopback gateway with requested aliases and no explicit models.")
    try:
        manager = _ReadOnlyAliases(root)
        records = {item.alias_name: item for item in manager.aliases()}
    except (ValueError, OSError, sqlite3.Error):
        raise ValueError(
            "Cannot read local gateway authority. Verify the root and gateway configuration."
        ) from None
    pinned: dict[str, GatewayModel] = {}
    for alias, kind in aliases.items():
        if alias not in records:
            raise ValueError(
                f"Missing local gateway alias {alias!r}. Configure it or choose a different alias."
            )
        try:
            pinned[alias] = _resolve_alias(manager.state_dir, records[alias], kind)
        except OSError:
            raise ValueError(
                "Cannot read the pinned snapshot. Restore or reconfigure the gateway alias."
            ) from None
    return GatewaySettings.model_validate({**settings.model_dump(), "models": pinned})
