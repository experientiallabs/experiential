"""Pure cost attribution helpers for the content-free attempt ledger.

Money is integer nano-USD everywhere in the engine (one nano-USD is a
billionth of a dollar; rates are nano-USD per MILLION tokens). Every cost is
rounded half-up at one nano-USD, and every amount must fit the signed 64-bit
ledger column, which :class:`NanoUsdOverflowError` guards explicitly so an
unrepresentable amount is refused rather than wrapped or coerced.
"""

from __future__ import annotations

import sqlite3

from exp.common.models.catalog_prices import GatewayTokenPrices, GatewayUnitPrices
from exp.common.models.token_cost import token_cost_nano_usd
from exp.runtime.gateway.contracts import (
    GatewayApiSurface,
    GatewayEvent,
    GatewayEventKind,
    GatewayFailure,
    GatewayFailureClass,
    GatewayUsage,
)
from exp.runtime.gateway.ledger_errors import GatewayLedgerError
from exp.runtime.gateway.stream_contracts import BilledUnits

MAXIMUM_NANO_USD = 9_223_372_036_854_775_807
"""Largest nano-USD amount the signed 64-bit ledger columns (SQLite INTEGER,
Postgres int8) can hold. Every cost, ceiling, reservation, and settlement is
checked against it by :func:`require_representable_nano_usd`."""


class NanoUsdOverflowError(ValueError):
    """A nano-USD amount does not fit the signed 64-bit ledger column.

    Raised instead of returning a wrapped, coerced, or silently unpriced value:
    with rates bounded at ``MAXIMUM_RATE_NANO_USD_PER_MILLION_TOKENS`` this is
    unreachable for any real request, so hitting it means a corrupt rate or a
    corrupt token count, both of which must fail closed by name.
    """


def require_representable_nano_usd(amount: int, *, what: str) -> int:
    """Return ``amount`` unless it exceeds the int8 ledger column, then raise.

    Args:
        amount: Nonnegative integer nano-USD amount.
        what: Short noun for the error message (``"attempt cost"``).

    Raises:
        NanoUsdOverflowError: The amount does not fit a signed 64-bit integer.
    """
    if amount > MAXIMUM_NANO_USD:
        raise NanoUsdOverflowError(
            f"{what} of {amount} nano-USD exceeds the signed 64-bit ledger column"
        )
    return amount


def estimated_cost_nano_usd(
    usage: GatewayUsage | None,
    *,
    input_rate: int | None,
    cached_input_rate: int | None,
    cache_creation_input_rate: int | None = None,
    cache_creation_1h_input_rate: int | None = None,
    output_rate: int | None,
    reasoning_rate: int | None,
    image_output_rate: int | None = None,
    cache_creation_12h_input_rate: int | None = None,
    image_input_rate: int | None = None,
) -> int | None:
    """Compute attributed integer nano-USD or preserve unknown pricing.

    Cache reads and writes are disjoint input subsets; one-hour writes are a
    subset of all writes. Clamp reads, then writes, to remaining input. A missing
    rate preserves unknown cost. An absent TTL split is priceable only when both
    authored write rates are identical, so every possible split has the same cost.
    Reasoning is an output subset. Price each remainder at its base rate exactly once.

    Rates are nano-USD per million tokens, so the sum of ``tokens * rate`` is divided by one
    million and rounded half-up at one nano-USD. This is the ONE rounding rule of the ledger:
    a figure that the former micro-USD ledger rounded to a whole micro-USD is now carried at
    three more digits, so the two differ by at most half a micro-USD (500 nano-USD) and agree
    exactly whenever the micro figure was exact.

    Args:
        usage: Provider-observed totals and subsets, or None.
        input_rate: Nano-USD per million fresh input tokens.
        cached_input_rate: Nano-USD per million cache-read tokens.
        cache_creation_input_rate: Nano-USD per million observed five-minute writes.
        cache_creation_1h_input_rate: Nano-USD per million observed one-hour writes.
        output_rate: Nano-USD per million non-reasoning output tokens.
        reasoning_rate: Nano-USD per million reasoning tokens.
        image_output_rate: Nano-USD per million generated-image output tokens, or
            None to keep them priced as ordinary output.
        cache_creation_12h_input_rate: Nano-USD per million observed OpenAI 12-hour
            writes, or None to price them at 2.5 times ``input_rate``.
        image_input_rate: Nano-USD per million image-modality input tokens, or
            None to keep them priced as ordinary input.

    Returns:
        Rounded nano-USD, or None when usage, TTL evidence, or a required rate is missing.

    Raises:
        NanoUsdOverflowError: The cost does not fit the signed 64-bit ledger column.
    """
    if usage is None or not usage.has_token_counts:
        return None
    assert usage.input_tokens is not None
    assert usage.output_tokens is not None
    cost = token_cost_nano_usd(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cached_input_tokens=usage.cached_input_tokens,
        cache_write_input_tokens=usage.cache_creation_input_tokens,
        cache_write_1h_input_tokens=usage.cache_creation_1h_input_tokens,
        reasoning_tokens=usage.reasoning_tokens,
        input_rate=input_rate,
        cached_input_rate=cached_input_rate,
        cache_creation_input_rate=cache_creation_input_rate,
        cache_creation_1h_input_rate=cache_creation_1h_input_rate,
        output_rate=output_rate,
        reasoning_rate=reasoning_rate,
        image_output_tokens=usage.image_output_tokens,
        image_output_rate=image_output_rate,
        cache_write_12h_input_tokens=usage.cache_creation_12h_input_tokens,
        cache_creation_12h_input_rate=cache_creation_12h_input_rate,
        image_input_tokens=usage.image_input_tokens,
        image_input_rate=image_input_rate,
    )
    return None if cost is None else require_representable_nano_usd(cost, what="attempt cost")


def unit_rate_nano_usd(billed: BilledUnits, card: GatewayUnitPrices | None) -> int | None:
    """Return the per-unit rate that prices ``billed`` on a frozen unit card.

    Fail-closed: a missing card, a card of another unit kind, or a variant with
    neither its own nor a flat rate leaves the units unpriced (``None``).

    Args:
        billed: The units one attempt consumed or produced.
        card: The unit card frozen at reservation, or None.

    Returns:
        Integer nano-USD per unit, or None when the units cannot be priced.
    """
    if card is None or card.kind != billed.kind:
        return None
    return card.rate_for(billed.variant)


def unit_cost_nano_usd(billed: BilledUnits, rate: int | None) -> int | None:
    """Price billed units at one rate: thousandths of a unit, rounded half-up.

    Args:
        billed: The units one attempt consumed or produced.
        rate: Integer nano-USD per whole unit, or None when unpriced.

    Returns:
        Rounded nano-USD, or None when the rate is unknown.

    Raises:
        NanoUsdOverflowError: The cost does not fit the signed 64-bit ledger column.
    """
    if rate is None:
        return None
    cost = (billed.quantity_milli * rate + 500) // 1000
    return require_representable_nano_usd(cost, what="unit cost")


def billed_units_cost_nano_usd(billed: BilledUnits, card: GatewayUnitPrices | None) -> int | None:
    """Price both legs of billed units on a frozen unit card.

    The produced leg prices at :func:`unit_rate_nano_usd`; a consumed leg
    (``input_quantity_milli``, an image edit's source images) prices at the
    card's input rate for the same variant. Either leg unpriced leaves the
    whole cost unknown, never the other leg alone.

    Args:
        billed: The units one attempt consumed or produced.
        card: The unit card frozen at reservation, or None.

    Returns:
        Rounded nano-USD, or None when a billed leg has no rate.

    Raises:
        NanoUsdOverflowError: The cost does not fit the signed 64-bit ledger column.
    """
    produced = unit_cost_nano_usd(billed, unit_rate_nano_usd(billed, card))
    if produced is None or billed.input_quantity_milli is None:
        return produced
    assert card is not None  # A priced produced leg proves the card exists.
    input_rate = card.input_rate_for(billed.variant)
    if input_rate is None:
        return None
    consumed = (billed.input_quantity_milli * input_rate + 500) // 1000
    return require_representable_nano_usd(produced + consumed, what="unit cost")


def provider_web_search_cost_nano_usd(prices: GatewayTokenPrices, usage: GatewayUsage) -> int:
    """Price the web searches the provider ran in one attempt at the card's per-call fee.

    The fee is a list leg beside the tokens: OpenAI bills each search action of
    its built-in web search tool per call, and the search content it feeds the
    model is already inside the reported input tokens.

    Args:
        prices: The card the attempt froze at reservation.
        usage: The attempt's settled usage.

    Returns:
        Integer nano-USD; 0 when the attempt ran no provider search or the card
        authors no per-call fee (the fee is then unpriced, never estimated).

    Raises:
        NanoUsdOverflowError: The fee does not fit the signed 64-bit ledger column.
    """
    calls = usage.provider_web_search_calls or 0
    rate = prices.web_search_call_nano_usd
    if calls == 0 or rate is None:
        return 0
    return require_representable_nano_usd(calls * rate, what="provider web search fee")


def frozen_unit_card(row: sqlite3.Row) -> GatewayUnitPrices | None:
    """Read the unit card an attempt froze at reservation, if any."""
    raw = row["unit_prices"]
    return None if raw is None else GatewayUnitPrices.model_validate_json(str(raw))


def billed_unit_columns(
    row: sqlite3.Row, usage: GatewayUsage | None
) -> tuple[str | None, str | None, int | None, int | None, int | None]:
    """The billed-unit kind, variant, quantity, pricing rate, and consumed quantity.

    Args:
        row: Attempt row carrying the unit card frozen at reservation.
        usage: Settled usage, or None.

    Returns:
        All five as None for a token-priced or unmetered attempt; the consumed
        quantity is None on an attempt that bills no consumed units.
    """
    billed = None if usage is None else usage.billed_units
    if billed is None:
        return None, None, None, None, None
    rate = unit_rate_nano_usd(billed, frozen_unit_card(row))
    return (
        billed.kind.value,
        billed.variant,
        billed.quantity_milli,
        rate,
        billed.input_quantity_milli,
    )


def terminal_values(
    terminal_event: GatewayEvent | None,
    failure: GatewayFailure | None,
) -> tuple[str, str | None, str | None, GatewayUsage | None]:
    """Normalize one finish call to state, failure class, message, and usage.

    The failure message is the provider's own sanitized explanation
    (``provider_detail``); it is present only for a client-error rejection and
    is the same bounded, credential-free sentence the caller already receives.
    """
    event_failure = None if terminal_event is None else terminal_event.failure
    normalized = failure or event_failure
    if terminal_event is None and normalized is None:
        raise GatewayLedgerError("attempt finish needs a terminal event or failure")
    if terminal_event is not None and terminal_event.kind not in {
        GatewayEventKind.COMPLETED,
        GatewayEventKind.INCOMPLETE,
        GatewayEventKind.FAILED,
    }:
        raise GatewayLedgerError("attempt finish event must be terminal")
    if normalized is not None:
        state = (
            "cancelled" if normalized.failure_class == GatewayFailureClass.CANCELLED else "failed"
        )
        return (
            state,
            normalized.failure_class.value,
            normalized.provider_detail,
            (None if terminal_event is None else terminal_event.usage),
        )
    assert terminal_event is not None
    return terminal_event.kind.value, None, None, terminal_event.usage


def observed_usage_cost(
    row: sqlite3.Row,
    usage: GatewayUsage | None,
    terminal_event: GatewayEvent | None,
) -> int | None:
    """Price provider or explicitly estimated usage; unestimated disconnects remain unknown."""
    threshold = optional_int(row["long_context_threshold_tokens"])
    long_context = (
        threshold is not None
        and usage is not None
        and usage.input_tokens is not None
        and usage.input_tokens >= threshold
    )
    prefix = "long_context_" if long_context else ""
    partial = (
        terminal_event is not None
        and terminal_event.usage_incomplete_due_to_disconnect
        and not terminal_event.usage_estimated
    )
    return None if partial else frozen_usage_cost(row, usage, prefix=prefix)


def budget_settlement_nano_usd(
    row: sqlite3.Row,
    cost: int | None,
    usage: GatewayUsage | None,
    terminal_event: GatewayEvent | None,
) -> int | None:
    """Project the conservative settlement while retaining unmetered decision liability."""
    budget_settlement = cost if cost is not None else optional_int(row["budget_reserved_nano_usd"])
    if row["api_surface"] == GatewayApiSurface.DECISIONS.value and cost is None:
        # An unmetered decision can still have executed upstream. Keep the
        # reservation held without inventing usage or a settled charge.
        # Only a witnessed HTTP rejection proves that this hold can release.
        rejected = (
            terminal_event is not None
            and terminal_event.kind is GatewayEventKind.FAILED
            and terminal_event.decision_provider_rejected
            and usage is None
        )
        budget_settlement = 0 if rejected else None
    if budget_settlement is not None and budget_settlement > MAXIMUM_NANO_USD:
        raise GatewayLedgerError("attempt cost exceeds SQLite integer capacity")
    return budget_settlement


def usage_source_label(usage: GatewayUsage | None, *, estimated: bool) -> str:
    """The ledger's usage provenance for one settlement.

    ``unknown`` without usage, ``estimated`` when the registry completed a
    disconnect's meter with the gateway tokenizer, ``observed`` otherwise.

    Args:
        usage: The usage the settlement carries, if any.
        estimated: Whether that usage is the gateway's disconnect estimate.

    Returns:
        One of the three ``usage_source`` labels every ledger schema accepts.
    """
    if usage is None:
        return "unknown"
    return "estimated" if estimated else "observed"


def optional_int(value: int | None) -> int | None:
    """Convert one nullable SQLite integer value to its precise type."""
    return None if value is None else int(value)


def image_input_rates(prices: GatewayTokenPrices) -> tuple[int | None, int | None]:
    """Freeze the base and long-context image-input rates beside the other attempt rates.

    Args:
        prices: The schedule the attempt was reserved on.

    Returns:
        The base and long-context image-input rates (None where unset).
    """
    tier = prices.long_context
    return (
        prices.image_input_nano_usd_per_million_tokens,
        None if tier is None else tier.image_input_nano_usd_per_million_tokens,
    )


def frozen_usage_cost(
    row: sqlite3.Row, usage: GatewayUsage | None, *, prefix: str = ""
) -> int | None:
    """Price usage with a frozen base, long-context, or preferred schedule.

    Billed media units are priced on the attempt's frozen unit card and added
    to the token cost; a unit-only attempt (speech by character, transcription
    by second) costs its units alone. Any unpriced leg leaves the cost unknown.

    Args:
        row: Attempt row containing every rate of the selected schedule.
        usage: Provider-observed usage, or None when not reported.
        prefix: Column namespace of the frozen schedule.

    Returns:
        Attributed nano-USD, or None when evidence or a required rate is missing.
    """
    token_cost = estimated_cost_nano_usd(
        usage,
        input_rate=optional_int(row[f"{prefix}input_rate"]),
        cached_input_rate=optional_int(row[f"{prefix}cached_input_rate"]),
        cache_creation_input_rate=optional_int(row[f"{prefix}cache_creation_input_rate"]),
        cache_creation_1h_input_rate=optional_int(row[f"{prefix}cache_creation_1h_input_rate"]),
        output_rate=optional_int(row[f"{prefix}output_rate"]),
        reasoning_rate=optional_int(row[f"{prefix}reasoning_rate"]),
        image_input_rate=(
            None if prefix == "preferred_" else optional_int(row[f"{prefix}image_input_rate"])
        ),
    )
    if prefix == "preferred_" and usage is not None and usage.image_input_tokens:
        # The preferred rung's image-input rate is not frozen; its
        # counterfactual price for image input stays unknown, never the text rate.
        return None
    if usage is None or usage.billed_units is None:
        return token_cost
    if prefix == "preferred_":
        # Only the dispatched rung's unit card is frozen; a counterfactual
        # price for units stays unknown rather than borrowing that card.
        return None
    unit_cost = billed_units_cost_nano_usd(usage.billed_units, frozen_unit_card(row))
    if unit_cost is None:
        return None
    if usage.input_tokens is None and usage.output_tokens is None:
        return unit_cost
    # Any token evidence beside the units must be priced too; a partial report
    # (one total missing) leaves the combined cost unknown, never units-only.
    if token_cost is None:
        return None
    return require_representable_nano_usd(token_cost + unit_cost, what="attempt cost")
