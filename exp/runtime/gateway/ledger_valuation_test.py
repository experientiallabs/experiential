"""Tests for the pure ledger cost-attribution helpers."""

import sqlite3

import pytest

from exp.common.models.catalog import MAXIMUM_RATE_NANO_USD_PER_MILLION_TOKENS
from exp.common.models.catalog_prices import (
    BilledUnitKind,
    GatewayServiceTierPrices,
    GatewayTokenPrices,
    GatewayUnitPrices,
)
from exp.runtime.gateway.contracts import (
    GatewayEvent,
    GatewayEventKind,
    GatewayFailure,
    GatewayFailureClass,
    GatewayUsage,
)
from exp.runtime.gateway.ledger_errors import GatewayLedgerError
from exp.runtime.gateway.ledger_valuation import (
    MAXIMUM_NANO_USD,
    NanoUsdOverflowError,
    billed_units_cost_nano_usd,
    budget_settlement_nano_usd,
    estimated_cost_nano_usd,
    frozen_usage_cost,
    optional_int,
    provider_web_search_cost_nano_usd,
    terminal_values,
    unit_cost_nano_usd,
    unit_rate_nano_usd,
)
from exp.runtime.gateway.stream_contracts import BilledUnits


@pytest.mark.parametrize(
    ("surface", "cost", "reserved", "rejected", "expected"),
    [
        ("decisions", None, 100, False, None),
        ("decisions", None, 100, True, 0),
        ("chat_completions", None, 100, False, 100),
        ("chat_completions", None, None, False, None),
        ("decisions", 12, 100, False, 12),
    ],
)
def test_budget_settlement_keeps_unknown_and_unmetered_liability(
    surface: str,
    cost: int | None,
    reserved: int | None,
    rejected: bool,
    expected: int | None,
) -> None:
    """Pure settlement preserves conservative bounds and releases only proven decision rejection."""
    connection = sqlite3.connect(":memory:")
    try:
        connection.row_factory = sqlite3.Row
        row = connection.execute(
            "SELECT ? AS api_surface, ? AS budget_reserved_nano_usd", (surface, reserved)
        ).fetchone()
        event = GatewayEvent(
            kind=GatewayEventKind.FAILED,
            sequence_number=0,
            decision_provider_rejected=rejected,
            failure=GatewayFailure(
                failure_class=GatewayFailureClass.UNAVAILABLE, safe_message="unavailable"
            ),
        )
        assert budget_settlement_nano_usd(row, cost, None, event) == expected
        with pytest.raises(GatewayLedgerError, match="integer capacity"):
            budget_settlement_nano_usd(row, MAXIMUM_NANO_USD + 1, None, None)
    finally:
        connection.close()


def test_terminal_value_normalization_keeps_unknown_usage_and_sanitized_failure() -> None:
    """The pure owner preserves terminal accounting without inventing observed usage."""
    event = GatewayEvent(kind=GatewayEventKind.COMPLETED, sequence_number=0)
    assert terminal_values(event, None) == ("completed", None, None, None)
    cancelled = GatewayFailure(
        failure_class=GatewayFailureClass.CANCELLED, safe_message="cancelled"
    )
    assert terminal_values(None, cancelled) == ("cancelled", "cancelled", None, None)
    with pytest.raises(GatewayLedgerError, match="needs a terminal"):
        terminal_values(None, None)


def test_subset_tokens_price_at_their_own_rates() -> None:
    """Cached-input and reasoning subsets bill at their rates, remainders at base."""
    usage = GatewayUsage(
        input_tokens=1_000,
        cached_input_tokens=400,
        output_tokens=200,
        reasoning_tokens=50,
    )
    cost = estimated_cost_nano_usd(
        usage,
        input_rate=10_000_000,
        cached_input_rate=1_000_000,
        output_rate=20_000_000,
        reasoning_rate=40_000_000,
    )
    # 600*10 + 400*1 + 150*20 + 50*40 = 11_400 nano-USD.
    assert cost == 11_400


def test_missing_rate_for_a_reported_subset_preserves_unknown_pricing() -> None:
    """A priced base rate never silently substitutes for a missing subset rate."""
    usage = GatewayUsage(input_tokens=100, cached_input_tokens=10, output_tokens=5)
    assert (
        estimated_cost_nano_usd(
            usage,
            input_rate=1_000_000,
            cached_input_rate=None,
            output_rate=1_000_000,
            reasoning_rate=None,
        )
        is None
    )


def test_malformed_subset_counts_clamp_to_their_totals() -> None:
    """Detail counts exceeding their totals clamp instead of going negative."""
    usage = GatewayUsage(
        input_tokens=10,
        cached_input_tokens=50,
        output_tokens=4,
        reasoning_tokens=9,
    )
    cost = estimated_cost_nano_usd(
        usage,
        input_rate=1_000_000,
        cached_input_rate=2_000_000,
        output_rate=3_000_000,
        reasoning_rate=5_000_000,
    )
    # 0*1 + 10*2 + 0*3 + 4*5 = 40 nano-USD.
    assert cost == 40


@pytest.mark.parametrize(
    "write_rate,hour_rate,expected",
    [
        (2_500_000, 2_500_000, 310),
        (0, 0, 160),
        (2_500_000, 5_000_000, None),
        (2_500_000, None, None),
        (None, 2_500_000, None),
        (None, None, None),
    ],
)
def test_unobserved_write_ttl_requires_equal_known_rates(
    write_rate: int | None, hour_rate: int | None, expected: int | None
) -> None:
    """An equal-rate schedule needs no invented TTL; unequal or unknown rates stay unknown."""
    usage = GatewayUsage(input_tokens=100, output_tokens=10, cache_creation_input_tokens=60)
    assert (
        estimated_cost_nano_usd(
            usage,
            input_rate=2_000_000,
            cached_input_rate=200_000,
            cache_creation_input_rate=write_rate,
            cache_creation_1h_input_rate=hour_rate,
            output_rate=8_000_000,
            reasoning_rate=None,
        )
        == expected
    )
    assert usage.cache_creation_1h_input_tokens is None


def test_cache_write_prices_at_its_surcharge_rate() -> None:
    """Cache-write tokens bill at their own rate, disjoint from cache-read."""
    fresh = GatewayUsage(input_tokens=1_000, output_tokens=10)
    written = GatewayUsage(
        input_tokens=1_000,
        cache_creation_input_tokens=1_000,
        cache_creation_1h_input_tokens=0,
        output_tokens=10,
    )
    # Synthetic nano-USD rates: the fresh request costs 3_150, cache writes cost 3_900.
    assert (
        estimated_cost_nano_usd(
            fresh,
            input_rate=3_000_000,
            cached_input_rate=300_000,
            cache_creation_input_rate=3_750_000,
            output_rate=15_000_000,
            reasoning_rate=15_000_000,
        )
        == 3_150
    )
    assert (
        estimated_cost_nano_usd(
            written,
            input_rate=3_000_000,
            cached_input_rate=300_000,
            cache_creation_input_rate=3_750_000,
            output_rate=15_000_000,
            reasoning_rate=15_000_000,
        )
        == 3_900
    )
    # Mixed: 400 cached read + 300 cache write + 300 fresh.
    mixed = GatewayUsage(
        input_tokens=1_000,
        cached_input_tokens=400,
        cache_creation_input_tokens=300,
        cache_creation_1h_input_tokens=0,
        output_tokens=10,
    )
    assert (
        estimated_cost_nano_usd(
            mixed,
            input_rate=3_000_000,
            cached_input_rate=300_000,
            cache_creation_input_rate=3_750_000,
            output_rate=15_000_000,
            reasoning_rate=15_000_000,
        )
        == 300 * 3_000_000 // 1_000_000
        + 400 * 300_000 // 1_000_000
        + 300 * 3_750_000 // 1_000_000
        + 10 * 15_000_000 // 1_000_000
    )


def test_missing_cache_write_rate_preserves_unknown_pricing() -> None:
    """A cache-write without its rate stays unknown even when base rate is known."""
    usage = GatewayUsage(
        input_tokens=100,
        cache_creation_input_tokens=10,
        cache_creation_1h_input_tokens=0,
        output_tokens=5,
    )
    assert (
        estimated_cost_nano_usd(
            usage,
            input_rate=1_000_000,
            cached_input_rate=1_000_000,
            cache_creation_input_rate=None,
            output_rate=1_000_000,
            reasoning_rate=None,
        )
        is None
    )


def test_malformed_cache_write_clamps_to_remaining_input() -> None:
    """Cache-write exceeding the remaining input clamps to input - cached."""
    usage = GatewayUsage(
        input_tokens=100,
        cached_input_tokens=60,
        cache_creation_input_tokens=90,
        cache_creation_1h_input_tokens=0,
        output_tokens=5,
    )
    # cached=60, creation clamps to 40, fresh=0.
    assert (
        estimated_cost_nano_usd(
            usage,
            input_rate=1_000_000,
            cached_input_rate=2_000_000,
            cache_creation_input_rate=3_000_000,
            output_rate=1_000_000,
            reasoning_rate=None,
        )
        == 60 * 2_000_000 // 1_000_000 + 40 * 3_000_000 // 1_000_000 + 5
    )


def test_absent_usage_or_counts_preserve_unknown_cost() -> None:
    """No usage, or usage without token counts, yields no estimate."""
    assert (
        estimated_cost_nano_usd(
            None, input_rate=1, cached_input_rate=1, output_rate=1, reasoning_rate=1
        )
        is None
    )
    tool_only = GatewayUsage(tool_names=("web_search",))
    assert (
        estimated_cost_nano_usd(
            tool_only,
            input_rate=1,
            cached_input_rate=1,
            output_rate=1,
            reasoning_rate=1,
        )
        is None
    )


def test_optional_int_preserves_null_and_narrows_values() -> None:
    """SQLite nullable integers convert precisely and keep None."""
    assert optional_int(None) is None
    assert optional_int(7) == 7


def test_nano_usd_cost_is_the_micro_usd_cost_at_three_more_digits() -> None:
    """Preserve exact costs while increasing the precision of the unit.

    The nano-USD ledger prices the same tokens at rates a thousand times
    finer, so where a micro-USD cost was exact (the numerator divisible by one
    million) the nano cost is exactly a thousand times it; at every other
    numerator the two differ by at most half a micro-USD, because each rounds
    half-up at its OWN unit. The rule, pinned by these examples, is that the
    nano figure is the finer truth and the micro figure was its rounding, never
    the other way around.
    """
    cases = (
        # (tokens x micro-rate numerator, old micro-USD cost, new nano-USD cost)
        (1_000_000, 1, 1_000),  # exact: nano == micro x 1000
        (2_000_000, 2, 2_000),
        (1_400_000, 1, 1_400),  # micro rounded 1.4 down; nano keeps it
        (1_499_500, 1, 1_500),  # nano rounds its own half up; micro did not
        (1_500_000, 2, 1_500),  # micro rounded 1.5 up; nano keeps 1.5 exactly
        (999_499, 1, 999),  # micro rounded up to 1; nano says 0.999
        (499_999, 0, 500),  # sub-micro-dollar work is no longer billed as zero
        (0, 0, 0),
    )
    for numerator, micro_expected, nano_expected in cases:
        usage = GatewayUsage(input_tokens=1, output_tokens=0)
        micro = (numerator + 500_000) // 1_000_000
        assert micro == micro_expected, numerator
        nano = estimated_cost_nano_usd(
            usage,
            input_rate=numerator * 1_000,
            cached_input_rate=None,
            output_rate=0,
            reasoning_rate=None,
        )
        assert nano == nano_expected, numerator
        assert abs(nano - micro * 1_000) <= 500, numerator
        if numerator % 1_000_000 == 0:
            assert nano == micro * 1_000


def test_nano_usd_cost_never_exceeds_the_int8_ledger_column() -> None:
    """Keep the total charge within the signed ledger range.

    A cost past the signed 64-bit ledger column raises a named error instead
    of being stored as a wrapped or coerced value.
    """
    usage = GatewayUsage(input_tokens=10**13, output_tokens=0)
    with pytest.raises(NanoUsdOverflowError):
        estimated_cost_nano_usd(
            usage,
            input_rate=MAXIMUM_RATE_NANO_USD_PER_MILLION_TOKENS,
            cached_input_rate=None,
            output_rate=0,
            reasoning_rate=None,
        )
    assert MAXIMUM_NANO_USD == 2**63 - 1


def test_max_authored_rate_and_million_token_context_fit_the_int8_column() -> None:
    """Exercise the token ceiling at the maximum allowed rate.

    Headroom pin: the highest authored rate today is $600 per million tokens
    (6e11 nano-USD per million); at the rate CEILING on every dimension of a
    1M-context request with the full output ceiling, both the pre-division
    numerator and the settled cost stay far inside the int8 ledger column.
    """
    tokens_per_dimension = 1_050_000
    dimensions = 4
    numerator = tokens_per_dimension * MAXIMUM_RATE_NANO_USD_PER_MILLION_TOKENS * dimensions
    assert 600_000_000 * 1_000 < MAXIMUM_RATE_NANO_USD_PER_MILLION_TOKENS
    assert numerator < MAXIMUM_NANO_USD
    usage = GatewayUsage(
        input_tokens=2 * tokens_per_dimension,
        cached_input_tokens=tokens_per_dimension,
        output_tokens=2 * tokens_per_dimension,
        reasoning_tokens=tokens_per_dimension,
    )
    cost = estimated_cost_nano_usd(
        usage,
        input_rate=MAXIMUM_RATE_NANO_USD_PER_MILLION_TOKENS,
        cached_input_rate=MAXIMUM_RATE_NANO_USD_PER_MILLION_TOKENS,
        output_rate=MAXIMUM_RATE_NANO_USD_PER_MILLION_TOKENS,
        reasoning_rate=MAXIMUM_RATE_NANO_USD_PER_MILLION_TOKENS,
    )
    assert cost == numerator // 1_000_000
    assert cost < MAXIMUM_NANO_USD // 1_000


@pytest.mark.parametrize("hour", [0, 200, 600])
def test_mixed_ttl_writes_are_priced_once(hour: int) -> None:
    """Provider TTL evidence partitions writes without changing the input total."""
    usage = GatewayUsage(
        input_tokens=1000,
        output_tokens=10,
        cached_input_tokens=100,
        cache_creation_input_tokens=600,
        cache_creation_1h_input_tokens=hour,
    )
    assert (
        estimated_cost_nano_usd(
            usage,
            input_rate=3_000_000_000,
            cached_input_rate=300_000_000,
            cache_creation_input_rate=3_750_000_000,
            cache_creation_1h_input_rate=6_000_000_000,
            output_rate=15_000_000_000,
            reasoning_rate=None,
        )
        == 300 * 3000 + 100 * 300 + (600 - hour) * 3750 + hour * 6000 + 10 * 15000
    )


@pytest.mark.parametrize("hour, hour_rate", [(None, 6_000_000_000), (200, None)])
def test_unobserved_ttl_or_missing_hour_rate_preserves_unknown_cost(
    hour: int | None, hour_rate: int | None
) -> None:
    """A request or default price must never invent a missing observed TTL split."""
    usage = GatewayUsage(
        input_tokens=1000,
        output_tokens=10,
        cache_creation_input_tokens=600,
        cache_creation_1h_input_tokens=hour,
    )
    assert (
        estimated_cost_nano_usd(
            usage,
            input_rate=3_000_000_000,
            cached_input_rate=300_000_000,
            cache_creation_input_rate=3_750_000_000,
            cache_creation_1h_input_rate=hour_rate,
            output_rate=15_000_000_000,
            reasoning_rate=None,
        )
        is None
    )


def test_cache_write_nano_usd_rounding_and_overflow_are_bounded() -> None:
    """Write dimensions use the shared single rounding and signed-ledger limit."""
    usage = GatewayUsage(
        input_tokens=2,
        output_tokens=0,
        cache_creation_input_tokens=2,
        cache_creation_1h_input_tokens=1,
    )
    assert (
        estimated_cost_nano_usd(
            usage,
            input_rate=None,
            cached_input_rate=None,
            cache_creation_input_rate=250_000,
            cache_creation_1h_input_rate=250_000,
            output_rate=None,
            reasoning_rate=None,
        )
        == 1
    )
    with pytest.raises(NanoUsdOverflowError):
        estimated_cost_nano_usd(
            usage,
            input_rate=None,
            cached_input_rate=None,
            cache_creation_input_rate=10**30,
            cache_creation_1h_input_rate=10**30,
            output_rate=None,
            reasoning_rate=None,
        )


def test_openrouter_gemini_cache_write_call_prices_at_openrouter_bill() -> None:
    """Separated OpenRouter Gemini write-call legs reproduce OpenRouter's own charge.

    OpenRouter reported 11,933 prompt tokens with 10,663 both read from and
    written to a new Gemini cache and billed 1,531,065.83 nano-USD of prompt
    (``upstream_inference_prompt_cost`` 0.0015310658333) plus 14,850 of
    output. The data plane settles that as 1,270 fresh plus 10,663 written
    tokens with no separate read leg, so a written token's rate is OpenRouter's
    cache-write rate plus its cache-read rate. No TTL split is reported, so the
    five-minute and one-hour write rates must be equal to price the leg.
    """
    written_and_read = 83_333_333 + 27_500_000
    usage = GatewayUsage(
        input_tokens=11_933,
        cached_input_tokens=0,
        cache_creation_input_tokens=10_663,
        output_tokens=9,
    )
    assert (
        estimated_cost_nano_usd(
            usage,
            input_rate=275_000_000,
            cached_input_rate=27_500_000,
            cache_creation_input_rate=written_and_read,
            cache_creation_1h_input_rate=written_and_read,
            output_rate=1_650_000_000,
            reasoning_rate=1_650_000_000,
        )
        == 1_545_916
    )


def test_unit_cost_rounds_thousandths_half_up_and_fails_closed() -> None:
    """Units price at their card's variant rate; anything unpriced stays unknown."""
    card = GatewayUnitPrices(kind=BilledUnitKind.AUDIO_SECOND, rates={"": 100_000})
    billed = BilledUnits(kind=BilledUnitKind.AUDIO_SECOND, quantity_milli=12_345)
    rate = unit_rate_nano_usd(billed, card)
    assert rate == 100_000
    # 12.345 s at 100,000 nano-USD/s = 1,234,500 nano-USD exactly.
    assert unit_cost_nano_usd(billed, rate) == 1_234_500
    odd = BilledUnits(kind=BilledUnitKind.AUDIO_SECOND, quantity_milli=1)
    assert unit_cost_nano_usd(odd, 499) == 0
    assert unit_cost_nano_usd(odd, 500) == 1
    wrong_kind = BilledUnits(kind=BilledUnitKind.CHARACTER, quantity_milli=1_000)
    assert unit_rate_nano_usd(wrong_kind, card) is None
    assert unit_rate_nano_usd(billed, None) is None
    assert unit_cost_nano_usd(billed, None) is None


def test_units_beside_a_partial_token_report_leave_the_cost_unknown() -> None:
    """Units price alone only when no token evidence exists at all."""
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    row = connection.execute(
        "SELECT 1 AS input_rate, NULL AS cached_input_rate, NULL AS cache_creation_input_rate, "
        "NULL AS cache_creation_1h_input_rate, 1 AS output_rate, NULL AS reasoning_rate, "
        "NULL AS image_input_rate, "
        '\'{"kind":"character","rates":{"":1000}}\' AS unit_prices'
    ).fetchone()
    units = BilledUnits(kind=BilledUnitKind.CHARACTER, quantity_milli=2_000)
    assert frozen_usage_cost(row, GatewayUsage(billed_units=units)) == 2_000
    partial = GatewayUsage(input_tokens=5, billed_units=units)
    assert frozen_usage_cost(row, partial) is None


def test_settled_image_tokens_price_at_the_image_rate_when_one_is_given() -> None:
    """The settled image subset meets its own rate; no rate keeps output pricing."""
    usage = GatewayUsage(input_tokens=0, output_tokens=1_126, image_output_tokens=1_120)
    rates = {"input_rate": 0, "cached_input_rate": 0, "output_rate": 12, "reasoning_rate": 12}
    assert (
        estimated_cost_nano_usd(usage, **rates, image_output_rate=None)
        == (1_126 * 12 + 500_000) // 1_000_000
    )
    assert (
        estimated_cost_nano_usd(usage, **rates, image_output_rate=120_000_000_000)
        == (1_120 * 120_000_000_000 + 6 * 12 + 500_000) // 1_000_000
    )


def test_settled_source_image_tokens_price_at_the_image_input_rate() -> None:
    """An edit's image-input subset meets its rate; text input keeps the input rate."""
    usage = GatewayUsage(input_tokens=1_554, output_tokens=196, image_input_tokens=1_536)
    rates = {
        "input_rate": 5_000_000_000,
        "cached_input_rate": 2_000_000_000,
        "output_rate": 30_000_000_000,
        "reasoning_rate": 30_000_000_000,
    }
    assert (
        estimated_cost_nano_usd(usage, **rates, image_input_rate=8_000_000_000)
        == (1_536 * 8_000_000_000 + 18 * 5_000_000_000 + 196 * 30_000_000_000 + 500_000)
        // 1_000_000
    )


def test_image_input_needs_a_covering_input_total() -> None:
    """The subset can never exceed the input it is part of."""
    with pytest.raises(ValueError, match="image input tokens"):
        GatewayUsage(input_tokens=5, output_tokens=0, image_input_tokens=6)


def test_a_consumed_leg_prices_at_the_input_rate_beside_the_produced_leg() -> None:
    """An xAI edit: two edited images at $0.06 and three source images at $0.01."""
    card = GatewayUnitPrices(
        kind=BilledUnitKind.IMAGE,
        rates={"": 40_000_000, "edit": 60_000_000},
        input_rates={"": 10_000_000},
    )
    billed = BilledUnits(
        kind=BilledUnitKind.IMAGE, variant="edit", quantity_milli=2_000, input_quantity_milli=3_000
    )
    assert billed_units_cost_nano_usd(billed, card) == 150_000_000
    unpriced = card.model_copy(update={"input_rates": None})
    assert billed_units_cost_nano_usd(billed, unpriced) is None
    produced_only = billed.model_copy(update={"input_quantity_milli": None})
    assert billed_units_cost_nano_usd(produced_only, unpriced) == 120_000_000


def test_frozen_rates_price_image_input_at_the_frozen_image_input_rate() -> None:
    """The attempt freezes its image-input rate; the preferred rung's stays unknown."""
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    row = connection.execute(
        "SELECT 5000000000 AS input_rate, NULL AS cached_input_rate, "
        "NULL AS cache_creation_input_rate, NULL AS cache_creation_1h_input_rate, "
        "30000000000 AS output_rate, NULL AS reasoning_rate, 8000000000 AS image_input_rate, "
        "5000000000 AS preferred_input_rate, NULL AS preferred_cached_input_rate, "
        "NULL AS preferred_cache_creation_input_rate, "
        "NULL AS preferred_cache_creation_1h_input_rate, 30000000000 AS preferred_output_rate, "
        "NULL AS preferred_reasoning_rate, NULL AS unit_prices"
    ).fetchone()
    edit = GatewayUsage(input_tokens=1_554, output_tokens=196, image_input_tokens=1_536)
    assert (
        frozen_usage_cost(row, edit)
        == (1_536 * 8_000_000_000 + 18 * 5_000_000_000 + 196 * 30_000_000_000 + 500_000)
        // 1_000_000
    )
    assert frozen_usage_cost(row, edit, prefix="preferred_") is None
    text = edit.model_copy(update={"image_input_tokens": 0})
    assert (
        frozen_usage_cost(row, text, prefix="preferred_")
        == (1_554 * 5_000_000_000 + 196 * 30_000_000_000 + 500_000) // 1_000_000
    )


def test_provider_web_search_fee_prices_each_call_at_the_card_rate() -> None:
    """Searches price at the per-call fee; none, or an unpriced card, add nothing."""
    card = GatewayTokenPrices(
        input_nano_usd_per_million_tokens=1_250_000_000,
        output_nano_usd_per_million_tokens=10_000_000_000,
        web_search_call_nano_usd=10_000_000,
    )
    searched = GatewayUsage(input_tokens=9000, output_tokens=40, provider_web_search_calls=3)
    assert provider_web_search_cost_nano_usd(card, searched) == 30_000_000
    plain = GatewayUsage(input_tokens=9000, output_tokens=40)
    assert provider_web_search_cost_nano_usd(card, plain) == 0
    unpriced = card.model_copy(update={"web_search_call_nano_usd": None})
    assert provider_web_search_cost_nano_usd(unpriced, searched) == 0


def test_web_search_fee_survives_tier_selection_and_stays_out_of_default_identity() -> None:
    """A processing tier reprices tokens only; an unset fee is absent from the dump."""
    tier = GatewayServiceTierPrices(
        input_nano_usd_per_million_tokens=2_500_000_000,
        output_nano_usd_per_million_tokens=20_000_000_000,
    )
    card = GatewayTokenPrices(
        input_nano_usd_per_million_tokens=1_250_000_000,
        output_nano_usd_per_million_tokens=10_000_000_000,
        priority=tier,
        web_search_call_nano_usd=10_000_000,
    )
    assert card.for_service_tier("priority").web_search_call_nano_usd == 10_000_000
    bare = card.model_copy(update={"web_search_call_nano_usd": None, "priority": None})
    assert "web_search_call_nano_usd" not in bare.model_dump(exclude_defaults=True)
    with pytest.raises(ValueError, match="web_search_call_nano_usd"):
        GatewayTokenPrices(web_search_call_nano_usd=-1)
