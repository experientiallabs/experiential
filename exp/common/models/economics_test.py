"""Usage aggregation, provenance and admission counter tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from exp.common.core.artifacts import sha256_json
from exp.common.models import NumericMeasurement, OperationEconomics, Usage, combine_economics


def test_absent_unbilled_counter_preserves_existing_economics_serialization() -> None:
    """Adding admission evidence does not change the canonical bytes of existing receipts."""
    legacy = {"provider_attempts": 1, "usage": None, "cost_usd": None, "latency_seconds": None}
    economics = OperationEconomics.model_validate(legacy)
    assert economics.unbilled_attempts == 0
    assert economics.model_dump(mode="json") == legacy
    assert sha256_json(economics) == sha256_json(legacy)


@pytest.mark.parametrize("attempts,unbilled", [(None, 1), (1, 2), (2, -1)])
def test_unbilled_attempts_require_a_complete_consistent_wire_count(
    attempts: int | None, unbilled: int
) -> None:
    """Incomplete or contradictory counters cannot release retry reservations."""
    with pytest.raises(ValidationError):
        OperationEconomics(provider_attempts=attempts, unbilled_attempts=unbilled)


def test_combine_economics_reports_partial_totals_only_when_asked() -> None:
    """Aggregation never presents a partial usage, cost, or provenance as complete."""
    priced = OperationEconomics(
        usage=Usage(input_tokens=10, output_tokens=2, cached_input_tokens=4),
        cost_usd=NumericMeasurement(value=0.5, provenance="observed"),
        latency_seconds=NumericMeasurement(value=1.0, provenance="observed"),
    )
    estimated = OperationEconomics(
        usage=Usage(input_tokens=5, output_tokens=1),
        cost_usd=NumericMeasurement(value=0.25, provenance="estimated"),
    )
    unmetered = OperationEconomics()

    complete = combine_economics((priced, estimated))
    partial = combine_economics((priced, unmetered), require_complete_usage=False)
    strict = combine_economics((priced, unmetered))

    assert combine_economics(()) == OperationEconomics()
    assert complete.usage == Usage(input_tokens=15, output_tokens=3, cached_input_tokens=None)
    assert complete.cost_usd == NumericMeasurement(value=0.75, provenance="estimated")
    assert complete.latency_seconds is None
    assert partial.usage == priced.usage
    assert partial.cost_usd is None
    assert strict.usage is None
    assert combine_economics((unmetered,), require_complete_usage=False).usage is None


def test_combine_economics_sums_present_usage_and_complete_measurements() -> None:
    """Usage sums when present. Cost and latency stay unknown unless every call reports them."""
    observed = NumericMeasurement(value=0.4, provenance="observed")
    estimated = NumericMeasurement(value=0.1, provenance="estimated")
    combined = combine_economics(
        (
            OperationEconomics(
                usage=Usage(input_tokens=3, output_tokens=1, cached_input_tokens=1),
                cost_usd=observed,
                latency_seconds=observed,
            ),
            OperationEconomics(
                usage=Usage(input_tokens=2, output_tokens=4),
                cost_usd=estimated,
            ),
        )
    )

    assert combined.usage == Usage(input_tokens=5, output_tokens=5, cached_input_tokens=None)
    assert combined.cost_usd == NumericMeasurement(value=0.5, provenance="estimated")
    assert combined.latency_seconds is None
    assert combine_economics(()) == OperationEconomics()


def test_combine_economics_preserves_cache_write_when_every_record_reports_it() -> None:
    """Aggregated usage keeps cache-write counts only when every record carries them."""
    first = OperationEconomics(
        usage=Usage(
            input_tokens=100,
            output_tokens=10,
            cached_input_tokens=20,
            cache_write_input_tokens=30,
        ),
        cost_usd=NumericMeasurement(value=0.2, provenance="observed"),
        latency_seconds=NumericMeasurement(value=0.4, provenance="observed"),
    )
    second = OperationEconomics(
        usage=Usage(
            input_tokens=50,
            output_tokens=5,
            cached_input_tokens=10,
            cache_write_input_tokens=15,
        ),
        cost_usd=NumericMeasurement(value=0.1, provenance="observed"),
        latency_seconds=NumericMeasurement(value=0.2, provenance="observed"),
    )
    partial = OperationEconomics(
        usage=Usage(input_tokens=20, output_tokens=2, cached_input_tokens=5),
        cost_usd=NumericMeasurement(value=0.05, provenance="observed"),
    )

    complete = combine_economics((first, second))
    mixed = combine_economics((first, partial))
    zero_write = combine_economics(
        (
            OperationEconomics(
                usage=Usage(
                    input_tokens=10,
                    output_tokens=1,
                    cached_input_tokens=2,
                    cache_write_input_tokens=0,
                ),
            ),
            OperationEconomics(
                usage=Usage(
                    input_tokens=10,
                    output_tokens=1,
                    cached_input_tokens=3,
                    cache_write_input_tokens=0,
                ),
            ),
        )
    )

    assert complete.usage == Usage(
        input_tokens=150,
        output_tokens=15,
        cached_input_tokens=30,
        cache_write_input_tokens=45,
    )
    assert mixed.usage == Usage(
        input_tokens=120,
        output_tokens=12,
        cached_input_tokens=25,
        cache_write_input_tokens=None,
    )
    assert zero_write.usage == Usage(
        input_tokens=20,
        output_tokens=2,
        cached_input_tokens=5,
        cache_write_input_tokens=0,
    )
    assert zero_write.usage is not None
    assert zero_write.usage.cache_write_input_tokens == 0


def test_combine_economics_cache_write_partial_mode_keeps_only_complete_subset() -> None:
    """Partial aggregation keeps cache-write totals only from the present subset."""
    priced = OperationEconomics(
        usage=Usage(
            input_tokens=10,
            output_tokens=2,
            cached_input_tokens=4,
            cache_write_input_tokens=2,
        ),
        cost_usd=NumericMeasurement(value=0.5, provenance="observed"),
    )
    unmetered = OperationEconomics()

    strict = combine_economics((priced, unmetered))
    relaxed = combine_economics((priced, unmetered), require_complete_usage=False)
    empty_relaxed = combine_economics((unmetered,), require_complete_usage=False)

    assert strict.usage is None
    assert relaxed.usage == priced.usage
    assert relaxed.usage is not None
    assert relaxed.usage.cache_write_input_tokens == 2
    assert empty_relaxed.usage is None
