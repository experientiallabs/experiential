"""Provider-neutral usage, measurement provenance and operation totals."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

from pydantic import Field, field_validator, model_validator

from exp.common.core.artifacts import ContractModel


class Usage(ContractModel):
    """Provider-neutral token accounting for one operation.

    Cache-read and cache-write counts are subsets of ``input_tokens`` when present. They never
    replace the total input count and must not be added a second time by callers.
    ``output_tokens`` is total generated usage, including provider-reported reasoning tokens;
    reasoning is a subset and must not be added again.

    Attributes:
        input_tokens: Total observed input, including cache-read and cache-write subsets.
        output_tokens: Total observed generated tokens, including reasoning.
        cached_input_tokens: Observed read subset, or None when unreported.
        cache_write_input_tokens: Observed write subset, or None when unreported.
        cache_write_1h_input_tokens: Observed one-hour portion of writes; zero and None differ.
        cache_write_12h_input_tokens: Observed OpenAI 12-hour portion of writes, disjoint
            from the one-hour portion; None when the provider reported no lifetime split.
        reasoning_tokens: Observed reasoning portion of output, or None when unreported.
        service_tier: Explicitly returned processing tier; None uses the ordinary request basis.
    """

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cached_input_tokens: int | None = Field(default=None, ge=0)
    cache_write_input_tokens: int | None = Field(default=None, ge=0)
    cache_write_1h_input_tokens: int | None = Field(
        default=None, ge=0, exclude_if=lambda value: value is None
    )
    cache_write_12h_input_tokens: int | None = Field(
        default=None, ge=0, exclude_if=lambda value: value is None
    )
    reasoning_tokens: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    service_tier: str | None = Field(
        default=None, min_length=1, max_length=64, exclude_if=lambda value: value is None
    )


class NumericMeasurement(ContractModel):
    """A numeric value with explicit observed versus estimated provenance.

    Attributes:
        value: Finite measurement in the units of the containing field.
        provenance: Whether this measurement was observed or estimated.
    """

    value: float
    provenance: Literal["observed", "estimated"]

    @field_validator("value")
    @classmethod
    def _require_finite_value(cls, value: float) -> float:
        """Reject infinite measurements and NaN."""
        if not math.isfinite(value):
            raise ValueError("numeric measurements must be finite")
        return value


class OperationEconomics(ContractModel):
    """Usage, cost, and latency observed for one isolated operation.

    Attributes:
        provider_attempts: Observed dispatch attempts, or None when not reported.
        unbilled_attempts: Trusted pre-dispatch refusals included in provider_attempts. Zero is
            omitted from serialized evidence to preserve artifacts without admission retries.
        usage: Successful-response token accounting, when available.
        cost_usd: Observed or conservatively estimated provider charge.
        latency_seconds: Observed or estimated operation duration.
    """

    provider_attempts: int | None = Field(default=None, ge=1)
    unbilled_attempts: int = Field(default=0, ge=0, exclude_if=lambda value: value == 0)
    usage: Usage | None = None
    cost_usd: NumericMeasurement | None = None
    latency_seconds: NumericMeasurement | None = None

    @model_validator(mode="after")
    def validate_unbilled_attempts(self) -> OperationEconomics:
        """Require a complete observed attempt count before releasing known unpaid retries."""
        if self.unbilled_attempts and (
            self.provider_attempts is None or self.unbilled_attempts > self.provider_attempts
        ):
            raise ValueError("unbilled attempts require a matching observed total attempt count")
        return self


def combine_economics(
    records: Sequence[OperationEconomics],
    *,
    require_complete_usage: bool = True,
) -> OperationEconomics:
    """Aggregate per-operation economics without representing a partial total as complete.

    Args:
        records: Economics observed for each aggregated operation.
        require_complete_usage: When ``True``, report usage only if every record carries it.
            When ``False``, sum the records that report usage and omit usage only when all
            records lack it.

    Returns:
        One economics value. Cost and latency are summed only when every record exposes that
        measurement, preserving a clear unknown rather than a partial sum.
    """
    if not records:
        return OperationEconomics()
    usages = tuple(record.usage for record in records)
    present = tuple(item for item in usages if item is not None)
    usage: Usage | None = None
    if present and (not require_complete_usage or len(present) == len(usages)):
        usage = _sum_usage(present)
    return OperationEconomics(
        usage=usage,
        cost_usd=_sum_measurements(tuple(record.cost_usd for record in records)),
        latency_seconds=_sum_measurements(tuple(record.latency_seconds for record in records)),
    )


def _sum_usage(values: Sequence[Usage]) -> Usage:
    """Sum provider token usage without manufacturing missing cache counts.

    Args:
        values: Usage records reported by the aggregated operations.

    Returns:
        Summed input and output tokens, with cached and cache-write input tokens
        summed only when every record reports them.
    """
    cached = tuple(value.cached_input_tokens for value in values)
    cached_total: int | None = None
    if all(item is not None for item in cached):
        cached_total = sum(item for item in cached if item is not None)
    written = tuple(value.cache_write_input_tokens for value in values)
    written_total: int | None = None
    if all(item is not None for item in written):
        written_total = sum(item for item in written if item is not None)
    return Usage(
        input_tokens=sum(value.input_tokens for value in values),
        output_tokens=sum(value.output_tokens for value in values),
        cached_input_tokens=cached_total,
        cache_write_input_tokens=written_total,
        cache_write_1h_input_tokens=_sum_optional_counts(
            tuple(value.cache_write_1h_input_tokens for value in values)
        ),
        cache_write_12h_input_tokens=_sum_optional_counts(
            tuple(value.cache_write_12h_input_tokens for value in values)
        ),
        reasoning_tokens=_sum_optional_counts(tuple(value.reasoning_tokens for value in values)),
        service_tier=(
            values[0].service_tier
            if all(value.service_tier == values[0].service_tier for value in values)
            else None
        ),
    )


def _sum_optional_counts(values: Sequence[int | None]) -> int | None:
    """Sum one observed subset only when every constituent reports it."""
    return (
        sum(value for value in values if value is not None)
        if all(value is not None for value in values)
        else None
    )


def _sum_measurements(
    values: Sequence[NumericMeasurement | None],
) -> NumericMeasurement | None:
    """Sum a measurement series while retaining its weakest provenance.

    Args:
        values: Optional measurements from each aggregated operation.

    Returns:
        The summed measurement, or ``None`` when any operation omitted it.
    """
    present: list[NumericMeasurement] = []
    for value in values:
        if value is None:
            return None
        present.append(value)
    return NumericMeasurement(
        value=sum(item.value for item in present),
        provenance=(
            "observed" if all(item.provenance == "observed" for item in present) else "estimated"
        ),
    )
