"""Price candidate calls using the same frozen schedules as the runtime."""

import pytest

from exp.common.models import CandidateTokenPrice, GatewayLongContextTier, GatewayTokenPrices, Usage
from exp.eval import candidate_usage_cost


def test_long_context_prices_apply_to_each_request() -> None:
    """A request reaching the published threshold is charged at the long-context rate."""
    prices = GatewayTokenPrices(
        input_nano_usd_per_million_tokens=1_000_000_000,
        output_nano_usd_per_million_tokens=2_000_000_000,
        long_context=GatewayLongContextTier(
            input_threshold_tokens=200_000,
            input_nano_usd_per_million_tokens=2_000_000_000,
            output_nano_usd_per_million_tokens=4_000_000_000,
        ),
    )
    price = CandidateTokenPrice(
        candidate_alias="alpha",
        token_prices=prices,
        input_usd_per_million_tokens=1,
        output_usd_per_million_tokens=2,
    )
    for size, expected in ((100_000, 0.10002), (200_000, 0.40004)):
        cost = candidate_usage_cost(
            Usage(
                input_tokens=size,
                output_tokens=10,
                cached_input_tokens=0,
                cache_write_input_tokens=0,
                reasoning_tokens=0,
            ),
            price,
        )
        assert cost is not None
        assert cost.value == pytest.approx(expected)
        assert cost.provenance == "estimated"


def test_unpriced_cache_usage_is_not_free() -> None:
    """A missing rate makes a comparison incomplete instead of discounting the candidate."""
    price = CandidateTokenPrice(
        candidate_alias="alpha", input_usd_per_million_tokens=1, output_usd_per_million_tokens=2
    )
    usage = Usage(input_tokens=20, output_tokens=3, cached_input_tokens=12)
    assert candidate_usage_cost(usage, price) is None
