"""Check forecast pricing without opening a gateway session."""

import pytest

from exp.build.base.costs import TokenForecast
from exp.runtime.gateway.reservation_tokenizer import count_reservation_tokens
from exp.runtime.models.gateway import GatewayModel


def test_forecast_prices_each_token_once_and_removes_paid_calls() -> None:
    """Only measured prompt text and projected replies contribute to the forecast."""
    model = GatewayModel(
        identity="chat",
        kind="chat",
        context_tokens=8192,
        max_output_tokens=1024,
        input_usd_per_million=1.0,
        output_usd_per_million=4.0,
    )
    forecast = TokenForecast()
    assert forecast.cost_usd(model) == 0
    for _ in range(2):
        forecast.chat("Review", {"topic": "café"}, 33)
    tokens = count_reservation_tokens("Review") + count_reservation_tokens('{"topic":"café"}')
    expected = (tokens + 4 * 33) / 1e6
    assert forecast.cost_usd(model) == pytest.approx(2 * expected)
    assert forecast.cost_usd(model, completed=1) == pytest.approx(expected)
    assert forecast.cost_usd(model, completed=3) == 0
