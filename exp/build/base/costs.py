"""Local forecasts of successful model work, independent of spend authorization."""

from dataclasses import dataclass

from exp.common.core.artifacts import JsonObject, canonical_json_bytes
from exp.runtime.gateway.reservation_tokenizer import count_reservation_tokens
from exp.runtime.models.gateway import GatewayModel


@dataclass
class TokenForecast:
    """Accumulate a single role's projected workload before payment or retries.

    Attributes:
        calls: Logical requests, with each decision batch counted once.
        input_tokens: Total projected billable input, including repeated question state.
        output_tokens: Total projected completions, excluding speculative repairs.
    """

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def chat(self, instructions: str, payload: JsonObject, reply_tokens: int) -> None:
        """Count the two prompt messages sent by the gateway and a projected reply."""
        self.calls += 1
        self.input_tokens += count_reservation_tokens(instructions)
        self.input_tokens += count_reservation_tokens(canonical_json_bytes(payload).decode())
        self.output_tokens += reply_tokens

    def cost_usd(self, model: GatewayModel, *, completed: int = 0) -> float:
        """Price the remaining fraction at the pinned rates and mean cost per call."""
        if self.calls <= completed:
            return 0.0
        amount = model.tariff().cost_usd(self.input_tokens, self.output_tokens)
        if amount is None:
            raise ValueError("Cannot price the forecast. Check the gateway model rates.")
        return amount * ((self.calls - completed) / self.calls)
