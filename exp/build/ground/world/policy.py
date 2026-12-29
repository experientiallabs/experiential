"""Internal limits shared by evidence selection, forecasting, generation and replay."""

from __future__ import annotations

from typing import Self

from pydantic import Field, model_validator

from exp.common.core.artifacts import ContractModel
from exp.runtime.models.gateway import GatewayModel

LOW_REASONING_OUTPUT_TOKENS = 32768


class CompilerPolicy(ContractModel):
    """Budget for one family, independent of the number of recorded requests.

    Attributes:
        description_chars: Maximum declaration length, retaining both ends on overflow.
        constraints: Maximum number of corroborated declarations highlighted during revision.
        sequences: Maximum number of observed action paths in the revision.
        path_length: Maximum number of successive actions in one path.
        reasoning_tokens: Headroom for reasoning before producing the requested JSON.
        target_tokens: Approximate JSON target for a complex family and forecast size.
        repair_tokens: Shorter target for a corrected response.
        spec_tokens: Maximum canonical JSON size accepted as a draft or revision.
        private_tokens: Maximum compiled text added to the private simulator prompt.
        margin_tokens: Room for the message envelope, JSON separators and repair feedback.
        workers: Number of independent families compiled at once.
        focus_share: Positive share of scored requests that warrants an explicit
            second look. The full inventory remains available, including rare signals.
    """

    description_chars: int = Field(default=4096, ge=64)
    constraints: int = Field(default=32, ge=1)
    sequences: int = Field(default=96, ge=1)
    path_length: int = Field(default=8, ge=2)
    reasoning_tokens: int = Field(default=262144, ge=0)
    target_tokens: int = Field(default=7000, ge=1)
    repair_tokens: int = Field(default=6000, ge=1)
    spec_tokens: int = Field(default=65536, ge=2048)
    private_tokens: int = Field(default=32768, ge=1)
    margin_tokens: int = Field(default=1024, ge=1)
    workers: int = Field(default=4, ge=1)
    focus_share: float = Field(default=0.5, gt=0, le=1)

    @model_validator(mode="after")
    def _budget(self) -> Self:
        """Keep forecasted generation within the actual completion limit."""
        if not self.repair_tokens <= self.target_tokens <= self.spec_tokens:
            raise ValueError(
                "Keep repair and draft targets within the specification and reply budgets."
            )
        return self

    def require_capacity(self, model: GatewayModel) -> None:
        """Reject a compiler unable to produce a complete response before spending."""
        if model.kind != "chat" or model.max_output_tokens < 2048:
            raise ValueError("Choose a chat compiler with at least 2048 output tokens.")

    def completion_limit(self, model: GatewayModel) -> int:
        """Cap the joint reasoning and JSON allowance at the pinned deployment limits.

        Reserve at least half the context for evidence. The other half must fit
        both a prior draft and the new completion. A draft cannot exceed either
        the structured size limit or the completion allowance that produced it.
        """
        available = model.context_tokens // 2
        with_draft = max(available // 2, available - self.spec_tokens)
        return min(self.reasoning_tokens + self.spec_tokens, model.max_output_tokens, with_draft)


POLICY = CompilerPolicy()


def description(text: str, limit: int) -> str:
    """Preserve trailing constraints and mark the omitted middle of oversized declarations."""
    if len(text) <= limit:
        return text
    marker = " [...] "
    head = (limit - len(marker)) // 2
    tail = limit - len(marker) - head
    return text[:head] + marker + text[-tail:]
