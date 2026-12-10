"""Canonical source-independent rendering and hashing for structured SFT examples."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Literal

from pydantic import Field

from exp.common.core.artifacts import (
    ContractModel,
    Sha256,
    canonical_jsonl_bytes,
    sha256_bytes,
    sha256_json,
)
from exp.common.models import AssistantAction
from exp.common.tasks import ToolSchema
from exp.optimize.evaluation.datasets.contracts import (
    AssistantActionEvent,
    PartitionedSFTExample,
    SFTContextEvent,
    SFTMessage,
    ToolEvent,
)


class CanonicalSFTAssistantAction(ContractModel):
    """One canonical prior assistant action without source-only approval metadata."""

    kind: Literal["assistant"] = "assistant"
    action: AssistantAction


CanonicalSFTContextEvent = Annotated[
    SFTMessage | CanonicalSFTAssistantAction | ToolEvent,
    Field(discriminator="kind"),
]


class CanonicalSFTTurn(ContractModel):
    """The source-independent task, ordered context, and complete assistant-action target."""

    task: str
    history: tuple[CanonicalSFTContextEvent, ...]
    target: AssistantAction
    tools: tuple[ToolSchema, ...] = Field(default=(), exclude_if=lambda value: not value)


def context_target_fingerprint(
    *,
    task: str,
    history: tuple[SFTContextEvent, ...],
    target: AssistantAction,
    tools: tuple[ToolSchema, ...] = (),
) -> Sha256:
    """Return the stable SHA-256 fingerprint used for lineage union and deduplication."""
    return sha256_json(_canonical_turn(task=task, history=history, target=target, tools=tools))


def canonical_partitioned_rows_jsonl(rows: Sequence[PartitionedSFTExample]) -> bytes:
    """Render ordered partitioned SFT rows as deterministic newline-terminated JSONL.

    Args:
        rows: Already ordered examples to serialize into the frozen dataset payload.

    Returns:
        Canonical JSONL bytes, or empty bytes when no examples are present.
    """
    return canonical_jsonl_bytes(rows)


def partitioned_rows_sha256(rows: Sequence[PartitionedSFTExample]) -> Sha256:
    """Return the SHA-256 digest of persisted canonical partitioned SFT JSONL rows."""
    return sha256_bytes(canonical_partitioned_rows_jsonl(rows))


def _canonical_turn(
    *,
    task: str,
    history: tuple[SFTContextEvent, ...],
    target: AssistantAction,
    tools: tuple[ToolSchema, ...] = (),
) -> CanonicalSFTTurn:
    """Build one typed canonical turn from source-visible context and its assistant target."""
    return CanonicalSFTTurn(
        task=task,
        history=tuple(_canonical_event(event) for event in history),
        target=target,
        tools=tools,
    )


def _canonical_event(event: SFTContextEvent) -> CanonicalSFTContextEvent:
    """Remove source-only approval metadata while preserving one context event exactly."""
    if isinstance(event, SFTMessage | ToolEvent):
        return event
    if isinstance(event, AssistantActionEvent):
        return CanonicalSFTAssistantAction(action=event.action)
    raise ValueError("canonical SFT context cannot contain an infrastructure failure")
