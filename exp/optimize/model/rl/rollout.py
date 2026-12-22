# Copyright (c) 2026 Experiential Labs. All rights reserved.
"""Pair the feedback-conditioned teacher prompt with the student's sampled response tokens."""

from typing import Protocol

from pydantic import BaseModel, ConfigDict

from exp.optimize.model.rl.runtime import TeacherMetadata


class Metadata(BaseModel):
    """Pre-rendered privileged prompt; outcome fields never enter student input.

    Attributes:
        teacher_prompt: Rendered feedback-conditioned prompt.
        example_id: Original trace example identifier.
        feedback_source: Origin of the written supervision.
    """

    model_config = ConfigDict(extra="forbid", strict=True)
    teacher_prompt: str
    example_id: str
    feedback_source: str


class Sample(Protocol):
    """The native Miles sample fields this reward hook consumes."""

    tokens: list[int]
    response_length: int
    metadata: dict[str, object]
    train_metadata: dict[str, object] | None


class RewardArgs(Protocol):
    """Tokenizer identity from the native Miles invocation."""

    hf_checkpoint: str
    chat_template_path: str | None


class Tokenizer(Protocol):
    """Only teacher context is tokenized; response IDs are always preserved."""

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        """Encode a newly constructed context exactly once."""
        ...


def attach_teacher_context(sample: Sample, tokenizer: Tokenizer) -> None:
    """Carry the privileged context and response identity through native train_metadata."""
    metadata = Metadata.model_validate(sample.metadata)
    if not metadata.teacher_prompt.strip():
        raise ValueError("Missing privileged teacher prompt")
    if sample.response_length <= 0 or sample.response_length >= len(sample.tokens):
        raise ValueError("SDPO requires a nonempty student prompt and response")
    prompt_ids = tokenizer.encode(metadata.teacher_prompt, add_special_tokens=False)
    response_ids = sample.tokens[-sample.response_length :]
    sample.train_metadata = TeacherMetadata(
        teacher_prompt_ids=prompt_ids,
        response_ids=list(response_ids),
    ).model_dump()


class RolloutDataSource(Protocol):
    """The deterministic batch boundary provided to native rollout generation."""

    def begin_rollout(self, rollout_id: int) -> None:
        """Select the random rows belonging to this exact rollout identity."""
        ...
