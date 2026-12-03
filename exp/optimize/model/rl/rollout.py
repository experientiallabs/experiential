# Copyright (c) 2026 Experiential Labs. All rights reserved.
"""Privileged teacher context transport based on Miles PRs 2074 and 3292."""

from functools import lru_cache
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from exp.optimize.model.rl.config import load_config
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


@lru_cache(maxsize=1)
def _tokenizer(checkpoint: str, template_path: str | None) -> Tokenizer:
    """Share the pinned tokenizer within the rollout worker."""
    from miles.utils.processing_utils import (  # ty: ignore[unresolved-import]
        load_tokenizer,
    )

    return load_tokenizer(checkpoint, chat_template_path=template_path)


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


async def reward_func(args: RewardArgs, sample: Sample, **kwargs: object) -> float:
    """Attach teacher context; historical outcomes are never scalar rollout rewards."""
    del kwargs
    attach_teacher_context(sample, _tokenizer(args.hf_checkpoint, args.chat_template_path))
    config = load_config()
    metadata = TeacherMetadata.model_validate(sample.train_metadata)
    if len(metadata.teacher_prompt_ids) > config.max_teacher_input_tokens:
        raise ValueError("Teacher prompt exceeds its approved input budget")
    return 0.0


class RolloutDataSource(Protocol):
    """The deterministic batch boundary provided to native rollout generation."""

    def begin_rollout(self, rollout_id: int) -> None:
        """Select the random rows belonging to this exact rollout identity."""
        ...


def generate_rollout(
    args: object, rollout_id: int, data_source: RolloutDataSource, evaluation: bool = False
) -> object:
    """Delegate generation to stock Miles after selecting the deterministic batch."""
    from miles.rollout.sglang_rollout import (  # ty: ignore[unresolved-import]
        generate_rollout as native_generate,
    )

    if not evaluation:
        data_source.begin_rollout(rollout_id)
    return native_generate(args, rollout_id, data_source, evaluation=evaluation)


def convert_samples(args: object, samples: list[Sample]) -> dict[str, object]:
    """Carry teacher prompts through stock Miles's existing ragged target_tokens field."""
    from miles.ray.rollout.train_data_conversion import (  # ty: ignore[unresolved-import]
        convert_samples_to_train_data,
    )

    data = convert_samples_to_train_data(args, samples, {}, None, None)
    prompts = []
    for sample in samples:
        metadata = TeacherMetadata.model_validate(sample.train_metadata)
        if metadata.response_ids != sample.tokens[-sample.response_length :]:
            raise ValueError("Sampled response identity differs from teacher metadata")
        prompts.append(metadata.teacher_prompt_ids)
    data["target_tokens"] = prompts
    return data
