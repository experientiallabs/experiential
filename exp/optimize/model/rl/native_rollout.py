"""Data-source and rollout hooks executed by the pinned Miles runtime."""

import logging
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from miles.ray.rollout.train_data_conversion import (  # ty: ignore[unresolved-import]
    convert_samples_to_train_data,
)
from miles.rollout.base_types import RolloutFnTrainOutput  # ty: ignore[unresolved-import]
from miles.rollout.sglang_rollout import (  # ty: ignore[unresolved-import]
    generate_rollout as native_generate,
)
from miles.utils.processing_utils import (  # ty: ignore[unresolved-import]
    load_tokenizer,
)
from miles.utils.types import Sample  # ty: ignore[unresolved-import]

from exp.common.core.files import write_text_atomic
from exp.optimize.model.rl.config import load_config
from exp.optimize.model.rl.dapo import TraceDataset
from exp.optimize.model.rl.data import RandomCursor, read_rows, render_views
from exp.optimize.model.rl.rollout import (
    Metadata,
    RewardArgs,
    RolloutDataSource,
    Tokenizer,
    attach_teacher_context,
)
from exp.optimize.model.rl.runtime import TeacherMetadata


class DataArgs(Protocol):
    """Native data settings checked against the one-response-per-prompt contract."""

    n_samples_per_prompt: int
    hf_checkpoint: str
    chat_template_path: str | None


class _OmitPreview(logging.Filter):
    """Keep sampled text out of the Miles progress log."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Remove the stock sample previews while keeping timing and count metrics."""
        message = record.getMessage().lower()
        return "text_preview=" not in message and "first sample" not in message


class FeedbackDataSource:
    """Native Miles data-source extension, without a second training loop."""

    def __init__(self, args: DataArgs) -> None:
        """Validate every prompt up front so the sampler never silently drops long rows."""

        if args.n_samples_per_prompt != 1:
            raise ValueError("SDPO requires one fresh response per prompt")
        logging.getLogger("miles.rollout.sglang_rollout").addFilter(_OmitPreview())
        self.config = load_config()
        self.dataset = read_rows(self.config)
        tokenizer = load_tokenizer(args.hf_checkpoint, chat_template_path=args.chat_template_path)
        self.views = [
            render_views(row, tokenizer, enable_thinking=self.config.enable_thinking)
            for row in self.dataset
        ]
        for student, teacher in self.views:
            if (
                len(tokenizer.encode(student, add_special_tokens=False))
                > self.config.max_student_input_tokens
            ):
                raise ValueError("Student prompt exceeds its approved budget; no rows were dropped")
            if (
                len(tokenizer.encode(teacher, add_special_tokens=False))
                > self.config.max_teacher_input_tokens
            ):
                raise ValueError("Teacher prompt exceeds its approved budget; no rows were dropped")
        self.cursor = RandomCursor(len(self.dataset), self.config.seed)
        self.rollout_end = 0

    def begin_rollout(self, rollout_id: int) -> None:
        """Seek by batch identity so incomplete async prefetches are regenerated exactly."""
        self.cursor.position = rollout_id * self.config.batch_size
        self.rollout_end = self.cursor.position + self.config.batch_size

    def get_samples(self, num_samples: int) -> list[list[object]]:
        """Construct fresh native samples; labels are carried only in teacher metadata."""

        if self.cursor.position + num_samples > self.rollout_end:
            raise ValueError("SDPO cannot oversample beyond the approved fresh batch")
        start = self.cursor.position
        result = []
        for index, row_index in enumerate(self.cursor.take(num_samples), start=start):
            row = self.dataset[row_index]
            student, teacher = self.views[row_index]
            metadata = Metadata(
                teacher_prompt=teacher,
                example_id=row.example_id,
                feedback_source="dataset",
            ).model_dump()
            result.append(
                [Sample(index=index, group_index=index, prompt=student, metadata=metadata)]
            )
        return result

    def add_samples(self, samples: list[list[object]]) -> None:
        """Refuse aborted or oversampled batches instead of silently changing the batch."""
        if samples:
            raise RuntimeError("SDPO does not discard or replay aborted/oversampled prompts")

    def save(self, directory: Path) -> None:
        """Write the cursor inside Miles's atomic rollout-checkpoint directory."""
        directory.mkdir(parents=True, exist_ok=True)
        write_text_atomic(directory / "dataset.sha256", self.config.digest)

    def load(self, directory: Path) -> None:
        """Resume the exact next random sample, refusing configuration drift."""
        if (directory / "dataset.sha256").read_text() != self.config.digest:
            raise ValueError("Dataset or settings changed since the checkpoint")

    def get_buffer_length(self) -> int:
        """Report the absence of a stale rollout buffer."""
        return 0


class DapoSource(TraceDataset):
    """Adapt the frozen trace dataset to native groups of sampled actions."""

    def batch(self, update: int) -> list[list[object]]:
        """Construct new Miles samples, preserving observed tokens, masks and probabilities."""

        count = self.config.batch_size // self.config.group_size
        cursor = RandomCursor(len(self.dataset), self.config.seed, update * count)
        batch = []
        for position, selected in enumerate(cursor.take(count), start=update * count):
            group, advantages = self.dataset[selected]
            samples = []
            for offset, (attempt, advantage) in enumerate(
                zip(group.attempts, advantages, strict=True)
            ):
                samples.append(
                    Sample(
                        index=position * self.config.group_size + offset,
                        group_index=position,
                        prompt=group.example_id,
                        tokens=[*group.prompt_ids, *attempt.tokens],
                        response_length=len(attempt.tokens),
                        rollout_log_probs=list(attempt.logprobs),
                        loss_mask=list(attempt.loss_mask),
                        reward=attempt.shaped_reward(self.config),
                        metadata={"dapo_advantage": advantage},
                        status=Sample.Status.TRUNCATED
                        if attempt.truncated
                        else Sample.Status.COMPLETED,
                    )
                )
            batch.append(samples)
        return batch


@lru_cache(maxsize=1)
def _tokenizer(checkpoint: str, template_path: str | None) -> Tokenizer:
    """Share the pinned tokenizer within the rollout worker."""

    return load_tokenizer(checkpoint, chat_template_path=template_path)


async def reward_func(args: RewardArgs, sample: Sample, **kwargs: object) -> float:
    """Attach teacher context; historical outcomes are never scalar rollout rewards."""
    del kwargs
    attach_teacher_context(sample, _tokenizer(args.hf_checkpoint, args.chat_template_path))
    config = load_config()
    metadata = TeacherMetadata.model_validate(sample.train_metadata)
    if len(metadata.teacher_prompt_ids) > config.max_teacher_input_tokens:
        raise ValueError("Teacher prompt exceeds its approved input budget")
    return 0.0


def generate_rollout(
    args: object, rollout_id: int, data_source: RolloutDataSource, evaluation: bool = False
) -> object:
    """Delegate generation to stock Miles after selecting the deterministic batch."""

    if not evaluation:
        data_source.begin_rollout(rollout_id)
    return native_generate(args, rollout_id, data_source, evaluation=evaluation)


def convert_samples(args: object, samples: list[Sample]) -> dict[str, object]:
    """Carry teacher prompts through stock Miles's existing ragged target_tokens field."""

    data = convert_samples_to_train_data(args, samples, {}, None, None)
    prompts = []
    for sample in samples:
        metadata = TeacherMetadata.model_validate(sample.train_metadata)
        if metadata.response_ids != sample.tokens[-sample.response_length :]:
            raise ValueError("Sampled response identity differs from teacher metadata")
        prompts.append(metadata.teacher_prompt_ids)
    data["target_tokens"] = prompts
    return data


def generate(
    args: object, rollout_id: int, data_source: DapoSource, evaluation: bool = False
) -> object:
    """Return a complete training batch to the native Miles rollout executor."""

    del args
    if evaluation:
        raise ValueError("Use a separate held-out dataset for evaluation")
    return RolloutFnTrainOutput(samples=data_source.batch(rollout_id))
