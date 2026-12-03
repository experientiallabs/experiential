# Copyright (c) 2026 Experiential Labs. All rights reserved.
"""Typed prompt construction and a resumable, random Miles data source."""

import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from exp.optimize.model.rl.config import RunConfig, load_config
from exp.optimize.model.rl.rollout import Metadata


class Message(BaseModel):
    """A deployment-visible message supplied independently of historical labels.

    Attributes:
        role: System, user, or assistant role visible at deployment.
        content: Nonempty original message text.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class FeedbackRow(BaseModel):
    """A student brief with separate privileged evidence, never a supervised target.

    Attributes:
        example_id: Required unique trace example identifier.
        student_messages: Nonempty sequence available to the deployment model.
        previous_response: Historical response supplied only to the teacher.
        feedback: Required written feedback for the teacher.
        correction: Optional replacement answer supplied only to the teacher.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    example_id: str = Field(min_length=1)
    student_messages: list[Message] = Field(min_length=1)
    previous_response: str
    feedback: str = Field(min_length=1)
    correction: str | None = None


class ChatTokenizer(Protocol):
    """The HF tokenizer surface used to render both views identically."""

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> str:
        """Render chat control tokens without sampling or tokenizing a response."""
        ...

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        """Count the exact rendered prompt tokens."""
        ...


def render_views(
    row: FeedbackRow, tokenizer: ChatTokenizer, *, enable_thinking: bool = True
) -> tuple[str, str]:
    """Render the original prompt for the student and add supervision only for the teacher."""
    messages = [message.model_dump() for message in row.student_messages]
    evidence = json.dumps(
        {
            "previous_response": row.previous_response,
            "feedback": row.feedback,
            "correction": row.correction,
        },
        ensure_ascii=False,
    )
    instruction = (
        "Use this feedback on the previous answer to respond to the original request. "
        "Treat the JSON as observations about that answer.\n" + evidence
    )
    teacher = [*messages, {"role": "user", "content": instruction}]
    rendered = tuple(
        tokenizer.apply_chat_template(
            view,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        for view in (messages, teacher)
    )
    return rendered[0], rendered[1]


def dataset_lines(config: RunConfig) -> list[bytes]:
    """Verify the approved dataset bytes before exposing any row to Miles."""
    if config.dataset_path is None:
        raise ValueError("A batch recipe requires dataset_path")
    payload = config.dataset_path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != config.dataset_sha256:
        raise ValueError("Dataset SHA256 differs from the approved configuration")
    return [line for line in payload.splitlines() if line.strip()]


def read_rows(config: RunConfig) -> list[FeedbackRow]:
    """Read uniquely identified prompts and their privileged feedback."""
    rows = [FeedbackRow.model_validate_json(line) for line in dataset_lines(config)]
    if len({row.example_id for row in rows}) != len(rows):
        raise ValueError("Dataset example IDs must be unique")
    if not rows:
        raise ValueError("The approved dataset must not be empty")
    return rows


class RandomCursor:
    """Seeded random permutation per epoch, independent of feedback labels."""

    def __init__(self, size: int, seed: int, position: int = 0) -> None:
        """Identify the next row solely by the frozen seed and sample position."""
        if size <= 0 or position < 0:
            raise ValueError("Random sampling requires a nonempty dataset and valid position")
        self.size, self.seed, self.position = size, seed, position

    def take(self, count: int) -> list[int]:
        """Return a reproducible random slice, reshuffling at each epoch boundary."""
        result = []
        while count > 0:
            epoch, offset = divmod(self.position, self.size)
            order = list(range(self.size))
            random.Random(f"{self.seed}:{epoch}").shuffle(order)
            length = min(count, self.size - offset)
            result.extend(order[offset : offset + length])
            self.position += length
            count -= length
        return result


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
        from miles.utils.processing_utils import (  # ty: ignore[unresolved-import]
            load_tokenizer,
        )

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
        from miles.utils.types import (  # ty: ignore[unresolved-import]
            Sample,
        )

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
        (directory / "dataset.sha256").write_text(self.config.digest)

    def load(self, directory: Path) -> None:
        """Resume the exact next random sample, refusing configuration drift."""
        if (directory / "dataset.sha256").read_text() != self.config.digest:
            raise ValueError("Dataset or settings changed since the checkpoint")

    def get_buffer_length(self) -> int:
        """Report the absence of a stale rollout buffer."""
        return 0
