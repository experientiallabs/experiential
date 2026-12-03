# Copyright (c) 2026 Experiential Labs. All rights reserved.
"""Typed prompt construction and a resumable, random Miles data source."""

import hashlib
import json
import random
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from exp.optimize.model.rl.config import RunConfig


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
