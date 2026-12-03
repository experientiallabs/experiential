"""The request-linked feedback wire contract for inference services."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, model_validator


class FeedbackInput(BaseModel):
    """Explicit supervision for one completed response.

    Attributes:
        feedback: A nonblank comment of up to 64 KiB in UTF-8.
        correction: Complete replacement text of up to 1 MiB. Empty text is a valid correction.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    feedback: str | None = None
    correction: str | None = None

    @model_validator(mode="after")
    def validate_content(self) -> "FeedbackInput":
        """Require at least one field and preserve the exact text the caller submitted."""
        if self.feedback is None and self.correction is None:
            raise ValueError("Provide feedback, correction, or both")
        if self.feedback is not None and not self.feedback.strip():
            raise ValueError("Feedback must contain non-whitespace text")
        for value, limit in ((self.feedback, 65536), (self.correction, 1048576)):
            if value is not None and ("\x00" in value or len(value.encode("utf-8")) > limit):
                raise ValueError("Feedback text is invalid or exceeds its size limit")
        return self


class FeedbackReceipt(BaseModel):
    """A committed observation without the original response or feedback text.

    Attributes:
        id: Unique observation ID, stable across an idempotent retry.
        object: The literal wire type.
        request_id: The inference response's request ID.
        created_at: Time the observation was committed.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    id: UUID
    object: Literal["feedback"] = "feedback"
    request_id: str
    created_at: datetime


def header_value(value: str) -> str:
    """Validate a request ID or idempotency key as one to 128 visible ASCII characters."""
    if not 1 <= len(value) <= 128 or any(not 33 <= ord(char) <= 126 for char in value):
        raise ValueError("Expected 1 to 128 visible ASCII characters without spaces")
    return value
