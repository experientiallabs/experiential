"""Public feedback implementations accept both forms of supervision independently."""

import pytest
from pydantic import ValidationError

from exp.common.traces.feedback import FeedbackInput, header_value


def test_empty_replacement_and_utf8_limits() -> None:
    """Preserve valid empty corrections and enforce UTF-8 and header bounds."""
    assert FeedbackInput(correction="").correction == ""
    assert FeedbackInput(feedback="  ok  ").feedback == "  ok  "
    with pytest.raises(ValidationError):
        FeedbackInput()
    with pytest.raises(ValidationError):
        FeedbackInput(feedback="é" * 32769)
    with pytest.raises(ValueError):
        header_value("two values")
