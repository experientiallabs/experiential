"""Shared batch progress and result decoding checks."""

from __future__ import annotations

from exp.runtime.gateway.batch.contracts import BatchStatus
from exp.runtime.gateway.batch.provider_results import openai_status, parse_output_line


def test_unknown_provider_status_keeps_job_open() -> None:
    """An unfamiliar provider state leaves the job available for a later poll."""
    assert openai_status("queued") is BatchStatus.IN_PROGRESS


def test_output_error_retains_the_response_body_without_usage() -> None:
    """A failed line reports the provider error without billing its usage fields."""
    result = parse_output_line(
        {
            "custom_id": "line",
            "response": {
                "status_code": 429,
                "body": {"message": "quota exceeded", "usage": {"prompt_tokens": 12}},
            },
        }
    )
    assert result is not None and result.status_code == 429
    assert result.failure_reason == "quota exceeded"
    assert result.input_tokens == result.output_tokens == 0
