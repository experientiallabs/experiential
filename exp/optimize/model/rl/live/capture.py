"""Capture exact behavior-policy records from a request-scoped Miles session."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from pydantic import JsonValue

from exp.optimize.model.rl.config import RunConfig
from exp.optimize.model.rl.live.records import Experience


class VersionSpan(Protocol):
    """Half-open absolute token range stamped by the inference engine."""

    version: str
    abs_start: int
    abs_end: int


class VersionCall(Protocol):
    """Version metadata for one OpenAI call inside the session."""

    spans: Sequence[VersionSpan]
    prefill_spans: Sequence[VersionSpan]


class CapturedSample(Protocol):
    """Miles fields produced by its session server from actual engine output."""

    response_length: int
    tokens: list[int]
    response: str
    rollout_log_probs: list[float] | None
    loss_mask: list[int] | None
    weight_versions: Sequence[VersionCall]


def experience(
    sample: CapturedSample,
    messages: list[dict[str, JsonValue]],
    tools: list[dict[str, JsonValue]],
    origin: int,
    config: RunConfig,
) -> Experience:
    """Accept one complete, single-policy decode with original input IDs and log probabilities."""
    length, total = sample.response_length, len(sample.tokens)
    start = total - length
    if (
        not 0 < start <= config.max_student_input_tokens
        or not 0 < length <= config.max_output_tokens
    ):
        raise ValueError("Request exceeds the replay token limits")
    if (
        len(sample.weight_versions) != 1
        or sample.loss_mask is None
        or sample.rollout_log_probs is None
    ):
        raise ValueError("Incomplete single-request sampling evidence")
    cursor = start
    versions = set()
    call = sample.weight_versions[0]
    for span in call.spans:
        if (
            span.abs_start != cursor
            or not cursor < span.abs_end <= total
            or not str(span.version).isdigit()
        ):
            raise ValueError("Unversioned or noncontiguous sampling evidence")
        versions.add(int(span.version))
        cursor = span.abs_end
    if cursor != total or len(versions) != 1:
        raise ValueError("The response spans multiple policies or has incomplete coverage")
    version = versions.pop()
    if any(str(span.version) != str(version) for span in call.prefill_spans):
        raise ValueError("The cached prompt spans another policy")
    return Experience.model_validate(
        dict(
            messages=messages,
            tools=tools,
            response=sample.response,
            prompt_ids=sample.tokens[:start],
            response_ids=sample.tokens[start:],
            logprobs=sample.rollout_log_probs,
            loss_mask=sample.loss_mask,
            policy_step=origin + version,
            engine_version=version,
        )
    )


@dataclass(frozen=True)
class Completion:
    """Opaque client response plus its independent training capture.

    Attributes:
        status: HTTP status from the registered Miles session server.
        content_type: JSON or OpenAI event stream media type.
        body: Response bytes, including original tool calls and reasoning.
        capture: Trainable experience when the model completed with full evidence.
    """

    status: int
    content_type: str
    body: bytes
    capture: Experience | None
