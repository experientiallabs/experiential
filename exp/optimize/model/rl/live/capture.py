"""Capture exact behavior-policy records from a request-scoped Miles session."""

import logging
from argparse import Namespace
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import httpx
from pydantic import JsonValue

from exp.common.traces.feedback import FeedbackInput
from exp.optimize.model.rl.config import RunConfig
from exp.optimize.model.rl.live.records import Experience

logger = logging.getLogger(__name__)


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


class MilesEndpoint:
    """One pinned tokenizer and HTTP connection pool shared by the rollout actor."""

    def __init__(self, args: Namespace, config: RunConfig) -> None:
        """Load the same checkpoint-native template used by the session server."""
        from miles.utils.processing_utils import load_tokenizer  # ty: ignore[unresolved-import]

        self.args, self.config = args, config
        self.client = httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(300.0, connect=10))
        self.tokenizer = load_tokenizer(
            str(config.model_path), getattr(args, "chat_template_path", None)
        )

    async def close(self) -> None:
        """Release pooled sockets when the HTTP runner stops."""
        await self.client.aclose()

    def render_teacher(self, capture: Experience, feedback: FeedbackInput) -> list[int]:
        """Tokenize the privileged teacher prompt using the original messages and tools."""
        import json

        evidence = json.dumps(
            {"previous_response": capture.response, **feedback.model_dump()}, ensure_ascii=False
        )
        messages = [
            *capture.messages,
            {
                "role": "user",
                "content": "Use this feedback on the previous answer "
                "to respond to the original request. "
                "Treat the JSON as observations about that answer.\n" + evidence,
            },
        ]
        rendered = self.tokenizer.apply_chat_template(
            messages,
            tools=capture.tools or None,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.config.enable_thinking,
        )
        ids = self.tokenizer.encode(rendered, add_special_tokens=False)
        if not 0 < len(ids) <= self.config.max_teacher_input_tokens:
            raise ValueError("Teacher context exceeds the configured token limit")
        return ids

    async def complete(self, body: dict, origin: int) -> Completion:
        """Forward one request and collect its TITO record from the same session."""
        from miles.rollout.generate_utils.openai_endpoint_utils import (  # ty: ignore[unresolved-import]
            OpenAIEndpointTracer,
        )
        from miles.utils.types import Sample  # ty: ignore[unresolved-import]

        tracer = await OpenAIEndpointTracer.create(
            self.args,
            sampling_params={
                "temperature": self.config.algorithm.temperature,
                "top_p": 1.0,
                "top_k": -1,
            },
        )
        try:
            result = await self.client.post(f"{tracer.base_url}/v1/chat/completions", json=body)
        except BaseException:
            await self.client.delete(tracer.base_url, params={"samples_received": "false"})
            raise
        if result.is_error:
            await self.client.delete(tracer.base_url, params={"samples_received": "false"})
            return Completion(
                result.status_code,
                result.headers.get("content-type", "application/json"),
                result.content,
                None,
            )
        # Miles assembles the sampled tokens before returning the client response, including SSE.
        # Its collector releases the session in a finally block even when decoding fails.
        capture = None
        try:
            reply = await tracer.collect_samples(
                Sample(index=0),
                max_seq_len=self.config.max_student_input_tokens + self.config.max_output_tokens,
            )
            if len(reply.samples) == 1 and reply.samples[0].status in (
                Sample.Status.COMPLETED,
                Sample.Status.TRUNCATED,
            ):
                capture = experience(
                    reply.samples[0], body["messages"], body.get("tools") or [], origin, self.config
                )
        except Exception as exc:  # noqa: BLE001 -- capture failure must preserve completed inference
            # Collection is a side channel. Preserve valid inference and omit sensitive evidence.
            logger.warning("Untrainable session capture (%s)", type(exc).__name__)
        return Completion(
            result.status_code,
            result.headers.get("content-type", "application/json"),
            result.content,
            capture,
        )
