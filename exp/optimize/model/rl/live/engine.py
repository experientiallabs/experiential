"""Serve and collect a request using the registered native Miles session server."""

import json
import logging
from argparse import Namespace

import httpx
from miles.rollout.fully_async_data_buffer import DataBufferInput  # ty: ignore[unresolved-import]
from miles.rollout.generate_utils.openai_endpoint_utils import (  # ty: ignore[unresolved-import]
    OpenAIEndpointTracer,
)
from miles.utils.chat_template_utils.template import (  # ty: ignore[unresolved-import]
    apply_chat_template,
)
from miles.utils.processing_utils import load_tokenizer  # ty: ignore[unresolved-import]
from miles.utils.types import Sample  # ty: ignore[unresolved-import]

from exp.common.traces.feedback import FeedbackInput
from exp.optimize.model.rl.config import RunConfig
from exp.optimize.model.rl.live.buffer import ConstructorInput, LiveBuffer
from exp.optimize.model.rl.live.capture import Completion, experience
from exp.optimize.model.rl.live.records import ChatRequest, Experience, ReplaySample

logger = logging.getLogger(__name__)


class MilesEndpoint:
    """One pinned tokenizer and HTTP connection pool shared by the rollout actor."""

    def __init__(self, args: Namespace, config: RunConfig) -> None:
        """Load the same checkpoint-native template used by the session server."""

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
        ids = apply_chat_template(
            messages,
            tokenizer=self.tokenizer,
            tools=capture.tools or None,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=self.config.enable_thinking,
        )
        if not isinstance(ids, list) or not 0 < len(ids) <= self.config.max_teacher_input_tokens:
            raise ValueError("Teacher context exceeds the configured token limit")
        return ids

    async def complete(self, body: ChatRequest, origin: int) -> Completion:
        """Forward one request and collect its TITO record from the same session."""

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


def native_group(item: ReplaySample, index: int) -> object:
    """Build a trainable group without rerunning inference or retokenizing any student data."""

    sample = Sample(
        group_index=index,
        index=index,
        tokens=[*item.prompt_ids, *item.response_ids],
        response_length=len(item.response_ids),
        rollout_log_probs=item.logprobs,
        loss_mask=item.loss_mask,
        reward=0.0,
        status=Sample.Status.COMPLETED,
        metadata={
            "request_id": item.request_id,
            "behavior_policy_step": item.policy_step,
            "engine_version": item.engine_version,
        },
        train_metadata={"teacher_prompt_ids": item.teacher_ids, "response_ids": item.response_ids},
    )
    return DataBufferInput(prompt_group=[sample], group=[sample])


class MilesBuffer(LiveBuffer):
    """Install the native session server and group builder on the durable feedback buffer."""

    def __init__(self, input: ConstructorInput) -> None:
        """Bind the pinned Miles interfaces for this rollout actor."""
        super().__init__(input, MilesEndpoint, native_group)
