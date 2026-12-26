"""Classify in-memory chat evidence for text replay and workload mining.

A user request is a mining candidate even when the recording ends before the
assistant answers. Screen the entire conversation for tools before accepting
any of its turns. The caller owns source access and persistence.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Literal, Self, cast

from pydantic import Field, field_validator, model_validator

from exp.common.core.artifacts import (
    ContractModel,
    JsonObject,
    assert_text_secret_free,
    redact_recorded_json,
)
from exp.common.traces import Trace
from exp.common.traces.ingest.trace_extensions import json_value
from exp.common.traces.ingest.vendor_records import message_role, message_text

type ChatRole = Literal["system", "developer", "user", "assistant"]


class ReplayInput(ContractModel):
    """One recorded chat with its original identities.

    Attributes:
        trace_id: Unique, nonsecret source occurrence ID.
        messages: Ordered recorded messages, including replies and tool activity.
        conversation_id: Optional trusted identity linking separate source records.
    """

    trace_id: str = Field(min_length=1, max_length=512)
    messages: tuple[JsonObject, ...] = Field(repr=False)
    conversation_id: str | None = Field(default=None, min_length=1, max_length=512)

    @field_validator("trace_id", "conversation_id")
    @classmethod
    def _opaque_id(cls, value: str | None) -> str | None:
        """Keep credentials out of provenance and exclusion summaries."""
        if value is not None:
            if not value.strip():
                raise ValueError("provide a nonblank source identifier")
            assert_text_secret_free(value)
        return value


class ReplayMessage(ContractModel):
    """One sanitized text message.

    Attributes:
        role: Original participant or instruction role.
        content: Recorded text with credentials redacted.
    """

    role: ChatRole
    content: str = Field(repr=False)


class ReplayTrace(ContractModel):
    """Text history stored once, with indices into the original message order.

    Attributes:
        trace_id: Source occurrence ID.
        conversation_id: Declared conversation ID, absent for independent traces.
        messages: Sanitized messages in order, including private recorded answers.
        incomplete: Positions of assistant replies that cannot be replay targets.
    """

    trace_id: str
    conversation_id: str | None
    messages: tuple[ReplayMessage, ...] = Field(repr=False)
    incomplete: frozenset[int] = frozenset()

    @property
    def conversation_key(self) -> tuple[str, str]:
        """Namespace explicit session IDs separately from independent trace IDs."""
        if self.conversation_id is not None:
            return ("conversation", self.conversation_id)
        return ("trace", self.trace_id)

    def user_turns(self) -> Iterator[int]:
        """Yield zero-based positions of user messages in source order."""
        return (i for i, m in enumerate(self.messages) if m.role == "user")

    def answer_at(self, turn_index: int) -> str | None:
        """Return only the complete assistant message immediately following this user."""
        if not 0 <= turn_index < len(self.messages) or self.messages[turn_index].role != "user":
            raise ValueError("choose a user message index from user_turns()")
        index = turn_index + 1
        if index == len(self.messages) or index in self.incomplete:
            return None
        reply = self.messages[index]
        return reply.content if reply.role == "assistant" and reply.content.strip() else None


class ReplayExclusion(ContractModel):
    """Content-free reason for omitting an entire source trace.

    Attributes:
        trace_id: Original ID for locating the affected source.
        reason: Disposition applied before extracting any prompts.
    """

    trace_id: str
    reason: Literal[
        "tool_call", "unsupported_content", "unsupported_role", "missing_user", "ambiguous_history"
    ]


class ReplayCorpus(ContractModel):
    """Eligible recordings and their exclusions.

    Attributes:
        traces: All usable histories, including those containing only mining drafts.
        exclusions: At most one diagnostic per rejected recording.
    """

    traces: tuple[ReplayTrace, ...]
    exclusions: tuple[ReplayExclusion, ...]

    @model_validator(mode="after")
    def _unique_sources(self) -> Self:
        """Reject repeated IDs even when the input is restored from serialized evidence."""
        seen: set[str] = set()
        for record in (*self.traces, *self.exclusions):
            if record.trace_id in seen:
                raise ValueError(
                    "duplicate trace_id, supply a distinct identity for each recording"
                )
            seen.add(record.trace_id)
        return self

    @property
    def replayable_count(self) -> int:
        """Count user turns with a complete recorded reply."""
        return sum(t.answer_at(i) is not None for t in self.traces for i in t.user_turns())

    @property
    def draft_count(self) -> int:
        """Count user turns that can be mined but cannot be replayed."""
        return sum(t.answer_at(i) is None for t in self.traces for i in t.user_turns())


_TOOL_KINDS = (
    "tool",
    "function",
    "tool_result",
    "function_call",
    "tool_use",
    "function_call_output",
    "tool_call",
)


def _uses_tool(message: JsonObject) -> bool:
    """Recognize action evidence, including malformed calls and orphaned results."""
    if message_role(message) in _TOOL_KINDS or message.get("finish_reason") in (
        "function_call",
        "tool_calls",
        "tool_use",
    ):
        return True
    if (
        message.get("tool_calls")
        or message.get("toolCalls")
        or any(
            message.get(key) is not None
            for key in (
                "function_call",
                "functionCall",
                "functionResponse",
                "tool_call_id",
                "tool_use_id",
            )
        )
    ):
        return True
    content = message.get("content")
    return isinstance(content, list) and any(
        isinstance(part, dict)
        and (
            part.get("type") in _TOOL_KINDS or "functionCall" in part or "functionResponse" in part
        )
        for part in content
    )


def _classify(record: ReplayInput) -> ReplayTrace | ReplayExclusion:
    """Check tool eligibility first, then retain text without silently dropping other media."""
    if any(_uses_tool(message) for message in record.messages):
        return ReplayExclusion(trace_id=record.trace_id, reason="tool_call")
    messages: list[ReplayMessage] = []
    incomplete: set[int] = set()
    for i, raw in enumerate(record.messages):
        role = message_role(raw)
        if role == "human":
            role = "user"
        if role not in ("system", "developer", "user", "assistant"):
            return ReplayExclusion(trace_id=record.trace_id, reason="unsupported_role")
        content = raw.get("content")
        if content is None and role == "assistant":
            content = ""
        if not isinstance(content, str) and not (
            isinstance(content, list)
            and all(
                isinstance(part, dict)
                and part.get("type") == "text"
                and isinstance(part.get("text"), str)
                for part in content
            )
        ):
            return ReplayExclusion(trace_id=record.trace_id, reason="unsupported_content")
        text, _ = redact_recorded_json(message_text(content))
        if not isinstance(text, str) or (role == "user" and not text.strip()):
            return ReplayExclusion(trace_id=record.trace_id, reason="unsupported_content")
        if role == "assistant" and (
            not text.strip()
            or raw.get("truncated")
            or raw.get("incomplete")
            or raw.get("interrupted")
            or raw.get("finish_reason") not in (None, "stop", "end_turn")
            or raw.get("status") in ("incomplete", "in_progress", "failed", "cancelled")
        ):
            incomplete.add(i)
        messages.append(ReplayMessage(role=cast(ChatRole, role), content=text))
    if not any(m.role == "user" for m in messages):
        return ReplayExclusion(trace_id=record.trace_id, reason="missing_user")
    return ReplayTrace(
        trace_id=record.trace_id,
        conversation_id=record.conversation_id,
        messages=tuple(messages),
        incomplete=frozenset(incomplete),
    )


def _canonical_chat(trace: Trace) -> ReplayInput | ReplayExclusion:
    """Recover a single recorded chat from exact, contiguous model input prefixes.

    History shared across spans ends before the last completion. Accept an
    unambiguous output only, and never infer an answer from outcome labels.
    """
    if any(
        span.name == "agent.tool_call"
        or span.attributes.get("gen_ai.operation.name") == "execute_tool"
        or "gen_ai.tool.name" in span.attributes
        or "gen_ai.tool.call.id" in span.attributes
        for span in trace.spans
    ):
        return ReplayExclusion(trace_id=trace.trace_id, reason="tool_call")
    ambiguous = ReplayExclusion(trace_id=trace.trace_id, reason="ambiguous_history")
    transcript: list[JsonObject] = []
    interrupted: set[int] = set()
    for span in trace.spans:
        attrs = trace.span_attributes(span)
        raw = json_value(trace.input_messages(span))
        if raw is None and attrs.get("gen_ai.operation.name") != "chat":
            continue
        if not isinstance(raw, list) or not all(isinstance(m, dict) for m in raw):
            return ambiguous
        if raw[: len(transcript)] != transcript:
            return ambiguous
        transcript = list(cast(list[JsonObject], raw))
        outputs = json_value(attrs.get("gen_ai.output.messages"))
        if outputs is None and isinstance(completion := attrs.get("gen_ai.completion"), str):
            reply: JsonObject = {"role": "assistant", "content": completion}
            outputs = [reply]
        if outputs is None or outputs == []:
            continue
        if (
            not isinstance(outputs, list)
            or len(outputs) != 1
            or not isinstance(outputs[0], dict)
            or message_role(outputs[0]) != "assistant"
        ):
            return ambiguous
        if (
            span.failure is not None
            or attrs.get("exp.capture.completed") is False
            or attrs.get("exp.capture.interrupted")
            or attrs.get("exp.capture.transport_error")
        ):
            interrupted.add(len(transcript))
        transcript.append(outputs[0])
    if not transcript:
        return ambiguous
    for i in interrupted:
        transcript[i] = {**transcript[i], "incomplete": True}
    return ReplayInput(
        trace_id=trace.trace_id, conversation_id=trace.conversation_id, messages=tuple(transcript)
    )


def classify_replay_inputs(inputs: Iterable[ReplayInput | Trace]) -> ReplayCorpus:
    """Screen conversations locally, preserving unanswered prompts for mining.

    Args:
        inputs: Authorized recordings with all turns in their original order,
            or canonical traces whose model spans describe one contiguous chat.
            Use ReplayInput for trailing unanswered prompts omitted by an importer.

    Returns:
        Sanitized text histories and explicit reasons for whole-trace exclusions.

    Raises:
        ValueError: A trace ID repeats or a record cannot be safely sanitized.
    """
    traces: list[ReplayTrace] = []
    exclusions: list[ReplayExclusion] = []
    for record in inputs:
        chat = _canonical_chat(record) if isinstance(record, Trace) else record
        result = chat if isinstance(chat, ReplayExclusion) else _classify(chat)
        if isinstance(result, ReplayTrace):
            traces.append(result)
        else:
            exclusions.append(result)
    return ReplayCorpus(traces=tuple(traces), exclusions=tuple(exclusions))
