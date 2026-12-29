"""Normalize OpenAI-style chat JSON conversations into canonical trace evidence.

A chat JSON export is the smallest useful trace source: an OpenAI Chat Completions style
conversation, which most agent frameworks can dump without any observability vendor. The supported
shapes are one conversation object with a ``messages`` array, an array of such conversations, a bare
message array, or JSONL with one conversation or message array per line.

Message mapping follows the roles the conversation already declares:

- the first ``user`` or ``human`` message supplies the trace request text,
- a final unanswered user message retains its observed history in a request span,
- an ``assistant`` message with ``tool_calls`` becomes one model call per requested tool,
- an ordinary ``assistant`` message becomes a model call carrying its completion text,
- a ``tool`` message becomes the tool result paired with the earlier call,
- ``system`` and ``developer`` messages are retained as initial instructions.

A model call's input is every message before it. The conversation's messages are declared once,
on the first observation, and stored once on the trace; each model span names how many of them
form its input. Import size and time therefore grow linearly with transcript length.

Chat JSON carries no source timing. When a message declares no timestamp, EXP assigns ordinal
timestamps that preserve message order only, and every resulting span records
``exp.source.time.synthetic`` so downstream consumers can never mistake assigned order for measured
latency. Provider and model identity is retained only when the conversation declares both.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta

from pydantic import JsonValue

from exp.common.core.artifacts import JsonObject, canonical_json_bytes
from exp.common.traces.ingest.vendor_observations import (
    VendorModelIdentity,
    VendorObservation,
    declared_tool_calls,
)
from exp.common.traces.ingest.vendor_records import (
    VendorTraceFormatError,
    first_text,
    flatten_records,
    message_role,
    message_text,
    required_text,
    source_timestamp,
)
from exp.common.traces.ingest.vendor_source import VendorSource
from exp.common.traces.ingest.vendor_trace import approved_extensions

VENDOR = "chat-json"

_CONVERSATION_KEYS = ("conversation_id", "session_id", "thread_id")
CHAT_TRACE_ID_KEYS = ("trace_id", "id", *_CONVERSATION_KEYS)
_MODEL_KEYS = ("model", "model_id")
_PROVIDER_KEYS = ("provider", "system")
_TIMESTAMP_KEYS = ("timestamp", "created_at", "created", "time")
_USER_ROLES = frozenset({"user", "human"})
_SYNTHETIC_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _conversations(payload: JsonValue) -> tuple[JsonObject, ...]:
    """Flatten supported chat export shapes into conversation objects.

    Args:
        payload: Decoded conversation, conversation array, or bare message array.

    Returns:
        Conversation objects in source order.

    Raises:
        VendorTraceFormatError: The payload is not a supported conversation shape.
    """
    if isinstance(payload, list) and payload and _is_message_array(payload):
        return ({"messages": payload},)
    return flatten_records(
        payload,
        vendor=VENDOR,
        wrapper_keys=("conversations", "data", "results"),
        record_keys=("messages", "conversation"),
    )


def _is_message_array(payload: Sequence[JsonValue]) -> bool:
    """Return whether a bare array holds chat messages rather than conversations.

    Args:
        payload: Decoded JSON array.

    Returns:
        Whether every array item is an object declaring a role.
    """
    return all(isinstance(item, dict) and "role" in item for item in payload)


def _conversation_observations(
    conversation: JsonObject, ordinal: int
) -> tuple[VendorObservation, ...]:
    """Convert one conversation's messages into declared vendor observations.

    Args:
        conversation: One conversation object with a message array.
        ordinal: Source order offset for the first emitted observation.

    Returns:
        Declared observations for every convertible message.

    Raises:
        VendorTraceFormatError: The conversation has no message array or no user message.
    """
    raw_messages = conversation.get("messages", conversation.get("conversation"))
    if not isinstance(raw_messages, list):
        raise VendorTraceFormatError("chat JSON conversations need a messages array")
    messages = [dict(message) for message in raw_messages if isinstance(message, dict)]
    if len(messages) != len(raw_messages):
        raise VendorTraceFormatError("chat JSON messages must be objects")
    source_trace_id = _source_trace_id(conversation)
    extensions = _extensions(conversation)
    if session := first_text(conversation, _CONVERSATION_KEYS):
        extensions.setdefault("exp.conversation.id", session)
    if "tools" in conversation:
        extensions["exp.request.tools"] = conversation["tools"]
    initial_messages: list[JsonValue] = []
    for message in messages:
        if message_role(message) in ("assistant", "tool"):
            break
        if message_role(message) in ("system", "developer"):
            initial_messages.append(
                {"role": message_role(message), "content": message_text(message.get("content"))}
            )
    if initial_messages:
        context = extensions.get("exp.request.context", {})
        if not isinstance(context, dict):
            raise VendorTraceFormatError("initial context must be an object")
        extensions["exp.request.context"] = {**context, "instruction_messages": initial_messages}
    model = _model_identity(conversation)
    request_text = _first_user_message(messages)
    if request_text is None:
        raise VendorTraceFormatError("chat JSON conversation has no user message")
    observations: list[VendorObservation] = []
    names_by_id: dict[str, str] = {}
    for index, message in enumerate(messages):
        role = message_role(message)
        timestamp, synthetic = _message_timestamp(message, index)
        emitted = _message_observations(
            message,
            role=role,
            index=index,
            ordinal=ordinal + len(observations),
            timestamp=timestamp,
            synthetic=synthetic,
            source_trace_id=source_trace_id,
            request_text=request_text if not observations else None,
            model=model,
            extensions=extensions,
            names_by_id=names_by_id,
        )
        for item in emitted:
            for call in item.tool_calls:
                if call.call_id is not None:
                    names_by_id[call.call_id] = call.name
        observations.extend(emitted)
    # A recorded user turn can be the last observation. Keep its position
    # even when no model was ever called, including in prompt-only exports.
    for index in reversed(range(len(messages))):
        role = message_role(messages[index])
        if role in ("assistant", "tool"):
            break
        if role in _USER_ROLES:
            timestamp, synthetic = _message_timestamp(messages[index], index)
            observations.append(
                VendorObservation(
                    source_trace_id=source_trace_id,
                    source_span_id=f"message-{index}",
                    ordinal=ordinal + len(observations),
                    started_at=timestamp,
                    ended_at=timestamp,
                    kind="agent",
                    request_text=request_text if not observations else None,
                    input_history_prefix=index + 1,
                    declared_attributes={"gen_ai.prompt": _exact_message_text(messages[index])},
                    extensions=extensions,
                    synthetic_time=synthetic,
                )
            )
            break
    if not observations:
        raise VendorTraceFormatError("chat JSON conversation has no recorded observations")
    return (replace(observations[0], message_history=tuple(messages)), *observations[1:])


def _message_observations(
    message: JsonObject,
    *,
    role: str,
    index: int,
    ordinal: int,
    timestamp: datetime,
    synthetic: bool,
    source_trace_id: str,
    request_text: str | None,
    model: VendorModelIdentity | None,
    extensions: JsonObject,
    names_by_id: dict[str, str],
) -> tuple[VendorObservation, ...]:
    """Convert one chat message into zero or more declared observations.

    Args:
        message: One chat message object.
        role: Lowercase message role.
        index: Message position in the conversation.
        ordinal: Source order position for the emitted observation.
        timestamp: Source or assigned message timestamp.
        synthetic: Whether the timestamp is EXP-assigned.
        source_trace_id: Vendor conversation key.
        request_text: Trace request text, supplied only on the first emitted observation.
        model: Declared conversation model identity.
        extensions: Approved EXP extension attributes for the conversation.
        names_by_id: Earlier action names for resolving results without rewriting messages.

    Returns:
        Declared observations for this message.

    Raises:
        VendorTraceFormatError: A tool message declares no resolvable tool name.
    """
    if role == "tool":
        call_id = first_text(message, ("tool_call_id", "call_id", "id"))
        return (
            VendorObservation(
                source_trace_id=source_trace_id,
                source_span_id=f"message-{index}",
                ordinal=ordinal,
                started_at=timestamp,
                ended_at=timestamp,
                kind="tool_result",
                request_text=request_text,
                tool_name=required_text(
                    first_text(message, ("name", "tool_name")) or names_by_id.get(call_id or ""),
                    "chat JSON tool message name",
                ),
                tool_message=_exact_message_text(message),
                tool_call_id=call_id,
                declared_attributes={
                    "gen_ai.output.messages": [message],
                    "gen_ai.tool.is_error": message.get("tool_is_error", False),
                },
                extensions=extensions,
                synthetic_time=synthetic,
            ),
        )
    if role != "assistant":
        return ()
    completion = _exact_message_text(message)
    return (
        VendorObservation(
            source_trace_id=source_trace_id,
            source_span_id=f"message-{index}",
            ordinal=ordinal,
            started_at=timestamp,
            ended_at=timestamp,
            kind="model",
            request_text=request_text,
            input_history_prefix=index,
            completion_text=completion or None,
            tool_calls=declared_tool_calls(message),
            model=model,
            declared_attributes={"gen_ai.output.messages": [message]},
            extensions=extensions,
            synthetic_time=synthetic,
        ),
    )


def _exact_message_text(message: JsonObject) -> str:
    """Keep source strings exact; structured content also stays in output messages."""
    content = message.get("content")
    return content if isinstance(content, str) else message_text(content)


def _first_user_message(messages: Sequence[JsonObject]) -> str | None:
    """Return the first user-visible request text in one conversation.

    Args:
        messages: Conversation messages in source order.

    Returns:
        Normalized request text, or ``None`` when the conversation declares none.
    """
    for message in messages:
        if message_role(message) not in _USER_ROLES:
            continue
        text = message_text(message.get("content"))
        if text:
            return text
    return None


def _message_timestamp(message: JsonObject, index: int) -> tuple[datetime, bool]:
    """Read a declared message timestamp or assign an order-preserving one.

    Args:
        message: One chat message object.
        index: Message position in the conversation.

    Returns:
        The timestamp and whether EXP assigned it.
    """
    for key in _TIMESTAMP_KEYS:
        if key in message:
            return source_timestamp(message[key], f"chat JSON message {key}"), False
    return _SYNTHETIC_EPOCH + timedelta(seconds=index), True


def _source_trace_id(conversation: JsonObject) -> str:
    """Resolve one stable conversation key for grouping and identity.

    Args:
        conversation: One conversation object.

    Returns:
        Declared conversation key, or a content digest when the export declares none.
    """
    declared = first_text(conversation, CHAT_TRACE_ID_KEYS)
    if declared is not None:
        return declared
    digest = hashlib.sha256(canonical_json_bytes(conversation)).hexdigest()
    return f"chat-json:{digest[:32]}"


def _extensions(conversation: JsonObject) -> JsonObject:
    """Read approved EXP extensions and declared metadata from one conversation.

    Args:
        conversation: One conversation object.

    Returns:
        Approved extension attributes for every span of this conversation.
    """
    extensions = approved_extensions(conversation)
    metadata = conversation.get("metadata")
    if isinstance(metadata, dict) and "exp.trace.metadata" not in extensions:
        extensions["exp.trace.metadata"] = metadata
    return extensions


def _model_identity(conversation: JsonObject) -> VendorModelIdentity | None:
    """Retain conversation model identity only when provider and model are declared.

    Args:
        conversation: One conversation object.

    Returns:
        Declared model identity, or ``None`` when the export declares neither field.

    Raises:
        VendorTraceFormatError: Only one of provider and model is declared.
    """
    model_id = first_text(conversation, _MODEL_KEYS)
    provider = first_text(conversation, _PROVIDER_KEYS)
    if model_id is None and provider is None:
        return None
    if model_id is None or provider is None:
        raise VendorTraceFormatError(
            "chat JSON model identity needs both a provider and a model to be retained"
        )
    return VendorModelIdentity(
        provider=provider,
        model_id=model_id,
        revision=first_text(conversation, ("model_revision", "revision")),
    )


def attach_request_context(
    payload: bytes, key: str, entries: Mapping[str, JsonValue]
) -> tuple[bytes, frozenset[str]]:
    """A copy of a chat JSON export with one request-context entry added per conversation.

    Conversations are matched by their declared key (``trace_id``, ``conversation_id``,
    ``session_id``, ``thread_id`` or ``id``, the first one present), the same key import uses
    to group a conversation into one trace. Every other byte of meaning is kept: the export
    keeps its shape (one document, or JSONL with one record per line, malformed lines
    verbatim), and only the matched conversations' ``exp.request.context`` gains the entry.

    Args:
        payload: The chat JSON or JSONL export.
        key: Request-context entry to add, such as ``instance_facts``.
        entries: Declared conversation key mapped to the entry's value.

    Returns:
        The re-serialized export and the conversation keys it matched.

    Raises:
        VendorTraceFormatError: The export is not UTF-8 chat JSON, a conversation key is
            declared twice, a matched request context is not an object, or it already has
            the entry.
    """
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise VendorTraceFormatError("chat JSON export is not UTF-8") from exc
    matched: set[str] = set()

    def annotate(document: JsonValue) -> None:
        """Add the entry to every matched conversation of one decoded document."""
        for conversation in _conversations(document):
            declared = first_text(conversation, CHAT_TRACE_ID_KEYS)
            if declared is None or declared not in entries:
                continue
            if declared in matched:
                raise VendorTraceFormatError(
                    f"chat JSON conversation key {declared!r} is declared twice"
                )
            context = conversation.get("exp.request.context", {})
            if not isinstance(context, dict):
                raise VendorTraceFormatError(
                    f"chat JSON conversation {declared!r} has a request context that is not "
                    "an object"
                )
            if key in context:
                raise VendorTraceFormatError(
                    f"chat JSON conversation {declared!r} already declares {key!r}; remove it "
                    "or leave this conversation out"
                )
            conversation["exp.request.context"] = {**context, key: entries[declared]}
            matched.add(declared)

    try:
        document: JsonValue = json.loads(text)
    except json.JSONDecodeError:
        lines: list[str] = []
        for line in text.split("\n"):
            try:
                record: JsonValue = json.loads(line) if line.strip() else None
            except json.JSONDecodeError:
                record = None
            if record is None:
                lines.append(line)
                continue
            annotate(record)
            lines.append(json.dumps(record, ensure_ascii=False))
        return "\n".join(lines).encode("utf-8"), frozenset(matched)
    annotate(document)
    return json.dumps(document, ensure_ascii=False).encode("utf-8"), frozenset(matched)


CHAT_JSON_SOURCE: VendorSource[JsonObject] = VendorSource(
    vendor=VENDOR,
    records=_conversations,
    convert=_conversation_observations,
)
