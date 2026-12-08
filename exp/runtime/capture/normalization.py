"""Normalize bounded protocol copies into credential-redacted OTLP request spans."""

from __future__ import annotations

import hashlib
import io
import json
import re
import zlib
from dataclasses import dataclass
from typing import Literal, TypeGuard, final
from uuid import uuid4

import brotli
import zstandard
from exp_gateway_native import CaptureResponse

from exp.common.core.artifacts import JsonObject, JsonValue

CaptureProtocol = Literal["responses", "chat", "messages", "generate_content"]
# Gemini `generateContent` on the public API (`models/` and `tunedModels/`), Vertex AI's publisher
# models, and the Cloud Code Assist wrapper Gemini CLI speaks (`v1internal:`).
_GEMINI_PATH = re.compile(
    r"/(?:v1|v1alpha|v1beta|v1beta1)/(?:"
    r"(?:models|tunedModels)/(?P<model>[^/:]+)"
    r"|projects/[^/]+/locations/[^/]+/publishers/[^/]+/models/(?P<vertex_model>[^/:]+)"
    r"):(?:generateContent|streamGenerateContent)"
    r"|/v1internal:(?:generateContent|streamGenerateContent)"
)
_CODE_ASSIST_PREFIX = "/v1internal:"
# Finish and block reasons that state the provider declined to answer; RECITATION and
# length or token limits stop an answer without refusing it.
_GEMINI_REFUSALS = frozenset(
    {
        "SAFETY",
        "PROHIBITED_CONTENT",
        "BLOCKLIST",
        "SPII",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
    }
)
_SECRET_KEY = re.compile(
    r"^(?:authorization|proxy.authorization|cookie|set.cookie|(?:x.)?api.?key|access.?token|"
    r"refresh.?token|id.?token|client.?secret|password|secret|credentials|token)$",
    re.I,
)
_SECRET_TEXT = re.compile(
    r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+|\b(?:sk-(?:ant-|proj-)?|xpl_)[A-Za-z0-9_-]{12,}"
)
_INVALID_TOOL_ARGUMENTS = "[REDACTED_INVALID_TOOL_ARGUMENTS]"


@dataclass(frozen=True)
class CapturedExchange:
    """A bounded model exchange copy containing no HTTP credentials or headers."""

    protocol: CaptureProtocol
    host: str
    path: str
    started_ns: int
    ended_ns: int
    request: bytes
    response: bytes
    status: int
    request_encoding: str = ""
    response_encoding: str = ""
    response_content_type: str = "application/json"
    failed: bool = False
    trace_id: str = ""

    @property
    def byte_count(self) -> int:
        """Return the retained wire-copy bytes for queue accounting."""
        return len(self.request) + len(self.response)


def capture_protocol(method: str, path: str) -> CaptureProtocol | None:
    """Select only known inference paths, excluding query strings and login traffic."""
    clean_path = path.partition("?")[0].rstrip("/")
    if method.upper() not in {"POST", "GET"}:
        return None
    if clean_path in {"/v1/responses", "/responses", "/backend-api/codex/responses"}:
        return "responses"
    if method.upper() == "POST" and clean_path in {"/v1/chat/completions", "/chat/completions"}:
        return "chat"
    if method.upper() == "POST" and clean_path in {"/v1/messages", "/messages"}:
        return "messages"
    if method.upper() == "POST" and _GEMINI_PATH.fullmatch(clean_path):
        return "generate_content"
    return None


def normalize_exchange(
    exchange: CapturedExchange, *, max_body_bytes: int
) -> tuple[bytes, tuple[int, int] | None, str]:
    """Build one OTLP envelope without importing the simulation ingestion layer.

    Args:
        exchange: A complete bounded copy of one model request and its reply.
        max_body_bytes: Maximum decompressed bytes permitted for either copy.

    Returns:
        Redacted OTLP bytes, reported token counts, and a content-free diagnostic receipt.

    Raises:
        ValueError: A body is oversized, malformed, or does not describe a model call.
    """
    request = _object(_decode(exchange.request, exchange.request_encoding, max_body_bytes))
    try:
        response_bytes = _decode(
            exchange.response,
            exchange.response_encoding,
            max_body_bytes,
            allow_partial=exchange.failed
            and (
                "text/event-stream" in exchange.response_content_type
                # A Gemini stream without `alt=sse` is a JSON array whose complete
                # elements survive an interruption like SSE records do.
                or exchange.protocol == "generate_content"
            ),
        )
    except ValueError:
        if not exchange.failed:
            raise
        response_bytes = b""
    sse = "text/event-stream" in exchange.response_content_type
    if exchange.protocol == "generate_content":
        body_json, completed, sse = _gemini_capture(
            response_bytes, sse=sse, wrapped=exchange.path.startswith(_CODE_ASSIST_PREFIX)
        )
        events_json = None
    else:
        captured = CaptureResponse(exchange.protocol, response_bytes, sse)
        body_json, completed, events_json = (
            captured.body_json,
            captured.completed,
            captured.events_json,
        )
    response = _object(body_json)
    events: list[JsonValue] = json.loads(events_json) if events_json else []
    if events and not response.get("capture_incomplete"):
        for event in reversed(events):
            if (
                isinstance(event, dict)
                and event.get("type")
                in {"response.completed", "response.incomplete", "response.failed"}
                and isinstance(source := event.get("response"), dict)
            ):
                response = source | {"error": response.get("error")}
                break
        events = []
    if (
        exchange.protocol == "messages"
        and "text/event-stream" in exchange.response_content_type
        and isinstance(content := response.get("content"), list)
    ):
        for block in content:
            if isinstance(block, dict) and isinstance(
                source := block.pop("capture_input_source_json", None), str
            ):
                block["input"] = json.loads(source)
    interrupted = exchange.failed and not completed
    refused = _refused(exchange.protocol, response)
    failed = (
        interrupted
        or refused
        or exchange.status >= 400
        or bool(response.get("error"))
        or bool(response.get("capture_incomplete"))
        or bool(response.get("capture_unparsed_response"))
        or response.get("status") in ("failed", "incomplete")
    )
    if exchange.protocol == "generate_content":
        model = response.get("modelVersion") or request.get("model") or _path_model(exchange.path)
    else:
        model = response.get("model") or request.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("captured request does not declare a model")
    messages = _input_messages(exchange.protocol, request)
    attributes: JsonObject = {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": _provider_name(exchange.protocol, exchange.path),
        "gen_ai.request.model": model,
        "gen_ai.input.messages": messages,
        "gen_ai.output.messages": _output_messages(exchange.protocol, response),
        "gen_ai.prompt": _prompt(messages),
        "exp.capture.protocol": exchange.protocol,
        "exp.capture.host": exchange.host,
        "exp.capture.path": exchange.path.partition("?")[0],
        "exp.capture.request": request,
        "exp.capture.response": response,
        "http.response.status_code": exchange.status,
        "exp.capture.interrupted": interrupted,
        "exp.capture.transport_error": exchange.failed,
        "exp.capture.completed": completed,
        "exp.capture.refused": refused,
    }
    response_id = response.get("responseId" if exchange.protocol == "generate_content" else "id")
    if isinstance(response_id, str) and response_id:
        attributes["exp.capture.response_id_hash"] = hashlib.sha256(
            response_id.encode()
        ).hexdigest()[:16]
    counts = None
    usage = response.get("usageMetadata" if exchange.protocol == "generate_content" else "usage")
    if exchange.protocol == "generate_content" and sse and not (completed or refused):
        # Gemini repeats a prompt-only usageMetadata on every frame before the last, so an
        # unfinished stream's totals would report output it never measured as zero.
        usage = None
    if isinstance(usage, dict) and (counts := _usage_counts(exchange.protocol, usage)) is not None:
        attributes["gen_ai.usage.input_tokens"] = counts[0]
        attributes["gen_ai.usage.output_tokens"] = counts[1]
    sanitized = _sanitize(attributes)
    assert isinstance(sanitized, dict)
    if events:
        sanitized["exp.capture.events"] = [
            _sanitize(event, events=True)
            if isinstance(event, dict)
            else "[REDACTED_UNPARSED_EVENT]"
            for event in events
        ]
    trace_id = exchange.trace_id or uuid4().hex
    span: JsonObject = {
        "traceId": trace_id,
        "spanId": uuid4().hex[:16],
        "name": "captured model request",
        "kind": 3,
        "startTimeUnixNano": str(exchange.started_ns),
        "endTimeUnixNano": str(max(exchange.started_ns, exchange.ended_ns)),
        "attributes": [
            {"key": key, "value": _attribute(value)} for key, value in sanitized.items()
        ],
        "status": {"code": 2 if failed else 1},
    }
    envelope = {"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]}
    payload = json.dumps(envelope, separators=(",", ":"), ensure_ascii=False).encode()
    trace = trace_id if re.fullmatch(r"[0-9a-f]{32}", trace_id) else "unknown"
    fingerprint = attributes.get("exp.capture.response_id_hash", "unknown")
    flags = " · ".join(
        f"{name}={attributes['exp.capture.' + name]}"
        for name in ("completed", "interrupted", "transport_error")
    )
    tokens = f"{counts[0]} in / {counts[1]} out tokens" if counts is not None else "usage unknown"
    outcome = "error" if failed else "ok"
    receipt = f"trace {trace} · response {fingerprint} · {flags} · {outcome} · {tokens}"
    return payload, counts, receipt


def _decode(body: bytes, encoding: str, limit: int, *, allow_partial: bool = False) -> bytes:
    """Bound decompression, retaining decoded SSE records after an interrupted response.

    Missing gzip, deflate, or Brotli footers are tolerated only for interrupted
    SSE replies. The SSE parser separately requires complete event records before
    retaining any output or usage. Decompressed size limits always apply.
    """
    if len(body) > limit:
        raise ValueError("capture exceeds the body limit")
    if encoding.lower().strip() in {"", "identity"}:
        return body
    if encoding.lower().strip() == "zstd":
        try:
            with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(body)) as reader:
                decoded = reader.read(limit + 1)
        except zstandard.ZstdError as exc:
            raise ValueError("invalid compressed capture") from exc
        if len(decoded) > limit:
            raise ValueError("compressed capture exceeds its limit")
        return decoded
    if encoding.lower().strip() == "br":
        decoder_br = brotli.Decompressor()
        try:
            decoded = decoder_br.process(body, output_buffer_limit=limit + 1)
        except brotli.error as exc:
            raise ValueError("invalid compressed capture") from exc
        if len(decoded) > limit or (not allow_partial and not decoder_br.is_finished()):
            raise ValueError("compressed capture exceeds its limit or is incomplete")
        return decoded
    if encoding.lower().strip() not in {"gzip", "deflate"}:
        raise ValueError("unsupported capture content encoding")
    decoder = zlib.decompressobj(31 if encoding.lower().strip() == "gzip" else 15)
    try:
        decoded = decoder.decompress(body, limit + 1)
    except zlib.error as exc:
        raise ValueError("invalid compressed capture") from exc
    if len(decoded) > limit or decoder.unconsumed_tail or (not allow_partial and not decoder.eof):
        raise ValueError("compressed capture exceeds its limit or is incomplete")
    return decoded


def _object(body: bytes | str) -> JsonObject:
    """Decode one object, rejecting deep or malformed input without exposing content."""
    try:
        parsed: JsonValue = json.loads(body)
    except (ValueError, RecursionError) as exc:
        raise ValueError("capture is not valid JSON") from exc
    if not isinstance(parsed, dict):
        raise ValueError("capture must contain a JSON object")
    return parsed


def _refused(protocol: CaptureProtocol, response: JsonObject) -> bool:
    """Identify explicit provider refusal evidence without guessing from assistant text."""
    if protocol == "messages":
        return response.get("stop_reason") == "refusal"
    if protocol == "generate_content":
        feedback = response.get("promptFeedback")
        if isinstance(feedback, dict) and feedback.get("blockReason") not in (
            None,
            "",
            "BLOCK_REASON_UNSPECIFIED",
        ):
            return True
        candidates = response.get("candidates")
        return isinstance(candidates, list) and any(
            isinstance(candidate, dict) and candidate.get("finishReason") in _GEMINI_REFUSALS
            for candidate in candidates
        )
    if protocol == "responses":
        output = response.get("output")
        if not isinstance(output, list):
            return False
        for message in output:
            if not isinstance(message, dict) or not isinstance(
                content := message.get("content"), list
            ):
                continue
            if any(isinstance(block, dict) and block.get("type") == "refusal" for block in content):
                return True
        return False
    choices = response.get("choices")
    if not isinstance(choices, list):
        return False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        if choice.get("finish_reason") == "content_filter":
            return True
        message = choice.get("message")
        if isinstance(message, dict) and isinstance(refusal := message.get("refusal"), str):
            if refusal:
                return True
    return False


def _input_messages(protocol: CaptureProtocol, request: JsonObject) -> list[JsonValue]:
    """Map provider input into the GenAI message surface without joining requests."""
    if protocol == "generate_content":
        return _gemini_input_messages(request)
    raw = request.get("input" if protocol == "responses" else "messages")
    if isinstance(raw, str):
        return [{"role": "user", "content": raw}]
    if isinstance(raw, list):
        return raw
    return []


def _output_messages(protocol: CaptureProtocol, response: JsonObject) -> list[JsonValue]:
    """Preserve provider output in a provider-neutral message-list container."""
    if protocol == "responses":
        output = response.get("output")
        return output if isinstance(output, list) else []
    if protocol == "messages":
        return [{"role": "assistant", "content": response.get("content", [])}]
    if protocol == "generate_content":
        candidates = response.get("candidates")
        if not isinstance(candidates, list):
            return []
        return [
            message
            for candidate in candidates
            if isinstance(candidate, dict) and isinstance(content := candidate.get("content"), dict)
            for message in _gemini_messages(content, assistant=True)
        ]
    choices = response.get("choices")
    if isinstance(choices, list):
        return [
            choice["message"]
            for choice in choices
            if isinstance(choice, dict) and "message" in choice
        ]
    return []


def _prompt(messages: list[JsonValue]) -> str:
    """Describe continuation-only requests truthfully when no user text is present."""
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content
            if isinstance(content, list):
                for block in content:
                    if (
                        isinstance(block, dict)
                        and isinstance(text := block.get("text"), str)
                        and text.strip()
                    ):
                        return text
    return "Model request (no user prompt present in this request)"


def _sanitize(
    value: JsonValue, depth: int = 0, *, events: bool = False, plain: bool = False
) -> JsonValue:
    """Redact credential fields and recognizable bearer secrets from copied content.

    `plain` redacts by field and text only, for values (such as tool output) whose
    `arguments` fields are ordinary data rather than encoded tool-call arguments.
    """
    if depth > 48:
        return "[REDACTED_DEEP_VALUE]"
    if isinstance(value, dict):
        result: JsonObject = {}
        for key, item in value.items():
            if _SECRET_KEY.fullmatch(key):
                result[key] = "[REDACTED]"
            elif plain:
                result[key] = _sanitize(item, depth + 1, plain=True)
            elif (events and key in {"partial_json", "arguments"}) or (
                key == "delta" and value.get("type") == "response.function_call_arguments.delta"
            ):
                result[key] = _INVALID_TOOL_ARGUMENTS
            elif key in {"arguments", "capture_partial_input"} and isinstance(item, str):
                result[key] = _sanitize_arguments(item, depth + 1)
            else:
                result[key] = _sanitize(item, depth + 1, events=events)
        return result
    if isinstance(value, list):
        return [_sanitize(item, depth + 1, events=events, plain=plain) for item in value]
    if isinstance(value, str):
        return _SECRET_TEXT.sub("[REDACTED]", value)
    return value


def _sanitize_arguments(value: str, depth: int) -> str:
    """Preserve benign JSON formatting and redact arguments that cannot be safely parsed."""
    if depth > 48:
        return "[REDACTED_DEEP_VALUE]"
    try:
        parsed: JsonValue = json.loads(value)
    except RecursionError:
        return "[REDACTED_DEEP_VALUE]"
    except ValueError:
        return _INVALID_TOOL_ARGUMENTS
    if isinstance(parsed, dict | list):
        sanitized = _sanitize(parsed, depth)
        if sanitized != parsed:
            return json.dumps(sanitized, separators=(",", ":"), ensure_ascii=False)
    return _SECRET_TEXT.sub("[REDACTED]", value)


def _attribute(value: JsonValue) -> JsonObject:
    """Encode scalar attributes directly and structured content as JSON strings."""
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, str):
        return {"stringValue": value}
    return {"stringValue": json.dumps(value, separators=(",", ":"), ensure_ascii=False)}


def _usage_counts(protocol: CaptureProtocol, usage: JsonObject) -> tuple[int, int] | None:
    """Return reported total input and output, including Anthropic's separate cache categories."""
    if protocol == "generate_content":
        return _gemini_usage_counts(usage)
    input_tokens = usage.get("input_tokens", usage.get("prompt_tokens"))
    output_tokens = usage.get("output_tokens", usage.get("completion_tokens"))
    if not _token_count(input_tokens) or not _token_count(output_tokens):
        return None
    if protocol == "messages":
        # Cache creation details partition the creation total and must not be added again.
        for key in ("cache_creation_input_tokens", "cache_read_input_tokens"):
            cached = usage.get(key, 0)
            if not _token_count(cached):
                return None
            input_tokens += cached
    return input_tokens, output_tokens


def _token_count(value: JsonValue) -> TypeGuard[int]:
    """Accept known nonnegative token counts, rejecting bool and unknown values."""
    return type(value) is int and value >= 0


def _provider_name(protocol: CaptureProtocol, path: str) -> str:
    """Name the provider with the GenAI semantic-convention value for its wire family."""
    match protocol:
        case "messages":
            return "anthropic"
        case "responses" | "chat":
            return "openai"
        case "generate_content":
            matched = _GEMINI_PATH.fullmatch(path.partition("?")[0].rstrip("/"))
            if matched is not None and matched.group("vertex_model"):
                return "gcp.vertex_ai"
            if matched is not None and matched.group("model"):
                return "gcp.gemini"
            return "gcp.gen_ai"


def _path_model(path: str) -> str | None:
    """Read the model a public Gemini or Vertex AI path names; Code Assist names it in the body."""
    matched = _GEMINI_PATH.fullmatch(path.partition("?")[0].rstrip("/"))
    if matched is None:
        return None
    return matched.group("model") or matched.group("vertex_model")


def _gemini_capture(body: bytes, *, sse: bool, wrapped: bool) -> tuple[str, bool, bool]:
    """Assemble a Gemini reply through the shared collector.

    Without `alt=sse` a stream arrives as one JSON array of responses; it is assembled like
    SSE, keeping every complete element of an interrupted array. Cloud Code Assist nests each
    response under `response`, which is unwrapped with any envelope-level error retained. The
    native assembler builds one candidate, so a stream carrying several (`candidateCount > 1`)
    is assembled once per candidate index and recombined, and complete only when every
    candidate is. A streamed prompt block's `promptFeedback`, which the assembler does not
    keep, is restored onto the reply without inventing a candidate.

    Args:
        body: The decoded reply copy.
        sse: Whether the reply declared `text/event-stream`.
        wrapped: Whether the reply is a Cloud Code Assist envelope.

    Returns:
        The reply as JSON text, whether the provider finished it, and whether it streamed.
    """
    frames: list[JsonValue | bytes] | None
    if sse:
        frames = _sse_payloads(body)
    elif body.lstrip().startswith(b"["):
        frames = _json_array_prefix(body)
    else:
        frames = None
    if frames is None:
        if wrapped:
            try:
                parsed: JsonValue = json.loads(body)
            except (ValueError, RecursionError):
                parsed = None
            if isinstance(parsed, dict) and (unwrapped := _unwrap(parsed)) is not parsed:
                body = json.dumps(unwrapped).encode()
        captured = CaptureResponse("generate_content", body, False)
        return captured.body_json, captured.completed, False
    presented, feedback = _present_frames(frames, wrapped=wrapped)
    indices = sorted(
        {index for frame in presented if isinstance(frame, dict) for index, _ in _candidates(frame)}
    )
    if len(indices) <= 1:
        captured = CaptureResponse("generate_content", _sse_stream(presented), True)
        response = _object(captured.body_json)
        completed = captured.completed
    else:
        assembled = [
            CaptureResponse("generate_content", _sse_stream(_frames_for(presented, index)), True)
            for index in indices
        ]
        bodies = [_object(captured.body_json) for captured in assembled]
        response = bodies[0]
        response["candidates"] = [
            candidate | {"index": index}
            for index, body_ in zip(indices, bodies, strict=True)
            if isinstance(candidates := body_.get("candidates"), list)
            and candidates
            and isinstance(candidate := candidates[0], dict)
        ]
        if (error := next((b["error"] for b in bodies if b.get("error")), None)) is not None:
            response["error"] = error
        completed = all(captured.completed for captured in assembled)
    if feedback is not None:
        response.setdefault("promptFeedback", feedback)
        candidates = response.get("candidates")
        if isinstance(candidates, list) and all(
            isinstance(candidate, dict)
            and not candidate.get("finishReason")
            and not (candidate.get("content") or {}).get("parts")
            for candidate in candidates
        ):
            # The assembler's placeholder for a candidate-less stream is not model output.
            response.pop("candidates")
    return json.dumps(response, ensure_ascii=False), completed, True


def _candidates(frame: JsonObject) -> list[tuple[int, JsonObject]]:
    """Return a frame's candidates with their index, defaulting to list position."""
    candidates = frame.get("candidates")
    if not isinstance(candidates, list):
        return []
    return [
        (index if isinstance(index := candidate.get("index"), int) else position, candidate)
        for position, candidate in enumerate(candidates)
        if isinstance(candidate, dict)
    ]


def _frames_for(frames: list[JsonValue | _RawPayload], index: int) -> list[JsonValue | _RawPayload]:
    """Select one candidate index's stream, keeping candidate-less frames such as usage."""
    selected: list[JsonValue | _RawPayload] = []
    for frame in frames:
        if not isinstance(frame, dict) or "candidates" not in frame:
            selected.append(frame)
            continue
        own: list[JsonValue] = [
            candidate for position, candidate in _candidates(frame) if position == index
        ]
        rest: JsonObject = {key: value for key, value in frame.items() if key != "candidates"}
        selected.append(rest | {"candidates": own} if own else rest)
    return selected


def _sse_stream(frames: list[JsonValue | _RawPayload]) -> bytes:
    """Encode presented frames as SSE; unparsed payloads are kept as their raw text."""
    return b"".join(
        _sse_event(frame.payload if isinstance(frame, _RawPayload) else json.dumps(frame).encode())
        for frame in frames
    )


@final
@dataclass(frozen=True)
class _RawPayload:
    """An SSE payload that is not JSON, passed to the collector unchanged."""

    payload: bytes


def _present_frames(
    frames: list[JsonValue | bytes], *, wrapped: bool
) -> tuple[list[JsonValue | _RawPayload], JsonObject | None]:
    """Parse, unwrap and clean stream frames for the native assembler.

    An empty `candidates` list carries no output and is not a shape the native assembler
    accepts, so the key is dropped. Payloads that are not JSON pass through unchanged.

    Returns:
        The presented frames and the first `promptFeedback` that names a block reason.
    """
    presented: list[JsonValue | _RawPayload] = []
    feedback: JsonObject | None = None
    for frame in frames:
        value: JsonValue
        if isinstance(frame, bytes):
            try:
                value = json.loads(frame)
            except (ValueError, RecursionError):
                presented.append(_RawPayload(frame))
                continue
        else:
            value = frame
        if wrapped:
            value = _unwrap(value)
        if isinstance(value, dict):
            if value.get("candidates") == []:
                value = {key: item for key, item in value.items() if key != "candidates"}
            reported = value.get("promptFeedback")
            if feedback is None and isinstance(reported, dict) and reported.get("blockReason"):
                feedback = reported
        presented.append(value)
    return presented, feedback


def _json_array_prefix(body: bytes) -> list[JsonValue | bytes] | None:
    """Decode the complete leading elements of a JSON array, or None for other text."""
    try:
        text = body.decode()
    except UnicodeDecodeError as exc:
        # An interrupted stream can end inside a multibyte character; keep what precedes it.
        if exc.reason != "unexpected end of data":
            return None
        text = body[: exc.start].decode()
    decoder = json.JSONDecoder()
    index = text.index("[") + 1
    frames: list[JsonValue | bytes] = []
    while True:
        while index < len(text) and text[index] in " \t\r\n,":
            index += 1
        if index >= len(text) or text[index] == "]":
            return frames
        try:
            frame, index = decoder.raw_decode(text, index)
        except (ValueError, RecursionError):
            return frames
        frames.append(frame)


def _sse_payloads(body: bytes) -> list[JsonValue | bytes]:
    """Split complete SSE events into their joined `data:` payloads."""
    payloads: list[JsonValue | bytes] = []
    data: list[bytes] = []
    # The final element follows the last newline and is an incomplete line.
    for raw in body.split(b"\n")[:-1]:
        line = raw.removesuffix(b"\r")
        if not line:
            if data:
                payloads.append(b"\n".join(data))
                data = []
        elif line.startswith(b"data:"):
            data.append(line.removeprefix(b"data:").removeprefix(b" "))
    return payloads


def _sse_event(payload: bytes) -> bytes:
    """Encode one SSE event, one `data:` line per payload line."""
    return b"".join(b"data: " + line + b"\n" for line in payload.split(b"\n")) + b"\n"


def _unwrap(value: JsonValue) -> JsonValue:
    """Return a Code Assist envelope's nested response, keeping an envelope error."""
    if not isinstance(value, dict) or not isinstance(inner := value.get("response"), dict):
        return value
    error = value.get("error")
    return inner | {"error": error} if error is not None else inner


def _gemini_input_messages(request: JsonObject) -> list[JsonValue]:
    """Map a Gemini request (or the Code Assist envelope around one) to chat-shaped messages."""
    if isinstance(inner := request.get("request"), dict) and "contents" in inner:
        request = inner
    messages: list[JsonValue] = []
    system = request.get("systemInstruction", request.get("system_instruction"))
    if isinstance(system, str) and system.strip():
        messages.append({"role": "system", "content": system})
    elif isinstance(system, dict) and isinstance(parts := system.get("parts"), list):
        text = "\n".join(
            part["text"]
            for part in parts
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
        if text.strip():
            messages.append({"role": "system", "content": text})
    contents = request.get("contents")
    if isinstance(contents, list):
        for content in contents:
            if isinstance(content, dict):
                messages.extend(_gemini_messages(content, assistant=content.get("role") == "model"))
    return messages


def _gemini_messages(content: JsonObject, *, assistant: bool) -> list[JsonValue]:
    """Map one Gemini `Content` to chat-shaped messages.

    Model turns become one assistant message carrying text, `reasoning_content` from thought
    parts, and `tool_calls` from `functionCall` parts. User turns emit one `tool` message per
    `functionResponse` part, then a user message for any remaining parts. Media keeps its type
    and reference only; the raw request copy retains the original parts.
    """
    parts = content.get("parts")
    if not isinstance(parts, list):
        return []
    blocks: list[JsonValue] = []
    reasoning: list[str] = []
    tool_calls: list[JsonValue] = []
    results: list[JsonValue] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if isinstance(call := part.get("functionCall"), dict):
            name = call.get("name") if isinstance(call.get("name"), str) else ""
            tool_calls.append(
                {
                    "id": call["id"] if isinstance(call.get("id"), str) else name,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(call.get("args", {}), ensure_ascii=False),
                    },
                }
            )
        elif isinstance(result := part.get("functionResponse"), dict):
            name = result.get("name") if isinstance(result.get("name"), str) else ""
            results.append(
                {
                    "role": "tool",
                    "tool_call_id": result["id"] if isinstance(result.get("id"), str) else name,
                    "name": name,
                    # Serialized after redaction: string content gets text redaction only.
                    "content": json.dumps(
                        _sanitize(result.get("response"), plain=True), ensure_ascii=False
                    ),
                }
            )
        elif isinstance(text := part.get("text"), str):
            if part.get("thought") is True:
                reasoning.append(text)
            else:
                blocks.append({"type": "text", "text": text})
        elif isinstance(inline := part.get("inlineData"), dict):
            blocks.append({"type": "inline_data", "mime_type": inline.get("mimeType")})
        elif isinstance(file := part.get("fileData"), dict):
            blocks.append(
                {"type": "file", "mime_type": file.get("mimeType"), "file_uri": file.get("fileUri")}
            )
        else:
            blocks.append({"type": "gemini_part", "part": part})
    text_only = all(isinstance(block, dict) and block.get("type") == "text" for block in blocks)
    body: JsonValue = (
        "".join(str(block["text"]) for block in blocks if isinstance(block, dict))
        if text_only
        else blocks
    )
    if assistant:
        if not (blocks or reasoning or tool_calls):
            return []
        message: JsonObject = {"role": "assistant", "content": body if blocks else None}
        if reasoning:
            message["reasoning_content"] = "".join(reasoning)
        if tool_calls:
            message["tool_calls"] = tool_calls
        return [message]
    return results + ([{"role": "user", "content": body}] if blocks else [])


def _gemini_usage_counts(usage: JsonObject) -> tuple[int, int] | None:
    """Return Gemini input and output totals.

    Cached content is already inside `promptTokenCount`; tool-use prompt tokens are not.
    Thinking tokens are billed as output beside the candidate tokens, and a reply with no
    output omits the counts it would report as zero.
    """
    prompt = usage.get("promptTokenCount")
    tool_prompt = usage.get("toolUsePromptTokenCount", 0)
    candidates = usage.get("candidatesTokenCount", 0)
    thoughts = usage.get("thoughtsTokenCount", 0)
    if (
        _token_count(prompt)
        and _token_count(tool_prompt)
        and _token_count(candidates)
        and _token_count(thoughts)
    ):
        return prompt + tool_prompt, candidates + thoughts
    return None
