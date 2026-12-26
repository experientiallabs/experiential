"""Derive the prepared request graph from canonical pre-redaction evidence.

Input identities are computed before redaction. The retained records use
the same sanitized fields and stable trace order as the canonical import.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from pydantic import JsonValue

from exp.build.prepare.evidence_records import (
    CallStatus,
    EvidenceCode,
    EvidenceCounts,
    EvidenceIssue,
    EvidenceSource,
    EvidenceTrace,
    HistoryMessage,
    PreparedCall,
    PreparedEvidence,
    PreparedInput,
    PreparedRequest,
    ToolAction,
    request_groups,
)
from exp.build.prepare.replay import classify_replay_inputs
from exp.common.core.artifacts import JsonObject, redact_recorded_json, sha256_json, stable_id
from exp.common.traces import INPUT_HISTORY_PREFIX_KEY, Trace, TraceSpan
from exp.common.traces.ingest.trace_extensions import json_value
from exp.common.traces.ingest.vendor_records import message_role
from exp.common.traces.ingest.vendor_trace import (
    DECLARED_TRACE_ATTRIBUTE,
    SOURCE_SPAN_ATTRIBUTE,
    SOURCE_TRACE_ATTRIBUTE,
    VENDOR_ATTRIBUTE,
)

__all__ = ["EvidenceCounts", "EvidenceSource", "PreparedEvidence", "prepare_evidence"]

type _Sanitizer = Callable[[JsonValue], tuple[JsonValue, int]]


@dataclass(frozen=True)
class _Prefix:
    """Local cursor into immutable actor message evidence.

    Attributes:
        history_id: Last included message identity, absent for an empty input.
        redacted: Whether the sanitized prefix differs from the source.
        user_id: Last user position seen in this prefix.
    """

    history_id: str | None = None
    redacted: bool = False
    user_id: str | None = None


@dataclass
class _Index:
    """Accumulate the minimal shared records for one evidence graph.

    Attributes:
        message_keys: Private lookup from original payload digest to retained prefix.
        input_keys: Private lookup from original actor inputs to retained references.
        histories: Prefix identity to sanitized node in topological order.
        inputs: Unique actor inputs including their visible schemas and context.
        tool_sets: Sanitized definitions shared by exact content across actor inputs.
        requests: Logical request records in declaration order.
        calls: Model invocations in declaration order.
        issues: Content-free diagnostic records.
    """

    message_keys: dict[str, str] = field(default_factory=dict)
    input_keys: dict[str, str] = field(default_factory=dict)
    histories: dict[str, HistoryMessage] = field(default_factory=dict)
    inputs: dict[str, PreparedInput] = field(default_factory=dict)
    tool_sets: dict[str, JsonValue] = field(default_factory=dict)
    requests: list[PreparedRequest] = field(default_factory=list)
    calls: list[PreparedCall] = field(default_factory=list)
    issues: list[EvidenceIssue] = field(default_factory=list)

    def append(self, prefix: _Prefix, raw: JsonObject, clean: JsonObject) -> _Prefix:
        """Add a single message, sharing common prefixes without copying histories."""
        identity = sha256_json([prefix.history_id, raw])
        key = self.message_keys.get(identity)
        if key is None:
            # Preserve distinct inputs after masking without publishing digests
            # that could be used to recover an original low-entropy value.
            key = stable_id("message", [prefix.history_id, clean, len(self.histories)])
            self.message_keys[identity] = key
            self.histories[key] = HistoryMessage(
                history_id=key, previous=prefix.history_id, message=clean
            )
        return _Prefix(
            key,
            prefix.redacted or raw != clean,
            key if message_role(raw) in ("user", "human") else prefix.user_id,
        )

    def bind_input(
        self,
        prefix: _Prefix,
        raw: JsonObject,
        clean: JsonObject,
        *,
        missing: bool = False,
        truncated: bool = False,
        owner: str,
    ) -> str:
        """Keep matching inputs together without equating unknown or truncated evidence."""
        identity = sha256_json([prefix.history_id, raw, owner if missing or truncated else None])
        key = self.input_keys.get(identity)
        if key is None:
            key = stable_id("input", [prefix.history_id, clean, len(self.inputs)])
            self.input_keys[identity] = key
            context = clean["context"]
            assert isinstance(context, dict)
            tools = clean["tools"]
            shared = self.tool_sets.setdefault(sha256_json(tools), tools)
            self.inputs[key] = PreparedInput(
                input_id=key,
                history_id=prefix.history_id,
                instructions=clean["instructions"],
                context=context,
                redacted=prefix.redacted or raw != clean,
                missing=missing,
                truncated=truncated,
            ).model_copy(update={"tools": shared})
        return key

    def finish(self, traces: list[EvidenceTrace]) -> PreparedEvidence:
        """Publish referenced paths only, since some inline histories may omit user turns."""
        used = {item.input_id for item in (*self.requests, *self.calls)}
        inputs = tuple(item for key, item in self.inputs.items() if key in used)
        needed: set[str] = set()
        for item in inputs:
            cursor = item.history_id
            while cursor is not None and cursor not in needed:
                needed.add(cursor)
                cursor = self.histories[cursor].previous
        requests = tuple(self.requests)
        calls = tuple(self.calls)
        return PreparedEvidence(
            traces=tuple(traces),
            histories=tuple(node for key, node in self.histories.items() if key in needed),
            inputs=inputs,
            requests=requests,
            calls=calls,
            groups=request_groups(requests, calls, inputs),
            issues=tuple(self.issues),
        )


def _visible(trace: Trace, span: TraceSpan, *, use_trace_tools: bool) -> JsonObject:
    """Keep policy and schemas specific to this invocation when available."""
    attrs = trace.span_attributes(span)
    tools = json_value(attrs.get("gen_ai.tool.definitions", attrs.get("exp.request.tools")))
    context = dict(trace.initial_context)
    if attrs.get(VENDOR_ATTRIBUTE) in ("chat-json", "experiential"):
        # The adapter copies initial instructions into the request context
        # for discovery. Only the actual messages establish per-call history.
        context.pop("instruction_messages", None)
    if tools is None and trace.tools and use_trace_tools:
        tools = [t.model_dump(mode="json") for t in trace.tools]
    return {
        "tools": tools,
        "context": context,
        "instructions": json_value(attrs.get("gen_ai.system_instructions")),
    }


def _output(trace: Trace, span: TraceSpan) -> JsonValue:
    """Retain structured outputs in preference to their flattened text projection."""
    attrs = trace.span_attributes(span)
    return (
        json_value(attrs["gen_ai.output.messages"])
        if "gen_ai.output.messages" in attrs
        else attrs.get("gen_ai.completion")
    )


def _tool_observations(trace: Trace) -> dict[str, TraceSpan]:
    """Index explicit result links using the original identifiers before redaction."""
    paired: dict[str, TraceSpan] = {}
    pending: dict[str, str] = {}
    for span in trace.spans:
        call_id = span.attributes.get("gen_ai.tool.call.id")
        if span.attributes.get("gen_ai.operation.name") != "execute_tool":
            if isinstance(call_id, str):
                pending[call_id] = span.span_id
            continue
        parent = pending.pop(call_id, None) if isinstance(call_id, str) else span.parent_span_id
        if parent is not None and parent not in paired:
            paired[parent] = span
    return paired


def _call_status(span: TraceSpan, output: JsonValue, actions: tuple[ToolAction, ...]) -> CallStatus:
    """Identify partial and interrupted completions independently of tool status."""
    attrs = span.attributes
    if span.failure or attrs.get("exp.capture.transport_error"):
        return "failed"
    if attrs.get("exp.capture.interrupted") or attrs.get("exp.capture.completed") is False:
        return "incomplete"
    if isinstance(output, list):
        if any(
            isinstance(message, dict)
            and (
                message.get("truncated")
                or message.get("incomplete")
                or message.get("interrupted")
                or message.get("finish_reason") in ("length", "content_filter")
                or message.get("status") in ("incomplete", "in_progress", "cancelled", "failed")
            )
            for message in output
        ):
            return "incomplete"
    if actions:
        return "tool_call"
    return "complete" if output else "unknown"


@dataclass
class _Request:
    """Pending parent for model invocations observed within one recording.

    Attributes:
        request_id: Source-scoped identity for this logical request.
        input_id: User-visible cutoff independent of subsequent model inputs.
        user_digest: Original user message identity for recognizing continued tool loops.
        calls: Model children visited in span order.
        replayable: True only when a plain-chat target exists.
    """

    request_id: str
    input_id: str
    user_digest: str
    calls: list[PreparedCall] = field(default_factory=list)
    replayable: bool = False


class _Recording:
    """Resolve one trace's observed model inputs without extending them speculatively."""

    def __init__(
        self, index: _Index, original: Trace, trace: Trace, link: EvidenceTrace, conversation: str
    ) -> None:
        """Collect canonical source and sanitized fields before visiting the activity."""
        self.index = index
        self.original = original
        self.trace = trace
        self.link = link
        self.conversation = conversation
        self.requests: dict[str, _Request] = {}
        self.cutoffs: dict[str, _Request] = {}
        self.spans = {
            s.span_id: clean for s, clean in zip(original.spans, trace.spans, strict=True)
        }
        self.results = _tool_observations(original)
        self.used_results: set[str] = set()
        self.prefixes = [_Prefix()]
        # The canonical inventory can be the union of several invocations.
        # Never attach another call's tool definitions to an inline input.
        self.use_trace_tools = not any(
            "gen_ai.tool.definitions" in span.attributes or "exp.request.tools" in span.attributes
            for span in original.spans
        )
        eligible = classify_replay_inputs([trace]).traces
        self.replay = eligible[0] if eligible else None

    def _warn(self, code: EvidenceCode, message: str) -> None:
        """Reference the recording without leaking its contents into diagnostics."""
        self.index.issues.append(
            EvidenceIssue(
                trace_ref=self.link.trace_ref,
                source_id=self.link.source_id,
                code=code,
                message=message,
            )
        )

    def _user(
        self,
        prefix: _Prefix,
        raw: JsonObject,
        clean: JsonObject,
        position: int,
        *,
        user: JsonObject,
        truncated: bool = False,
        may_continue: bool = False,
    ) -> _Request:
        """Register the user cutoff once, even if several model calls repeat it."""
        key = prefix.user_id or self.link.trace_ref
        if key not in self.cutoffs:
            digest = sha256_json(user)
            if may_continue and self.requests:
                latest = next(reversed(self.requests.values()))
                if (
                    latest.user_digest == digest
                    and latest.calls
                    and latest.calls[-1].status in ("tool_call", "failed", "incomplete")
                ):
                    # A client can compact a tool loop or replace instructions
                    # while retrying a call on the same outstanding request.
                    self.cutoffs[key] = latest
                    return latest
            rid = stable_id("request", [self.link.trace_ref, len(self.requests) + 1])
            input_id = self.index.bind_input(prefix, raw, clean, owner=rid, truncated=truncated)
            complete = (
                not truncated
                and self.replay is not None
                and position >= 0
                and position < len(self.replay.messages)
                and self.replay.messages[position].role == "user"
                and self.replay.answer_at(position) is not None
            )
            self.requests[key] = _Request(rid, input_id, digest, replayable=complete)
            self.cutoffs[key] = self.requests[key]
        return self.cutoffs[key]

    def _history(
        self, span: TraceSpan, raw: JsonObject, clean: JsonObject, truncated: bool
    ) -> _Prefix:
        """Resolve an exact canonical prefix or an independent inline message list."""
        bound = span.attributes.get(INPUT_HISTORY_PREFIX_KEY)
        if isinstance(bound, int):
            while len(self.prefixes) <= bound:
                i = len(self.prefixes) - 1
                current = self.index.append(
                    self.prefixes[-1],
                    self.original.message_history[i],
                    self.trace.message_history[i],
                )
                self.prefixes.append(current)
                if current.user_id == current.history_id:
                    self._user(
                        current,
                        raw,
                        clean,
                        i,
                        user=self.original.message_history[i],
                        truncated=truncated,
                    )
            return self.prefixes[bound]

        before = json_value(self.original.input_messages(span))
        after = json_value(self.trace.input_messages(self.spans[span.span_id]))
        if not isinstance(before, list) or not isinstance(after, list) or len(before) != len(after):
            return _Prefix()
        current = _Prefix()
        for i, (source, message) in enumerate(zip(before, after, strict=True)):
            if not isinstance(source, dict) or not isinstance(message, dict):
                return _Prefix()
            first_user = current.user_id is None
            current = self.index.append(current, source, message)
            if current.user_id == current.history_id:
                self._user(
                    current,
                    raw,
                    clean,
                    i,
                    user=source,
                    truncated=truncated,
                    may_continue=first_user,
                )
        return current

    def _action(self, span: TraceSpan) -> ToolAction:
        """Preserve the model action and the observation paired by canonical ingestion."""
        actor = self.spans[span.span_id]
        attrs = actor.attributes
        call_id = attrs.get("gen_ai.tool.call.id")
        paired = self.results.get(span.span_id)
        result = self.spans[paired.span_id] if paired else None
        if result is None:
            self._warn("unpaired_tool", "No recorded tool result is linked to this action.")
        else:
            self.used_results.add(result.span_id)
        return ToolAction(
            span_id=actor.span_id,
            name=str(attrs["gen_ai.tool.name"]),
            arguments=attrs.get("gen_ai.tool.call.arguments"),
            tool_call_id=call_id if isinstance(call_id, str) else None,
            result_span_id=result.span_id if result else None,
            result=result.attributes.get("gen_ai.tool.message", _output(self.trace, result))
            if result
            else None,
            failed=bool(
                result and (result.failure or result.attributes.get("gen_ai.tool.is_error"))
            ),
        )

    def _call(self, spans: list[TraceSpan]) -> None:
        """Link one invocation to the observed user and retain all its parallel tool actions."""
        first = spans[0]
        actor = self.spans[first.span_id]
        raw = _visible(self.original, first, use_trace_tools=self.use_trace_tools)
        clean = _visible(self.trace, actor, use_trace_tools=self.use_trace_tools)
        attrs = first.attributes
        truncated = any(
            attrs.get(key)
            for key in (
                "exp.capture.truncated",
                "exp.capture.messages_truncated",
                "gen_ai.input.truncated",
            )
        )
        prefix = self._history(first, raw, clean, truncated)
        request = self.cutoffs.get(prefix.user_id or "")
        if request is None:
            if self.requests:
                request = next(reversed(self.requests.values()))
            else:
                # The trace task is observed evidence, but cannot establish the exact
                # history passed to a specific model invocation.
                fallback = self.index.append(
                    _Prefix(),
                    {"role": "user", "content": self.original.task},
                    {"role": "user", "content": self.trace.task},
                )
                request = self._user(
                    fallback,
                    raw,
                    clean,
                    -1,
                    user={"role": "user", "content": self.original.task},
                    truncated=True,
                )
        if attrs.get("gen_ai.operation.name") == "user_request":
            return
        missing = prefix.history_id is None
        call_id = stable_id("call", [self.link.trace_ref, actor.span_id])
        input_id = self.index.bind_input(
            prefix, raw, clean, owner=call_id, missing=missing, truncated=truncated
        )
        if missing:
            self._warn("missing_input", "No complete input history was recorded for this call.")
        elif truncated:
            self._warn("truncated_input", "The source reports an incomplete input history.")
        output = _output(self.trace, actor)
        actions = tuple(self._action(s) for s in spans if "gen_ai.tool.name" in s.attributes)
        model = (
            actor.model.model_id if actor.model else actor.attributes.get("gen_ai.request.model")
        )
        request.calls.append(
            PreparedCall(
                call_id=call_id,
                request_id=request.request_id,
                trace_ref=self.link.trace_ref,
                span_ids=tuple(self.spans[s.span_id].span_id for s in spans),
                input_id=input_id,
                model_id=model if isinstance(model, str) else None,
                output=output,
                actions=actions,
                status=_call_status(first, output, actions),
            )
        )

    def build(self) -> None:
        """Collect model spans by their producer's observation ID and publish parent records."""
        invocations: dict[str, list[TraceSpan]] = defaultdict(list)
        for span in self.original.spans:
            op = span.attributes.get("gen_ai.operation.name")
            if op in ("execute_tool", "embeddings") or span.name == "agent.tool_call":
                continue
            if (
                op not in ("chat", "text_completion", "generate_content", "user_request")
                and span.model is None
                and span.name != "agent.model_call"
            ):
                continue
            source_span = span.attributes.get(SOURCE_SPAN_ATTRIBUTE)
            invocations[source_span if isinstance(source_span, str) else span.span_id].append(span)
        for spans in invocations.values():
            self._call(spans)
        if not self.requests:
            request = self.index.append(
                _Prefix(),
                {"role": "user", "content": self.original.task},
                {"role": "user", "content": self.trace.task},
            )
            self._user(
                request,
                _visible(
                    self.original, self.original.spans[0], use_trace_tools=self.use_trace_tools
                ),
                _visible(self.trace, self.trace.spans[0], use_trace_tools=self.use_trace_tools),
                -1,
                user={"role": "user", "content": self.original.task},
                truncated=True,
            )
        if any(
            s.attributes.get("gen_ai.operation.name") == "execute_tool"
            and s.span_id not in self.used_results
            for s in self.trace.spans
        ):
            self._warn(
                "unpaired_tool", "One or more tool observations have no linked model action."
            )
        for i, parent in enumerate(self.requests.values(), start=1):
            self.index.requests.append(
                PreparedRequest(
                    request_id=parent.request_id,
                    conversation_id=self.conversation,
                    ordinal=i,
                    trace_refs=(self.link.trace_ref,),
                    input_id=parent.input_id,
                    call_ids=tuple(c.call_id for c in parent.calls),
                    status=parent.calls[-1].status if parent.calls else "unanswered",
                    replayable=parent.replayable
                    and bool(parent.calls)
                    and parent.calls[-1].status == "complete",
                )
            )
            self.index.calls.extend(parent.calls)


def _origin(trace: Trace) -> str:
    """Resolve the producer's source trace identity rather than its canonical ID when present."""
    attrs = trace.spans[0].attributes
    original = attrs.get(DECLARED_TRACE_ATTRIBUTE, attrs.get(SOURCE_TRACE_ATTRIBUTE))
    return original if isinstance(original, str) else trace.trace_id


def _signature(trace: Trace) -> str:
    """Require matching behavior, provenance links, models, outcomes and action results.

    Exports can use different carrier-specific IDs for equivalent spans. Compare
    the parent relation in local order while preserving all model and tool fields.
    """
    payload = trace.model_dump(mode="json", exclude={"trace_id", "source", "spans"})
    positions = {span.span_id: i for i, span in enumerate(trace.spans)}
    rows: list[JsonValue] = []
    for span in trace.spans:
        row = span.model_dump(
            mode="json", exclude={"span_id", "parent_span_id", "attributes", "attribute_refs"}
        )
        if span.parent_span_id is not None:
            row["parent"] = positions.get(span.parent_span_id, span.parent_span_id)
        row["attributes"] = {
            k: v
            for k, v in trace.span_attributes(span).items()
            if k
            not in (
                DECLARED_TRACE_ATTRIBUTE,
                SOURCE_TRACE_ATTRIBUTE,
                SOURCE_SPAN_ATTRIBUTE,
                VENDOR_ATTRIBUTE,
            )
        }
        rows.append(row)
    payload["spans"] = rows
    return sha256_json(payload)


class EvidenceBuilder:
    """Reconcile source-scoped inputs incrementally without retaining trace pairs."""

    def __init__(self) -> None:
        """Keep only the sanitized index and cross-record identity keys."""
        self.index = _Index()
        self.traces: list[EvidenceTrace] = []
        self.seen: set[str] = set()
        self.sessions: dict[str, str] = {}
        self.copies: dict[tuple[str, str], dict[str, tuple[int, ...]]] = {}
        self.source_id: str | None = None
        self.namespace: str | None = None

    def start_source(self, source_id: str, namespace: str | None) -> None:
        """Enter the next source in canonical label order, even for empty segments."""
        if source_id in self.seen:
            raise ValueError("supply a unique source_id for each recording source")
        self.seen.add(source_id)
        self.source_id = source_id
        self.namespace = namespace

    def append(self, original: Trace, trace: Trace) -> None:
        """Match on original evidence and retain only sanitized fields for one recording."""
        index = self.index
        source_id = self.source_id
        if source_id is None:
            raise ValueError("declare a preparation source before appending traces")
        link = EvidenceTrace.bind(source_id, trace)
        self.traces.append(link)
        origin = _origin(original)
        namespace = self.namespace
        if origin.startswith(("prepare-record-", "chat-json:")):
            namespace = None
        scope = ("shared", namespace) if namespace else ("source", source_id)
        session = (
            ("conversation", original.conversation_id)
            if original.conversation_id
            else ("trace", origin)
        )
        conversation = self.sessions.setdefault(
            sha256_json([*scope, *session]), stable_id("conversation", [link.trace_ref])
        )
        signature = _signature(original) if namespace else None
        prior = self.copies.setdefault((namespace, origin), {}) if namespace else {}
        if signature is not None and signature in prior:
            for position in prior[signature]:
                r = index.requests[position]
                index.requests[position] = r.model_copy(
                    update={"trace_refs": (*r.trace_refs, link.trace_ref)}
                )
            return
        if prior or DECLARED_TRACE_ATTRIBUTE in original.spans[0].attributes:
            index.issues.append(
                EvidenceIssue(
                    source_id=source_id,
                    trace_ref=link.trace_ref,
                    code="identity_conflict",
                    message="A declared source identity has conflicting evidence. Kept both.",
                )
            )
        start = len(index.requests)
        _Recording(index, original, trace, link, conversation).build()
        if signature is not None:
            prior[signature] = tuple(range(start, len(index.requests)))

    def finish(self) -> PreparedEvidence:
        """Close the corpus-wide graph and check all references and leakage groups."""
        return self.index.finish(self.traces)


def prepare_evidence(
    sources: Iterable[EvidenceSource], *, sanitize: _Sanitizer = redact_recorded_json
) -> PreparedEvidence:
    """Build a sanitized, verifiable graph of requests, invocations and leakage groups.

    Args:
        sources: Canonical recordings in declared source order, before redaction.
        sanitize: Credential and privacy policy also used for canonical publication.

    Returns:
        The unique request and input inventories, verified against their source traces.

    Raises:
        ValueError: Duplicate source identity, unsafe sanitization or invalid evidence.
    """
    builder = EvidenceBuilder()
    for source in sources:
        builder.start_source(source.source_id, source.namespace)
        for original in source.traces:
            value, _ = sanitize(original.model_dump(mode="json"))
            builder.append(original, Trace.model_validate(value))
    return builder.finish()
