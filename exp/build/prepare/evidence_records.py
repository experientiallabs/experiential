"""Verified, source-scoped requests, model inputs and tool transitions."""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from typing import Literal, Self

from pydantic import Field, JsonValue, model_validator

from exp.build.prepare.leakage import leakage_components
from exp.common.core.artifacts import (
    ArtifactId,
    ContractModel,
    JsonObject,
    Sha256,
    assert_secret_free,
    sha256_json,
    stable_id,
)
from exp.common.traces import Trace

type EvidenceCode = Literal[
    "identity_conflict", "missing_input", "truncated_input", "unpaired_tool"
]
type CallStatus = Literal["complete", "incomplete", "failed", "tool_call", "unknown"]


class EvidenceSource(ContractModel):
    """Canonical recordings under a caller-assigned source identity.

    Attributes:
        source_id: Distinct opaque label within the preparation.
        traces: Ordered recordings accepted by the source adapter.
        namespace: Optional trusted namespace for original IDs across exports.
            Without it each source has independent identities.
    """

    source_id: ArtifactId
    traces: tuple[Trace, ...] = Field(repr=False)
    namespace: ArtifactId | None = None


class EvidenceTrace(ContractModel):
    """Bridge from a source-local recording to a verified sanitized import.

    Attributes:
        trace_ref: Unique identity within this corpus.
        source_id: Declared source label.
        trace_id: Trace identity inside the sanitized source.
        trace_sha256: Complete sanitized trace digest.
        span_ids: Original ordered span identities in the sanitized trace.
    """

    trace_ref: ArtifactId
    source_id: ArtifactId
    trace_id: str
    trace_sha256: Sha256
    span_ids: tuple[str, ...]

    @classmethod
    def bind(cls, source_id: str, trace: Trace, *, digest: str | None = None) -> Self:
        """Bind the exact sanitized record and qualify its local trace identity."""
        return cls(
            trace_ref=stable_id("trace", [source_id, trace.trace_id]),
            source_id=source_id,
            trace_id=trace.trace_id,
            trace_sha256=digest if digest is not None else sha256_json(trace),
            span_ids=tuple(s.span_id for s in trace.spans),
        )


class EvidenceIssue(ContractModel):
    """One content-free evidence warning.

    Attributes:
        source_id: Declared source label.
        trace_ref: Opaque source-scoped occurrence reference.
        code: Machine-readable reason for review.
        message: Description independent of the recorded prompt or reply.
    """

    source_id: ArtifactId
    trace_ref: ArtifactId
    code: EvidenceCode
    message: str


class HistoryMessage(ContractModel):
    """A sanitized message with one immutable predecessor.

    Attributes:
        history_id: Prefix ending at this message.
        previous: Prefix immediately preceding it, absent at the root.
        message: Recorded message preserving role, content and action metadata.
    """

    history_id: ArtifactId
    previous: ArtifactId | None
    message: JsonObject = Field(repr=False)


class PreparedInput(ContractModel):
    """The model-visible evidence for a request or invocation.

    Attributes:
        input_id: Identity based on observed inputs before sanitization.
        history_id: Last included message, absent for missing or empty history.
        tools: Declared visible tool schemas if supplied.
        instructions: Separately declared instructions if supplied.
        context: Additional non-private request context.
        redacted: Whether sanitization changed this input.
        truncated: Whether the source indicated loss of input evidence.
        missing: Whether the source omitted a usable message list.
    """

    input_id: ArtifactId
    history_id: ArtifactId | None
    tools: JsonValue = Field(default=None, repr=False)
    instructions: JsonValue = Field(default=None, repr=False)
    context: JsonObject = Field(default_factory=dict, repr=False)
    redacted: bool
    truncated: bool
    missing: bool

    @property
    def exact(self) -> bool:
        """Return whether the original recorded input can be recovered exactly."""
        return not (self.redacted or self.truncated or self.missing)


class ToolAction(ContractModel):
    """A tool invocation and its observed response, when available.

    Attributes:
        span_id: Span containing this invocation.
        tool_call_id: Explicit call identity if preserved by the source.
        name: Recorded tool name.
        arguments: Recorded parameters.
        result_span_id: Linked observation span when present.
        result: Private observed tool output, possibly empty.
        failed: Whether the source identified a failed result.
    """

    span_id: str
    tool_call_id: str | None
    name: str
    arguments: JsonValue = Field(repr=False)
    result_span_id: str | None
    result: JsonValue = Field(repr=False)
    failed: bool


class PreparedCall(ContractModel):
    """A single model invocation, including any parallel actions.

    Attributes:
        call_id: Addressable child identity.
        request_id: Parent request.
        trace_ref: Source trace holding model, timing, usage and failure evidence.
        span_ids: Related model spans. One call can emit several tool actions.
        input_id: Exact input reference with explicit fidelity indicators.
        model_id: Recorded model identity when declared.
        output: Private recorded response, absent for unobserved output.
        actions: Tool actions in recorded order.
        status: Recorded response disposition.
    """

    call_id: ArtifactId
    request_id: ArtifactId
    trace_ref: ArtifactId
    span_ids: tuple[str, ...] = Field(min_length=1)
    input_id: ArtifactId
    model_id: str | None
    output: JsonValue = Field(repr=False)
    actions: tuple[ToolAction, ...]
    status: CallStatus


class PreparedRequest(ContractModel):
    """One observed user request independent of its number of model calls.

    Attributes:
        request_id: Source-scoped logical request identity.
        conversation_id: Scoped conversation identity shared by related requests.
        ordinal: One-based position within the selected source recording.
        trace_refs: Source records supporting this request, including verified copies.
        input_id: Recorded user cutoff, independent of later call-specific input.
        call_ids: Child model calls in recorded order.
        status: Final observed outcome, or unanswered for a request without a reply.
        replayable: Whether a complete plain-chat answer was recorded.
    """

    request_id: ArtifactId
    conversation_id: ArtifactId
    ordinal: int = Field(ge=1)
    trace_refs: tuple[ArtifactId, ...] = Field(min_length=1)
    input_id: ArtifactId
    call_ids: tuple[ArtifactId, ...]
    status: CallStatus | Literal["unanswered"]
    replayable: bool


class EvidenceGroup(ContractModel):
    """One inseparable component of request identities.

    Attributes:
        lineage_group_id: Stable identity over sorted members.
        request_ids: Requests connected by conversation or exact input, including singletons.
    """

    lineage_group_id: ArtifactId
    request_ids: tuple[ArtifactId, ...] = Field(min_length=1)


class EvidenceCounts(ContractModel):
    """Combined counts after reconciliation across the whole corpus.

    Attributes:
        conversations: Distinct declared or source-scoped conversations.
        requests: Logical user requests across the combined evidence.
        unique_inputs: Distinct known input identities, excluding missing and truncated records.
        model_calls: Recorded model invocations, counting parallel actions once.
        tool_calls: Tool actions, including calls with missing responses.
        unanswered: User requests with no recorded answering invocation.
        replayable: Complete text exchanges eligible for replay.
        leakage_groups: Inseparable components across all sources.
        issues: Evidence warnings requiring review.
    """

    conversations: int = Field(ge=0)
    requests: int = Field(ge=0)
    unique_inputs: int = Field(ge=0)
    model_calls: int = Field(ge=0)
    tool_calls: int = Field(ge=0)
    unanswered: int = Field(ge=0)
    replayable: int = Field(ge=0)
    leakage_groups: int = Field(ge=0)
    issues: int = Field(ge=0)


def request_groups(
    requests: tuple[PreparedRequest, ...],
    calls: tuple[PreparedCall, ...],
    inputs: tuple[PreparedInput, ...],
) -> tuple[EvidenceGroup, ...]:
    """Keep complete known inputs and all requests in one conversation together."""
    eligible = {i.input_id for i in inputs if not i.missing and not i.truncated}
    call_input = {c.call_id: c.input_id for c in calls}
    links = (
        (
            r.request_id,
            ("conversation", r.conversation_id),
            tuple(
                key for key in (r.input_id, *(call_input[c] for c in r.call_ids)) if key in eligible
            ),
        )
        for r in requests
    )
    return tuple(
        EvidenceGroup(lineage_group_id=stable_id("lineage", [*group]), request_ids=group)
        for group in leakage_components(links)
    )


def _unique(items: Iterable[str]) -> set[str]:
    """Reject duplicate primary or ownership references."""
    seen: set[str] = set()
    for item in items:
        if item in seen:
            raise ValueError("duplicate preparation identity, prepare fresh evidence")
        seen.add(item)
    return seen


class PreparedEvidence(ContractModel):
    """A self-contained index of request histories and recorded outcomes.

    Attributes:
        traces: References back to the exact sanitized source recordings.
        histories: Shared message prefixes, each stored once before its descendants.
        inputs: Actor inputs indexed independently from model outputs.
        requests: User turns, including those without an assistant reply.
        calls: Model invocations with linked tool actions and observations.
        groups: Verified leakage components.
        issues: Explicit content-free diagnostics.
    """

    traces: tuple[EvidenceTrace, ...]
    histories: tuple[HistoryMessage, ...] = Field(repr=False)
    inputs: tuple[PreparedInput, ...]
    requests: tuple[PreparedRequest, ...]
    calls: tuple[PreparedCall, ...]
    groups: tuple[EvidenceGroup, ...]
    issues: tuple[EvidenceIssue, ...]

    @property
    def counts(self) -> EvidenceCounts:
        """Compute counts from the validated records."""
        return EvidenceCounts(
            conversations=len({r.conversation_id for r in self.requests}),
            requests=len(self.requests),
            unique_inputs=sum(not (i.missing or i.truncated) for i in self.inputs),
            model_calls=len(self.calls),
            tool_calls=sum(len(c.actions) for c in self.calls),
            unanswered=sum(r.status == "unanswered" for r in self.requests),
            replayable=sum(r.replayable for r in self.requests),
            leakage_groups=len(self.groups),
            issues=len(self.issues),
        )

    @model_validator(mode="after")
    def _verify(self) -> Self:
        """Verify graph ownership, exact partitions and transitive reachability."""
        _unique(t.trace_ref for t in self.traces)
        _unique(r.request_id for r in self.requests)
        _unique(c.call_id for c in self.calls)
        input_ids = _unique(i.input_id for i in self.inputs)
        prior: dict[str, str | None] = {}
        for message in self.histories:
            if message.history_id in prior or (
                message.previous is not None and message.previous not in prior
            ):
                raise ValueError("unresolved or repeated message prefix, prepare fresh evidence")
            prior[message.history_id] = message.previous
        needed: set[str] = set()
        for item in self.inputs:
            cursor = item.history_id
            while cursor is not None and cursor not in needed:
                if cursor not in prior:
                    raise ValueError("unknown input history, prepare fresh evidence")
                needed.add(cursor)
                cursor = prior[cursor]
        if len(needed) != len(prior):
            raise ValueError("unused input history, prepare fresh evidence")
        refs = {t.trace_ref: t for t in self.traces}
        spans = {t.trace_ref: set(t.span_ids) for t in self.traces}
        owners = {r.request_id: r for r in self.requests}
        children = _unique(i for r in self.requests for i in r.call_ids)
        if children != {c.call_id for c in self.calls}:
            raise ValueError("model calls differ from request links, prepare fresh evidence")
        if input_ids != {item.input_id for item in (*self.requests, *self.calls)}:
            raise ValueError("input references differ from evidence, prepare fresh evidence")
        if set(refs) != {key for r in self.requests for key in r.trace_refs}:
            raise ValueError("trace membership differs from requests, prepare fresh evidence")
        by_id = {c.call_id: c for c in self.calls}
        for row in self.requests:
            _unique(row.trace_refs)
            final = by_id[row.call_ids[-1]].status if row.call_ids else "unanswered"
            if row.status != final or (row.replayable and final != "complete"):
                raise ValueError("request outcome differs from its calls, prepare fresh evidence")
        for call in self.calls:
            request = owners.get(call.request_id)
            if (
                request is None
                or call.call_id not in request.call_ids
                or call.trace_ref not in request.trace_refs
                or not spans[call.trace_ref].issuperset(call.span_ids)
            ):
                raise ValueError("invalid model call ownership, prepare fresh evidence")
            for action in call.actions:
                if action.span_id not in call.span_ids or (
                    action.result_span_id is not None
                    and action.result_span_id not in spans[call.trace_ref]
                ):
                    raise ValueError("invalid tool observation link, prepare fresh evidence")
        for issue in self.issues:
            if issue.trace_ref not in refs or issue.source_id != refs[issue.trace_ref].source_id:
                raise ValueError("invalid evidence diagnostic source, prepare fresh evidence")
        if self.groups != request_groups(self.requests, self.calls, self.inputs):
            raise ValueError("leakage membership differs from evidence, prepare fresh evidence")
        for rows in (
            self.traces,
            self.histories,
            self.requests,
            self.calls,
            self.groups,
            self.issues,
        ):
            for row in rows:
                assert_secret_free(row)
        checked: set[int] = set()
        for item in self.inputs:
            assert_secret_free(item.model_dump(mode="json", exclude={"tools"}))
            if id(item.tools) not in checked:
                assert_secret_free(item.tools)
                checked.add(id(item.tools))
        return self

    def verify_sources(self, sources: Iterable[EvidenceSource]) -> None:
        """Verify exact sanitized trace contents and membership after restoration."""
        found = tuple(EvidenceTrace.bind(s.source_id, t) for s in sources for t in s.traces)
        if found != self.traces:
            raise ValueError(
                "evidence differs from its sanitized trace imports, prepare fresh evidence"
            )

    def input_messages(self, input_id: str) -> tuple[JsonObject, ...]:
        """Materialize a recorded input without sharing mutable content with the caller."""
        return HistoryIndex(self).input_messages(input_id)

    def request_messages(self, request_id: str) -> tuple[JsonObject, ...]:
        """Resolve the original user cutoff, excluding any subsequent model output."""
        for request in self.requests:
            if request.request_id == request_id:
                return self.input_messages(request.input_id)
        raise ValueError("unknown request ID, select a request from the prepared evidence")

    def call_messages(self, call_id: str) -> tuple[JsonObject, ...]:
        """Resolve the actual recorded model input, including compaction and omitted context."""
        for call in self.calls:
            if call.call_id == call_id:
                return self.input_messages(call.input_id)
        raise ValueError("unknown call ID, select an invocation from the prepared evidence")


class HistoryIndex:
    """Resolve repeated inputs in time proportional to each recorded history."""

    def __init__(self, evidence: PreparedEvidence) -> None:
        """Build request-independent indexes once for a complete evidence scan."""
        self._inputs = {item.input_id: item for item in evidence.inputs}
        self._records = {m.history_id: m for m in evidence.histories}

    def input_messages(self, input_id: str) -> tuple[JsonObject, ...]:
        """Materialize one input with independent, mutable message copies."""
        item = self._inputs.get(input_id)
        if item is None or item.missing:
            raise ValueError("no recorded input for this ID, inspect its fidelity and source")
        messages = []
        cursor = item.history_id
        while cursor is not None:
            part = self._records[cursor]
            messages.append(deepcopy(part.message))
            cursor = part.previous
        return tuple(reversed(messages))
