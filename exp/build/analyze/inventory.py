"""Index declared capabilities at the exact recorded cutoffs without expanding histories."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import cached_property

from exp.build.analyze.contracts import Disposition
from exp.build.prepare.evidence_records import (
    HistoryMessage,
    PreparedCall,
    PreparedEvidence,
    PreparedInput,
    PreparedRequest,
)
from exp.common.core.artifacts import (
    SECRET_REDACTION_PLACEHOLDER,
    JsonObject,
    canonical_json_bytes,
    sha256_json,
    stable_id,
)
from exp.common.tasks import ToolSchema
from exp.common.traces.ingest.trace_extensions import collect_tools
from exp.common.traces.ingest.vendor_observations import VendorToolCall, declared_tool_calls
from exp.common.traces.ingest.vendor_records import (
    VendorTraceFormatError,
    message_role,
    message_text,
)


@dataclass(frozen=True, slots=True)
class Inventory:
    """Explicit definitions or local evidence for grouping a conversation.

    Attributes:
        definitions: Content IDs from the opening cutoff and each child invocation.
        status: Missing, empty or unusable declarations. Absent for valid tools.
        observations: Paired results, or one completed reply for an action-free request.
        context: Private comparison terms used only in the absence of definitions.
    """

    definitions: tuple[str, ...]
    status: Disposition | None
    observations: int
    context: tuple[str, ...] = field(default=(), repr=False)

    @property
    def observed_only(self) -> bool:
        """Separate action-bearing context from text alone without creating permissions."""
        return any(key.startswith("operation:") for key in self.context)

    @property
    def exclusion(self) -> Disposition | None:
        """Missing or empty declarations only exclude a request lacking usable context."""
        return None if self.context else self.status


def tool_text(tool: ToolSchema) -> str:
    """Render exactly the sanitized name, description and schema sent for embedding."""
    return canonical_json_bytes(tool).decode()


def assistant_text(call: PreparedCall) -> str:
    """Keep assistant prose, excluding function payloads and private reasoning blocks."""
    value = call.output
    if isinstance(value, str):
        return value.strip()
    messages = value if isinstance(value, list) else [value]
    return "\n".join(
        message_text(m.get("content")).strip()
        for m in messages
        if isinstance(m, dict) and message_role(m) == "assistant"
    ).strip()


class Corpus:
    """Build one small, stable lookup index beside the verified preparation.

    Tool lists can be shared and include declarations that were never invoked.
    A missing list is unknown, and an empty list declares no capabilities.
    """

    def __init__(self, evidence: PreparedEvidence) -> None:
        """Index each definition once and retain links to the exact source inputs."""
        self.evidence = evidence
        self.inputs = {v.input_id: v for v in evidence.inputs}
        self.calls = {v.call_id: v for v in evidence.calls}
        self.requests = {v.request_id: v for v in evidence.requests}
        self.groups = {rid: g.lineage_group_id for g in evidence.groups for rid in g.request_ids}
        self.tools: dict[str, ToolSchema] = {}
        self._sets: dict[int, dict[str, str] | None] = {}
        self._prefixes: dict[str, tuple[str, str, tuple[str, ...]]] = {}
        self.inventory = {r.request_id: self._inventory(r) for r in evidence.requests}
        self._prefixes.clear()

    @cached_property
    def messages(self) -> dict[str, HistoryMessage]:
        """Index history links for compact per-call deltas on first use."""
        return {v.history_id: v for v in self.evidence.histories}

    def declarations(self, item: PreparedInput) -> dict[str, str] | None:
        """Resolve the original tool name to its exact version at a single model input."""
        key = id(item.tools)
        if key not in self._sets:
            by_name: dict[str, str] = {}
            try:
                schemas = collect_tools(
                    [{"tools": item.tools}], keys=("tools",), error_type=ValueError
                )
                for tool in schemas:
                    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", tool.name):
                        raise ValueError("Unsupported function name.")
                    identifier = stable_id("tool", tool)
                    self.tools.setdefault(identifier, tool)
                    by_name[tool.name] = identifier
                self._sets[key] = by_name
            except ValueError:
                self._sets[key] = None
        return self._sets[key]

    def _prefix(self, cursor: str | None) -> tuple[str, str, tuple[str, ...]]:
        """Index instructions, opening goal and latest action names in the visible prefix."""
        path = []
        while cursor and cursor not in self._prefixes:
            entry = self.messages[cursor]
            path.append(entry)
            cursor = entry.previous
        digest, opening, attempts = self._prefixes[cursor] if cursor else ("", "", ())
        for entry in reversed(path):
            role = message_role(entry.message)
            if role in ("system", "developer"):
                text = message_text(entry.message.get("content")).strip()
                if text:
                    digest = sha256_json([digest, role, text])
            elif role in ("user", "human") and not opening:
                opening = message_text(entry.message.get("content")).strip()[:1200]
            elif role == "assistant" and (batch := batch_calls(entry.message)):
                attempts = tuple(sorted({call.name for call in batch.values() if call}))
            self._prefixes[entry.history_id] = (digest, opening, attempts)
        return digest, opening, attempts

    def _context(self, item: PreparedInput, actions: set[str]) -> tuple[str, ...]:
        """Use operating context and observed names, falling back to bounded user vocabulary.

        These local features never reach the capability vocabulary, public tool vector
        or gateway. Require a usable initiating message even for an observed action.
        """
        if item.missing or item.truncated or not item.history_id:
            return ()
        entry = self.messages[item.history_id]
        text = message_text(entry.message.get("content")).strip()
        if (
            message_role(entry.message) not in ("user", "human")
            or not text
            or text == SECRET_REDACTION_PLACEHOLDER
        ):
            return ()
        system, opening, previous = self._prefix(entry.previous)
        # A brief follow-up can depend on the preceding exchange. Never inspect
        # future calls, inherit their declarations or credit a result twice.
        if len(text) <= 360 and opening and opening != SECRET_REDACTION_PLACEHOLDER:
            text = opening
            if not actions and item.tools is None:
                actions = set(previous)
        terms = {f"operation:{name}" for name in actions}
        if system or item.instructions:
            terms.add("instructions:" + sha256_json([system, item.instructions]))
        if not terms:
            # Ignore varying record numbers, retaining exact identity for symbol-only prompts.
            words = re.findall(r"[^\W\d_]+", text[:1200].casefold())
            terms.update(words[:48])
        return tuple(sorted(terms)) or (sha256_json(text),)

    def _inventory(self, request: PreparedRequest) -> Inventory:
        """Union declared capabilities while excluding irreconcilable same-name contracts."""
        ids = {request.input_id}
        observed = 0
        for key in request.call_ids:
            call = self.calls[key]
            ids.add(call.input_id)
            observed += sum(a.result_span_id is not None for a in call.actions)
        unique = {id(self.inputs[k].tools): self.inputs[k] for k in sorted(ids)}
        union: set[str] = set()
        names: dict[str, str] = {}
        known = False
        for item in unique.values():
            if item.tools is None:
                continue
            known = True
            data = self.declarations(item)
            if data is None:
                return Inventory((), "invalid_tools", observed)
            for name, key in data.items():
                if names.setdefault(name, key) != key:
                    return Inventory((), "conflicting_tools", observed)
                union.add(key)
        if union:
            return Inventory(tuple(sorted(union)), None, observed)
        actions = {a.name for key in request.call_ids for a in self.calls[key].actions}
        if not actions and request.status == "complete":
            reply = assistant_text(self.calls[request.call_ids[-1]])
            observed = int(bool(reply) and reply != SECRET_REDACTION_PLACEHOLDER)
        return Inventory(
            (),
            "empty_tools" if known else "missing_tools",
            observed,
            self._context(self.inputs[request.input_id], actions),
        )

    def available(self) -> dict[str, ToolSchema]:
        """Select only definitions supporting eligible requests for embedding."""
        ids = {key for row in self.inventory.values() for key in row.definitions}
        return {k: self.tools[k] for k in sorted(ids)}

    def action_tools(self, call: PreparedCall) -> dict[str, str]:
        """Resolve names against the call cutoff without borrowing later declarations."""
        return self.declarations(self.inputs[call.input_id]) or {}


def action_id(call_id: str, span_id: str) -> str:
    """Address one attempt in a source-scoped model invocation."""
    return stable_id("action", [call_id, span_id])


def observation_id(call_id: str, result_span_id: str) -> str:
    """Address the observation paired with an action."""
    return stable_id("observation", [call_id, result_span_id])


def batch_calls(message: JsonObject) -> dict[str, VendorToolCall | None]:
    """Pair results only when an explicit call ID identifies one visible action."""
    by_id: dict[str, VendorToolCall | None] = {}
    try:
        calls = declared_tool_calls(message)
    except VendorTraceFormatError:
        return {}
    for call in calls:
        if call.call_id:
            by_id[call.call_id] = None if call.call_id in by_id else call
    return by_id
