"""Construct actor-visible turn inputs and ordered, reference-preserving trajectories."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass

from exp.build.analyze.inventory import Corpus
from exp.build.prepare.evidence_records import (
    PreparedCall,
    PreparedInput,
    PreparedRequest,
    ToolAction,
)
from exp.common.core.artifacts import SECRET_REDACTION_PLACEHOLDER, JsonObject, JsonValue
from exp.common.project.request_budget import has_duplicate_recorded_json_keys
from exp.common.traces.ingest.vendor_observations import VendorToolCall, declared_tool_calls
from exp.common.traces.ingest.vendor_records import (
    VendorTraceFormatError,
    message_role,
    message_text,
)

_REFERENCE = re.compile(
    r"(?:^|_)(?:id|ids|ref|name|path|file|branch|target|account|recipient|address|city|"
    r"version|status|state|success|ok|passed|failed|error|errors|count|total|amount|"
    r"quantity|currency|unit|code|balance|time|date|pending|completed|approved)$",
    re.I,
)
_OUTCOME = re.compile(
    r"\b(?:pass(?:ed)?|fail(?:ed|ure)?|error|exception|warning|denied|pending|queued|"
    r"success|completed?|accepted|rejected|blocked|exit code|not found|assertionerror)\b",
    re.I,
)


def _decode(value: JsonValue) -> JsonValue:
    """Preserve ambiguous or malformed argument text instead of guessing its structure."""
    if not isinstance(value, str) or not value.lstrip().startswith(("{", "[")):
        return value
    if has_duplicate_recorded_json_keys(value):
        return value
    try:
        return json.loads(value)
    except (ValueError, RecursionError, OverflowError):
        return value


def _values(value: JsonValue) -> Iterator[str]:
    """Collect possible cross-action references without disclosing future choices to turns."""
    if isinstance(value, dict):
        for child in value.values():
            yield from _values(child)
    elif isinstance(value, list):
        for child in value:
            yield from _values(child)
    elif (
        isinstance(value, (str, int, float))
        and not isinstance(value, bool)
        and value != SECRET_REDACTION_PLACEHOLDER
    ):
        yield str(value)


def linked_values(turns: list[Turn]) -> set[str]:
    """Index cross-action references only for a request that needs compression."""
    return {value for turn in turns for value in _values(_decode(turn.action.arguments))}


def references(value: JsonValue, linked: set[str]) -> JsonValue:
    """Keep structured identifiers, status and values reused by another action.

    Preserve nested grouping so two records with the same field names remain
    distinguishable. Plain text keeps concise receipts and diagnostic lines.
    """

    def project(item: JsonValue, key: str) -> JsonValue:
        """Reduce one subtree while retaining the paths to informative scalars."""
        if isinstance(item, dict):
            return {k: v for k, x in item.items() if (v := project(x, k)) not in (None, {}, [])}
        if isinstance(item, list):
            return [v for x in item if (v := project(x, key)) not in (None, {}, [])]
        if item is None or item == SECRET_REDACTION_PLACEHOLDER:
            return None
        if str(item) in linked or _REFERENCE.search(re.sub(r"([a-z])([A-Z])", r"\1_\2", key)):
            return item
        return None

    decoded = _decode(value)
    if isinstance(decoded, str):
        if len(decoded) <= 256:
            return decoded
        return [
            line
            for line in decoded.splitlines()
            if _OUTCOME.search(line)
            or line.strip() in linked
            or any(token in linked for token in re.findall(r"[\w-]+", line))
        ]
    return project(decoded, "")


def _answer(call: PreparedCall) -> str:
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


def _batch_calls(message: JsonObject) -> dict[str, VendorToolCall | None]:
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


class _History:
    """Resolve each invocation's actual prefix with shared links for repeated context."""

    def __init__(self, corpus: Corpus) -> None:
        """Cache only this request's instruction cutoffs and latest observed tool batch."""
        self.corpus = corpus
        self._known: dict[
            str, tuple[list[JsonValue], list[JsonValue], dict[str, VendorToolCall | None]]
        ] = {}

    def view(self, item: PreparedInput, *, opening: bool = False) -> JsonObject:
        """Include prior assistant prose at the cutoff. Later speech belongs in the steps."""
        if item.missing:
            return {"missing": True}
        cursor = item.history_id
        path = []
        while cursor and cursor not in self._known:
            entry = self.corpus.messages[cursor]
            path.append(entry)
            cursor = entry.previous
        goals, observed, calls = self._known[cursor] if cursor else ([], [], {})
        for entry in reversed(path):
            msg = entry.message
            role = message_role(msg)
            if role in ("user", "human", "system", "developer") or (
                opening and role == "assistant"
            ):
                text = message_text(msg.get("content"))
                if text:
                    goals = [*goals, {"role": role, "text": text}]
            if role == "assistant":
                calls = _batch_calls(msg)
            elif role == "tool":
                prev = entry.previous
                if not prev or message_role(self.corpus.messages[prev].message) != "tool":
                    observed = []
                observation: JsonObject = {"tool": msg.get("name"), "result": msg.get("content")}
                link = msg.get("tool_call_id")
                call = calls.get(link) if isinstance(link, str) else None
                if call and observation["tool"] in (None, call.name):
                    observation.update(tool=call.name, arguments=_decode(call.arguments))
                observed = [*observed, observation]
            else:
                calls = {}
            self._known[entry.history_id] = (goals, observed, calls)
        return {
            "objective": goals,
            "instructions": item.instructions,
            "previous_observations": observed,
            "truncated": item.truncated,
            "redacted": item.redacted,
        }


@dataclass(frozen=True, slots=True)
class Turn:
    """One action and its own observation with references outside the wire payload.

    Attributes:
        call: Originating invocation.
        action: Marked tool action.
        data: Self-contained evidence for the turn questions.
        step: Complete chronological action, shared with its enclosing request.
    """

    call: PreparedCall
    action: ToolAction
    data: JsonObject
    step: JsonObject


class Trajectory:
    """Build a single logical request without re-expanding each invocation's transcript."""

    def __init__(self, corpus: Corpus, request: PreparedRequest) -> None:
        """Bind the source and prepare independent, per-request indexes."""
        self.corpus = corpus
        self.calls = [corpus.calls[k] for k in request.call_ids]
        self._history = _History(corpus)
        self._opening = self._history.view(corpus.inputs[request.input_id], opening=True)
        self._steps: list[JsonValue] = []
        self._tools: list[JsonValue] = []
        self._definitions: dict[str, int] = {}

        self._turns = tuple(self._build_turns())

    def turns(self) -> Iterator[Turn]:
        """Iterate the same turn evidence without changing the request timeline."""
        return iter(self._turns)

    def _build_turns(self) -> Iterator[Turn]:
        """Build action evidence and the complete ordered timeline together."""
        for call in self.calls:
            view = self._history.view(self.corpus.inputs[call.input_id])
            actions: list[JsonValue] = []
            group: JsonObject = {"status": call.status, "actions": actions}
            if call is not self.calls[-1] and (speech := _answer(call)):
                group["speech"] = speech
            if any(
                view.get(k) != self._opening.get(k)
                for k in ("objective", "instructions", "redacted", "truncated", "missing")
            ):
                group["context"] = {k: v for k, v in view.items() if k != "previous_observations"}
            self._steps.append(group)
            declarations = self.corpus.action_tools(call)
            for action in call.actions:
                definition = declarations.get(action.name)
                schema: JsonObject = {}
                if definition:
                    tool = self.corpus.tools[definition]
                    schema = {"description": tool.description, "schema": tool.input_schema}
                    if definition not in self._definitions:
                        self._definitions[definition] = len(self._tools)
                        self._tools.append({"name": action.name, **schema})
                choice: JsonObject = {"tool": action.name, "arguments": _decode(action.arguments)}
                outcome: JsonObject = {
                    "observed": action.result_span_id is not None,
                    "failed": action.failed,
                }
                step: JsonObject = {
                    **choice,
                    **outcome,
                    "capability": self._definitions.get(definition) if definition else None,
                }
                if action.result_span_id is not None:
                    step["result"] = action.result
                actions.append(step)
                yield Turn(
                    call,
                    action,
                    {
                        **view,
                        "choice": choice,
                        "contract": schema,
                        "observation": {
                            **outcome,
                            "result": action.result if action.result_span_id else None,
                        },
                    },
                    step,
                )

    def request_data(self) -> JsonObject | None:
        """Return the complete request timeline, excluding unanswered requests."""
        if not self.calls:
            return None
        resolution = _answer(self.calls[-1])
        if not self._tools and not any(c.actions or _answer(c) for c in self.calls):
            return None
        return {
            **self._opening,
            "capabilities": self._tools,
            "trajectory": self._steps,
            "resolution": resolution or None,
        }
