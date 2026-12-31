"""Extract bounded evidence of the state involved in each request."""

from __future__ import annotations

import json
import re
from collections import Counter

from pydantic import JsonValue

from exp.build.analyze.inventory import Corpus, batch_calls
from exp.build.analyze.state.contracts import StateVocabulary
from exp.build.prepare.evidence_records import PreparedRequest
from exp.common.core.artifacts import JsonObject, sha256_json
from exp.common.traces.ingest.vendor_records import message_role, message_text


def _user_context(corpus: Corpus, request: PreparedRequest) -> JsonObject:
    """Read a bounded goal and the preceding turn visible to a short follow-up.

    Keep the beginning and the end of long user inputs. Only carry tool observations
    present in the actual prefix and still named by the opening tool inventory.
    """
    item = corpus.inputs[request.input_id]
    cursor = item.history_id
    context: JsonObject = {}
    prior: Counter[str] = Counter()
    unnamed: set[str] = set()
    names = corpus.declarations(item) or {}
    current = True
    while cursor and not item.missing:
        entry = corpus.messages[cursor]
        role = message_role(entry.message)
        if role in ("user", "human"):
            text = message_text(entry.message.get("content")).strip()
            if text and text != "[REDACTED]":
                size = 600 if current else 360
                context["task" if current else "previous_user_context"] = (
                    text if len(text) <= 2 * size else text[:size] + " ... " + text[-size:]
                )
            if not current or item.truncated or len(text) > 360:
                break
            current = False
        elif not current and role == "tool":
            name = entry.message.get("name")
            if isinstance(name, str) and name in names:
                prior[name] += 1
            elif name is None and isinstance(link := entry.message.get("tool_call_id"), str):
                unnamed.add(link)
        elif unnamed:
            # Walking backwards, only the immediately preceding assistant batch
            # can identify these results. Never consult later or unrelated calls.
            if role == "assistant":
                for key, call in batch_calls(entry.message).items():
                    if key in unnamed and call and call.name in names:
                        prior[call.name] += 1
            unnamed.clear()
        cursor = entry.previous
    if prior:
        context["previous_observed_tools"] = sorted(k for k, _ in prior.most_common(10))
    return context


def _object(value: JsonValue) -> JsonObject:
    """Decode small JSON objects without expanding large tool outputs."""
    if isinstance(value, str) and len(value) <= 65536 and value.lstrip().startswith("{"):
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            return {}
    return value if isinstance(value, dict) else {}


def _fields(value: JsonObject) -> str:
    """Preserve a small structural cue without copying argument or result values."""
    return ",".join(sorted(k for k in value if re.fullmatch("[a-zA-Z_][a-zA-Z0-9_]{0,39}", k))[:8])


def _operation(args: JsonObject) -> str:
    """Distinguish common text executors using only recognized verbs, never raw commands."""
    for key in ("command", "cmd", "sql", "query"):
        value = args.get(key)
        if isinstance(value, str) and (
            match := re.match(
                r"\s*(git|kubectl|docker|terraform|python3?|pytest|npm|cargo|ls|cat|grep|"
                r"select|update|insert|delete|alter|create|drop)\b",
                value,
                re.IGNORECASE,
            )
        ):
            return " " + match[1].lower()
    return ""


def packet(corpus: Corpus, request: PreparedRequest) -> JsonObject:
    """Summarize relevant actions at their actual cutoffs without exposing a tool menu.

    Keep bounded goal text and distinct action shapes. Do not include assistant answers,
    private references, source identifiers or the contents of rows and files.
    """
    data = _user_context(corpus, request)
    operations: Counter[str] = Counter()
    observed_only = not corpus.inventory[request.request_id].definitions
    for cid in request.call_ids:
        call = corpus.calls[cid]
        declarations = corpus.action_tools(call)
        for action in call.actions:
            if action.name not in declarations and not (
                observed_only
                and corpus.inputs[call.input_id].tools is None
                and action.result_span_id is not None
            ):
                continue
            args = _object(action.arguments)
            status = (
                "unconfirmed"
                if action.result_span_id is None
                else ("failed" if action.failed else "observed")
            )
            result = _fields(_object(action.result))
            operation = f"{action.name}{_operation(args)}({_fields(args)}) {status} {result}"
            operations[operation.strip()[:180]] += 1
    if operations:
        data["interactions"] = sorted(k for k, _ in operations.most_common(12))
    return data


def packets(
    corpus: Corpus, vocabulary: StateVocabulary
) -> tuple[dict[str, str], dict[str, JsonObject]]:
    """Index each eligible task by exact decision input and store duplicate packets once."""
    refs = {}
    unique = {}
    bank = sha256_json(vocabulary.level_questions(1))
    for rid, item in corpus.inventory.items():
        if item.exclusion is None and (data := packet(corpus, corpus.requests[rid])):
            key = sha256_json([bank, data])
            refs[rid] = key
            unique.setdefault(key, data)
    return refs, unique
