"""Attribute errors conservatively and keep statistical anomalies separate from incidents."""

from __future__ import annotations

import json
import re
from collections import Counter
from functools import lru_cache
from statistics import median

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from jsonschema.protocols import Validator
from referencing import Registry
from referencing.exceptions import Unresolvable

from exp.build.analyze.contracts import (
    EnvironmentFamily,
    FamilyStatistics,
    Incident,
    RequestProfile,
    Signal,
    SignalKind,
)
from exp.build.analyze.inventory import Corpus, action_id
from exp.build.prepare.evidence_records import PreparedRequest
from exp.common.core.artifacts import (
    SECRET_REDACTION_PLACEHOLDER,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    sha256_json,
    stable_id,
)
from exp.common.project.request_budget import has_duplicate_recorded_json_keys


@lru_cache(maxsize=1024)
def _validator(payload: bytes) -> Validator | None:
    """Validate a tool contract once and disable external schema resolution."""
    schema = json.loads(payload)
    try:
        if (
            schema.get("$schema", Draft202012Validator.META_SCHEMA["$id"])
            != Draft202012Validator.META_SCHEMA["$id"]
        ):
            return None
        Draft202012Validator.check_schema(schema)
        return Draft202012Validator(schema, registry=Registry())
    except (SchemaError, ValueError, RecursionError, re.error):
        return None


def _arguments(value: JsonValue) -> JsonValue:
    """Decode a standalone action argument object while preserving invalid text."""
    if not isinstance(value, str):
        return value
    try:
        decoded = json.loads(value)
        canonical_json_bytes(decoded)
        return decoded
    except (ValueError, RecursionError, OverflowError):
        return value


def _invalid(args: JsonValue, schema: JsonObject) -> bool | None:
    """Return unknown for unresolved schemas or masked values."""
    payload = canonical_json_bytes(schema)
    if (
        SECRET_REDACTION_PLACEHOLDER.encode() in payload
        or SECRET_REDACTION_PLACEHOLDER.encode() in canonical_json_bytes(args)
    ):
        return None
    validator = _validator(payload)
    if validator is None:
        return None
    try:
        return not validator.is_valid(args)
    except (Unresolvable, RecursionError, ValueError, TypeError, re.error, ArithmeticError):
        return None


def local_checks(
    corpus: Corpus, request: PreparedRequest
) -> tuple[tuple[Signal, ...], tuple[Incident, ...]]:
    """Scan every attempt against the declaration at its own model call.

    Exact retries are linked only across decisions. A provider error or a
    repeated operation alone never establishes an actor mistake.
    """
    signals = []
    incidents = []
    prior: dict[tuple[str, str], tuple[str, bool]] = {}
    streak = 0
    for key in request.call_ids:
        call = corpus.calls[key]
        item = corpus.inputs[call.input_id]
        tools = corpus.declarations(item)
        if call.status in ("failed", "incomplete"):
            signals.append(Signal(kind="incomplete_call", call_id=key))
        updates = {}
        failures = 0
        for action in call.actions:
            aid = action_id(key, action.span_id)
            kinds: list[SignalKind] = []
            if action.failed:
                failures += 1
                kinds.append("failed_tool")
            if action.result_span_id is None:
                kinds.append("missing_result")
            args = _arguments(action.arguments)
            definition = tools.get(action.name) if tools is not None else None
            ambiguous = isinstance(action.arguments, str) and has_duplicate_recorded_json_keys(
                action.arguments
            )
            if definition is None:
                if (
                    tools is not None
                    and item.tools is not None
                    and not item.truncated
                    and not item.missing
                ):
                    kinds.append("unavailable_tool")
            elif action.arguments is not None:
                invalid = (
                    None
                    if ambiguous or item.truncated
                    else _invalid(args, corpus.tools[definition].input_schema)
                )
                if invalid is None:
                    kinds.append("unchecked_schema")
                elif invalid:
                    kinds.append("invalid_arguments")
                    incidents.append(
                        Incident(
                            incident_id=stable_id(
                                "incident", [request.request_id, aid, "invalid_arguments"]
                            ),
                            action_ids=(aid,),
                        )
                    )
            signals.extend(Signal(kind=kind, call_id=key, action_id=aid) for kind in kinds)
            if (
                action.arguments is None
                or ambiguous
                or SECRET_REDACTION_PLACEHOLDER.encode() in canonical_json_bytes(args)
            ):
                continue
            signature = (definition or action.name, sha256_json(args))
            earlier = prior.get(signature)
            if earlier:
                signals.append(
                    Signal(
                        kind="repeated_arguments",
                        call_id=key,
                        action_id=aid,
                        related_action_id=earlier[0],
                    )
                )
                if earlier[1] and action.result_span_id is not None and not action.failed:
                    signals.append(
                        Signal(
                            kind="successful_retry",
                            call_id=key,
                            action_id=aid,
                            related_action_id=earlier[0],
                        )
                    )
            updates[signature] = (aid, action.failed)
        prior.update(updates)
        streak = streak + 1 if failures and failures == len(call.actions) else 0
        if streak >= 2:
            signals.append(Signal(kind="failure_streak", call_id=key))
    return tuple(signals), tuple(incidents)


def _transitions(corpus: Corpus, profile: RequestProfile) -> list[tuple[str, str, str]]:
    """Link consecutive single actions without ordering parallel siblings."""
    it = iter(profile.trajectory)
    result = []
    last = None
    for key in corpus.requests[profile.request_id].call_ids:
        batch = [next(it) for _ in corpus.calls[key].actions]
        current = batch[0] if len(batch) == 1 else None
        if last and current:
            result.append((last, current, key))
        last = current
    return result


def family_statistics(
    corpus: Corpus, family: EnvironmentFamily, profiles: dict[str, RequestProfile]
) -> EnvironmentFamily:
    """Summarize behavior and add conservative anomaly signals inside a single family."""
    rows = [profiles[k] for k in family.members]
    lengths = [len(corpus.requests[k].call_ids) for k in family.members]
    baseline = median(lengths)
    mad = median(abs(length - baseline) for length in lengths)
    edges = Counter((x, y) for p in rows for x, y, _ in _transitions(corpus, p))
    starts: Counter[str] = Counter()
    for (x, _), n in edges.items():
        starts[x] += n
    counts = Counter(s.kind for p in rows for s in p.signals)
    for p, n in zip(rows, lengths, strict=True):
        extra = []
        if len(rows) >= 6 and n > baseline + max(3, 4 * mad):
            extra.append(Signal(kind="long_trajectory"))
        for x, y, key in _transitions(corpus, p):
            if starts[x] >= 20 and edges[x, y] / starts[x] <= 0.05:
                extra.append(Signal(kind="rare_transition", call_id=key))
        if extra:
            profiles[p.request_id] = p.model_copy(update={"signals": p.signals + tuple(extra)})
    stats = FamilyStatistics(
        median_calls=baseline,
        attempts=sum(len(p.trajectory) for p in rows),
        failed=counts["failed_tool"],
        retries_succeeded=counts["successful_retry"],
        transitions=tuple((x, y, n) for (x, y), n in sorted(edges.items())),
    )
    return family.model_copy(update={"statistics": stats})
