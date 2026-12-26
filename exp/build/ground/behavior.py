"""Compile bounded structural observations and repeated value flows without model calls."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import lru_cache

from pydantic import JsonValue

from exp.build.analyze.contracts import RecordedAction
from exp.build.ground.contracts import (
    EvidenceRef,
    OperationSpec,
    OutcomePattern,
    RequestEvidence,
    ResponseShape,
    ValueLink,
)
from exp.build.ground.tools import Catalog, Operation
from exp.common.core.artifacts import (
    SECRET_REDACTION_PLACEHOLDER,
    SecretBoundaryError,
    assert_key_secret_free,
)
from exp.runtime.simulation.driver import argument_profile

_MAX_TEXT = 131072
_FIELD = re.compile(r"[a-zA-Z_][a-zA-Z_0-9-]{0,47}")
_ID = re.compile(
    r"(?:^|_)(?:id|uuid|key|ref|path|uri|handle|cursor|number)$|(?:Id|ID|Key|Ref|Path|Number)$"
)
_ERRORS = (
    ("timeout", r"timed? out|timeout|deadline exceeded"),
    ("rate_limit", r"rate limit|too many requests|\b429\b"),
    ("access_denied", r"unauthori[sz]ed|forbidden|permission|access denied|not allowed|\b40[13]\b"),
    ("not_found", r"not found|does not exist|no such|\b404\b|\bunknown\b"),
    ("conflict", r"already exists|duplicate|conflict|\b409\b"),
    ("validation", r"invalid|missing|required|rejected|validation|malformed|syntax|\b400\b"),
    ("unavailable", r"unavailable|connection (?:refused|reset)|\b50[0234]\b"),
)
_CATEGORIES = tuple((name, re.compile(pattern, re.I)) for name, pattern in _ERRORS)


def decode(value: JsonValue) -> JsonValue:
    """Inspect structured strings only within a bounded input size."""
    if isinstance(value, str) and len(value) <= _MAX_TEXT and value.lstrip().startswith(("{", "[")):
        try:
            return json.loads(value)
        except (ValueError, RecursionError):
            pass
    return value


@lru_cache(maxsize=4096)
def _safe_field(name: str) -> bool:
    """Restrict learned paths to short, noncredential field names."""
    if not _FIELD.fullmatch(name) or re.search(r"\d{5}", name):
        return False
    try:
        assert_key_secret_free(name)
        return True
    except SecretBoundaryError:
        return False


def _kind(value: JsonValue) -> str:
    """Describe an actual JSON value including observed nulls."""
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (float, int)):
        return "number"
    return "null" if value is None else "string"


def _error(value: JsonValue) -> str:
    """Identify common failure modes without retaining arbitrary provider messages."""
    if isinstance(value, dict):
        text = " ".join(
            str(value[k])[:256] for k in ("code", "error", "message", "status") if k in value
        )
    else:
        text = value[:512] if isinstance(value, str) else ""
    return next((label for label, pattern in _CATEGORIES if pattern.search(text)), "other")


def describe(value: JsonValue, failed: bool) -> ResponseShape:
    """Summarize representative fields. Never copy recorded scalar values into a guide."""
    fields: list[str] = []
    truncated = isinstance(value, str) and len(value) > _MAX_TEXT

    def walk(item: JsonValue, prefix: str, depth: int) -> None:
        """Retain outer keys before nested keys and inspect one representative list element."""
        nonlocal truncated
        if not isinstance(item, (dict, list)) or not item:
            return
        if depth >= 4 or len(fields) >= 28:
            truncated = True
            return
        if isinstance(item, list):
            fields.append(f"{prefix}[]:{_kind(item[0])}")
            walk(item[0], prefix + "[]", depth + 1)
            return
        paths = []
        for key in sorted(item):
            if len(fields) >= 28:
                truncated = True
                break
            if not _safe_field(key):
                truncated = True
                continue
            path = f"{prefix}.{key}" if prefix else key
            fields.append(f"{path}:{_kind(item[key])}")
            paths.append((path, item[key]))
        for path, child in paths:
            walk(child, path, depth + 1)

    walk(value, "", 0)
    return ResponseShape(
        kind=_kind(value),
        fields=tuple(fields),
        truncated=truncated,
        error=_error(value) if failed else None,
    )


def _identifiers(value: JsonValue) -> Iterator[tuple[str, str, str]]:
    """Yield field, path and comparable identifier for bounded nested objects."""
    remaining = 96

    def walk(item: JsonValue, prefix: str, depth: int) -> Iterator[tuple[str, str, str]]:
        """Limit traversal of large lists and avoid retaining free text as state."""
        nonlocal remaining
        if depth > 5 or remaining <= 0:
            return
        if isinstance(item, list):
            for child in item[:12]:
                yield from walk(child, prefix + "[]", depth + 1)
        elif isinstance(item, dict):
            for k in sorted(item):
                if remaining <= 0:
                    break
                remaining -= 1
                if not _safe_field(k):
                    continue
                path = f"{prefix}.{k}" if prefix else k
                v = item[k]
                if isinstance(v, (dict, list)):
                    yield from walk(v, path, depth + 1)
                elif _ID.search(k) and isinstance(v, (str, int)) and not isinstance(v, bool):
                    text = str(v)
                    if 2 <= len(text) <= 128 and SECRET_REDACTION_PLACEHOLDER not in text:
                        yield k, path, text

    yield from walk(value, "", 0)


type Link = tuple[str, str, str]
type Variant = tuple[bool, ResponseShape]


@dataclass
class _Profile:
    """Evidence for one recurring argument form.

    Attributes:
        counts: Observed responses for this form.
        sources: First source for each response pattern.
        groups: Independent leakage groups for each pattern.
    """

    counts: Counter[Variant] = field(default_factory=Counter)
    sources: dict[Variant, EvidenceRef] = field(default_factory=dict)
    groups: dict[Variant, set[str]] = field(default_factory=lambda: defaultdict(set))

    def representative(self) -> OutcomePattern | None:
        """Require independent corroboration and a majority outcome and container type."""
        totals: Counter[tuple[bool, str]] = Counter()
        for (failed, shape), count in self.counts.items():
            totals[failed, shape.kind] += count
        for key, count in self.counts.most_common():
            failed, shape = key
            if totals[failed, shape.kind] * 2 > self.counts.total() and len(self.groups[key]) >= 3:
                return OutcomePattern(
                    failed=failed, shape=shape, count=count, example=self.sources[key]
                )
        return None


@dataclass
class _Evidence:
    """Mutable counters for one operation, consumed during compilation only.

    Attributes:
        successes: Paired responses without an explicit failure.
        failures: Paired responses marked failed.
        missing: Unpaired attempts.
        groups: Independent sources of observed responses.
        counts: Frequencies of response shapes by failure status.
        sources: One deterministic witness per shape.
        links: Independent observations of identifier propagation.
        echoes: Independent sources of top-level copied arguments.
        changed: Same-named fields with conflicting returned values.
        profiles: Bounded, argument-conditioned result evidence.
    """

    successes: int = 0
    failures: int = 0
    missing: int = 0
    groups: set[str] = field(default_factory=set)
    counts: Counter[tuple[bool, ResponseShape]] = field(default_factory=Counter)
    sources: dict[tuple[bool, ResponseShape], EvidenceRef] = field(default_factory=dict)
    links: dict[Link, set[str]] = field(default_factory=lambda: defaultdict(set))
    echoes: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    changed: set[str] = field(default_factory=set)
    profiles: dict[str, _Profile] = field(default_factory=dict)

    def record(
        self,
        action: RecordedAction,
        request: RequestEvidence,
        call_id: str,
        result: JsonValue,
        args: JsonValue,
    ) -> None:
        """Count all observed pairs and retain references to their private source."""
        self.groups.add(request.leakage_group_id)
        self.failures += int(action.failed)
        self.successes += int(not action.failed)
        variant = (action.failed, describe(result, action.failed))
        self.counts[variant] += 1
        profile = None
        if isinstance(args, dict):
            key = argument_profile(args)
            profile = self.profiles.get(key)
        if variant not in self.sources or (profile and variant not in profile.sources):
            ref = EvidenceRef(
                request_id=request.request_id,
                group_id=request.leakage_group_id,
                call_id=call_id,
                action_id=action.action_id,
            )
            self.sources.setdefault(variant, ref)
            if profile:
                profile.sources[variant] = ref
        if profile:
            profile.counts[variant] += 1
            profile.groups[variant].add(request.leakage_group_id)

    def compile(self, op: Operation) -> OperationSpec:
        """Choose frequent outcomes separately for successes and failures."""
        patterns = []
        for failed in (False, True):
            choices = [(k, n) for k, n in self.counts.most_common() if k[0] == failed]
            for key, count in choices[:3]:
                patterns.append(
                    OutcomePattern(
                        failed=failed, shape=key[1], count=count, example=self.sources[key]
                    )
                )
        links = sorted(self.links.items(), key=lambda x: (-len(x[1]), x[0]))
        profiles = {}
        if self.profiles:
            ordered = sorted(self.profiles.items(), key=lambda x: (-x[1].counts.total(), x[0]))
            for key, observations in ordered:
                if pattern := observations.representative():
                    profiles[key] = pattern
        return OperationSpec(
            profiles=profiles,
            operation_id=op.key,
            capability_id=op.capability,
            names=op.names,
            declarations=op.declarations,
            successes=self.successes,
            failures=self.failures,
            missing=self.missing,
            groups=len(self.groups),
            patterns=tuple(patterns),
            echoes=tuple(
                sorted(k for k, v in self.echoes.items() if len(v) >= 2 and k not in self.changed)[
                    :12
                ]
            ),
            links=tuple(
                ValueLink(producer=k[0], output_field=k[1], input_field=k[2], groups=len(groups))
                for k, groups in links[:5]
                if len(groups) >= 2
                and (
                    len(groups) * 20 >= len(self.groups) or (k == links[0][0] and len(groups) >= 5)
                )
            ),
        )


def _profile_counts(
    members: list[RequestEvidence], catalog: Catalog, held_out: set[str]
) -> dict[str, Counter[str]]:
    """Rank by frequency after filtering out forms without three independent groups."""
    support: dict[tuple[str, str], set[str]] = defaultdict(set)
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for request in members:
        if request.leakage_group_id in held_out:
            continue
        for call in request.calls:
            for action in call.actions:
                if action.observation_id is None:
                    continue
                op = catalog.lookup(call.input.input_id, action.name)
                if op:
                    args = decode(action.arguments)
                    if isinstance(args, dict):
                        profile = argument_profile(args)
                        counts[op.key][profile] += 1
                        groups = support[op.key, profile]
                        if len(groups) < 3:
                            groups.add(request.leakage_group_id)
    return {
        key: Counter({p: n for p, n in forms.items() if len(support[key, p]) >= 3})
        for key, forms in counts.items()
        if len(forms) > 1
    }


def compile_behavior(
    members: list[RequestEvidence],
    catalog: Catalog,
    operations: tuple[Operation, ...],
    held_out: set[str],
) -> tuple[tuple[OperationSpec, ...], int]:
    """Learn from earlier successful observations in the same request only.

    The temporary value index is reset for each request. Parallel sibling
    actions cannot depend on one another. Missing observations, unknown tool
    calls and held-out groups never create evidence of successful behavior.
    """
    counters = {op.key: _Evidence() for op in operations}
    for key, counts in _profile_counts(members, catalog, held_out).items():
        if counts:
            selected = sorted(counts, key=lambda p: (-counts[p], p))[:24]
            counters[key].profiles = {p: _Profile() for p in selected}
    unbound = 0
    for request in members:
        group = request.leakage_group_id
        if group in held_out:
            continue
        prior: dict[tuple[str, str], tuple[str, str]] = {}
        for call in request.calls:
            pending = {}
            for action in call.actions:
                op = catalog.lookup(call.input.input_id, action.name)
                if not op:
                    unbound += 1
                    continue
                stats = counters[op.key]
                if action.observation_id is None:
                    stats.missing += 1
                    continue
                result = decode(action.result)
                args = decode(action.arguments)
                stats.record(action, request, call.call_id, result, args)
                if action.failed:
                    continue
                for key, path, value in _identifiers(args):
                    source = prior.get((key, value))
                    # A nested consumer may qualify a producer's identifier, e.g.
                    # latest_job_id for job_id. Never match on a bare suffix "id".
                    if not source and key.count("_") >= 2:
                        source = prior.get(("_".join(key.split("_")[-2:]), value))
                    if source and source[0] != op.key:
                        stats.links[source[0], source[1], path].add(group)
                for key, path, value in _identifiers(result):
                    if (key, value) not in prior and len(prior) + len(pending) < 1024:
                        pending.setdefault((key, value), (op.key, path))
                if isinstance(args, dict) and isinstance(result, dict):
                    for field_name in args.keys() & result.keys():
                        argument, returned = args[field_name], result[field_name]
                        if _safe_field(field_name) and isinstance(argument, (int, float, str)):
                            if argument == returned and isinstance(argument, bool) == isinstance(
                                returned, bool
                            ):
                                stats.echoes[field_name].add(group)
                            else:
                                stats.changed.add(field_name)
            prior.update(pending)
    return tuple(counters[op.key].compile(op) for op in operations), unbound
