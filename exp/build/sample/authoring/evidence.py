"""Project exact historical observations into a bounded, time-aware inventory."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field

from pydantic import JsonValue

from exp.build.ground.contracts import (
    Grounding,
    RecordedAction,
    RecordedInput,
)
from exp.build.sample.authoring.contracts import Asset, Source
from exp.build.sample.contracts import Candidate, Selection
from exp.common.core.artifacts import (
    SECRET_REDACTION_PLACEHOLDER,
    JsonObject,
    canonical_json_bytes,
    sha256_json,
)
from exp.common.project.request_budget import has_duplicate_recorded_json_keys

_READ = re.compile(
    r"(?:^|_)(?:get|read|load|fetch|list|search|look_?up|find|show|view|inspect|describe|"
    r"retrieve|cat|ls|grep|scan|display|browse|info|details|history|status|roster|screen|"
    r"check_approval|check_git_state|open_file|appointments|filings|snapshot_info)(?:_|$)"
)
_MUTATION = re.compile(
    r"(?:^|_)(?:write|save|create|submit|post|send|update|delete|change_status|commit|"
    r"push|modify|remove|apply|append|put|overwrite|replace|cancel|reset|refund|transfer|"
    r"rotate|grant|release|revoke|close|approve|publish|deploy|switch|checkout|"
    r"export|execute|run|shell|bash|pay|reply|deliver|persist|finalize|add|activate|"
    r"assign|provision|unlock|set|log_in|edit|insert|validate|verify|clear)(?:_|$)"
)
_SESSION = re.compile(r"(?:check|validate|verify)_(?:verification|identity)_factor$")


@dataclass(frozen=True)
class RecordingInput:
    """A visible cutoff with its own ordered, possibly parallel attempts.

    Attributes:
        item: Observed input at the initiating request.
        actions: One-based call number and action pairs, in source order.
    """

    item: RecordedInput
    actions: tuple[tuple[int, RecordedAction], ...]


def _ids(c: Candidate) -> tuple[str, ...]:
    """Never use evidence from a different world, even with identical visible inputs."""
    return (
        c.request_id,
        *(r.request_id for r in c.other_recordings if r.environment == c.environment),
    )


def recordings(
    ground: Grounding, selection: Selection, replacements: tuple[Candidate, ...] = ()
) -> dict[str, RecordingInput]:
    """Resolve only selected cutoffs, with identical results after an index-free transfer."""
    candidates = selection.candidates + replacements
    data: dict[str, RecordingInput] = {}
    index = ground.transition_index()
    if index is not None:
        if index.checkpoint != ground.checkpoint:
            raise ValueError("Transition index differs. Reopen the selected Ground checkpoint.")
        for c in candidates:
            item = index.state(c.input_id)
            if item.input_id != c.input_id:
                raise ValueError("Unexpected input identity. Restore the transition index.")
            for rid in _ids(c):
                if rid in data:
                    continue
                entries = []
                for row in index.find(request_id=rid, family_id=c.environment.family_id):
                    if (
                        row.support != "supported"
                        or row.initial_state_id != c.input_id
                        or row.leakage_group_id != c.leakage_group_id
                        or row.request_id != rid
                    ):
                        raise ValueError("Mismatched recording. Restore the transition index.")
                    entries.append((row.call_index + 1, row.action))
                data[rid] = RecordingInput(item, tuple(entries))
        return data
    for ref in dict.fromkeys(c.environment for c in candidates):
        wanted = {rid: c for c in candidates if c.environment == ref for rid in _ids(c)}
        for member in ground.sampling_evidence(ref).requests:
            c = wanted.get(member.request_id)
            if c is None:
                continue
            if member.input.input_id != c.input_id or member.leakage_group_id != c.leakage_group_id:
                raise ValueError("Recording input changed. Restore the selected Ground checkpoint.")
            data[member.request_id] = RecordingInput(
                member.input,
                tuple((i, a) for i, call in enumerate(member.calls, 1) for a in call.actions),
            )
        if wanted.keys() - data.keys():
            raise ValueError("Missing recording. Restore the selected Ground checkpoint.")
    return data


def _arguments(value: JsonValue) -> JsonObject | None:
    """Reject ambiguous calls and preserve field types in the evidence key."""
    if isinstance(value, str):
        try:
            if has_duplicate_recorded_json_keys(value):
                return None
            value = json.loads(value)
        except (ValueError, RecursionError):
            return None
    if not isinstance(value, dict):
        return None
    try:
        canonical_json_bytes(value)
    except (ValueError, RecursionError, OverflowError):
        return None
    return value


def _read(name: str, args: JsonObject) -> bool:
    """Limit candidates to lookups, excluding generic executors and mixed write operations."""
    name = re.sub(r"([a-z])([A-Z])", r"\1_\2", name).lower().replace("-", "_")
    if not _READ.search(name) or _MUTATION.search(name):
        return False
    return not any(args.get(k) for k in ("write", "checkout", "delete", "commit", "update"))


def _values(value: JsonValue) -> set[str]:
    """Track nested object identities, including IDs issued by a historical write."""
    if isinstance(value, dict):
        return set().union(*(_values(v) for v in value.values()))
    if isinstance(value, list):
        return set().union(*(_values(v) for v in value))
    return {str(value)} if type(value) in (str, int) and value != "" else set()


def _view(args: JsonObject, result: JsonValue) -> JsonObject | None:
    """Extract tabular measurements without query handles, logs or spent budget."""
    statement = args.get("sql", args.get("query"))
    if not isinstance(statement, str) or not re.match(r"(?is)^\s*(?:select|with)\b", statement):
        return None
    if re.search(
        r"(?i)\b(?:update|delete|insert|create|replace|alter|drop|merge|call|copy)\b", statement
    ) or ";" in statement.rstrip().rstrip(";"):
        return None
    body = _arguments(result)
    if not body or body.get("truncated") or body.get("error"):
        return None
    headers, rows = body.get("columns"), body.get("rows")
    if not isinstance(headers, list) or not isinstance(rows, list) or not rows:
        return None
    return {"columns": headers, "rows": rows}


@dataclass
class Inventory:
    """Local payloads and their addressable, deduplicated source evidence.

    Attributes:
        assets: Evidence label to permitted read and its provenance.
        payloads: Exact sanitized observations, keyed by digest.
        history: Compact chronological action batches with no recorded answers.
        witnesses: Narrow evidence of pre-existing facts revealed during interactions.
        conflicts: Lookups with inconsistent pre-action observations across recordings.
    """

    assets: dict[str, Asset] = field(default_factory=dict)
    payloads: dict[str, JsonValue] = field(default_factory=dict)
    history: list[JsonValue] = field(default_factory=list)
    conflicts: set[str] = field(default_factory=set)
    witnesses: dict[str, JsonObject] = field(default_factory=dict)


def _witness(action: RecordedAction) -> JsonObject | None:
    """Keep reported facts separate from later deliveries, decisions and derived status."""
    body = _arguments(action.result)
    if not body or action.failed or not action.observation_id:
        return None
    if re.search(r"(?:ask|question|reply|contact|query)_", action.name):
        for key in ("customer_reply", "answer", "reply"):
            value = body.get(key)
            if isinstance(value, str) and value.strip():
                return {"statement": value}
    # Reconciliation operations can both report measurements of earlier
    # events and change workflow status. Project only the former.
    lines = body.get("lines")
    if isinstance(lines, list) and re.search(r"(?:match|reconcile|compare)", action.name):
        quantities: list[JsonValue] = []
        for line in lines:
            if not isinstance(line, dict):
                continue
            observed = {
                k: v
                for k, v in line.items()
                if re.fullmatch(
                    r"(?:received|prior|previous|original)_(?:qty|quantity|amount|balance)", k
                )
            }
            if observed:
                observed.update(
                    {k: v for k, v in line.items() if k == "line_no" or k.endswith("_line")}
                )
                quantities.append(observed)
        links = {k: v for k, v in body.items() if k.endswith("_id") and isinstance(v, (str, int))}
        if quantities and links:
            return {"resources": links, "measurements": quantities}
    return None


def collect(candidate: Candidate, data: dict[str, RecordingInput], tools: set[str]) -> Inventory:
    """Find plausible initial observations and quarantine subsequent changes.

    A write and a read in one batch have no safe relative order. Later reads
    of that object cannot establish the initial value. Other reads remain
    hypotheses for the author. Peers require an identical input and at least
    one matching observation before they can supply an additional resource.
    """
    result = Inventory()
    keys: dict[str, str] = {}
    primary: set[tuple[str, str]] = set()
    for number, rid in enumerate(_ids(candidate)):
        events: dict[int, list[RecordedAction]] = defaultdict(list)
        for batch, action in data[rid].actions:
            events[batch].append(action)
        pending: dict[str, tuple[Asset, JsonValue]] = {}
        changed: set[str] = set()
        written = False
        revision_changed = False
        timeline: list[JsonValue] = []
        access_changed = False
        for batch, actions in events.items():
            # Verification can change the visibility of any resource. Sibling
            # reads have no established order relative to the grant.
            access_changed = access_changed or any(
                _SESSION.search(a.name) and not a.failed for a in actions
            )
            names: list[JsonValue] = []
            observations = []
            for a in actions:
                args = _arguments(a.arguments)
                names.append(
                    a.name + ("!" if a.failed else "?" if a.observation_id is None else "")
                )
                if access_changed or _SESSION.search(a.name):
                    continue
                if not number and a.name in tools and (witness := _witness(a)):
                    resources = _values(witness.get("resources"))
                    if not resources.intersection(
                        changed
                    ) and SECRET_REDACTION_PLACEHOLDER.encode() not in canonical_json_bytes(
                        witness
                    ):
                        result.witnesses[f"W{len(result.witnesses) + 1}"] = {
                            "tool": a.name,
                            "call": batch,
                            "observation": a.observation_id,
                            **witness,
                        }
                view = _view(args, a.result) if args else None
                if args is None or (view is None and not _read(a.name, args)):
                    written = True
                    if re.search(r"(?:commit|push|reset|revert|merge|publish|deploy)", a.name):
                        revision_changed = True
                    changed.update(_values(args or {}))
                    result_args = _arguments(a.result)
                    if result_args:
                        # Linked records returned by a write can remain unchanged.
                        # Track direct outputs, especially newly issued identities.
                        created = re.search(
                            r"(?:create|register|open|provision|start|submit|issue)", a.name
                        )
                        changed.update(
                            _values(
                                {
                                    k: v
                                    for k, v in result_args.items()
                                    if k in ("id", "sha", "version", "revision", "path")
                                    or (created and k.endswith("_id"))
                                }
                            )
                        )
                    continue
                if a.name in tools and not a.failed and a.observation_id and a.result is not None:
                    observations.append((a, args, a.observation_id, view))
            for a, args, oid, view in observations:
                if revision_changed and re.search(
                    r"(?:diff|status|ci_results|revision|build)", a.name
                ):
                    continue
                # Distinct SQL statements can affect the same rows. After a possible
                # write we cannot establish independence from argument equality.
                if written and (
                    view is not None or not _values(args) or changed.intersection(_values(args))
                ):
                    continue
                if (
                    SECRET_REDACTION_PLACEHOLDER.encode() in canonical_json_bytes(args)
                    or a.result == SECRET_REDACTION_PLACEHOLDER
                ):
                    continue
                if isinstance(a.result, str) and a.result.lstrip().lower().startswith(
                    ("error:", "failed:")
                ):
                    continue
                value = a.result if view is None else view
                key = sha256_json([a.name, args])
                origin = Source(request_id=rid, observation_id=oid, call=batch)
                asset = Asset(
                    name=a.name,
                    arguments=args,
                    digest=sha256_json(value),
                    origins=(origin,),
                    measurement=view is not None,
                )
                pending.setdefault(key, (asset, value))
            timeline.append([batch, *names])
        if number:
            # A shared empty list or generic status alone cannot authenticate another world.
            if not any(
                (key, a.digest) in primary and a.arguments and value
                for key, (a, value) in pending.items()
            ):
                continue
            conflicts = {
                keys[key]
                for key, (a, _) in pending.items()
                if key in keys and result.assets[keys[key]].digest != a.digest
            }
            if conflicts:
                result.conflicts.update(conflicts)
                continue
        if not number:
            primary.update((k, a.digest) for k, (a, _) in pending.items())
        for key, (asset, value) in pending.items():
            if key in keys:
                label = keys[key]
                old = result.assets[label]
                if old.digest != asset.digest:
                    result.conflicts.add(label)
                else:
                    result.assets[label] = old.model_copy(
                        update={"origins": old.origins + asset.origins}
                    )
            else:
                label = f"E{len(keys) + 1}"
                keys[key] = label
                result.assets[label] = asset
                result.payloads[asset.digest] = value
        result.history.append(timeline)
    for label in result.conflicts:
        del result.assets[label]
    return result
