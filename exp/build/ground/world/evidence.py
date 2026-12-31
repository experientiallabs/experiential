"""Bounded operation summaries and chronological evidence for private world compilation."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, replace

from pydantic import JsonValue

from exp.build.analyze.contracts import StateVocabulary
from exp.build.ground.contracts import OperationSpec, RequestEvidence
from exp.build.ground.tools import Catalog
from exp.build.ground.world.policy import POLICY, description
from exp.common.core.artifacts import JsonObject, assert_secret_free

type Signature = tuple[tuple[int, ...], tuple[str, ...] | None]


@dataclass(frozen=True)
class Evidence:
    """Input for the family compiler with no recorded prompts or instance values.

    Attributes:
        catalog: Stable operation index with descriptions, signatures, outcomes and links.
        sequences: Short action paths paired with their own request's positive tags, if scored.
        state: Optional aggregate counts over only the supported construction requests.
        vocabulary_revision: Digest of the complete pinned questions, for offline verification.
    """

    catalog: list[JsonValue]
    sequences: list[JsonValue]
    state: JsonObject | None = None
    vocabulary_revision: str | None = None

    def for_draft(self) -> Evidence:
        """Prefer corroborated operations while preserving the full catalog for revision.

        When no operation has independent support, use observed operations or,
        for a family with no recorded results, the available declarations.
        Preserve original catalog IDs so references mean the same in both passes.
        """
        observed = [r for r in self.catalog if isinstance(r, dict) and r.get("groups")]
        repeated = [r for r in observed if isinstance(r["groups"], int) and r["groups"] > 1]
        return replace(self, catalog=repeated or observed or self.catalog, sequences=[])


# These cues prioritize a second look. They never create rules, discard
# other operations or grant permissions in an episode.
_CONDITION = re.compile(
    r"\b(?:only if|unless|reusing|irreversibl[ey]|expires?|when|twice|two|three|four|five|"
    r"per call|immediately|remaining|staged|partial(?:ly)?)\b|"
    r"\d+\s+(?:per|minutes?|hours?|days?)\b|\bcost\s*=",
    re.IGNORECASE,
)


def action_constraints(evidence: Evidence) -> list[JsonValue]:
    """Pair explicit conditions with observed return fields for the revision audit.

    Keep the complete catalog available separately. A clause from a single
    independent group must not gain prominence just because it contains numbers.
    """
    selected: list[JsonValue] = []
    for row in evidence.catalog:
        if not isinstance(row, dict):
            continue
        groups, text = row.get("groups"), row.get("description")
        if not isinstance(groups, int) or groups < 2 or not isinstance(text, str):
            continue
        conditions = [s for s in re.split(r"(?<=[.!?])\s+", text) if _CONDITION.search(s)]
        if conditions:
            fields = row.get("returns")
            selected.append(
                {
                    "id": row["id"],
                    "conditions": conditions,
                    "result_fields": fields[1:] if isinstance(fields, list) else [],
                }
            )
            if len(selected) >= POLICY.constraints:
                break
    return selected


def _operation(
    spec: OperationSpec, catalog: Catalog, index: dict[str, int], offered: Counter[str]
) -> JsonObject | None:
    """Prefer common declarations and omit versions available only in held-out requests."""
    keys = sorted((k for k in spec.declarations if offered[k]), key=lambda k: (-offered[k], k))
    if not keys:
        return None
    names: dict[str, None] = {}
    for key in keys:
        function = catalog.definition(key)["function"]
        assert isinstance(function, dict) and isinstance(function["name"], str)
        names[function["name"]] = None
    fn = catalog.definition(keys[0])["function"]
    assert isinstance(fn, dict)
    params = fn["parameters"]
    assert isinstance(params, dict)
    props = params.get("properties")
    required = params.get("required")
    success = next((p.shape for p in spec.patterns if not p.failed), None)
    item: JsonObject = {
        "id": index[spec.operation_id],
        "names": list(names)[:3],
        "description": description(str(fn.get("description", "")), POLICY.description_chars),
        "arguments": sorted(props)[:16] if isinstance(props, dict) else [],
        "required": [k for k in required[:16] if isinstance(k, str)]
        if isinstance(required, list)
        else [],
        "ok": spec.successes,
        "failed": spec.failures,
        "groups": spec.groups,
    }
    if success:
        item["returns"] = [success.kind, *success.fields[:12]]
    if spec.failures:
        item["errors"] = sorted({p.shape.error for p in spec.patterns if p.shape.error})
    if spec.links:
        item["reuse"] = [
            [index[link.producer], link.output_field, link.input_field, link.groups]
            for link in spec.links[:4]
        ]
    return item


def _state_hints(members: list[RequestEvidence], vocabulary: StateVocabulary) -> JsonObject:
    """Project the pinned vocabulary after filtering individual histories and entire groups."""
    observed: Counter[str] = Counter()
    positive: Counter[str] = Counter()
    negative: Counter[str] = Counter()
    scored = 0
    for member in members:
        state = member.profile.state
        if state is None:
            continue
        scored += 1
        observed.update(state.probabilities.keys())
        positive.update(state.tags)
        # Binary decisions have no ambiguity band. An empty negative set in
        # ternary mode instead leaves all unmarked components uncertain.
        if state.negative_tags is None:
            negative.update(state.probabilities.keys() - set(state.tags))
        else:
            negative.update(state.negative_tags)
    components: list[JsonValue] = []
    mechanics: list[JsonValue] = []
    if scored:
        for component in vocabulary.components:
            key = component.component_id
            yes, no = positive[key], negative[key]
            if observed[key]:
                rows = mechanics if component.level == 3 else components
                rows.append([key, component.definition, yes, no, observed[key] - yes - no])
    hints: JsonObject = {
        "scored": scored,
        "missing": len(members) - scored,
        "components": components,
    }
    if mechanics:
        hints["mechanics"] = mechanics
    return hints


def _select(counts: Counter[Signature]) -> list[JsonValue]:
    """Balance common paths, failures, state combinations and operation coverage."""
    ranked = sorted(counts, key=lambda s: (-counts[s], -len(set(s[0])), s[0], s[1] is None, s[1]))
    failures = [s for s in ranked if min(s[0]) < 0]
    # Reserve a share for failure paths and repeated behavior as the sample grows.
    chosen = list(
        dict.fromkeys([*failures[: POLICY.sequences // 6], *ranked[: POLICY.sequences // 4]])
    )
    # Include a real path per distinct state combination before filling the
    # remaining slots by operation. Never combine tags from different requests.
    represented = {tags for _, tags in chosen}
    for signature in ranked:
        if len(chosen) >= 2 * POLICY.sequences // 3:
            break
        tags = signature[1]
        if tags and tags not in represented:
            chosen.append(signature)
            represented.add(tags)
    covered = {abs(i) for path, _ in chosen for i in path}
    for signature in ranked:
        if len(chosen) >= POLICY.sequences:
            break
        path = signature[0]
        if counts[signature] >= 2 and any(abs(i) not in covered for i in path):
            chosen.append(signature)
            covered.update(map(abs, path))
    sequences: list[JsonValue] = []
    for path, tags in list(dict.fromkeys([*chosen, *ranked]))[: POLICY.sequences]:
        row: list[JsonValue] = [list(path), counts[path, tags]]
        if tags is not None:
            row.append(list(tags))
        sequences.append(row)
    return sequences


def collect(
    members: list[RequestEvidence],
    catalog: Catalog,
    operations: tuple[OperationSpec, ...],
    held_out: set[str],
    vocabulary: StateVocabulary | None = None,
) -> Evidence:
    """Summarize only supported, non-held-out evidence for both compiler passes.

    Count each leakage group at most once per path and tag combination.
    Parallel calls, missing responses and unrecognized operations break the path.
    """
    training = [m for m in members if m.leakage_group_id not in held_out]
    hints = _state_hints(training, vocabulary) if vocabulary else None
    index = {op.operation_id: i for i, op in enumerate(operations, 1)}
    offered: Counter[str] = Counter()
    seen: dict[str, set[Signature]] = {}
    for member in training:
        offered.update(catalog.declarations_for(member))
        decision = member.profile.state
        tags = decision.tags if vocabulary and decision else None
        signatures = seen.setdefault(member.leakage_group_id, set())
        window: tuple[int, ...] = ()
        for call in member.calls:
            if len(call.actions) != 1:
                window = ()
                continue
            action = call.actions[0]
            op = catalog.lookup(call.input.input_id, action.name)
            if op is None or action.observation_id is None:
                window = ()
                continue
            number = index[op.key]
            window = (*window[1 - POLICY.path_length :], -number if action.failed else number)
            if len(window) >= 2:
                signatures.add((window, tags))
    counts: Counter[Signature] = Counter()
    for observations in seen.values():
        counts.update(observations)
    rows: list[JsonValue] = []
    for op in operations:
        if row := _operation(op, catalog, index, offered):
            rows.append(row)
    assert_secret_free(rows)
    assert_secret_free(hints)
    return Evidence(rows, _select(counts), hints, vocabulary.revision if vocabulary else None)
