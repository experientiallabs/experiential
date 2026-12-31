"""Map tool definitions and request inventories to analysis-local clustering strategies."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator

from exp.build.analyze.clusterers.algorithms import clusterer
from exp.build.analyze.clusterers.interfaces import ClusteringMethod, Samples
from exp.build.analyze.clusterers.metrics import Cosine
from exp.build.analyze.contracts import (
    AnalysisPolicy,
    Capability,
    Description,
    EnvironmentFamily,
    RequestProfile,
    StateDecision,
)
from exp.build.analyze.features import inventories
from exp.build.analyze.inventory import Corpus
from exp.build.analyze.state.contracts import StateVocabulary
from exp.build.analyze.state.encoding import summarize
from exp.common.core.artifacts import sha256_json, stable_id
from exp.common.models import Embedding
from exp.common.tasks import ToolSchema


def cluster_embeddings(
    vectors: dict[str, Embedding],
    threshold: float,
    *,
    method: ClusteringMethod,
    min_neighbors: int = 2,
) -> list[tuple[str, tuple[str, ...]]]:
    """Map stable text IDs to cosine clusters with a medoid selected from each."""
    keys = sorted(vectors)
    metric = Cosine([vectors[k] for k in keys])
    algorithm = clusterer(method, min_neighbors=min_neighbors)
    return sorted(
        (keys[metric.medoid(group)], tuple(keys[i] for i in group))
        for group in algorithm.partition(Samples(metric), threshold)
    )


def vocabulary(
    tools: dict[str, ToolSchema], vectors: dict[str, Embedding], policy: AnalysisPolicy
) -> tuple[Capability, ...]:
    """Form a stable binary vocabulary from every eligible tool, including noise."""
    if vectors.keys() != tools.keys():
        raise ValueError("Embedding coverage differs from the declared tool inventory.")
    partitions = cluster_embeddings(
        vectors,
        policy.tool_similarity,
        method=policy.tool_clustering,
        min_neighbors=policy.min_neighbors,
    )
    return tuple(
        Capability(
            capability_id=stable_id("capability", list(members)),
            representative=medoid,
            members=members,
        )
        for medoid, members in partitions
    )


def _inventory_groups(
    corpus: Corpus,
    mapping: dict[str, str],
    bits: dict[str, int],
    policy: AnalysisPolicy,
    states: dict[str, StateDecision],
    bank: StateVocabulary | None,
) -> Iterator[tuple[str, ...]]:
    """Cluster each partition and restore original requests in canonical order."""
    algorithm = clusterer(policy.family_clustering, min_neighbors=policy.family_min_neighbors)
    for samples, members in inventories(corpus, mapping, bits, policy, states, bank):
        for group in algorithm.partition(samples, policy.family_similarity):
            yield tuple(sorted(rid for index in group for rid in members[index]))


def _description(
    members: tuple[str, ...],
    corpus: Corpus,
    capabilities: tuple[Capability, ...],
    mapping: dict[str, str],
) -> Description:
    """Expose exact local aliases and concrete state fields without inventing semantics."""
    definitions = {key for rid in members for key in corpus.inventory[rid].definitions}
    if not definitions:
        item = corpus.inventory[members[0]]
        scope = (
            "The recorded tool list was empty."
            if item.status == "empty_tools"
            else "Tool availability was not recorded."
        )
        return Description(
            description=f"Use the recorded conversational context. {scope} "
            "Historical actions do not grant permission to call tools.",
            tools=(),
            aliases={},
            state=("Conversation context", "Recorded interactions")
            if item.observed_only
            else ("Conversation context",),
        )
    names_by_tool = {corpus.tools[key].name: mapping[key] for key in definitions}
    aliases: dict[str, list[str]] = defaultdict(list)
    for name, cid in sorted(names_by_tool.items()):
        aliases[cid].append(name)
    tools = []
    fields: set[str] = set()
    for capability in capabilities:
        if names := aliases.get(capability.capability_id):
            representative = corpus.tools[capability.representative]
            tools.append(representative.name if representative.name in names else names[0])
    for key in definitions:
        props = corpus.tools[key].input_schema.get("properties")
        if isinstance(props, dict):
            fields.update(props)
    return Description(
        description="Simulate the declared operations and their recorded transitions. "
        "Use the caller's original tool names and respect its permissions.",
        tools=tuple(tools),
        aliases={k: tuple(v) for k, v in aliases.items()},
        state=tuple(sorted(fields)) or ("Recorded operation outcomes",),
    )


def group_requests(
    corpus: Corpus,
    capabilities: tuple[Capability, ...],
    policy: AnalysisPolicy,
    *,
    states: dict[str, StateDecision] | None = None,
    bank: StateVocabulary | None = None,
) -> tuple[tuple[RequestProfile, ...], tuple[EnvironmentFamily, ...]]:
    """Group exact profiles first, then join compatible inventories by Jaccard similarity."""
    mapping = {key: c.capability_id for c in capabilities for key in c.members}
    bits = {c.capability_id: 1 << i for i, c in enumerate(capabilities)}
    families: list[EnvironmentFamily] = []
    assigned: dict[str, str] = {}
    unsupported: set[str] = set()
    states = states or {}
    if bool(bank) != policy.state_enabled or (states and not bank):
        raise ValueError("Supply the exact vocabulary for state clustering.")
    for members in _inventory_groups(corpus, mapping, bits, policy, states, bank):
        count = len({corpus.groups[k] for k in members})
        if count < policy.min_family_size:
            continue
        observations = sum(corpus.inventory[k].observations for k in members)
        if observations < policy.min_observations:
            unsupported.update(members)
            continue
        fid = stable_id("family", list(members))
        description = _description(members, corpus, capabilities, mapping)
        revision = sha256_json(
            [
                fid,
                policy.family_similarity,
                description.model_dump(mode="json"),
                [
                    [rid, corpus.groups[rid], list(corpus.inventory[rid].definitions)]
                    for rid in members
                ],
            ]
        )
        if not corpus.inventory[members[0]].definitions:
            # Commit to the local context used for these assignments without
            # publishing words from the initiating requests in the description.
            revision = sha256_json(
                [
                    revision,
                    observations,
                    [sha256_json(list(corpus.inventory[r].context)) for r in members],
                ]
            )
        summary = None
        if bank:
            summary = summarize(bank, (states.get(rid) for rid in members))
            revision = sha256_json(
                [
                    revision,
                    sha256_json(
                        policy.model_dump(mode="json", exclude={"errors", "error_ambiguity"})
                    ),
                    sha256_json(summary),
                    [sha256_json(states[rid]) if rid in states else None for rid in members],
                ]
            )
        families.append(
            EnvironmentFamily(
                family_id=fid,
                revision=revision,
                members=members,
                groups=count,
                observations=observations,
                state_summary=summary,
                description=description,
            )
        )
        assigned.update(dict.fromkeys(members, fid))
    profiles = []
    features = set(bank.feature_ids) if bank else set()
    for rid, item in corpus.inventory.items():
        trajectory = []
        for cid in corpus.requests[rid].call_ids:
            call = corpus.calls[cid]
            local = corpus.action_tools(call)
            trajectory.extend(mapping.get(local.get(action.name, "")) for action in call.actions)
        profiles.append(
            RequestProfile(
                request_id=rid,
                definitions=item.definitions,
                capabilities=tuple(sorted({mapping[k] for k in item.definitions})),
                state=states.get(rid),
                trajectory=tuple(trajectory),
                family_id=assigned.get(rid),
                disposition=item.exclusion
                or (
                    "assigned"
                    if rid in assigned
                    else "insufficient_state"
                    if (policy.strict_state or policy.state_weight == 1)
                    and (rid not in states or features.isdisjoint(states[rid].tags))
                    else "too_few_observations"
                    if rid in unsupported
                    else "too_few_groups"
                ),
            )
        )
    return tuple(profiles), tuple(sorted(families, key=lambda f: f.family_id))
