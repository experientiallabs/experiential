"""Compare declared inventories or conversational context alongside state evidence."""

from collections import defaultdict
from collections.abc import Iterator

from exp.build.analyze.clusterers.interfaces import Samples
from exp.build.analyze.clusterers.metrics import Jaccard, TernaryJaccard, WeightedJaccard
from exp.build.analyze.contracts import AnalysisPolicy, Disposition, StateDecision
from exp.build.analyze.inventory import Corpus
from exp.build.analyze.state.contracts import StateVocabulary


def _inventory_samples(
    masks: list[int],
    weights: list[int],
    bindings: list[dict[str, str]] | None,
    policy: AnalysisPolicy,
    tool_count: int,
    state_count: int,
    signed: bool,
) -> Samples:
    """Use the selected representation for both density and complete-link clustering."""
    weight = policy.state_weight
    if signed:
        metric = TernaryJaccard(
            masks, tool_count=tool_count, state_count=state_count, weight=weight
        )
        limit = policy.max_state_contradictions

        def allowed(left: int, right: int) -> bool:
            """Apply the contradiction budget independently of the similarity threshold."""
            return limit is None or metric.contradictions(left, right) <= limit

        return Samples(metric, weights, bindings, allowed if limit is not None else None)
    binary = (
        WeightedJaccard(masks, tool_count, weight)
        if weight is not None and 0 < weight < 1
        else Jaccard(masks)
    )
    return Samples(binary, weights, bindings)


type _Buckets = dict[tuple[tuple[str, ...], int], list[str]]


def inventories(
    corpus: Corpus,
    mapping: dict[str, str],
    bits: dict[str, int],
    policy: AnalysisPolicy,
    states: dict[str, StateDecision],
    bank: StateVocabulary | None,
) -> Iterator[tuple[Samples, list[list[str]]]]:
    """Yield compact samples with request IDs for each independent partition.

    Only names assigned to multiple capabilities can conflict. Equal masks with
    identical constraints can share a row. The combined frequency of each mask
    sets the priority, with ties resolved by mask then original definition IDs.
    """
    meanings: dict[str, set[str]] = defaultdict(set)
    for key, cid in mapping.items():
        meanings[corpus.tools[key].name].add(cid)
    ambiguous = {name for name, values in meanings.items() if len(values) > 1}

    columns = {tag: 1 << i for i, tag in enumerate(bank.feature_ids if bank else ())}
    # Conditional binary scores also need a third value for an unasked branch.
    signed = policy.state_ambiguity is not None or (
        bank is not None and bank.depth > 1 and not policy.strict_state
    )
    # Context terms and tool IDs have independent spaces. Neither an observed call
    # nor similar user text can give another request a declared capability.
    scopes: dict[tuple[Disposition | None, bool], _Buckets] = {}
    for rid, item in corpus.inventory.items():
        if item.exclusion is None:
            evidence = states.get(rid)
            mask = sum(columns.get(tag, 0) for tag in evidence.tags) if evidence else 0
            if not mask and (policy.strict_state or policy.state_weight == 1):
                continue
            if evidence is not None and signed:
                if policy.state_ambiguity is not None and evidence.negative_tags is None:
                    raise ValueError(
                        "Re-encode saved probabilities with the selected ambiguity band."
                    )
                negatives = (
                    evidence.negative_tags
                    if evidence.negative_tags is not None
                    else evidence.probabilities.keys() - set(evidence.tags)
                )
                mask |= sum(columns.get(tag, 0) for tag in negatives) << len(columns)
            buckets = scopes.setdefault((item.status, item.observed_only), {})
            buckets.setdefault((item.definitions or item.context, mask), []).append(rid)

    for (status, _), buckets in scopes.items():
        yield from _partition(
            corpus,
            buckets,
            mapping,
            bits,
            ambiguous,
            policy,
            len(columns),
            signed,
            conversational=status is not None,
        )


def _partition(
    corpus: Corpus,
    buckets: _Buckets,
    mapping: dict[str, str],
    bits: dict[str, int],
    ambiguous: set[str],
    policy: AnalysisPolicy,
    state_count: int,
    signed: bool,
    *,
    conversational: bool,
) -> Iterator[tuple[Samples, list[list[str]]]]:
    """Combine the applicable local features with the requested state representation."""
    positions: dict[str, int] = {}
    if conversational:
        terms = {term for keys, _ in buckets for term in keys}
        positions = {term: i for i, term in enumerate(sorted(terms))}
    width = len(positions) if conversational else len(bits)
    type Bindings = tuple[tuple[str, str], ...]
    type Profiles = dict[int, dict[Bindings, list[str]]]
    partitions: dict[int, Profiles] = defaultdict(dict)
    for (keys, state), requests in sorted(buckets.items()):
        if conversational:
            mask = sum(1 << positions[k] for k in keys)
            labels: Bindings = ()
        else:
            mask = sum(bits[cid] for cid in {mapping[k] for k in keys})
            labels = tuple(
                sorted(
                    (corpus.tools[k].name, mapping[k])
                    for k in keys
                    if corpus.tools[k].name in ambiguous
                )
            )
        if signed:
            if policy.state_weight == 1:
                mask = 0
            if policy.state_weight != 0 or policy.max_state_contradictions is not None:
                mask |= state << width
        elif policy.state_weight == 1:
            mask = state
        elif not policy.strict_state and policy.state_weight != 0:
            mask |= state << width
        profiles = partitions[state if policy.strict_state else 0]
        profiles.setdefault(mask, {}).setdefault(labels, []).extend(requests)
    for profiles in partitions.values():
        order = sorted(profiles, key=lambda mask: (-sum(map(len, profiles[mask].values())), mask))
        masks = []
        bindings = []
        members = []
        for mask in order:
            for labels, requests in profiles[mask].items():
                masks.append(mask)
                bindings.append(dict(labels))
                members.append(requests)
        samples = _inventory_samples(
            masks,
            [len(m) for m in members],
            bindings if ambiguous and not conversational else None,
            policy,
            width,
            state_count,
            signed,
        )
        yield samples, members
