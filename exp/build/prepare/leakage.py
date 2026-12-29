"""Exact conversation and request relationships for independent data splits."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from exp.build.prepare.replay import ReplayCorpus, ReplayTrace
from exp.common.core.artifacts import ArtifactId, Sha256, sha256_json, stable_id


@dataclass(frozen=True)
class Prompt:
    """A position in a shared recorded history.

    Attributes:
        trace: Sanitized conversation, including private evidence.
        turn_index: Zero-based index of the user message.
        digest: Digest of the ordered conversation through that user message.
    """

    trace: ReplayTrace
    turn_index: int
    digest: Sha256

    @property
    def replayable(self) -> bool:
        """Return whether a recorded reply exists for this exact turn."""
        return self.trace.answer_at(self.turn_index) is not None


@dataclass(frozen=True)
class LeakageGroup:
    """Connected component of conversations sharing identical request inputs.

    Attributes:
        lineage_group_id: Stable ID over sorted source membership.
        trace_ids: Distinct recorded occurrences retained in this component.
        prompts: Original user positions including repeated and unanswered requests.
    """

    lineage_group_id: ArtifactId
    trace_ids: tuple[str, ...]
    prompts: tuple[Prompt, ...]


def leakage_components(
    links: Iterable[tuple[str, tuple[str, str], tuple[str, ...]]],
) -> tuple[tuple[str, ...], ...]:
    """Find the transitive closure of declared conversation and exact input links.

    Args:
        links: Each row has a unique member ID, scoped conversation key and
            zero or more input identities. Incomplete inputs must be omitted.

    Returns:
        Ordered components. Members with no links form singleton groups.
    """
    parents: dict[str, str] = {}
    sessions: dict[tuple[str, str], str] = {}
    inputs: dict[str, str] = {}

    def root(key: str) -> str:
        """Find the component representative and shorten repeated lookup paths."""
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for identity, conversation, digests in sorted(links):
        if identity in parents:
            raise ValueError("supply a unique ID for each leakage group member")
        parents[identity] = sessions.setdefault(conversation, identity)
        for digest in digests:
            other = inputs.setdefault(digest, identity)
            left, right = root(identity), root(other)
            parents[max(left, right)] = min(left, right)

    members: dict[str, list[str]] = defaultdict(list)
    for key in parents:
        members[root(key)].append(key)
    return tuple(tuple(ids) for ids in members.values())


def form_leakage_groups(corpus: ReplayCorpus) -> tuple[LeakageGroup, ...]:
    """Connect declared conversations and exact actor inputs without joining transcripts.

    An identical request includes every preceding message and excludes the target
    reply. A shared prompt can connect two conversations transitively. Incremental
    digests avoid copying every conversation prefix during grouping.

    Args:
        corpus: Classified chat recordings, with unique source IDs.

    Returns:
        Disjoint groups in stable source order with no semantic similarity inference.
    """
    positions: dict[str, list[Prompt]] = defaultdict(list)
    for trace in corpus.traces:
        digest = ""
        for index, message in enumerate(trace.messages):
            digest = sha256_json([digest, message.role, message.content])
            if message.role == "user":
                positions[trace.trace_id].append(Prompt(trace, index, digest))
    members = leakage_components(
        (t.trace_id, t.conversation_key, tuple(p.digest for p in positions[t.trace_id]))
        for t in corpus.traces
    )
    return tuple(
        LeakageGroup(
            stable_id("lineage", [*ids]), ids, tuple(p for key in ids for p in positions[key])
        )
        for ids in members
    )
