"""Exact conversation and request relationships for independent data splits."""

from __future__ import annotations

from collections import defaultdict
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
    parents: dict[str, str] = {}
    sessions: dict[tuple[str, str], str] = {}
    inputs: dict[str, str] = {}
    prompts: list[Prompt] = []

    def root(key: str) -> str:
        """Find the component representative and shorten repeated lookup paths."""
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for trace in sorted(corpus.traces, key=lambda t: t.trace_id):
        identity = trace.trace_id
        parents[identity] = sessions.setdefault(trace.conversation_key, identity)
        digest = ""
        for index, message in enumerate(trace.messages):
            digest = sha256_json([digest, message.role, message.content])
            if message.role == "user":
                prompts.append(Prompt(trace, index, digest))
                other = inputs.setdefault(digest, identity)
                left, right = root(identity), root(other)
                parents[max(left, right)] = min(left, right)

    members: dict[str, list[str]] = defaultdict(list)
    positions: dict[str, list[Prompt]] = defaultdict(list)
    for key in parents:
        members[root(key)].append(key)
    for prompt in prompts:
        positions[root(prompt.trace.trace_id)].append(prompt)
    return tuple(
        LeakageGroup(stable_id("lineage", [*ids]), tuple(ids), tuple(positions[key]))
        for key, ids in members.items()
    )
