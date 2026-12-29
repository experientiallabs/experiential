"""Deterministic mining from chat evidence without inference or persistent storage."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Literal, Self

from pydantic import Field, model_validator

from exp.build.prepare.leakage import LeakageGroup, Prompt, form_leakage_groups
from exp.build.prepare.replay import ReplayCorpus, ReplayMessage
from exp.common.core.artifacts import ArtifactId, ContractModel, JsonObject, stable_id
from exp.common.tasks import TaskCase

type Partition = Literal["fit", "held_out"]


class PartitionCoverage(ContractModel):
    """Selection counts for one disjoint partition.

    Attributes:
        budget: Requested maximum number of tasks.
        eligible_task_count: Unique actor inputs available in this partition.
        selected_task_count: Actual number sampled without replacement.
    """

    budget: int = Field(ge=0)
    eligible_task_count: int = Field(ge=0)
    selected_task_count: int = Field(ge=0)


class MiningCoverage(ContractModel):
    """Coverage counts with trace and task units kept separate.

    Attributes:
        input_trace_count: Recorded traces including rejected inputs.
        eligible_trace_count: Usable conversations including draft-only records.
        duplicate_trace_count: Occurrences with an identical sequence of actor inputs
            beyond the first, independent of the final recorded answer.
        fit: Fit partition counts.
        held_out: Held-out partition counts.
        split_separation_verified: Whether the selected lineage IDs are disjoint.
    """

    input_trace_count: int
    eligible_trace_count: int
    duplicate_trace_count: int
    fit: PartitionCoverage
    held_out: PartitionCoverage
    split_separation_verified: bool

    @property
    def selected_task_count(self) -> int:
        """Count distinct tasks selected across both partitions."""
        return self.fit.selected_task_count + self.held_out.selected_task_count


class SelectedPrompt(ContractModel):
    """Immutable actor input shared by representative drafts and replay cases.

    Attributes:
        source_trace_ids: Recording IDs with the selected occurrence first.
        turn_index: Zero-based user message position in that recording.
        messages: Sanitized history ending with the target request.
        lineage_group_id: Identity shared across related source recordings.
        partition: Evidence split assigned to the entire lineage group.
        workload_weight: Total share of represented conversations, always positive.
    """

    source_trace_ids: tuple[str, ...] = Field(min_length=1)
    turn_index: int = Field(ge=0)
    messages: tuple[ReplayMessage, ...] = Field(min_length=1, repr=False)
    lineage_group_id: ArtifactId
    partition: Partition
    workload_weight: float = Field(gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_cutoff(self) -> Self:
        """Reject an ambiguous source or a transcript running past the target."""
        if (
            len(self.messages) != self.turn_index + 1
            or self.messages[-1].role != "user"
            or not self.messages[-1].content.strip()
        ):
            raise ValueError("end the conversation at the requested user turn")
        if len(set(self.source_trace_ids)) != len(self.source_trace_ids) or not all(
            self.source_trace_ids
        ):
            raise ValueError("provide unique, nonempty source trace IDs")
        return self

    @property
    def trace_id(self) -> str:
        """Identify the selected recording among equivalent requests."""
        return self.source_trace_ids[0]

    @property
    def task_id(self) -> ArtifactId:
        """Pin actor inputs independently of private references and weighting."""
        return stable_id(
            "task",
            [self.trace_id, self.turn_index, [m.model_dump(mode="json") for m in self.messages]],
        )

    @property
    def task(self) -> TaskCase:
        """Project a fresh task so mutable JSON context cannot alter frozen evidence."""
        context: JsonObject = {"messages": [m.model_dump(mode="json") for m in self.messages[:-1]]}
        return TaskCase(
            task_id=self.task_id,
            lineage_group_id=self.lineage_group_id,
            partition=self.partition,
            instruction=self.messages[-1].content,
            initial_context=context,
            workload_weight=self.workload_weight,
            source_trace_ids=self.source_trace_ids,
        )


class Representative(SelectedPrompt):
    """A selected draft with an explicit replay disposition.

    Attributes:
        replayable: Whether the representative has a complete recorded answer.
    """

    replayable: bool


class MiningResult(ContractModel):
    """A reproducible selection with no recorded target replies.

    Attributes:
        drafts: Selected representatives, including unanswered prompts.
        coverage: Requested and actual counts, including any shortfall.
        seed: Random seed used to allocate groups and sample prompts.
    """

    drafts: tuple[Representative, ...]
    coverage: MiningCoverage
    seed: int

    @property
    def tasks(self) -> tuple[TaskCase, ...]:
        """Return the ordered tasks for callers that only need draft inputs."""
        return tuple(d.task for d in self.drafts)


def assign_partitions(
    groups: Iterable[LeakageGroup], *, fit_budget: int, held_out_budget: int = 0, seed: int = 0
) -> dict[str, Partition]:
    """Allocate whole groups, balancing prompt capacity against the requested budgets.

    Args:
        groups: Disjoint leakage groups from one classified corpus.
        fit_budget: Requested fit count. A zero total leaves everything in fit.
        held_out_budget: Requested held-out count, default zero.
        seed: Local seed for breaking equal-size ties reproducibly.

    Returns:
        Partition by lineage ID. An indivisible group can cause a shortfall.

    Raises:
        ValueError: A budget is invalid or a source appears in multiple groups.
    """
    for budget in (fit_budget, held_out_budget):
        if type(budget) is not int or budget < 0:
            raise ValueError("supply nonnegative integer task budgets")
    ordered = sorted(groups, key=lambda g: g.lineage_group_id)
    random.Random(seed).shuffle(ordered)
    sizes = {g.lineage_group_id: len({p.digest for p in g.prompts}) for g in ordered}
    assignments: dict[str, Partition] = {}
    seen: set[str] = set()
    fit = held_out = 0
    for group in sorted(ordered, key=lambda g: -sizes[g.lineage_group_id]):
        key = group.lineage_group_id
        if key in assignments or not seen.isdisjoint(group.trace_ids):
            raise ValueError("supply disjoint leakage groups from a single corpus")
        seen.update(group.trace_ids)
        if held_out_budget and (
            not fit_budget
            or (held_out + sizes[key]) * fit_budget < (fit + sizes[key]) * held_out_budget
        ):
            assignments[key] = "held_out"
            held_out += sizes[key]
        else:
            assignments[key] = "fit"
            fit += sizes[key]
    return assignments


def _sample_partition(
    groups: list[LeakageGroup], partition: Partition, budget: int, seed: int
) -> tuple[list[Representative], PartitionCoverage]:
    """Draw unique requests and distribute each selected conversation's unit mass."""
    origins: dict[str, list[Prompt]] = defaultdict(list)
    group_ids: dict[str, str] = {}
    for group in groups:
        for prompt in group.prompts:
            origins[prompt.digest].append(prompt)
            group_ids[prompt.digest] = group.lineage_group_id

    selected = random.Random(seed).sample(sorted(origins), min(budget, len(origins)))
    conversations = {key: {p.trace.conversation_key for p in origins[key]} for key in selected}
    counts = Counter(session for sessions in conversations.values() for session in sessions)
    drafts = []
    for key in selected:
        matches = sorted(origins[key], key=lambda p: not p.replayable)
        representative = matches[0]
        ids = tuple(dict.fromkeys(p.trace.trace_id for p in matches))
        drafts.append(
            Representative(
                lineage_group_id=group_ids[key],
                partition=partition,
                workload_weight=sum(1 / counts[session] for session in sorted(conversations[key])),
                source_trace_ids=ids,
                messages=representative.trace.messages[: representative.turn_index + 1],
                turn_index=representative.turn_index,
                replayable=representative.replayable,
            )
        )
    return drafts, PartitionCoverage(
        budget=budget, eligible_task_count=len(origins), selected_task_count=len(drafts)
    )


def select_representatives(
    corpus: ReplayCorpus, *, fit_budget: int, held_out_budget: int = 0, seed: int = 0
) -> MiningResult:
    """Mine a seeded sample of distinct user requests, including unanswered drafts.

    Args:
        corpus: Classified conversations with exact trace occurrence identities.
        fit_budget: Maximum number of fit drafts.
        held_out_budget: Maximum number of held-out drafts, default zero.
        seed: Fixed local seed for both partitioning and sampling.

    Returns:
        Representatives with earlier messages, coverage and source provenance.
        A duplicate input prefers the first complete recording in stable ID order.
    """
    groups = form_leakage_groups(corpus)
    partitions = assign_partitions(
        groups, fit_budget=fit_budget, held_out_budget=held_out_budget, seed=seed
    )
    by_split: dict[Partition, list[LeakageGroup]] = {"fit": [], "held_out": []}
    last_input: dict[str, str] = {}
    for group in groups:
        by_split[partitions[group.lineage_group_id]].append(group)
        for p in group.prompts:
            last_input[p.trace.trace_id] = p.digest
    fit, fit_counts = _sample_partition(by_split["fit"], "fit", fit_budget, seed)
    held, held_counts = _sample_partition(by_split["held_out"], "held_out", held_out_budget, seed)
    fit_ids = {d.lineage_group_id for d in fit}
    separate = fit_ids.isdisjoint(d.lineage_group_id for d in held)
    return MiningResult(
        drafts=(*fit, *held),
        seed=seed,
        coverage=MiningCoverage(
            input_trace_count=len(corpus.traces) + len(corpus.exclusions),
            eligible_trace_count=len(corpus.traces),
            duplicate_trace_count=len(last_input) - len(set(last_input.values())),
            fit=fit_counts,
            held_out=held_counts,
            split_separation_verified=separate,
        ),
    )
