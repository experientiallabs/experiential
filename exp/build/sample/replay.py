"""Generate independent reply trials with private recorded evidence."""

from __future__ import annotations

import random
from collections import Counter

from pydantic import Field

from exp.build.analyze.representatives import SelectedPrompt, assign_partitions
from exp.build.prepare.leakage import form_leakage_groups
from exp.build.prepare.replay import ReplayCorpus


class ReplayCase(SelectedPrompt):
    """One conversation cutoff and its independently graded target.

    Attributes:
        recorded_answer: Private evidence for review. Policy and rubric determine
            correctness even when the recorded assistant was wrong.
    """

    recorded_answer: str = Field(min_length=1, repr=False)


def replay_cases(
    corpus: ReplayCorpus,
    *,
    max_cases: int | None = None,
    fit_budget: int = 1,
    held_out_budget: int = 0,
    seed: int = 0,
) -> tuple[ReplayCase, ...]:
    """Expand every complete exchange, keeping one total vote per conversation.

    Send only the case's messages to a candidate. Earlier replies are recorded
    history, independent of any candidate's responses to other cases.

    Args:
        corpus: Sanitized text histories, in the desired source order.
        max_cases: Optional maximum number of eligible exchanges to sample
            without replacement before allocating conversation weights.
        fit_budget: Relative fit allocation for splitting, never a cap on replay.
        held_out_budget: Relative held-out allocation, default zero.
        seed: Fixed local seed for splitting and optional sampling.

    Returns:
        Selected turns in input order with private recorded answers.

    Raises:
        ValueError: A budget or maximum case count is negative or nonintegral.
    """
    if max_cases is not None and (type(max_cases) is not int or max_cases < 0):
        raise ValueError("supply a nonnegative integer for max_cases")
    groups = form_leakage_groups(corpus)
    partitions = assign_partitions(
        groups, fit_budget=fit_budget, held_out_budget=held_out_budget, seed=seed
    )
    turns = {
        (p.trace.trace_id, p.turn_index): (g.lineage_group_id, p)
        for g in groups
        for p in g.prompts
        if p.replayable
    }
    if max_cases is not None and max_cases < len(turns):
        selected = random.Random(seed).sample(sorted(turns), max_cases)
        turns = {key: turns[key] for key in selected}
    counts = Counter(p.trace.conversation_key for _, p in turns.values())
    cases = []
    for trace in corpus.traces:
        for index in trace.user_turns():
            answer = trace.answer_at(index)
            if answer is None or (trace.trace_id, index) not in turns:
                continue
            group_id, _ = turns[trace.trace_id, index]
            cases.append(
                ReplayCase(
                    lineage_group_id=group_id,
                    partition=partitions[group_id],
                    workload_weight=1 / counts[trace.conversation_key],
                    source_trace_ids=(trace.trace_id,),
                    turn_index=index,
                    messages=trace.messages[: index + 1],
                    recorded_answer=answer,
                )
            )
    return tuple(cases)
