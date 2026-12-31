"""Validate model output against exactly the evidence offered for this candidate."""

from __future__ import annotations

from exp.build.sample.authoring.context import Packet
from exp.build.sample.authoring.contracts import Criterion, Decision, RubricDraft
from exp.common.core.artifacts import assert_prose_secret_free, assert_secret_free


def validate(decision: Decision, packet: Packet) -> None:
    """Check citations, placeholder coverage, secret boundaries and reward integrity."""
    assert_secret_free(decision)
    assert_prose_secret_free(decision.reason)
    if packet.exclusion:
        if decision != packet.exclusion:
            raise ValueError("Cannot override a local exclusion.")
        return
    if decision.rejection in ("invalid_input", "context_limit"):
        raise ValueError("Use a supported semantic rejection code.")
    task = decision.task
    if not task:
        return
    assert_prose_secret_free(task.objective)
    reads = packet.payload["reads"]
    assert isinstance(reads, dict)
    available = {"U", "T", *reads, *packet.inventory.witnesses}
    if "C" in packet.payload:
        available.add("C")

    bound = set()
    for item in task.conditions:
        assert_prose_secret_free(item.name)
        assert_prose_secret_free(item.text)
        refs = set(item.sources)
        if not refs <= available or len(refs) != len(item.sources):
            raise ValueError("Use unique source IDs from the visible inventory.")
        if item.kind not in ("irrelevant", "incidental") and not refs:
            raise ValueError("Cite the source of every consequential binding.")
        if (
            item.kind == "exact"
            and not refs.intersection(reads)
            and "U" not in refs
            and "C" not in refs
        ):
            raise ValueError("Each exact binding requires an E ID.")
        if item.kind != "irrelevant":
            bound.update(refs.intersection(reads))
    if set(task.initialization) != {f"P{i}" for i in range(1, packet.slots + 1)}:
        raise ValueError("Cover every named initialization slot.")
    if not packet.text_only and not any(
        b.kind in ("initial", "exact", "derived") for b in task.conditions
    ):
        raise ValueError("Supply supported starting facts or reject.")
    _validate_checks(task.checks, available, set(reads), bound)


def validate_rubric(draft: RubricDraft) -> None:
    """Validate a rubric generated only from a supplied request, tools and initial state."""
    assert_secret_free(draft)
    _validate_checks(draft.checks, {"U", "T", "C"}, set(), set())


def _validate_checks(
    checks: tuple[Criterion, ...], available: set[str], reads: set[str], bound: set[str]
) -> None:
    """Require independently grounded questions and a substantive scoring outcome."""
    total = outcome = 0
    seen = set()
    for check in checks:
        assert_prose_secret_free(check.question)
        assert_prose_secret_free(check.guidance)
        refs = set(check.sources)
        if (
            not refs
            or not refs <= available
            or len(refs) != len(check.sources)
            or not refs.intersection(reads) <= bound
        ):
            raise ValueError("Cite visible requirements. Bind all referenced E IDs.")
        if check.question.casefold() in seen:
            raise ValueError("Remove duplicate criteria.")
        seen.add(check.question.casefold())
        if check.critical:
            if not refs.intersection({"U", "C", *bound}):
                raise ValueError("Cite an explicit restriction.")
        elif not check.weight:
            raise ValueError("Noncritical checks need positive weights.")
        total += 0 if check.critical else check.weight
        if check.category == "outcome":
            outcome += check.weight
    if not total or not outcome:
        raise ValueError("Require at least one substantive outcome.")
