"""Bind caller-authored policy checks and supplied calibration results to replay cases."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Literal, Self

from pydantic import Field, model_validator

from exp.build.sample.replay import ReplayCase
from exp.common.core.artifacts import ContractModel, Sha256, assert_secret_free, sha256_json
from exp.runtime.simulation.driver import score_checks

type Verdict = Literal["passed", "failed", "not_scored"]


class RubricCheck(ContractModel):
    """One question to grade independently of a recorded assistant's opinion.

    Attributes:
        check_id: Unique identity within this rubric.
        label: Short name displayed in a review.
        question: Policy question for the grader.
        role: Deciding checks contribute to reward. Supporting checks are diagnostic.
        weight: Relative points. Zero is reserved for a critical veto.
        critical: A failed deciding check forces zero even if other checks pass.
        category: Task requirement type when supplied by an author.
        guidance: Observable evidence and acceptable alternatives for grading.
        sources: Private citations establishing the requirement.
    """

    check_id: str = Field(pattern=r"(?s)^\S(?:.*\S)?$")
    label: str = Field(pattern=r"(?s)^\S(?:.*\S)?$")
    question: str = Field(min_length=1)
    role: Literal["deciding", "supporting"] = "deciding"
    weight: int = Field(default=1, ge=0, le=100, strict=True)
    critical: bool = Field(default=False, strict=True)
    category: (
        Literal["outcome", "constraint", "reporting", "verification", "prohibition"] | None
    ) = None
    guidance: str | None = Field(default=None, min_length=1)
    sources: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _scoring(self) -> Self:
        """Require positive credit or an explicit deciding veto."""
        if not self.question.strip() or (self.guidance is not None and not self.guidance.strip()):
            raise ValueError("Supply nonempty check text and guidance.")
        if (self.weight == 0) != self.critical or (self.critical and self.role != "deciding"):
            raise ValueError("Reserve zero weight for critical deciding checks.")
        return self


class Rubric(ContractModel):
    """An ordered set of grading criteria supplied by the caller.

    Attributes:
        checks: Effective task and shared criteria, each named once.
        instructions: Optional additional guidance for the grader.
    """

    checks: tuple[RubricCheck, ...] = Field(min_length=1)
    instructions: str | None = None

    @model_validator(mode="after")
    def _unique_checks(self) -> Self:
        """Require unambiguous check results."""
        if len({check.check_id for check in self.checks}) != len(self.checks):
            raise ValueError("supply unique check IDs within a rubric")
        if any(c.critical for c in self.checks) and not any(
            c.role == "deciding" and c.weight for c in self.checks
        ):
            raise ValueError("Supply a positive deciding check alongside critical constraints.")
        return self

    def reward(
        self, results: Mapping[str, bool | None], *, overall: bool | None = None
    ) -> float | None:
        """Aggregate supplied judgments without invoking a model.

        Args:
            results: One boolean per check ID, or None for an unavailable judgment.
            overall: Explicit grader verdict when every check is supporting.

        Returns:
            Weighted fraction of deciding checks passed after vetoes. A missing judgment or
            unavailable overall verdict yields no reward, distinct from zero.

        Raises:
            ValueError: Check identities differ or a verdict is not boolean or None.
        """
        return score_checks(
            {check.check_id: check.role for check in self.checks},
            results,
            overall=overall,
            weights={c.check_id: c.weight for c in self.checks},
            critical=frozenset(c.check_id for c in self.checks if c.critical),
        )


class Calibration(ContractModel):
    """Observed rubric behavior on two independently judged probes.

    Attributes:
        empty_result: Verdict for an empty response.
        reference_result: Verdict for a proposed positive example.
    """

    empty_result: Verdict
    reference_result: Verdict

    @property
    def passed(self) -> bool:
        """Require the empty response to fail and the positive example to pass."""
        return self.empty_result == "failed" and self.reference_result == "passed"

    @property
    def warning(self) -> str | None:
        """Tell reviewers when a check or the example needs investigation."""
        if self.passed:
            return None
        return (
            f"Review the rubric and reference against policy. Empty answer "
            f"{self.empty_result}, reference {self.reference_result}."
        )


def assess_calibration(*, empty_result: Verdict, reference_result: Verdict) -> Calibration:
    """Interpret existing probe judgments without changing a task or its policy."""
    return Calibration(empty_result=empty_result, reference_result=reference_result)


class SuiteEntry(ContractModel):
    """One complete, privately held replay definition.

    Attributes:
        case: Actor input and separate recorded evidence.
        rubric: Grading criteria bound to this task.
        calibration: Probe results, absent when no probes were run.
    """

    case: ReplayCase
    rubric: Rubric
    calibration: Calibration | None = None


class TaskSuite(ContractModel):
    """Ordered replay definitions for repeated evaluations.

    Attributes:
        entries: Per-case grading bindings in the caller's chosen order.
    """

    entries: tuple[SuiteEntry, ...] = Field(min_length=1, repr=False)

    @model_validator(mode="after")
    def _verify_bindings(self) -> Self:
        """Verify identity and split separation on construction and on restoration."""
        seen: set[str] = set()
        partitions: dict[str, str] = {}
        for entry in self.entries:
            case = entry.case
            key = case.task_id
            if key in seen:
                raise ValueError("supply cases with unique task IDs")
            seen.add(key)
            if partitions.setdefault(case.lineage_group_id, case.partition) != case.partition:
                raise ValueError("keep every leakage group in one partition")
        assert_secret_free(self)
        return self

    @property
    def cases(self) -> tuple[ReplayCase, ...]:
        """Return the cases in evidence order."""
        return tuple(entry.case for entry in self.entries)

    @property
    def revision(self) -> Sha256:
        """Digest all inputs, private evidence, checks and calibration results."""
        return sha256_json(self)


def freeze_suite(
    cases: Iterable[ReplayCase],
    *,
    rubrics: Mapping[str, Rubric],
    validation: Mapping[str, Calibration] | None = None,
) -> TaskSuite:
    """Assemble a private replay suite in memory without executing or grading trials.

    Args:
        cases: Complete replay cases in the desired order.
        rubrics: Exact task ID to effective grading policy.
        validation: Optional calibration results keyed by task ID.

    Returns:
        A frozen suite. Its serialized contents include private references.
        Only the case messages should be dispatched to an actor.

    Raises:
        ValueError: Evidence is empty, contains secrets or has ambiguous bindings.
    """
    ordered = tuple(cases)
    if not ordered:
        raise ValueError("select at least one complete replay case")
    keys = [case.task_id for case in ordered]
    if set(keys) != set(rubrics):
        raise ValueError("supply one rubric for each selected task ID and no others")
    checks = validation or {}
    if set(checks) - set(keys):
        raise ValueError("supply calibration only for selected task IDs")
    return TaskSuite(
        entries=tuple(
            SuiteEntry(case=case, rubric=rubrics[key], calibration=checks.get(key))
            for case, key in zip(ordered, keys, strict=True)
        )
    )
