"""Frozen replay rubrics, calibration evidence and independent actor views."""

import pytest

from exp.build.prepare.replay import ReplayInput, classify_replay_inputs
from exp.build.sample.replay import ReplayCase, replay_cases
from exp.build.sample.rubrics import (
    Rubric,
    RubricCheck,
    TaskSuite,
    assess_calibration,
    freeze_suite,
)


def _case(recorded: str = "30 days") -> ReplayCase:
    """Supply a case where recorded behavior can violate the governing policy."""
    corpus = classify_replay_inputs(
        [
            ReplayInput(
                trace_id="support",
                messages=(
                    {"role": "system", "content": "Returns allowed within 60 days."},
                    {"role": "user", "content": "How long do I have?"},
                    {"role": "assistant", "content": recorded},
                ),
            )
        ]
    )
    return replay_cases(corpus)[0]


_CHECK = RubricCheck(check_id="policy", label="Policy", question="Does the answer say 60 days?")
_RUBRIC = Rubric(checks=(_CHECK,))


def test_policy_decides_even_when_recorded_reply_is_wrong() -> None:
    """A supporting check about the reference neither vetoes nor rescues the result."""
    rubric = Rubric(
        checks=(
            _CHECK,
            RubricCheck(
                check_id="same",
                label="Similarity",
                question="Did it match the original reply?",
                role="supporting",
            ),
        )
    )
    assert rubric.reward({"policy": True, "same": False}) == 1.0
    assert rubric.reward({"policy": False, "same": True}) == 0.0
    assert rubric.reward({"policy": None, "same": True}) is None
    with pytest.raises(ValueError, match="check"):
        rubric.reward({"policy": True})


def test_calibration_failure_is_a_warning() -> None:
    """Passing an empty answer or rejecting a reference needs review, not a task rewrite."""
    result = assess_calibration(empty_result="failed", reference_result="passed")
    assert result.passed and result.warning is None
    for verdict in ("failed", "not_scored"):
        failed = assess_calibration(empty_result="failed", reference_result=verdict)
        assert not failed.passed and failed.warning


def test_freeze_binds_private_reference_and_exact_rubric() -> None:
    """Freeze the complete evidence separately from the task seen by the actor."""
    case = _case()
    key = case.task.task_id
    mapping = {key: _RUBRIC}
    suite = freeze_suite([case], rubrics=mapping)
    assert suite.cases == (case,)
    assert suite.revision == freeze_suite([case], rubrics=mapping).revision
    changed = _case("Different historical answer")
    assert changed.task.task_id == key
    assert suite.revision != freeze_suite([changed], rubrics=mapping).revision
    mapping[key] = Rubric(checks=(_CHECK,), instructions="New policy")
    assert suite.revision != freeze_suite([case], rubrics=mapping).revision
    assert suite.entries[0].rubric == _RUBRIC
    assert case.recorded_answer not in case.task.model_dump_json()
    assert case.recorded_answer not in repr(suite)


def test_reject_ambiguous_and_incomplete_bindings() -> None:
    """Never silently skip ungraded tasks or use overlapping check identities."""
    case = _case()
    with pytest.raises(ValueError, match="unique"):
        Rubric(checks=(_CHECK, _CHECK))
    with pytest.raises(ValueError, match="rubric"):
        freeze_suite([case], rubrics={})
    with pytest.raises(ValueError, match="unique"):
        freeze_suite([case, case], rubrics={case.task.task_id: _RUBRIC})


def test_frozen_suite_survives_mutation_of_caller_owned_task_context() -> None:
    """Saving and restoring evidence preserves the exact actor inputs and revision."""
    case = _case()
    key = case.task.task_id
    suite = freeze_suite([case], rubrics={key: _RUBRIC})
    digest = suite.revision
    case.task.initial_context.clear()
    assert suite.revision == digest
    restored = TaskSuite.model_validate_json(suite.model_dump_json())
    assert restored.revision == digest
    assert restored.cases[0].task.initial_context == {
        "messages": [{"role": "system", "content": "Returns allowed within 60 days."}]
    }
    with pytest.raises(ValueError, match="unique"):
        TaskSuite(entries=(*suite.entries, *suite.entries))


def test_partial_credit_and_supporting_only_rubrics() -> None:
    """Partial success, overall fallback and verifier unavailability stay distinct."""
    second = RubricCheck(check_id="explain", label="Context", question="Explains the policy?")
    both = Rubric(checks=(_CHECK, second))
    assert both.reward({"policy": True, "explain": False}) == 0.5
    supporting = Rubric(checks=(second.model_copy(update={"role": "supporting"}),))
    assert supporting.reward({"explain": True}) is None
    assert supporting.reward({"explain": False}, overall=True) == 1


def test_calibration_and_partition_evidence_survive_restoration() -> None:
    """A suite keeps its validation evidence and refuses conflicting split claims."""
    first = _case()
    second = first.model_copy(update={"source_trace_ids": ("another",), "partition": "held_out"})
    checks = {case.task_id: _RUBRIC for case in (first, second)}
    with pytest.raises(ValueError, match="one partition"):
        freeze_suite((first, second), rubrics=checks)
    with pytest.raises(ValueError, match="calibration"):
        freeze_suite(
            (first,),
            rubrics={first.task_id: _RUBRIC},
            validation={
                second.task_id: assess_calibration(empty_result="failed", reference_result="passed")
            },
        )
    probe = assess_calibration(empty_result="failed", reference_result="failed")
    suite = freeze_suite(
        (first,), rubrics={first.task_id: _RUBRIC}, validation={first.task_id: probe}
    )
    assert TaskSuite.model_validate_json(suite.model_dump_json()).entries[0].calibration == probe
