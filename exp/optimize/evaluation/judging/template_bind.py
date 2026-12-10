"""Bind a judge prompt contract to independently bounded rubric axes."""

from __future__ import annotations

from exp.common.judging import RubricDimension, default_task_success_axis, score_bounds
from exp.common.judging.definition import JudgeDefinition
from exp.common.judging.prompts import PromptDefinition
from exp.optimize.evaluation.judging.contracts import JudgePromptTemplate, judge_feedback_schema

_PROMPT_TEXT = (
    "Evaluate the supplied rollout against every rubric axis. Use only evidence in the "
    "rollout. Return strict JSON matching the supplied schema, with one integer score inside "
    "each axis inclusive range and an optional nullable rationale for every axis."
)
DEFAULT_JUDGE_PROMPT = PromptDefinition.from_text("exp-judge-evidence-json-v3", _PROMPT_TEXT)


def default_judge_dimensions() -> tuple[RubricDimension, ...]:
    """Return the editable default task-success axis for first setup.

    Returns:
        One 0-1 axis whose meaning is completion of the original user prompt.
    """
    return (default_task_success_axis(),)


def default_judge_template(
    dimensions: tuple[RubricDimension, ...] | None = None,
) -> JudgePromptTemplate:
    """Return the built-in scalar prompt contract bound to one rubric's score bounds.

    Args:
        dimensions: Axes whose inclusive ranges set the scalar schema. Defaults to the
            built-in task-success axis.

    Returns:
        Versioned prompt, mapping, and response schema for those axes.
    """
    selected = dimensions or default_judge_dimensions()
    lowest, highest = score_bounds(selected)
    return JudgePromptTemplate(
        prompt=DEFAULT_JUDGE_PROMPT,
        variable_mapping={"rubric": "RUBRIC", "rollout": "ROLLOUT"},
        response_schema=judge_feedback_schema("scalar", min_score=lowest, max_score=highest),
    )


DEFAULT_JUDGE_TEMPLATE = default_judge_template()


def judge_template(definition: JudgeDefinition) -> JudgePromptTemplate:
    """Bind reusable authored criteria to the canonical executable scalar judge contract.

    Args:
        definition: Immutable named syllabus and complete per-axis score meanings.

    Returns:
        A prompt and response schema for setup, simulation judging or calibration. The prompt
        identity pins the entire definition; changing any criterion invalidates calibration reuse.
    """
    template = default_judge_template(definition.dimensions)
    return template.model_copy(
        update={
            "prompt": PromptDefinition.from_text(
                f"judge-{definition.revision}",
                f"{_PROMPT_TEXT}\n\nSyllabus:\n{definition.syllabus}",
            ),
        }
    )


def bind_prompt_template(
    template: JudgePromptTemplate,
    dimensions: tuple[RubricDimension, ...],
) -> JudgePromptTemplate:
    """Bind a prompt contract to independently bounded rubric axes.

    Args:
        template: Current prompt contract.
        dimensions: Replacement ordered axes.

    Returns:
        The same contract with scalar bounds updated to the selected range, or
        the unchanged non-scalar contract after projection checks.

    Raises:
        ValueError: The axes are empty or a custom projection leaves any axis range.
    """
    lowest, highest = score_bounds(dimensions)
    for axis in dimensions:
        _require_projection_in_range(template, axis.min_score, axis.max_score)
    if template.response_shape != "scalar":
        return template
    return template.model_copy(
        update={
            "response_schema": judge_feedback_schema(
                "scalar",
                min_score=lowest,
                max_score=highest,
            )
        }
    )


def _require_projection_in_range(
    template: JudgePromptTemplate,
    min_score: int,
    max_score: int,
) -> None:
    """Reject custom projections that fall outside the selected axis range.

    Args:
        template: Current prompt contract.
        min_score: Inclusive lower bound of the selected axes.
        max_score: Inclusive upper bound of the selected axes.

    Raises:
        ValueError: A projected score is outside the shared axis range.
    """
    projection = template.score_projection
    if template.response_shape == "boolean":
        values = tuple(projection.boolean_scores.values())
    elif template.response_shape == "categorical":
        values = tuple(projection.categorical_scores.values())
    elif template.response_shape == "pairwise":
        values = tuple(projection.pairwise_scores.values())
    else:
        return
    if any(value < min_score or value > max_score for value in values) or (
        values and (min(values) != min_score or max(values) != max_score)
    ):
        raise ValueError(
            f"custom {template.response_shape} score projections must include "
            f"{min_score} and {max_score} and stay inside that range"
        )
