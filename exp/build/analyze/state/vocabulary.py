"""Load the ordered state hierarchy for a new analysis."""

from pathlib import Path

from pydantic import Field, field_validator

from exp.build.analyze.question_files import QuestionText, question_file
from exp.build.analyze.state.contracts import (
    ComponentId,
    StateLevel,
    StateQuestion,
    StateVocabulary,
)
from exp.common.core.artifacts import ContractModel, assert_secret_free

EXAMPLE = Path(__file__).with_name("example_state_questions.toml")


class _Component(ContractModel):
    """Declare one feature or simulator rule.

    Attributes:
        id: Unique component key in this bank.
        definition: Text substituted into the template and shared with Ground.
        parents: Alternative triggers on the preceding level. Empty for roots.
    """

    id: ComponentId
    definition: QuestionText
    parents: tuple[ComponentId, ...] = ()


class _Level(ContractModel):
    """A batch of questions using one phrasing.

    Attributes:
        level: One-based depth of the batch.
        template: Full question wording with one literal definition placeholder.
        questions: Ordered members of this level.
    """

    level: StateLevel
    template: QuestionText
    questions: tuple[_Component, ...] = Field(min_length=1)

    @field_validator("template")
    @classmethod
    def _placeholder(cls, value: str) -> str:
        """Allow a single substitution without evaluating arbitrary format expressions."""
        rest = value.replace("{definition}", "", 1)
        if rest == value or "{" in rest or "}" in rest:
            raise ValueError("Use exactly one {definition} placeholder in each template")
        return value


class _Bank(ContractModel):
    """Ordered batches for the state decision pipeline.

    Attributes:
        levels: Contiguous levels beginning at one and ending at or before three.
    """

    levels: tuple[_Level, ...] = Field(min_length=1, max_length=3)

    @field_validator("levels")
    @classmethod
    def _order(cls, levels: tuple[_Level, ...]) -> tuple[_Level, ...]:
        """Reject gaps and repeated level tables."""
        if any(row.level != i for i, row in enumerate(levels, 1)):
            raise ValueError("Declare consecutive state levels starting at 1")
        return levels


def vocabulary(
    depth: int = 3, route_threshold: float = 0.5, *, path: Path | None = None
) -> StateVocabulary:
    """Validate the entire file, then freeze only levels selected for collection.

    Args:
        depth: Maximum enabled state level, from one through three.
        route_threshold: Inclusive cutoff for opening the next level.
        path: Custom TOML file. Omit to load the packaged example.

    Returns:
        Rendered questions with validated parent links and a content revision.

    Raises:
        ValueError: Invalid depth, question file or hierarchy.
    """
    if type(depth) is not int or depth not in (1, 2, 3):
        raise ValueError("Select a state depth of 1, 2 or 3.")
    with question_file(path or EXAMPLE, "state") as data:
        config = _Bank.model_validate(data)
        rows = tuple(
            StateQuestion(
                component_id=item.id,
                definition=item.definition,
                level=batch.level,
                parents=item.parents,
                instructions=batch.template.replace("{definition}", item.definition),
            )
            for batch in config.levels
            for item in batch.questions
        )
        bank = StateVocabulary.create(
            rows, route_threshold=route_threshold if len(config.levels) > 1 else None
        )
        assert_secret_free(bank)
        if depth >= bank.depth:
            return bank
        return StateVocabulary.create(
            tuple(q for q in rows if q.level <= depth),
            route_threshold=route_threshold if depth > 1 else None,
        )
