"""Load ordered action tags and whole-request checks for actor decisions."""

from pathlib import Path

from exp.build.analyze.errors.contracts import (
    CheckId,
    ErrorQuestion,
    ErrorVocabulary,
    Probability,
    TurnQuestion,
)
from exp.build.analyze.question_files import QuestionText, question_file
from exp.common.core.artifacts import ContractModel, assert_secret_free

EXAMPLE = Path(__file__).with_name("example_error_questions.toml")


class _Tag(ContractModel):
    """A question for one tool interaction.

    Attributes:
        id: Tag included in compressed trajectories.
        category: Human-readable grouping of related tags.
        question: Question following the shared action instructions.
    """

    id: CheckId
    category: QuestionText
    question: QuestionText


class _Check(ContractModel):
    """Three independent judgments about one skill.

    Attributes:
        id: Base ID for the three question keys.
        skill: Human-readable purpose of the check.
        applies: Question about whether the skill was relevant.
        conflict: Question about contradictory behavior.
        handled: Question about affirmative evidence of correct handling.
    """

    id: CheckId
    skill: QuestionText
    applies: QuestionText
    conflict: QuestionText
    handled: QuestionText


class _Turn(ContractModel):
    """Configure optional compression of large observations.

    Attributes:
        instructions: Shared action guidance, prepended to each question.
        threshold: Minimum probability for retaining a tag, inclusive.
        questions: Action questions in dispatch order.
    """

    instructions: str = ""
    threshold: Probability = 0.5
    questions: tuple[_Tag, ...]


class _Request(ContractModel):
    """Configure assessment of complete requests.

    Attributes:
        instructions: Shared guidance, prepended to each skill question.
        checks: Ordered request-level skills.
    """

    instructions: str = ""
    checks: tuple[_Check, ...]


class _Bank(ContractModel):
    """Both parts of an actor vocabulary.

    Attributes:
        turn: Tool interaction tags.
        request: Request-level skill checks.
    """

    turn: _Turn
    request: _Request


def vocabulary(*, path: Path | None = None) -> ErrorVocabulary:
    """Load an explicit TOML bank or the packaged example and freeze the exact prompts."""
    with question_file(path or EXAMPLE, "error") as data:
        config = _Bank.model_validate(data)
        action = config.turn.instructions.strip()
        request = config.request.instructions.strip()
        bank = ErrorVocabulary.create(
            turns=tuple(
                TurnQuestion(
                    tag=q.id, category=q.category, instructions=f"{action} {q.question}".strip()
                )
                for q in config.turn.questions
            ),
            checks=tuple(
                ErrorQuestion(
                    check_id=q.id,
                    skill=q.skill,
                    applies=f"{request} {q.applies}".strip(),
                    conflict=f"{request} {q.conflict}".strip(),
                    handled=f"{request} {q.handled}".strip(),
                )
                for q in config.request.checks
            ),
            turn_threshold=config.turn.threshold,
        )
        assert_secret_free(bank)
        return bank
