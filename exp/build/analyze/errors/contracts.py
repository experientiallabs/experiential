"""Immutable question banks and linked evidence for whole-request actor analysis."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from exp.common.core.artifacts import ArtifactId, ContractModel, Sha256, sha256_json
from exp.runtime.gateway.decisions_contracts import MAX_DECISION_QUESTIONS

type CheckId = Annotated[str, Field(pattern=r"^[A-Z][A-Z0-9_]{0,63}$")]
type Probability = Annotated[float, Field(strict=True, ge=0, le=1)]
type Verdict = Literal["conflict", "handled", "inapplicable", "unknown", "inconsistent"]

type Abstention = Literal["no_response", "invalid_evidence", "context_limit"]

TURN_ROLE = "errors.turn"
REQUEST_ROLE = "errors.request"
ERROR_ROLES = (TURN_ROLE, REQUEST_ROLE)


class TurnQuestion(ContractModel):
    """One independent description of an action or its observation.

    Attributes:
        tag: Stable key used in compressed trajectories.
        category: Human-readable parent for this tag.
        instructions: Exact proposition sent with one tool interaction.
    """

    tag: CheckId
    category: str = Field(min_length=1)
    instructions: str = Field(min_length=1)


class ErrorQuestion(ContractModel):
    """One skill assessed across a whole request.

    Attributes:
        check_id: Stable leaf identifier, independent of the wording.
        skill: Parent skill for inspection and grouping.
        applies: Exact question establishing applicability.
        conflict: Exact question about contradictory behavior.
        handled: Exact question requiring positive evidence of correct handling.
    """

    check_id: CheckId
    skill: str = Field(min_length=1)
    applies: str = Field(min_length=1)
    conflict: str = Field(min_length=1)
    handled: str = Field(min_length=1)

    @property
    def questions(self) -> dict[str, str]:
        """Project this leaf into stable SystemOne question IDs."""
        return {
            f"{self.check_id}_APPLIES": self.applies,
            f"{self.check_id}_CONFLICT": self.conflict,
            f"{self.check_id}_HANDLED": self.handled,
        }


class ErrorVocabulary(ContractModel):
    """Pin both ordered question banks and the rule that connects them.

    Attributes:
        turns: Questions for actions whose results need compression.
        checks: Independent three-part comparisons over the whole request.
        turn_threshold: Inclusive cutoff for including an action tag in the request.
        revision: Digest covering the banks, their order and the tagging rule.
    """

    turns: tuple[TurnQuestion, ...] = Field(min_length=1, max_length=MAX_DECISION_QUESTIONS)
    checks: tuple[ErrorQuestion, ...] = Field(min_length=1, max_length=MAX_DECISION_QUESTIONS // 3)
    turn_threshold: Probability
    revision: Sha256

    @property
    def turn_questions(self) -> dict[str, str]:
        """Return the ordered action questions."""
        return {q.tag: q.instructions for q in self.turns}

    @property
    def questions(self) -> dict[str, str]:
        """Return the ordered request-level questions."""
        return {k: v for c in self.checks for k, v in c.questions.items()}

    @staticmethod
    def _digest(
        turns: tuple[TurnQuestion, ...],
        checks: tuple[ErrorQuestion, ...],
        threshold: float,
    ) -> str:
        """Bind the exact prompts and rules governing conditional dispatch."""
        return sha256_json(
            [
                [t.model_dump(mode="json") for t in turns],
                [c.model_dump(mode="json") for c in checks],
                threshold,
            ]
        )

    @classmethod
    def create(
        cls,
        turns: tuple[TurnQuestion, ...],
        checks: tuple[ErrorQuestion, ...],
        *,
        turn_threshold: float = 0.5,
    ) -> Self:
        """Freeze the definitions and encoding selected for a new operation."""
        return cls(
            turns=turns,
            checks=checks,
            turn_threshold=turn_threshold,
            revision=cls._digest(turns, checks, float(turn_threshold)),
        )

    @model_validator(mode="after")
    def _validate_bank(self) -> Self:
        """Reject ambiguous keys and edits to frozen prompts."""
        if self.revision != self._digest(self.turns, self.checks, self.turn_threshold):
            raise ValueError("Error vocabulary changed. Rebuild from Prepare.")
        if len(self.turn_questions) != len(self.turns) or len(self.questions) != 3 * len(
            self.checks
        ):
            raise ValueError("Use distinct IDs within each error question bank.")
        return self


class TurnDecision(ContractModel):
    """One action in a call, with no presumed ordering between parallel actions.

    Attributes:
        call_id: Model decision at which the tool was invoked.
        action_id: Recorded tool action.
        observation_id: Linked observation when available.
        evidence_sha256: Digest of the turn input and question bank.
        probabilities: Every tag score, including negatives.
        tags: Positive tags in vocabulary order used in the request pass.
        shortened: Whether the input had to be reduced to fit the model.
    """

    call_id: ArtifactId
    action_id: ArtifactId
    observation_id: ArtifactId | None
    evidence_sha256: Sha256
    probabilities: dict[CheckId, Probability]
    tags: tuple[CheckId, ...]
    shortened: bool


class ErrorScore(ContractModel):
    """Independent evidence for one skill across a request.

    Attributes:
        check_id: Leaf in the binding's request vocabulary.
        applies: Score for a relevant, established requirement.
        conflict: Score for a supported violation.
        handled: Score for affirmative handling.
        verdict: Conservative interpretation, independent of local incidents.
    """

    check_id: CheckId
    applies: Probability
    conflict: Probability
    handled: Probability
    verdict: Verdict

    @property
    def probabilities(self) -> dict[str, float]:
        """Reconstruct the exact gateway answers for offline replay."""
        return {
            f"{self.check_id}_APPLIES": self.applies,
            f"{self.check_id}_CONFLICT": self.conflict,
            f"{self.check_id}_HANDLED": self.handled,
        }


class RequestDecision(ContractModel):
    """Scores grounded in a whole trajectory with optional result compression.

    Attributes:
        evidence_sha256: Digest of the actual compressed request and its questions.
        scores: One interpretation per request question group.
        shortened: Whether any result was replaced with action tags.
    """

    evidence_sha256: Sha256
    scores: tuple[ErrorScore, ...] = Field(min_length=1)
    shortened: bool

    @property
    def probabilities(self) -> dict[str, float]:
        """Restore the raw request scores without applying any cutoffs."""
        return {k: v for score in self.scores for k, v in score.probabilities.items()}


class ErrorEvidence(ContractModel):
    """Anchored request verdicts and any actions tagged to make room for them.

    Attributes:
        turns: Only actions whose observations needed compression, in source order.
        request: Verdicts from the final whole-request batch, if assessed.
        intact_results: Number of complete observations in the submitted request.
        unassessable: Actions missing their recorded observation.
        abstention: Why no request could be scored. Absent for a completed review.
    """

    turns: tuple[TurnDecision, ...]
    request: RequestDecision | None
    intact_results: int = Field(ge=0)
    unassessable: int = Field(ge=0)
    abstention: Abstention | None


class ErrorSummary(ContractModel):
    """Content-free coverage of actor decisions across the corpus.

    Attributes:
        requests: Logical requests scored, counting duplicate occurrences.
        turns: Tagged tool actions, counting duplicate occurrences.
        intact_results: Complete observations included directly in request judgments.
        unassessable: Actions missing their recorded observation.
        abstentions: Requests without a verdict, counted by reason.
        shortened_turns: Action prompts reduced to fit their own context.
        shortened_requests: Requests with at least one result replaced by tags.
        tags: Counts of positive tags over compressed actions only.
        verdicts: Request counts by check and interpretation.
    """

    requests: int = Field(ge=0)
    turns: int = Field(ge=0)
    intact_results: int = Field(ge=0)
    unassessable: int = Field(ge=0)
    abstentions: dict[Abstention, int]
    shortened_turns: int = Field(ge=0)
    shortened_requests: int = Field(ge=0)
    tags: dict[CheckId, int]
    verdicts: dict[CheckId, dict[Verdict, int]]
