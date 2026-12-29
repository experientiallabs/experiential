"""Check pilot gates, class balance, redundancy and rare error ranking with known scores."""

from __future__ import annotations

import pytest

from exp.build.analyze.tagging.contracts import (
    Candidate,
    Question,
    Ratings,
    Sample,
    TaggingConfig,
)
from exp.build.analyze.tagging.selection import (
    group_metrics,
    ranked_questions,
    score_candidates,
    select_environment,
)


def _candidate(index: int = 0, *, error: Ratings | None = None) -> Candidate:
    """Create a question with no model dependencies."""
    return Candidate(
        question=Question(
            id=f"q-{index}",
            level="request",
            text=f"Is feature {index} present?",
            purpose="error" if error else "environment",
        ),
        ratings=error,
    )


def _pilot(n: int) -> Sample:
    """Use n distinct identities per group so each column can be controlled."""
    return Sample(
        requested=2 * n,
        random_ids=tuple(f"r-{i}" for i in range(n)),
        diversity_ids=tuple(f"d-{i}" for i in range(n)),
        group_ids=("g",) * (2 * n),
    )


@pytest.mark.parametrize(("positive", "passes"), [(6, False), (7, True), (121, True), (122, False)])
def test_prevalence(positive: int, passes: bool) -> None:
    """Only 7 through 121 positives qualify among 128 default responses."""
    values = [1.0] * positive + [0.0] * (128 - positive)
    result = group_metrics(values, TaggingConfig())
    assert result and (result.failure is None) == passes


@pytest.mark.parametrize(("ambiguous", "passes"), [(32, True), (33, False)])
def test_inclusive_ambiguity_band(ambiguous: int, passes: bool) -> None:
    """Include both endpoints of the uncertainty band and allow exactly 25 percent."""
    values = [0.3] * 16 + [0.7] * (ambiguous - 16) + [0.0] * 48 + [1.0] * (80 - ambiguous)
    result = group_metrics(values, TaggingConfig())
    assert result and result.ambiguous == ambiguous / 128
    assert (result.failure is None) == passes
    assert group_metrics([], TaggingConfig()) is None


def test_spread_threshold_and_positive_boundary() -> None:
    """A value of exactly one half counts as ambiguous and negative."""
    config = TaggingConfig(max_ambiguous=1.0)
    result = group_metrics([0.4, 0.6], config)
    assert result and result.spread == pytest.approx(0.10)
    assert result.failure is None
    result = group_metrics([0, 0.5, 1], config)
    assert result and result.prevalence == pytest.approx(1 / 3)
    result = group_metrics([0.49, 0.51], config)
    assert result and result.failure == "spread"
    with pytest.raises(ValueError, match="probability"):
        group_metrics([1.8], config)


def test_groups_must_pass_together_and_rank_by_weighted_maximum() -> None:
    """Do not combine a prevalence-only success with a separate ambiguity-only success."""
    n = 100
    pilot = _pilot(n)
    proposals = tuple(_candidate(i) for i in range(3))

    def column(first: list[float], second: list[float]) -> dict[str, float]:
        """Align the two controlled measurements in pilot order."""
        return dict(zip(pilot.request_ids, first + second, strict=True))

    balanced = [0, 1] * 40 + [0.5, 0.7] * 10
    mostly_clear = [0, 1] * 48 + [0.5, 0.7] * 2
    constant = [0.0] * n
    settings = TaggingConfig()
    results = score_candidates(
        proposals,
        {
            "q-0": column([0.3, 0.7] * 50, constant),
            "q-1": column(constant, mostly_clear),
            "q-2": column(mostly_clear, balanced),
        },
        pilot,
        settings,
    )
    failed, one, two = results
    assert failed.reason == "screening" and failed.score == 0
    assert failed.random and failed.random.failure == "ambiguity"
    assert failed.diversity and failed.diversity.failure == "prevalence"
    assert one.score == pytest.approx(0.72)
    assert two.score == pytest.approx(0.92)
    assert two.diversity and two.diversity.score == pytest.approx(0.8)
    assert [q.id for q in ranked_questions(results)] == ["q-2", "q-1"]


def test_redundancy_requires_same_retained_question_in_both_groups() -> None:
    """An inverse duplicate is redundant. Correlation in only one group is insufficient."""
    pilot = _pilot(20)
    candidates = tuple(_candidate(i) for i in range(6))
    x = [1.0] * 10 + [0.0] * 10
    y = [1.0, 0.0] * 10
    inverse = [1.0 - v for v in x]
    equal_cutoff = x.copy()
    equal_cutoff[0], equal_cutoff[10] = 0, 1
    answers = {
        f"q-{i}": dict(zip(pilot.request_ids, first + second, strict=True))
        for i, (first, second) in enumerate(
            [(x, x), (y, y), (x, y), (inverse, inverse), (equal_cutoff, equal_cutoff), (y, x)]
        )
    }
    settings = TaggingConfig(environment_limit=4)
    raw = score_candidates(candidates, answers, pilot, settings)
    measured = select_environment(raw, answers, pilot, settings)
    assert [q.id for q in ranked_questions(measured)] == ["q-0", "q-1", "q-2", "q-4"]
    assert measured[3].reason == "correlated" and measured[3].redundant_with == "q-0"
    assert measured[5].reason == "limit"


def test_error_ranking_uses_top_k_and_author_ratings_without_frequency_gate() -> None:
    """A hypothetical error can remain eligible even if every answer is confidently no."""
    pilot = _pilot(10)
    config = TaggingConfig()
    candidate = _candidate(error=Ratings(severity=0.9, plausibility=0.6, training_value=0.75))
    values = [0.96, 0.90, 0.84, 0.01, 0.01] + [0.0] * 15
    answers = {"q-0": dict(zip(pilot.request_ids, values, strict=True))}
    (result,) = score_candidates([candidate], answers, pilot, config)
    assert result.pilot_evidence == pytest.approx(0.544)
    assert result.llm_assessment == pytest.approx(0.75)
    assert result.score == pytest.approx((0.544 + 0.75) / 2)
    all_negative = {"q-0": dict.fromkeys(pilot.request_ids, 0.0)}
    (result,) = score_candidates([candidate], all_negative, pilot, config)
    assert result.reason == "kept" and result.score == pytest.approx(0.375)
    answers = {"q-0": dict(zip(pilot.random_ids[:3], values[:3], strict=True))}
    (result,) = score_candidates([candidate], answers, pilot, config)
    assert result.pilot_evidence == pytest.approx(0.9)
    (none,) = score_candidates([candidate], {}, pilot, config)
    assert none.reason == "unscored" and none.pilot_evidence is None
