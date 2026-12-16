"""Cluster complete environment feature vectors using seeded Bernoulli mixtures."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import numpy.typing as npt

from exp.build.analyze.families.contracts import (
    BernoulliSpec,
    Clusterer,
    ClusteringResult,
    ClusterScore,
    FeatureMatrix,
    cluster_id,
    validation_folds,
)
from exp.common.core.artifacts import sha256_json

type _Values = npt.NDArray[np.float64]
type _Labels = npt.NDArray[np.int64]


def _agreement(left: _Labels, right: _Labels) -> float:
    """Compute the adjusted Rand index without depending on label numbering."""
    _, a = np.unique(left, return_inverse=True)
    _, b = np.unique(right, return_inverse=True)
    counts = np.zeros((a.max() + 1, b.max() + 1), dtype=np.float64)
    np.add.at(counts, (a, b), 1)

    def pairs(values: _Values) -> float:
        """Count unordered pairs of rows assigned to the same bin."""
        return float((values * (values - 1)).sum() / 2)

    total = math.comb(len(left), 2)
    same_left = pairs(counts.sum(axis=1))
    same_right = pairs(counts.sum(axis=0))
    chance = (same_left * same_right / total) if total else 0.0
    scale = (same_left + same_right) / 2 - chance
    if not scale:
        return 1.0
    return (pairs(counts) - chance) / scale


def _initialize(values: _Values, count: int, seed: int) -> _Values:
    """Choose k-means++ starting centers with a single vector of nearest distances."""
    generator = np.random.default_rng(seed)
    n = len(values)
    indices = [int(generator.integers(n))]
    nearest = np.full(n, np.inf)
    while len(indices) < count:
        delta = values - values[indices[-1]]
        nearest = np.minimum(nearest, np.einsum("ij,ij->i", delta, delta))
        total = float(nearest.sum())
        if total == 0:
            indices.extend([indices[-1]] * (count - len(indices)))
            break
        indices.append(int(generator.choice(n, p=nearest / total)))
    return 0.1 + 0.8 * values[indices]


def _posterior(
    values: _Values, probabilities: _Values, weights: _Values
) -> tuple[_Values, _Values]:
    """Compute stable per-row log likelihoods and membership weights for soft answers."""
    absent = np.log1p(-probabilities)
    # The fractional Bernoulli log likelihood for x is x log p + (1 - x) log(1 - p).
    joint = values @ (np.log(probabilities) - absent).T
    joint += absent.sum(axis=1) + np.log(weights)
    peak = joint.max(axis=1, keepdims=True)
    shifted = np.exp(joint - peak)
    total = shifted.sum(axis=1, keepdims=True)
    return (peak + np.log(total))[:, 0], shifted / total


@dataclass(frozen=True)
class _Fit:
    """Internal fit data, never exposed as environment labels or probabilities.

    Attributes:
        likelihood: Smoothed training log likelihood used to compare seeded starts.
        labels: Best component for each training row.
        probabilities: Unsmoothed component means clipped only for validation logarithms.
        weights: Normalized component frequencies.
    """

    likelihood: float
    labels: _Labels
    probabilities: _Values
    weights: _Values


def _fit(values: _Values, count: int, seed: int, spec: BernoulliSpec) -> _Fit:
    """Run one regularized expectation-maximization fit from a seeded start."""
    theta = _initialize(values, count, seed)
    weights = np.full(count, 1 / count, dtype=np.float64)
    previous = -math.inf
    for _ in range(spec.max_iterations):
        scores, post = _posterior(values, theta, weights)
        likelihood = float(scores.sum())
        if abs(likelihood - previous) <= spec.tolerance * max(abs(likelihood), 1):
            break
        previous = likelihood
        mass = post.sum(axis=0)
        weights = np.clip(mass, 1e-12, None)
        weights /= weights.sum()
        theta = (post.T @ values + spec.smoothing) / (mass[:, None] + 2 * spec.smoothing)
        theta = np.clip(theta, 1e-10, 1 - 1e-10)
    scores, post = _posterior(values, theta, weights)
    means = (post.T @ values) / np.clip(post.sum(axis=0)[:, None], 1e-12, None)
    return _Fit(
        likelihood=float(scores.sum()),
        labels=post.argmax(axis=1),
        probabilities=np.clip(means, 1e-4, 1 - 1e-4),
        weights=weights,
    )


def _starts(values: _Values, count: int, seed: int, spec: BernoulliSpec) -> list[_Fit]:
    """Run the configured independent starts, collapsing identical one-component fits."""
    if count == 1:
        means = np.mean(values, axis=0, keepdims=True)
        theta = (values.sum(axis=0, keepdims=True) + spec.smoothing) / (
            len(values) + 2 * spec.smoothing
        )
        weights = np.ones(1)
        scores, _ = _posterior(values, np.clip(theta, 1e-10, 1 - 1e-10), weights)
        return [
            _Fit(
                float(scores.sum()),
                np.zeros(len(values), dtype=np.int64),
                np.clip(means, 1e-4, 1 - 1e-4),
                weights,
            )
        ]
    return [_fit(values, count, (seed + n) % (2**64), spec) for n in range(spec.seeds)]


def _validate_count(
    values: _Values, folds: _Labels, count: int, seed: int, spec: BernoulliSpec
) -> _Values:
    """Score each row using only fits that excluded its entire leakage group."""
    likelihood = np.empty(len(values), dtype=np.float64)
    for fold in np.unique(folds):
        test = folds == fold
        fit = max(_starts(values[~test], count, seed, spec), key=lambda x: x.likelihood)
        likelihood[test], _ = _posterior(values[test], fit.probabilities, fit.weights)
    return likelihood


def _select(
    scores: list[ClusterScore], validation: dict[int, _Values], minimum: float
) -> tuple[ClusterScore, ...]:
    """Choose the smallest stable fit within one paired standard error of the best."""
    if not validation:
        return (scores[0].model_copy(update={"selected": True}),)
    best = max(
        (s.components for s in scores if s.stability >= minimum),
        key=lambda count: float(validation[count].mean()),
    )
    candidates = []
    for score in scores:
        delta = validation[best] - validation[score.components]
        gap = float(delta.mean())
        error = float(delta.std(ddof=1) / math.sqrt(len(delta)))
        candidates.append(score.model_copy(update={"gap": gap, "standard_error": error}))
    winner = min(
        (
            s
            for s in candidates
            if s.stability >= minimum
            and s.gap is not None
            and s.standard_error is not None
            and s.gap <= s.standard_error + 1e-6
        ),
        key=lambda s: (s.occupied, s.components),
    )
    return tuple(
        s.model_copy(update={"selected": s.components == winner.components}) for s in candidates
    )


@dataclass(frozen=True)
class BernoulliMixture:
    """Fit a mixture over per-feature probabilities and select the component count.

    Attributes:
        spec: Numerical controls for fitting and selection.
    """

    spec: BernoulliSpec

    def cluster(self, matrix: FeatureMatrix, *, seed: int) -> ClusteringResult:
        """Compare stable fits, selecting one cluster for an unsplittable corpus.

        Args:
            matrix: Complete feature rows for this level. Order does not affect the fit.
            seed: Deterministic base seed for grouping and initialization.

        Returns:
            Selected opaque memberships, fold membership and per-count evidence.
        """
        rows = sorted(matrix.rows, key=lambda r: r.unit_id)
        values = np.asarray([r.values for r in rows], dtype=np.float64)
        groups = tuple(r.group_id for r in rows)
        fold_by_group = validation_folds(matrix, self.spec.folds, seed)
        folds = np.asarray([fold_by_group.get(g, 0) for g in groups], dtype=np.int64)
        training = len(rows) - int(np.bincount(folds).max())
        limit = max(1, min(training, self.spec.max_clusters))
        scores = []
        labels = {}
        validation = {}
        for count in range(1, limit + 1):
            fits = _starts(values, count, seed, self.spec)
            chosen = max(fits, key=lambda fit: fit.likelihood)
            labels[count] = chosen.labels
            pairs = [_agreement(a.labels, b.labels) for a, b in combinations(fits, 2)]
            stability = sum(pairs) / len(pairs) if pairs else 1.0
            if fold_by_group:
                validation[count] = _validate_count(values, folds, count, seed, self.spec)
            scores.append(
                ClusterScore(
                    components=count,
                    occupied=len(np.unique(chosen.labels)),
                    stability=stability,
                    log_likelihood=chosen.likelihood,
                    validation_mean=float(validation[count].mean()) if fold_by_group else None,
                )
            )
        diagnostics = _select(scores, validation, self.spec.min_stability)
        selected = next(s for s in diagnostics if s.selected)
        members: dict[int, list[str]] = defaultdict(list)
        for row, label in zip(rows, labels[selected.components], strict=True):
            members[int(label)].append(row.unit_id)
        assignments = {}
        for units in members.values():
            key = cluster_id(matrix.level, units)
            assignments.update({u: key for u in units})
        outcome = ClusteringResult(
            level=matrix.level,
            matrix_sha256=sha256_json(matrix),
            spec=self.spec,
            seed=seed,
            folds=fold_by_group,
            scores=diagnostics,
            count=selected.occupied,
            assignments=assignments,
        )
        outcome.verify(matrix)
        return outcome


def cluster_features(
    matrix: FeatureMatrix, spec: BernoulliSpec, *, seed: int = 0
) -> ClusteringResult:
    """Cluster a complete environment matrix with the selected level's algorithm."""
    handler: Clusterer = BernoulliMixture(spec)
    return handler.cluster(matrix, seed=seed)
