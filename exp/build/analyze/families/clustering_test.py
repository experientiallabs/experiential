"""Clustering checks for soft features, grouped folds, tiny samples and stable membership."""

import numpy as np
import pytest

from exp.build.analyze.families.clustering import BernoulliMixture, cluster_features
from exp.build.analyze.families.contracts import (
    BernoulliSpec,
    Clusterer,
    ClusteringResult,
    FeatureMatrix,
    FeatureRow,
)


def _features() -> FeatureMatrix:
    """Produce three environments with continuous uncertainty and repeated group IDs."""
    rng = np.random.default_rng(100)
    groups = np.repeat(np.eye(3), 20, axis=0)
    columns = np.repeat(groups, 5, axis=1)
    values = np.clip(0.05 + 0.9 * columns + rng.normal(0, 0.025, columns.shape), 0.0, 1.0)
    return FeatureMatrix(
        level="request",
        columns=tuple(f"feature-{i}" for i in range(values.shape[1])),
        rows=tuple(
            FeatureRow(
                unit_id=f"request-{i}",
                group_id=f"group-{i // 2}",
                values=tuple(float(v) for v in row),
            )
            for i, row in enumerate(values)
        ),
    )


def test_cluster_selection_uses_all_members_and_keeps_groups_together() -> None:
    """Recover the three underlying families while validating by entire leakage groups."""
    matrix = _features()
    spec = BernoulliSpec(max_clusters=6)
    handler: Clusterer = BernoulliMixture(spec)
    result = handler.cluster(matrix, seed=6)
    result.verify(matrix)
    assert result.count == 3
    assert set(result.folds.values()) == set(range(5)) and len(result.folds) == 30
    assert len(result.scores) == 6 and result.scores[2].selected
    assert all(s.validation_mean is not None for s in result.scores)
    assert result == cluster_features(matrix, spec, seed=6)
    assert set(result.groups().values()) == {
        tuple(sorted(f"request-{i}" for i in range(j, j + 20))) for j in (0, 20, 40)
    }
    assert "confidence" not in result.model_dump()
    reversed_matrix = matrix.model_copy(update={"rows": tuple(reversed(matrix.rows))})
    reversed_result = cluster_features(reversed_matrix, spec, seed=6)
    assert reversed_result.assignments == result.assignments
    assert reversed_result.folds == result.folds
    assert reversed_result.scores == result.scores


def test_homogeneous_and_unsplittable_inputs_stay_whole() -> None:
    """A valid bank can support one cluster, including with only one leakage group."""
    matrix = _features()
    homogeneous = matrix.model_copy(
        update={
            "rows": tuple(
                row.model_copy(update={"values": matrix.rows[0].values}) for row in matrix.rows
            )
        }
    )
    assert cluster_features(homogeneous, BernoulliSpec(max_clusters=4)).count == 1
    for rows in (matrix.rows[:1], matrix.rows[:2]):
        result = cluster_features(matrix.model_copy(update={"rows": rows}), BernoulliSpec())
        assert result.count == 1 and len(result.scores) == 1
        assert not result.folds and result.scores[0].validation_mean is None


def test_cluster_assignments_and_inputs_are_bound() -> None:
    """Incomplete or substituted evidence cannot validate as the original analysis."""
    matrix = _features()
    result = cluster_features(matrix, BernoulliSpec(max_clusters=2))
    altered = matrix.model_copy(update={"rows": matrix.rows[1:]})
    with pytest.raises(ValueError, match="matrix"):
        result.verify(altered)
    raw = result.model_dump()
    raw["assignments"].pop("request-0")
    with pytest.raises(ValueError, match="membership"):
        ClusteringResult.model_validate(raw)


def test_replayed_fold_selection_rejects_reassigned_groups() -> None:
    """A well-formed fold map still has to be the one derived from the registered seed."""
    matrix = _features()
    result = cluster_features(matrix, BernoulliSpec(max_clusters=2))
    shifted = {group: (fold + 1) % 5 for group, fold in result.folds.items()}
    with pytest.raises(ValueError, match="matrix"):
        result.model_copy(update={"folds": shifted}).verify(matrix)
