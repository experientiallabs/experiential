"""Regressions for invalid clustering evidence and model response ownership."""

import pytest
from pydantic import ValidationError

from exp.build.analyze.families.contracts import (
    BernoulliSpec,
    ClusteringConfig,
    FeatureMatrix,
    FeatureRow,
    Reconciliation,
    Verdicts,
)


def test_clustering_is_selected_independently_of_feature_availability() -> None:
    """Default request-only clustering can be exchanged per hierarchy level."""
    defaults = ClusteringConfig()
    assert defaults.for_level("request") == BernoulliSpec()
    assert defaults.for_level("conversation") is None
    per_level = ClusteringConfig(request=None, action=BernoulliSpec(max_clusters=2))
    assert per_level.for_level("request") is None
    assert per_level.for_level("action") == BernoulliSpec(max_clusters=2)
    with pytest.raises(ValidationError):
        BernoulliSpec(folds=1)


@pytest.mark.parametrize("invalid", [True, None, -0.001, 1.001, float("nan"), float("inf")])
def test_features_are_probabilities(invalid: float | bool | None) -> None:
    """Only finite numeric probabilities can participate in the mixture."""
    with pytest.raises(ValidationError):
        FeatureRow.model_validate({"unit_id": "row", "group_id": "group", "values": [invalid]})


def test_clustering_input_requires_dense_unique_rows_and_columns() -> None:
    """Missing, repeated or mismatched input evidence cannot enter a fit."""
    row = FeatureRow(unit_id="only", group_id="group", values=(0.0, 1.0))
    for columns, rows in (
        (("a", "b"), (row, row)),
        (("a", "a"), (row,)),
        (("a",), (row,)),
        (("a", "b"), ()),
    ):
        with pytest.raises(ValidationError):
            FeatureMatrix(level="action", columns=columns, rows=rows)


def test_verdicts_must_cover_the_exact_prepared_requests() -> None:
    """Unknown, omitted or duplicated judgments all leave review incomplete."""
    context = {"requests": [{"request_id": "r1"}], "proposals": [{}]}
    verdict = {"request_id": "r1", "verdict": "accept", "reason": "Tools match."}
    for batch in (
        [],
        [verdict, verdict],
        [{**verdict, "request_id": "r2"}],
        [{**verdict, "reason": "  "}],
    ):
        with pytest.raises(ValidationError):
            Verdicts.model_validate({"verdicts": batch}, context=context)
    with pytest.raises(ValidationError, match="proposal_index"):
        Verdicts.model_validate({"verdicts": [verdict]}, context={**context, "proposals": [{}, {}]})


def test_reconciliation_rejects_invalid_revisions() -> None:
    """A cluster cannot disappear through malformed, overlapping or unknown changes."""
    context = {"clusters": [{"cluster_id": "c1"}, {"cluster_id": "c2"}]}
    description = {"description": "Orders", "tools": [], "state": ["orders"]}
    reject = {"kind": "reject", "cluster_ids": ["c1"], "reason": "Incompatible state."}
    for changes in (
        [reject, reject],
        [{**reject, "cluster_ids": ["other"]}],
        [{**reject, "kind": "merge", "proposals": [description]}],
        [{**reject, "kind": "split", "proposals": [description, description]}],
        [{**reject, "kind": "split", "proposals": [description]}],
        [{**reject, "proposals": [description]}],
    ):
        with pytest.raises(ValidationError):
            Reconciliation.model_validate({"changes": changes}, context=context)
