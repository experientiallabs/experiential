"""Check observation metadata at the clustering boundary."""

import pytest

from exp.build.analyze.clusterers.interfaces import Samples
from exp.build.analyze.clusterers.metrics import Jaccard


def test_observation_metadata_must_align_with_features() -> None:
    """Reject incomplete or zero-weight records before either algorithm runs."""
    metric = Jaccard([1, 2])
    for weights in ([1], [1, 0], [1, -1]):
        with pytest.raises(ValueError, match="positive weight"):
            Samples(metric, weights=weights)
    with pytest.raises(ValueError, match="binding map"):
        Samples(metric, bindings=[{}])
