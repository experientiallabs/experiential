"""Check exact publication and recovery for downstream domain records."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from exp.build.base.checkpoints_test import checkpoint, save_stage_checkpoint
from exp.build.base.contracts import BuildStage
from exp.build.base.publication import completed_result, load_result, output_id, publish_result
from exp.common.core.artifacts import ArtifactEnvelope


def test_exact_publication_and_conflict(tmp_path: Path) -> None:
    """Reuse an identical immutable payload, rejecting changed contents or wrong ancestry."""
    store, prepare = checkpoint(tmp_path)
    upstream = save_stage_checkpoint(store, BuildStage.ANALYZE, prepare)
    stage = BuildStage.GROUND
    result = ArtifactEnvelope(
        schema_version=1, created_at=datetime.now(UTC), code_revision="test", inputs=(upstream,)
    )
    key = output_id(stage, upstream, result)
    assert completed_result(store, stage, upstream, key) is None
    ref = publish_result(store, stage, upstream, key, result)
    assert ref == completed_result(store, stage, upstream, key)
    assert load_result(store, ref, stage, ArtifactEnvelope) == result
    replay = result.model_copy(update={"created_at": datetime.now(UTC)})
    assert publish_result(store, stage, upstream, key, replay) == ref
    with pytest.raises(ValueError, match="differs"):
        publish_result(store, stage, upstream, key, result.model_copy(update={"schema_version": 2}))
    with pytest.raises(ValueError, match="lineage"):
        completed_result(store, stage, prepare, key)
    with pytest.raises(ValueError, match="digest"):
        load_result(store, ref.model_copy(update={"sha256": "0" * 64}), stage, ArtifactEnvelope)
