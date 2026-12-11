"""Exact stage and artifact identity checks for saved pipeline handoffs."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from exp.common.core.artifacts import ArtifactEnvelope, ArtifactInput, sorted_unique_inputs
from exp.common.project import ProjectConfig, ProjectStore, artifact_input
from exp.optimize.build.checkpoints import CHECKPOINT_PATH, CHECKPOINT_TYPE, load_checkpoint
from exp.optimize.build.contracts import BuildStage, StageCheckpoint
from exp.optimize.build.service import plan_build


def save_stage_checkpoint(
    store: ProjectStore,
    stage: BuildStage,
    upstream: ArtifactInput | None = None,
    *,
    output_id: str | None = None,
) -> ArtifactInput:
    """Publish a real stage handoff for pipeline composition and lineage regressions."""
    envelope = ArtifactEnvelope(
        schema_version=1,
        created_at=datetime.now(UTC),
        code_revision="fixture",
        inputs=() if upstream is None else (upstream,),
    )
    output = artifact_input(
        store.artifacts.write_json(
            artifact_id=output_id or f"{stage.value}-evidence",
            artifact_type="stage-fixture",
            envelope=envelope,
            files={"output.json": {"stage": stage.value}},
        )
    )
    saved = StageCheckpoint(
        created_at=envelope.created_at,
        code_revision="fixture",
        inputs=sorted_unique_inputs(output, *(() if upstream is None else (upstream,))),
        stage=stage,
        upstream=upstream,
        output=output,
    )
    return artifact_input(
        store.artifacts.write_json(
            artifact_id=f"checkpoint-{stage.value}-{output.artifact_id}",
            artifact_type=CHECKPOINT_TYPE,
            envelope=saved,
            files={CHECKPOINT_PATH: saved.model_dump(mode="json")},
        )
    )


def checkpoint(tmp_path: Path) -> tuple[ProjectStore, ArtifactInput]:
    """Persist a real digest-verified preparation handoff with the common artifact owner."""
    store = ProjectStore(tmp_path, "support")
    store.initialize(ProjectConfig(project_id="support"))
    envelope = ArtifactEnvelope(
        schema_version=1, created_at=datetime.now(UTC), code_revision="fixture"
    )
    output = store.artifacts.write_json(
        artifact_id="prepared-evidence",
        artifact_type="trace-dataset",
        envelope=envelope,
        files={"evidence.json": {"traces": []}},
    )
    reference = artifact_input(output)
    saved = StageCheckpoint(
        created_at=envelope.created_at,
        code_revision="fixture",
        inputs=(reference,),
        stage=BuildStage.PREPARE,
        output=reference,
    )
    manifest = store.artifacts.write_json(
        artifact_id="prepared-checkpoint",
        artifact_type=CHECKPOINT_TYPE,
        envelope=saved,
        files={CHECKPOINT_PATH: saved.model_dump(mode="json")},
    )
    return store, artifact_input(manifest)


def test_exact_upstream_checkpoint_is_visible_but_does_not_enable_stub(tmp_path: Path) -> None:
    """A valid saved input is reusable without making its unimplemented consumer runnable."""
    store, reference = checkpoint(tmp_path)
    before = store.artifacts.list_ids()
    plan = plan_build(
        "support", root=tmp_path, stage=BuildStage.ANALYZE, input_checkpoint=reference
    )
    assert plan.stages[0].input_checkpoint == reference
    assert plan.stages[0].blockers == ("analyze: not implemented",)
    assert store.artifacts.list_ids() == before


def test_wrong_stage_or_digest_is_refused(tmp_path: Path) -> None:
    """A checkpoint cannot be substituted for a different stage or manifest identity."""
    store, reference = checkpoint(tmp_path)
    with pytest.raises(ValueError, match="expected a ground checkpoint"):
        load_checkpoint(store.artifacts, reference, stage=BuildStage.GROUND)
    with pytest.raises(ValueError, match="digest changed"):
        load_checkpoint(
            store.artifacts,
            reference.model_copy(update={"sha256": "0" * 64}),
            stage=BuildStage.PREPARE,
        )


@pytest.mark.parametrize("stage", [None, BuildStage.PREPARE])
def test_trace_entry_points_do_not_accept_downstream_checkpoints(
    tmp_path: Path, stage: BuildStage | None
) -> None:
    """Whole-build and preparation entry points cannot bypass their trace-input boundary."""
    _, reference = checkpoint(tmp_path)
    with pytest.raises(ValueError, match="single downstream stage"):
        plan_build("support", root=tmp_path, stage=stage, input_checkpoint=reference)


@pytest.mark.parametrize("output_id", ["aaa-analysis", "zzz-analysis"])
def test_downstream_checkpoint_accepts_canonical_order_in_both_directions(
    tmp_path: Path, output_id: str
) -> None:
    """Output identity ordering cannot prevent valid predecessor/output bindings."""
    store, upstream = checkpoint(tmp_path)
    reference = save_stage_checkpoint(store, BuildStage.ANALYZE, upstream, output_id=output_id)
    loaded = load_checkpoint(store.artifacts, reference, stage=BuildStage.ANALYZE)
    assert loaded.upstream == upstream
    assert loaded.inputs == sorted_unique_inputs(upstream, loaded.output)


@pytest.mark.parametrize("stage", tuple(BuildStage)[1:])
def test_checkpoint_cannot_use_its_predecessor_as_its_output(
    tmp_path: Path, stage: BuildStage
) -> None:
    """Canonical input deduplication cannot collapse the two different lineage roles."""
    _, upstream = checkpoint(tmp_path)
    with pytest.raises(ValueError, match="distinct"):
        StageCheckpoint(
            stage=stage,
            upstream=upstream,
            output=upstream,
            inputs=(upstream,),
            created_at=datetime.now(UTC),
            code_revision="fixture",
        )


def test_checkpoint_cannot_present_an_earlier_checkpoint_as_domain_output(tmp_path: Path) -> None:
    """A distinct wrapper ID still cannot substitute a checkpoint for a stage's actual data."""
    store, prepare = checkpoint(tmp_path)
    analyze = save_stage_checkpoint(store, BuildStage.ANALYZE, prepare)
    forged = StageCheckpoint(
        stage=BuildStage.GROUND,
        upstream=analyze,
        output=prepare,
        inputs=sorted_unique_inputs(analyze, prepare),
        created_at=datetime.now(UTC),
        code_revision="fixture",
    )
    reference = artifact_input(
        store.artifacts.write_json(
            artifact_id="forged-grounding",
            artifact_type=CHECKPOINT_TYPE,
            envelope=forged,
            files={CHECKPOINT_PATH: forged.model_dump(mode="json")},
        )
    )
    with pytest.raises(ValueError, match="domain artifact"):
        load_checkpoint(store.artifacts, reference, stage=BuildStage.GROUND)
