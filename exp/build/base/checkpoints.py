"""Verify stage handoffs through the shared immutable artifact store."""

from exp.build.base.contracts import BuildStage, StageCheckpoint
from exp.common.core.artifacts import ArtifactInput, envelope_matches_manifest
from exp.common.project import ArtifactStore, artifact_input

CHECKPOINT_TYPE = "build-stage-checkpoint"
CHECKPOINT_PATH = "checkpoint.json"


def load_checkpoint_marker(
    store: ArtifactStore, reference: ArtifactInput, *, stage: BuildStage
) -> StageCheckpoint:
    """Verify only a checkpoint marker for locating independently verified derived data.

    Use load_checkpoint for stage handoffs and before deriving new data. This
    check authenticates the selected manifest and marker without opening the
    potentially large output or its dependencies.
    """
    stored = store.read(reference.artifact_id)
    if artifact_input(stored.manifest) != reference:
        raise ValueError("build checkpoint digest changed; select an exact saved checkpoint")
    if stored.manifest.artifact_type != CHECKPOINT_TYPE:
        raise ValueError("input is not a build stage checkpoint; select a completed stage output")
    checkpoint = StageCheckpoint.model_validate_json(
        store.read_bytes(reference.artifact_id, CHECKPOINT_PATH)
    )
    if checkpoint.stage != stage:
        raise ValueError(f"expected a {stage.value} checkpoint, got {checkpoint.stage.value}")
    if not envelope_matches_manifest(checkpoint, stored.manifest):
        raise ValueError("build checkpoint manifest differs from its declared provenance")
    return checkpoint


def load_checkpoint(
    store: ArtifactStore, reference: ArtifactInput, *, stage: BuildStage
) -> StageCheckpoint:
    """Verify one exact completed handoff before it becomes a downstream input.

    Args:
        store: Project's immutable artifact store.
        reference: Exact checkpoint manifest identity supplied by the caller.
        stage: Required producing stage.

    Returns:
        The verified checkpoint, including its output artifact reference.

    Raises:
        ValueError: The manifest, producing stage, output, or ancestry does not match.
    """
    checkpoint = load_checkpoint_marker(store, reference, stage=stage)
    output = store.read(checkpoint.output.artifact_id)
    if artifact_input(output.manifest) != checkpoint.output:
        raise ValueError("build checkpoint output changed; select verified saved evidence")
    if output.manifest.artifact_type == CHECKPOINT_TYPE:
        raise ValueError("stage output must be a domain artifact, not another build checkpoint")
    if checkpoint.upstream is not None and stage.prerequisite is not None:
        load_checkpoint(store, checkpoint.upstream, stage=stage.prerequisite)
    return checkpoint
