"""Verify stage handoffs through the shared immutable artifact store."""

from exp.common.core.artifacts import ArtifactInput, envelope_matches_manifest
from exp.common.project import ArtifactStore, artifact_input
from exp.optimize.build.contracts import BuildStage, StageCheckpoint

CHECKPOINT_TYPE = "build-stage-checkpoint"
CHECKPOINT_PATH = "checkpoint.json"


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
    output = store.read(checkpoint.output.artifact_id)
    if artifact_input(output.manifest) != checkpoint.output:
        raise ValueError("build checkpoint output changed; select verified saved evidence")
    if output.manifest.artifact_type == CHECKPOINT_TYPE:
        raise ValueError("stage output must be a domain artifact, not another build checkpoint")
    if checkpoint.upstream is not None:
        previous = tuple(BuildStage)[tuple(BuildStage).index(stage) - 1]
        load_checkpoint(store, checkpoint.upstream, stage=previous)
    return checkpoint
