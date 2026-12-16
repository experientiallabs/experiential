"""Publish and verify stages whose complete domain output is one typed JSON record."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from exp.build.base.checkpoints import CHECKPOINT_PATH, CHECKPOINT_TYPE, load_checkpoint
from exp.build.base.contracts import BuildStage, StageCheckpoint
from exp.common.core.artifacts import (
    ArtifactEnvelope,
    ArtifactInput,
    ContractModel,
    assert_secret_free,
    canonical_json_bytes,
    envelope_matches_manifest,
    sha256_json,
    sorted_unique_inputs,
    stable_id,
)
from exp.common.core.files import fsync_directory_best_effort
from exp.common.project import ProjectStore, artifact_input
from exp.common.release_revision import installed_execution_revision

RESULT_PATH = "result.json"


def output_id(stage: BuildStage, upstream: ArtifactInput, settings: ContractModel) -> str:
    """Bind a deterministic result to an exact predecessor, effective inputs and producer."""
    return stable_id(
        stage.value, [sha256_json(upstream), sha256_json(settings), installed_execution_revision()]
    )


def checkpoint_id(stage: BuildStage, key: str) -> str:
    """Return the unique completion marker for a stage output."""
    return stable_id(f"{stage.value}-checkpoint", key)


def completed_result(
    store: ProjectStore, stage: BuildStage, upstream: ArtifactInput, key: str
) -> ArtifactInput | None:
    """Resolve only the requested marker, verifying its stage, output and upstream lineage."""
    marker_id = checkpoint_id(stage, key)
    if not store.artifacts.exists(marker_id):
        return None
    ref = artifact_input(store.artifacts.read(marker_id).manifest)
    marker = load_checkpoint(store.artifacts, ref, stage=stage)
    if marker.upstream != upstream or marker.output.artifact_id != key:
        raise ValueError("Build lineage differs. Restore the exact stage checkpoint.")
    return ref


def load_result[T: ArtifactEnvelope](
    store: ProjectStore, reference: ArtifactInput, stage: BuildStage, model: type[T]
) -> T:
    """Load a canonical single-record result after validating the entire predecessor chain.

    Args:
        store: Authorized project containing the pinned artifacts.
        reference: Completion marker including its digest.
        stage: Expected producing stage.
        model: Concrete output schema supplied by the stage owner.

    Returns:
        The checked domain record for additional stage-specific validation.

    Raises:
        ValueError: Artifact bytes, provenance or output type differ from the checkpoint.
    """
    marker = load_checkpoint(store.artifacts, reference, stage=stage)
    key = marker.output.artifact_id
    manifest = store.artifacts.read(key).manifest
    if (
        reference.artifact_id != checkpoint_id(stage, key)
        or marker.source is not None
        or marker.upstream is None
        or manifest.artifact_type != f"build-{stage.value}-result"
        or tuple(f.path for f in manifest.files) != (RESULT_PATH,)
    ):
        raise ValueError(f"Invalid {stage.value} artifact. Restore the exact stage bundle.")
    raw = store.artifacts.read_bytes(key, RESULT_PATH)
    result = model.model_validate_json(raw)
    if (
        canonical_json_bytes(result) != raw
        or result.inputs != (marker.upstream,)
        or result.source is not None
        or result.code_revision != marker.code_revision
        or result.created_at != marker.created_at
        or not envelope_matches_manifest(result, manifest)
    ):
        raise ValueError(f"Inconsistent {stage.value} record. Restore a verified bundle.")
    assert_secret_free(result)
    return result


def publish_result[T: ArtifactEnvelope](
    store: ProjectStore, stage: BuildStage, upstream: ArtifactInput, key: str, output: T
) -> ArtifactInput:
    """Persist verified domain data before marking the exact stage complete.

    Args:
        store: Authorized destination for this operation.
        stage: Owner of the concrete payload.
        upstream: Predecessor checkpoint the stage consumed.
        key: Planned domain output identity.
        output: Validated, fully assembled result.

    Returns:
        The immutable checkpoint, reusing an exact match on replay.

    Raises:
        ValueError: Invalid lineage, secrets or conflicting persisted contents.
    """
    prerequisite = stage.prerequisite
    if prerequisite is None or output.inputs != (upstream,) or output.source is not None:
        raise ValueError("Invalid result lineage. Rebuild from the exact preceding checkpoint.")
    load_checkpoint(store.artifacts, upstream, stage=prerequisite)
    assert_secret_free(output)
    saved, manifest = store.artifacts.write_or_replay(
        artifact_id=key,
        artifact_type=f"build-{stage.value}-result",
        envelope=output,
        envelope_path=RESULT_PATH,
        envelope_type=type(output),
        files={RESULT_PATH: canonical_json_bytes(output)},
    )
    out = artifact_input(manifest)
    marker = StageCheckpoint(
        stage=stage,
        output=out,
        upstream=upstream,
        inputs=sorted_unique_inputs(upstream, out),
        created_at=saved.created_at,
        code_revision=saved.code_revision,
    )
    _, completed = store.artifacts.write_or_replay(
        artifact_id=checkpoint_id(stage, key),
        artifact_type=CHECKPOINT_TYPE,
        envelope=marker,
        envelope_path=CHECKPOINT_PATH,
        envelope_type=StageCheckpoint,
        files={CHECKPOINT_PATH: canonical_json_bytes(marker)},
    )
    reference = artifact_input(completed)
    load_result(store, reference, stage, type(output))
    return reference


def write_private_bundle(path: Path, payload: bytes) -> None:
    """Publish private bundle bytes atomically without replacing a different file."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            staging = Path(temporary.name)
            try:
                temporary.write(payload)
                temporary.flush()
                os.fsync(temporary.fileno())
                temporary.close()
                try:
                    os.link(staging, path)
                except FileExistsError:
                    if path.is_symlink() or not path.is_file() or path.read_bytes() != payload:
                        raise ValueError("bundle destination exists, choose a new file") from None
            finally:
                staging.unlink(missing_ok=True)
        fsync_directory_best_effort(path.parent)
    except OSError as exc:
        raise ValueError("cannot write private bundle, check permissions and disk space") from exc
