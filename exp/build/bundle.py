"""Transfer a private downstream checkpoint with only its exact predecessor chain."""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import Field

from exp.build.analyze.bundle import AnalysisBundle, analysis_snapshot, restore_analysis_snapshot
from exp.build.base.checkpoints import CHECKPOINT_PATH, CHECKPOINT_TYPE, load_checkpoint
from exp.build.base.contracts import BuildStage, StageCheckpoint
from exp.build.base.publication import RESULT_PATH, checkpoint_id, load_result, write_private_bundle
from exp.build.export.contracts import HarborDataset
from exp.build.export.service import load_export
from exp.build.ground.contracts import EnvironmentSet
from exp.build.ground.service import load_grounding
from exp.build.prepare.bundle import preflight_manifests, verify_manifest
from exp.build.sample.contracts import SampleResult
from exp.build.sample.service import load_candidates
from exp.common.core.artifacts import ArtifactInput, ContractModel, canonical_json_bytes
from exp.common.project import ProjectStore, artifact_input
from exp.common.project.manifests import ArtifactManifest

type Result = EnvironmentSet | SampleResult | HarborDataset
_MODELS: dict[BuildStage, type[Result]] = {
    BuildStage.GROUND: EnvironmentSet,
    BuildStage.SAMPLE: SampleResult,
    BuildStage.EXPORT: HarborDataset,
}


class _StageData(ContractModel):
    """One immutable pair of output and completion marker.

    Attributes:
        result: The exact typed stage payload.
        manifest: The payload's artifact manifest.
        checkpoint: Its completed handoff.
        marker: Manifest of the completion marker.
    """

    result: Result = Field(repr=False)
    manifest: ArtifactManifest
    checkpoint: StageCheckpoint
    marker: ArtifactManifest

    def verify(self, stage: BuildStage, previous: ArtifactInput) -> ArtifactInput:
        """Verify the exact bytes, identities, type and predecessor without publishing."""
        marker = self.checkpoint
        if (
            marker.upstream != previous
            or marker.stage != stage
            or not isinstance(self.result, _MODELS[stage])
            or marker.output != artifact_input(self.manifest)
            or self.result.inputs != (previous,)
            or self.result.source is not None
            or marker.source is not None
            or self.marker.artifact_id != checkpoint_id(stage, self.manifest.artifact_id)
            or marker.code_revision != self.result.code_revision
            or marker.created_at != self.result.created_at
        ):
            raise ValueError("Bundle lineage changed. Restore an intact transfer.")
        verify_manifest(
            self.manifest,
            self.result,
            f"build-{stage.value}-result",
            {RESULT_PATH: canonical_json_bytes(self.result)},
        )
        verify_manifest(
            self.marker, marker, CHECKPOINT_TYPE, {CHECKPOINT_PATH: canonical_json_bytes(marker)}
        )
        return artifact_input(self.marker)


class _Transfer(ContractModel):
    """Portable private collection in dependency order.

    Attributes:
        schema_version: Fixed transfer schema.
        analysis: Root dependency including the prepared import.
        entries: Ordered stage outputs ending at the exported stage.
        reference: Final checkpoint digest.
    """

    schema_version: Literal[1]
    analysis: AnalysisBundle = Field(repr=False)
    entries: tuple[_StageData, ...] = Field(min_length=1, max_length=3, repr=False)
    reference: ArtifactInput

    def verify(self, stage: BuildStage) -> None:
        """Verify every lineage edge and require exactly the requested stage."""
        self.analysis.verify()
        prior = self.analysis.reference
        for expected, data in zip(_MODELS, self.entries, strict=False):
            prior = data.verify(expected, prior)
        if prior != self.reference or self.entries[-1].checkpoint.stage != stage:
            raise ValueError("Requested stage differs. Choose the right stage bundle.")

    def restore(self, store: ProjectStore) -> None:
        """Preflight immutable collisions before publishing in dependency order."""
        for row in self.entries:
            preflight_manifests(store, row.manifest, row.marker)
        restore_analysis_snapshot(store, self.analysis)
        for row in self.entries:
            for manifest, envelope, name in (
                (row.manifest, row.result, RESULT_PATH),
                (row.marker, row.checkpoint, CHECKPOINT_PATH),
            ):
                store.artifacts.write_or_verify_exact(
                    artifact_id=manifest.artifact_id,
                    artifact_type=manifest.artifact_type,
                    envelope=envelope,
                    files={name: canonical_json_bytes(envelope)},
                )
        _check_reader(store, self.entries[-1].checkpoint.stage, self.reference)


def _check_reader(store: ProjectStore, stage: BuildStage, ref: ArtifactInput) -> None:
    """Validate domain semantics through the stage's own reader."""
    if stage == BuildStage.EXPORT:
        load_export(store, ref)
    elif stage == BuildStage.SAMPLE:
        load_candidates(store, ref)
    elif stage == BuildStage.GROUND:
        load_grounding(store, ref)
    else:
        raise ValueError("Choose ground, sample or export for a downstream transfer.")


def write_build_bundle(
    store: ProjectStore, stage: BuildStage, reference: ArtifactInput, path: Path
) -> None:
    """Collect a downstream checkpoint without copying unrelated project files.

    Args:
        store: Authorized project.
        stage: Last stage to include.
        reference: Exact completed checkpoint.
        path: Private file to publish without overwriting other data.

    Raises:
        ValueError: Missing or inconsistent dependencies or destination conflict.
    """
    _check_reader(store, stage, reference)
    current = reference
    chain = []
    for key in reversed(tuple(_MODELS)[: tuple(_MODELS).index(stage) + 1]):
        marker = load_checkpoint(store.artifacts, current, stage=key)
        result = load_result(store, current, key, _MODELS[key])
        chain.append(
            _StageData(
                result=result,
                checkpoint=marker,
                manifest=store.artifacts.read(marker.output.artifact_id).manifest,
                marker=store.artifacts.read(current.artifact_id).manifest,
            )
        )
        if marker.upstream is None:
            raise ValueError("Missing predecessor. Restore the full dependency chain.")
        current = marker.upstream
    data = _Transfer(
        schema_version=1,
        reference=reference,
        analysis=analysis_snapshot(store, current),
        entries=tuple(reversed(chain)),
    )
    data.verify(stage)
    write_private_bundle(path, canonical_json_bytes(data))


def read_build_bundle(
    path: Path,
    stage: BuildStage,
    *,
    destination: ProjectStore | None = None,
    expected: ArtifactInput | None = None,
) -> ArtifactInput:
    """Validate the transfer in isolation and optionally restore the verified graph.

    Args:
        path: Private transfer from a trusted origin.
        stage: Expected final stage.
        destination: Project to populate, omitted for dry runs.
        expected: Optional independent pin for the final marker.

    Returns:
        The verified final reference, usable after restore.

    Raises:
        ValueError: Missing or corrupt inputs, wrong scope or destination conflicts.
    """
    try:
        data = _Transfer.model_validate_json(path.read_bytes())
        if expected is not None and expected != data.reference:
            raise ValueError("Checkpoint digest differs.")
        data.verify(stage)
        with TemporaryDirectory() as folder:
            data.restore(ProjectStore(Path(folder), "verify"))
    except (OSError, ValueError):
        raise ValueError(
            "Invalid build transfer. Check the stage, digest and bundle contents."
        ) from None
    if destination is not None:
        data.restore(destination)
    return data.reference
