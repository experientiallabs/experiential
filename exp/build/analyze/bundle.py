"""Private transfer of one analyzed corpus and its verified preparation dependency."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from exp.build.analyze.artifacts import (
    ANALYSIS_PATH,
    OUTPUT_TYPE,
    REPORT_PATH,
    checkpoint_id,
    load_analyzed_corpus,
)
from exp.build.analyze.contracts import AnalysisReport, AnalyzedCorpus
from exp.build.analyze.verify import verify_analysis
from exp.build.analyze.views import evidence_views
from exp.build.base.checkpoints import CHECKPOINT_PATH, CHECKPOINT_TYPE, load_checkpoint
from exp.build.base.contracts import BuildStage, StageCheckpoint
from exp.build.base.publication import write_private_bundle
from exp.build.prepare.bundle import (
    PrepareBundle,
    preflight_manifests,
    prepare_snapshot,
    restore_prepare_snapshot,
    verify_manifest,
)
from exp.common.core.artifacts import ArtifactInput, ContractModel, canonical_json_bytes, stable_id
from exp.common.project import ProjectStore, artifact_input
from exp.common.project.manifests import ArtifactManifest


class AnalysisBundle(ContractModel):
    """A single closed dependency chain without workspace settings or operation state.

    Attributes:
        schema_version: Transfer format revision.
        reference: Exact analysis checkpoint identity.
        marker: Completion marker manifest.
        checkpoint: Digest-bound link to the analysis and its preparation.
        manifest: Manifest of the analyzed corpus and coverage report.
        output: Analysis including the exact report used to regenerate the report file.
        prepared: Only the preparation named by this analysis.
    """

    schema_version: Literal[1]
    reference: ArtifactInput
    marker: ArtifactManifest
    checkpoint: StageCheckpoint
    manifest: ArtifactManifest
    output: AnalyzedCorpus = Field(repr=False)
    prepared: PrepareBundle = Field(repr=False)

    def marker_files(self) -> dict[str, bytes]:
        """Construct only the fixed stage checkpoint file."""
        return {CHECKPOINT_PATH: canonical_json_bytes(self.checkpoint)}

    def output_files(self) -> dict[str, bytes]:
        """Construct only the two files owned by the analysis stage."""
        return {
            ANALYSIS_PATH: canonical_json_bytes(self.output),
            REPORT_PATH: canonical_json_bytes(self.output.report),
        }

    def verify(self) -> None:
        """Check both stage manifests, canonical imports and all references in memory."""
        verify_manifest(self.marker, self.checkpoint, CHECKPOINT_TYPE, self.marker_files())
        verify_manifest(self.manifest, self.output, OUTPUT_TYPE, self.output_files())
        key = self.manifest.artifact_id
        if (
            self.reference != artifact_input(self.marker)
            or self.reference.artifact_id != checkpoint_id(key)
            or self.checkpoint.stage != BuildStage.ANALYZE
            or self.checkpoint.output != artifact_input(self.manifest)
            or self.checkpoint.upstream != self.prepared.reference
            or self.checkpoint.source is not None
            or self.checkpoint.code_revision != self.output.code_revision
            or self.checkpoint.created_at != self.output.created_at
            or self.output.binding.upstream != self.prepared.reference
            or key != stable_id("analyzed", self.output.report.operation_id)
        ):
            raise ValueError("Analysis checkpoint or preparation binding mismatch.")
        evidence = self.prepared.verify()
        verify_analysis(self.output, evidence_views(evidence))


def write_analyze_bundle(store: ProjectStore, reference: ArtifactInput, path: Path) -> None:
    """Export an exact analysis result and its preparation to an owner-only JSON file.

    Args:
        store: Project authorized to read the selected evidence.
        reference: Completed analysis checkpoint.
        path: New destination or a previously exported identical file.

    Raises:
        ValueError: Evidence is inconsistent or the destination cannot be published.
    """
    write_private_bundle(path, canonical_json_bytes(analysis_snapshot(store, reference)))


def analysis_snapshot(store: ProjectStore, reference: ArtifactInput) -> AnalysisBundle:
    """Collect the exact analysis subtree for private transfer."""
    output = load_analyzed_corpus(store, reference)
    checkpoint = load_checkpoint(store.artifacts, reference, stage=BuildStage.ANALYZE)
    data = AnalysisBundle(
        schema_version=1,
        reference=reference,
        marker=store.artifacts.read(reference.artifact_id).manifest,
        checkpoint=checkpoint,
        manifest=store.artifacts.read(checkpoint.output.artifact_id).manifest,
        output=output,
        prepared=prepare_snapshot(store, output.binding.upstream),
    )
    data.verify()
    return data


def _read(path: Path, expected: ArtifactInput | None) -> AnalysisBundle:
    """Check an independent reference when available and redact malformed bundle errors."""
    try:
        data = AnalysisBundle.model_validate_json(path.read_bytes())
        if expected is not None and expected != data.reference:
            raise ValueError("Unexpected checkpoint reference.")
        data.verify()
    except (OSError, ValueError):
        raise ValueError(
            "Cannot verify analysis bundle. Use an intact export from a trusted source."
        ) from None
    return data


def inspect_analyze_bundle(
    path: Path, *, expected: ArtifactInput | None = None
) -> tuple[ArtifactInput, AnalysisReport]:
    """Return a verified receipt with no model calls or destination writes."""
    data = _read(path, expected)
    return data.reference, data.output.report


def restore_analyze_bundle(
    store: ProjectStore, path: Path, *, expected: ArtifactInput | None = None
) -> ArtifactInput:
    """Restore a verified preparation and analysis in dependency order.

    Args:
        store: Destination project, initialized only after complete verification.
        path: Portable analysis export from a trusted origin.
        expected: Optional checkpoint pin from an independent trusted source.

    Returns:
        Exact source analysis reference, usable without the original workspace.

    Raises:
        ValueError: A digest, lineage check or immutable destination conflicts.
    """
    return restore_analysis_snapshot(store, _read(path, expected))


def restore_analysis_snapshot(store: ProjectStore, data: AnalysisBundle) -> ArtifactInput:
    """Restore one exact analysis snapshot after verifying all dependencies."""
    data.verify()
    preflight_manifests(store, data.manifest, data.marker)
    restore_prepare_snapshot(store, data.prepared)
    for manifest, envelope, files in (
        (data.manifest, data.output, data.output_files()),
        (data.marker, data.checkpoint, data.marker_files()),
    ):
        store.artifacts.write_or_verify_exact(
            artifact_id=manifest.artifact_id,
            artifact_type=manifest.artifact_type,
            envelope=envelope,
            files=files,
        )
    load_analyzed_corpus(store, data.reference)
    return data.reference
