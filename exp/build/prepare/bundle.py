"""Private transfer of a single preparation without copying shared workspace databases."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from pydantic import Field

from exp.build.base.checkpoints import CHECKPOINT_PATH, CHECKPOINT_TYPE, load_checkpoint
from exp.build.base.contracts import BuildStage, StageCheckpoint
from exp.build.prepare.contracts import PreparedCorpus, PrepareReport
from exp.build.prepare.evidence_records import PreparedEvidence
from exp.build.prepare.service import (
    OUTPUT_PATH,
    OUTPUT_TYPE,
    REPORT_PATH,
    checkpoint_id,
    load_prepared_corpus,
    verify_payload,
)
from exp.common.core.artifacts import (
    ArtifactEnvelope,
    ArtifactInput,
    ContractModel,
    assert_secret_free,
    canonical_json_bytes,
    envelope_matches_manifest,
)
from exp.common.core.files import fsync_directory_best_effort
from exp.common.project import ProjectConfig, ProjectStore, artifact_input
from exp.common.project.manifests import ArtifactManifest, file_digest
from exp.common.traces.sqlite import SQLiteTraceStore, TraceImportEvidence
from exp.common.traces.sqlite_import import prepare_import
from exp.common.traces.sqlite_schema import trace_database_path


class PrepareBundle(ContractModel):
    """A closed collection of two artifacts and their single authorized import.

    Attributes:
        schema_version: Transfer format revision.
        checkpoint: Completion marker including the exact output reference.
        marker: Manifest of the completion marker.
        output: Prepared corpus header.
        manifest: Output manifest, including every mapping and evidence digest.
        files: UTF-8 artifact payloads other than the prepared corpus header.
        imported: Only the canonical import selected by this checkpoint.
        reference: Origin checkpoint identity for restore verification.
    """

    schema_version: Literal[1]
    checkpoint: StageCheckpoint
    marker: ArtifactManifest
    output: PreparedCorpus
    manifest: ArtifactManifest
    files: dict[str, str] = Field(repr=False)
    imported: TraceImportEvidence = Field(repr=False)
    reference: ArtifactInput

    def output_files(self) -> dict[str, bytes]:
        """Restore the exact canonical bytes, keeping payloads out of the filesystem."""
        return {
            **{name: value.encode() for name, value in self.files.items()},
            OUTPUT_PATH: canonical_json_bytes(self.output),
        }

    def marker_files(self) -> dict[str, bytes]:
        """Serialize the completion receipt reproducibly."""
        return {CHECKPOINT_PATH: canonical_json_bytes(self.checkpoint)}

    def verify(self) -> PreparedEvidence:
        """Verify the complete chain before opening any destination for writing."""
        verify_manifest(self.marker, self.checkpoint, CHECKPOINT_TYPE, self.marker_files())
        verify_manifest(self.manifest, self.output, OUTPUT_TYPE, self.output_files())
        if (
            self.checkpoint.stage != BuildStage.PREPARE
            or self.checkpoint.output != artifact_input(self.manifest)
            or self.reference != artifact_input(self.marker)
            or self.reference.artifact_id != checkpoint_id(self.manifest.artifact_id)
            or self.checkpoint.source != self.output.source
            or self.checkpoint.code_revision != self.output.code_revision
        ):
            raise ValueError("invalid prepare checkpoint binding")
        with prepare_import(
            self.imported.source_format,
            self.imported.source,
            self.imported.traces,
            self.imported.metadata,
        ) as staged:
            if staged.import_id != self.imported.import_id:
                raise ValueError("canonical import changed")
        return verify_payload(
            self.manifest.artifact_id,
            self.output,
            {key: value.encode() for key, value in self.files.items()},
            self.imported,
        )


def verify_manifest(
    manifest: ArtifactManifest, envelope: ArtifactEnvelope, kind: str, files: dict[str, bytes]
) -> None:
    """Verify artifact type, exact file set, byte digests and envelope identity."""
    if (
        manifest.artifact_type != kind
        or not envelope_matches_manifest(envelope, manifest)
        or manifest.files != tuple(file_digest(k, v) for k, v in sorted(files.items()))
    ):
        raise ValueError("artifact manifest mismatch")
    assert_secret_free(manifest)


def write_prepare_bundle(store: ProjectStore, reference: ArtifactInput, path: Path) -> None:
    """Write the selected private result to a new file with owner-only permissions.

    Args:
        store: Source project holding the checkpoint and sanitized trace import.
        reference: Exact checkpoint returned by preparation.
        path: Destination file. An identical export is idempotent.

    Raises:
        ValueError: The destination already holds different data or publication fails.
    """
    bundle = prepare_snapshot(store, reference)
    bundle.verify()
    write_private_bundle(path, canonical_json_bytes(bundle))


def prepare_snapshot(store: ProjectStore, reference: ArtifactInput) -> PrepareBundle:
    """Collect an exact preparation dependency for transfer without opening a destination."""
    output = load_prepared_corpus(store, reference)
    checkpoint = load_checkpoint(store.artifacts, reference, stage=BuildStage.PREPARE)
    manifest = store.artifacts.read(checkpoint.output.artifact_id).manifest
    return PrepareBundle(
        schema_version=1,
        checkpoint=checkpoint,
        marker=store.artifacts.read(reference.artifact_id).manifest,
        output=output,
        manifest=manifest,
        reference=reference,
        files={
            item.path: store.artifacts.read_bytes(manifest.artifact_id, item.path).decode()
            for item in manifest.files
            if item.path != OUTPUT_PATH
        },
        imported=SQLiteTraceStore(trace_database_path(store.paths.root)).read_import(
            output.import_id
        ),
    )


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


def _read(path: Path, expected: ArtifactInput | None) -> PrepareBundle:
    """Reject untrusted paths, malformed contents and altered dependencies without echoing them."""
    try:
        data = PrepareBundle.model_validate_json(path.read_bytes())
        data.verify()
        if expected is not None and expected != data.reference:
            raise ValueError("unexpected reference")
    except (ValueError, OSError):
        raise ValueError(
            "Cannot verify prepare bundle. Use an intact export from a trusted source."
        ) from None
    return data


def inspect_prepare_bundle(
    path: Path, *, expected: ArtifactInput | None = None
) -> tuple[ArtifactInput, PrepareReport]:
    """Read and verify one portable checkpoint without initializing a destination."""
    data = _read(path, expected)
    return data.reference, PrepareReport.model_validate_json(data.files[REPORT_PATH])


def restore_prepare_bundle(
    store: ProjectStore, path: Path, *, expected: ArtifactInput | None = None
) -> ArtifactInput:
    """Restore a verified private bundle with the original checkpoint identity.

    Args:
        store: Destination project, initialized only after verification.
        path: Bundle previously exported from a trusted workspace.
        expected: Optional independently obtained checkpoint pin.

    Returns:
        Exact restored prepare checkpoint for later consumption.

    Raises:
        ValueError: An input digest or existing immutable artifact disagrees.
    """
    return restore_prepare_snapshot(store, _read(path, expected))


def preflight_manifests(store: ProjectStore, *manifests: ArtifactManifest) -> None:
    """Fail before publishing dependencies if any immutable destination conflicts."""
    for manifest in manifests:
        if (
            store.artifacts.exists(manifest.artifact_id)
            and store.artifacts.read(manifest.artifact_id).manifest != manifest
        ):
            raise ValueError(
                "different artifact already exists, restore bundle in a fresh workspace"
            )


def restore_prepare_snapshot(store: ProjectStore, data: PrepareBundle) -> ArtifactInput:
    """Install a preparation dependency with exact immutable bindings after verification."""
    data.verify()
    preflight_manifests(store, data.manifest, data.marker)
    if store.exists():
        store.load_project()
    else:
        store.initialize(ProjectConfig(project_id=store.paths.project_id))
    source = data.imported
    receipt = SQLiteTraceStore(trace_database_path(store.paths.root)).write_import(
        store.paths.project_id,
        source_format=source.source_format,
        source=source.source,
        traces=source.traces,
        metadata=source.metadata,
    )
    if receipt.import_id != source.import_id:
        raise ValueError("restored import differs from bundle, verify the source")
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
    load_prepared_corpus(store, data.reference)
    return data.reference
