"""Publish and load analysis evidence with exact preparation and report lineage."""

from pydantic import ValidationError

from exp.build.analyze.contracts import Analysis, AnalyzedCorpus
from exp.build.analyze.inventory import Corpus
from exp.build.analyze.output import AnalysisSnapshot
from exp.build.analyze.verify import verify_analysis
from exp.build.base.checkpoints import CHECKPOINT_PATH, CHECKPOINT_TYPE, load_checkpoint
from exp.build.base.contracts import BuildStage, StageCheckpoint
from exp.build.prepare.evidence_records import PreparedEvidence
from exp.build.prepare.service import load_prepared_evidence
from exp.common.core.artifacts import (
    ArtifactInput,
    canonical_json_bytes,
    envelope_matches_manifest,
    sorted_unique_inputs,
    stable_id,
)
from exp.common.project import ProjectStore, artifact_input

OUTPUT_TYPE = "analyzed-corpus"
ANALYSIS_PATH = "analysis.json"
REPORT_PATH = "report.json"


def checkpoint_id(output_id: str) -> str:
    """Derive the completion marker for one immutable analysis operation."""
    return stable_id("analyze-checkpoint", output_id)


def completed_reference(store: ProjectStore, operation: str) -> ArtifactInput | None:
    """Resolve the exact operation marker without consulting the most recent result."""
    key = checkpoint_id(stable_id("analyzed", operation))
    if not store.artifacts.exists(key):
        return None
    return artifact_input(store.artifacts.read(key).manifest)


def read_analysis(
    store: ProjectStore, reference: ArtifactInput, upstream: ArtifactInput, corpus: Corpus
) -> AnalyzedCorpus:
    """Verify a handoff using the already resolved evidence of the exact predecessor."""
    marker = load_checkpoint(store.artifacts, reference, stage=BuildStage.ANALYZE)
    return _read_marked_output(store, reference, marker, upstream, corpus)


def _read_marked_output(
    store: ProjectStore,
    reference: ArtifactInput,
    marker: StageCheckpoint,
    upstream: ArtifactInput,
    corpus: Corpus,
) -> AnalyzedCorpus:
    """Bind an already verified marker to the evidence used to read its output."""
    key = marker.output.artifact_id
    if (
        marker.upstream != upstream
        or marker.source is not None
        or reference.artifact_id != checkpoint_id(key)
    ):
        raise ValueError(
            "Analysis checkpoint lineage changed. Restore the exact preparation and analysis."
        )
    result = read_output(store, marker.output, upstream, corpus)
    if marker.code_revision != result.code_revision or marker.created_at != result.created_at:
        raise ValueError("Analysis marker changed. Restore verified evidence.")
    return result


def read_output(
    store: ProjectStore, reference: ArtifactInput, upstream: ArtifactInput, corpus: Corpus
) -> AnalyzedCorpus:
    """Verify a saved result independently of its final completion marker."""
    key = reference.artifact_id
    stored = store.artifacts.read(key)
    manifest = stored.manifest
    if (
        reference != artifact_input(manifest)
        or manifest.artifact_type != OUTPUT_TYPE
        or {f.path for f in manifest.files} != {ANALYSIS_PATH, REPORT_PATH}
    ):
        raise ValueError("Analysis output manifest changed. Restore verified evidence.")
    body = stored.payloads[ANALYSIS_PATH]
    try:
        result = AnalyzedCorpus.model_validate_json(body)
    except ValidationError:
        raise ValueError(
            "Invalid Analyze evidence or vocabulary. Rebuild from the Prepare checkpoint."
        ) from None
    if (
        result.binding.upstream != upstream
        or not envelope_matches_manifest(result, manifest)
        or stable_id("analyzed", result.report.operation_id) != key
        or body != canonical_json_bytes(result)
        or stored.payloads[REPORT_PATH] != canonical_json_bytes(result.report)
    ):
        raise ValueError(
            "Analysis output differs from its report or marker. Restore verified evidence."
        )
    del body, stored
    verify_analysis(result, corpus)
    return result


def _load_verified(
    store: ProjectStore, reference: ArtifactInput
) -> tuple[AnalyzedCorpus, PreparedEvidence]:
    """Verify the selected checkpoint against one materialization of its exact evidence."""
    marker = load_checkpoint(store.artifacts, reference, stage=BuildStage.ANALYZE)
    if marker.upstream is None:
        raise ValueError("Missing prepare checkpoint. Restore an intact analysis bundle.")
    evidence = load_prepared_evidence(store, marker.upstream)
    output = _read_marked_output(store, reference, marker, marker.upstream, Corpus(evidence))
    return output, evidence


def load_analyzed_corpus(store: ProjectStore, reference: ArtifactInput) -> AnalyzedCorpus:
    """Verify the complete checkpoint chain and return the persisted analysis for inspection.

    Args:
        store: Authorized project containing both stages and the sanitized import.
        reference: Exact analysis checkpoint returned by execution or restore.

    Returns:
        Verified analysis and coverage with source-scoped membership references.

    Raises:
        ValueError: The saved analysis or its preparation is missing or inconsistent.
    """
    return _load_verified(store, reference)[0]


def load_analysis(store: ProjectStore, reference: ArtifactInput) -> Analysis:
    """Open approved families for consumption without model calls or durable writes.

    Args:
        store: Authorized project containing the completed analysis or restored bundle.
        reference: Exact analysis checkpoint returned by execution or restore.

    Returns:
        An in-memory reader bound to one verified snapshot. It requires no open store.

    Raises:
        ValueError: The checkpoint or its dependencies are missing or inconsistent.
    """
    corpus, evidence = _load_verified(store, reference)
    return AnalysisSnapshot(
        reference,
        corpus.result,
        evidence,
        corpus.binding.state_vocabulary,
        corpus.binding.error_vocabulary,
    )


def publish_analysis(store: ProjectStore, output: AnalyzedCorpus) -> ArtifactInput:
    """Read back the dependency and verified payload before writing the completion marker."""
    upstream = output.binding.upstream
    corpus = Corpus(load_prepared_evidence(store, upstream))
    verify_analysis(output, corpus)
    key = stable_id("analyzed", output.report.operation_id)
    files = {
        ANALYSIS_PATH: canonical_json_bytes(output),
        REPORT_PATH: canonical_json_bytes(output.report),
    }
    saved, manifest = store.artifacts.write_or_replay(
        artifact_id=key,
        artifact_type=OUTPUT_TYPE,
        envelope=output,
        envelope_path=ANALYSIS_PATH,
        envelope_type=AnalyzedCorpus,
        files=files,
    )
    del files
    out_ref = artifact_input(manifest)
    checkpoint = StageCheckpoint(
        stage=BuildStage.ANALYZE,
        output=out_ref,
        upstream=upstream,
        inputs=sorted_unique_inputs(out_ref, upstream),
        created_at=saved.created_at,
        code_revision=saved.code_revision,
    )
    _, marker = store.artifacts.write_or_replay(
        artifact_id=checkpoint_id(key),
        artifact_type=CHECKPOINT_TYPE,
        envelope=checkpoint,
        envelope_path=CHECKPOINT_PATH,
        envelope_type=StageCheckpoint,
        files={CHECKPOINT_PATH: canonical_json_bytes(checkpoint)},
    )
    ref = artifact_input(marker)
    read_analysis(store, ref, upstream, corpus)
    return ref
