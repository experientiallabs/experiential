"""Provider-free preparation and verification of one immutable evidence collection.

Use PrepareInput with one primary export and any additional labeled sources.
Preview with plan_prepare, then pass the returned preview to execute_prepare.
The returned checkpoint pins both the canonical import and the request index.
"""

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import ClassVar

from exp.build.base.checkpoints import CHECKPOINT_PATH, CHECKPOINT_TYPE, load_checkpoint
from exp.build.base.contracts import BuildStage, StageCheckpoint, StagePlan
from exp.build.prepare.collection import Collection, prepare_collection, trace_digest
from exp.build.prepare.contracts import (
    PreparedCorpus,
    PrepareInput,
    PreparePlan,
    PreparePreview,
    PrepareReport,
)
from exp.build.prepare.evidence_records import EvidenceSource, PreparedEvidence
from exp.common.core.artifacts import (
    ArtifactInput,
    assert_secret_free,
    canonical_json_bytes,
    envelope_matches_manifest,
    sha256_bytes,
    stable_id,
)
from exp.common.project import ProjectConfig, ProjectStore, artifact_input
from exp.common.release_revision import installed_execution_revision
from exp.common.traces.ingest.preparation import PREPARATION_POLICY
from exp.common.traces.sqlite import SQLiteTraceStore, TraceImportEvidence
from exp.common.traces.sqlite_import import prepare_import
from exp.common.traces.sqlite_schema import trace_database_path

OUTPUT_TYPE = "prepared-corpus"
OUTPUT_PATH = "prepared.json"
REPORT_PATH = "report.json"
RECORDS_PATH = "source-records.jsonl"
TRACES_PATH = "trace-map.jsonl"
EVIDENCE_PATH = "evidence.json"
_TRANSFORMATIONS = (
    "Normalize declared sources independently and preserve their record mappings.",
    "Remove only exact transport duplicates with declared identity within each export.",
    "Retain failed and unanswered requests and recorded tool interactions.",
    "Redact credentials and apply the selected corpus-wide redaction policy.",
    "Link conversations and exact inputs for leakage control without joining transcripts.",
)


@dataclass(frozen=True)
class _Prepared:
    """Private result of planning, discarded when the caller receives the preview.

    Attributes:
        collection: Sanitized import and verified source inventory.
        output_id: Identity fixed by all canonical bytes and the producer.
        output: Envelope absent when no evidence survived preparation.
        files: Domain files without the time-dependent output envelope.
    """

    collection: Collection
    output_id: str
    output: PreparedCorpus | None
    files: dict[str, bytes]


def _output_id(
    import_id: str, policy: str, revision: str, digest: str, files: dict[str, bytes]
) -> str:
    """Bind all canonical bytes while excluding the time of first publication."""
    return stable_id(
        "prepared",
        {
            "import_id": import_id,
            "policy": policy,
            "code_revision": revision,
            "corpus": digest,
            "files": {path: sha256_bytes(payload) for path, payload in files.items()},
        },
    )


def _prepare(inputs: PrepareInput) -> _Prepared:
    """Compute the exact source, import and artifact identities before any durable write."""
    data = prepare_collection(inputs, policy=PREPARATION_POLICY, transformations=_TRANSFORMATIONS)
    report = data.report
    files = {
        REPORT_PATH: canonical_json_bytes(report),
        RECORDS_PATH: data.records,
        TRACES_PATH: data.mapping,
        EVIDENCE_PATH: canonical_json_bytes(data.evidence),
    }
    revision = installed_execution_revision()
    digest = trace_digest(data.traces)
    with prepare_import(report.source_format, data.source, data.traces, data.metadata) as imported:
        output_id = _output_id(imported.import_id, PREPARATION_POLICY, revision, digest, files)
        output = None
        if data.traces:
            output = PreparedCorpus(
                created_at=datetime.now(UTC),
                code_revision=revision,
                source=data.source,
                policy=PREPARATION_POLICY,
                source_format=report.source_format,
                import_id=imported.import_id,
                corpus_sha256=digest,
                report_sha256=sha256_bytes(files[REPORT_PATH]),
                records_sha256=sha256_bytes(data.records),
                traces_sha256=sha256_bytes(data.mapping),
                evidence_sha256=sha256_bytes(files[EVIDENCE_PATH]),
                trace_count=len(data.traces),
            )
        return _Prepared(data, output_id, output, files)


def plan_prepare(store: ProjectStore, inputs: PrepareInput) -> PreparePreview:
    """Parse locally and verify exact reuse without publishing artifacts or imports."""
    prepared = _prepare(inputs)
    size = sum(map(len, prepared.files.values())) + prepared.collection.report.canonical_bytes
    if prepared.output is not None:
        size += len(canonical_json_bytes(prepared.output))
    return PreparePreview(
        report=prepared.collection.report,
        output_id=prepared.output_id,
        checkpoint=_existing(store, prepared),
        expected_saved_bytes=size,
    )


def execute_prepare(
    store: ProjectStore, inputs: PrepareInput, preview: PreparePreview
) -> ArtifactInput:
    """Recompute the preview, then publish import, artifact and completion marker in order.

    Unfinished writes do not constitute a checkpoint. A retry verifies and
    adopts any matching evidence that was already committed.
    """
    prepared = _prepare(inputs)
    if prepared.output_id != preview.output_id:
        raise ValueError(
            "prepare source or policy changed after preview; inspect a new dry run and retry"
        )
    if prepared.output is None:
        raise ValueError(
            "prepare has no accepted traces; fix the reported exclusions and export again"
        )
    if (reference := _existing(store, prepared)) is not None:
        return reference
    try:
        return _publish(store, prepared)
    except OSError as exc:
        raise ValueError(
            "Cannot stage trace import or publish evidence. Check disk space and retry."
        ) from exc


def _publish(store: ProjectStore, prepared: _Prepared) -> ArtifactInput:
    """Publish only a complete and rechecked inventory, writing the checkpoint last."""
    assert prepared.output is not None
    if store.exists():
        store.load_project()
    else:
        store.initialize(ProjectConfig(project_id=store.paths.project_id))
    data = prepared.collection
    imports = SQLiteTraceStore(trace_database_path(store.paths.root))
    receipt = imports.write_import(
        store.paths.project_id,
        source_format=data.report.source_format,
        source=data.source,
        traces=data.traces,
        metadata=data.metadata,
    )
    if receipt.import_id != prepared.output.import_id:
        raise ValueError("prepared import identity changed; inspect source and retry preparation")
    imported = imports.read_import(receipt.import_id)
    verify_payload(prepared.output_id, prepared.output, prepared.files, imported)
    output, manifest = store.artifacts.write_or_replay(
        artifact_id=prepared.output_id,
        artifact_type=OUTPUT_TYPE,
        envelope=prepared.output,
        envelope_path=OUTPUT_PATH,
        envelope_type=PreparedCorpus,
        files={**prepared.files, OUTPUT_PATH: canonical_json_bytes(prepared.output)},
    )
    output_ref = artifact_input(manifest)
    checkpoint = StageCheckpoint(
        stage=BuildStage.PREPARE,
        output=output_ref,
        inputs=(output_ref,),
        created_at=output.created_at,
        code_revision=output.code_revision,
        source=output.source,
    )
    _, checkpoint_manifest = store.artifacts.write_or_replay(
        artifact_id=checkpoint_id(prepared.output_id),
        artifact_type=CHECKPOINT_TYPE,
        envelope=checkpoint,
        envelope_path=CHECKPOINT_PATH,
        envelope_type=StageCheckpoint,
        files={CHECKPOINT_PATH: canonical_json_bytes(checkpoint)},
    )
    reference = artifact_input(checkpoint_manifest)
    load_prepared_corpus(store, reference)
    return reference


def _verify_import(
    output: PreparedCorpus,
    report: PrepareReport,
    imported: TraceImportEvidence,
    evidence: PreparedEvidence,
) -> None:
    """Require normalized bytes, source scopes and request evidence to describe one input."""
    if (
        imported.source_format != output.source_format
        or imported.source != output.source
        or imported.import_id != output.import_id
        or imported.metadata.get("preparation_policy") != output.policy
        or imported.metadata.get("schema_version") != 1
        or len(imported.traces) != output.trace_count
        or trace_digest(imported.traces) != output.corpus_sha256
    ):
        raise ValueError("prepared import differs from its checkpoint; restore verified evidence")
    if (
        output.source is None
        or report.policy != output.policy
        or report.source_format != output.source_format
        or report.source_sha256 != output.source.sha256
        or report.accepted_traces != output.trace_count
        or report.accepted_spans != sum(len(t.spans) for t in imported.traces)
        or report.canonical_bytes != sum(len(canonical_json_bytes(t)) + 1 for t in imported.traces)
        or report.exclusion_diagnostics != len(report.issues)
        or [
            issue.model_dump(mode="json", exclude={"source_id", "reason"})
            for issue in report.issues
        ]
        != imported.metadata.get("issues")
        or report.redaction.model_dump(mode="json") != imported.metadata.get("redaction")
        or [s.model_dump(mode="json") for s in report.sources] != imported.metadata.get("sources")
        or report.counts != evidence.counts
    ):
        raise ValueError(
            "prepare report differs from the canonical import; restore verified evidence"
        )
    offset = 0
    segments = []
    for source in report.sources:
        stop = offset + source.accepted_traces
        traces = imported.traces[offset:stop]
        if any(t.source.identity.sha256 != source.source_sha256 for t in traces):
            raise ValueError("prepare source membership changed; restore verified evidence")
        segments.append(
            EvidenceSource(source_id=source.source_id, namespace=source.namespace, traces=traces)
        )
        offset = stop
    if offset != len(imported.traces):
        raise ValueError("prepare report differs from trace membership; restore verified evidence")
    evidence.verify_sources(segments)


def verify_payload(
    output_id: str, output: PreparedCorpus, files: dict[str, bytes], imported: TraceImportEvidence
) -> PreparedEvidence:
    """Check a complete saved handoff or transferred copy before consuming any records."""
    digests = {
        REPORT_PATH: output.report_sha256,
        RECORDS_PATH: output.records_sha256,
        TRACES_PATH: output.traces_sha256,
        EVIDENCE_PATH: output.evidence_sha256,
    }
    if (
        output.policy != PREPARATION_POLICY
        or output.inputs
        or set(files) != set(digests)
        or any(sha256_bytes(files[key]) != digest for key, digest in digests.items())
        or output_id
        != _output_id(
            output.import_id, output.policy, output.code_revision, output.corpus_sha256, files
        )
    ):
        raise ValueError("prepare policy, mapping or report differs; restore verified evidence")
    report = PrepareReport.model_validate_json(files[REPORT_PATH])
    evidence = PreparedEvidence.model_validate_json(files[EVIDENCE_PATH])
    assert_secret_free(imported)
    assert_secret_free(report)
    assert_secret_free(evidence)
    _verify_import(output, report, imported, evidence)
    return evidence


def load_preparation(
    store: ProjectStore, reference: ArtifactInput
) -> tuple[PreparedCorpus, PreparedEvidence]:
    """Load one exact, complete handoff and verify its project-scoped dependencies.

    Args:
        store: Project receiving the evidence.
        reference: Exact checkpoint identity returned by execution or restoration.

    Returns:
        The verified prepared corpus and its materializable request evidence.
    """
    checkpoint = load_checkpoint(store.artifacts, reference, stage=BuildStage.PREPARE)
    identifier = checkpoint.output.artifact_id
    manifest = store.artifacts.read(identifier).manifest
    if manifest.artifact_type != OUTPUT_TYPE:
        raise ValueError("input is not a prepared corpus; select a prepare result")
    output = PreparedCorpus.model_validate_json(store.artifacts.read_bytes(identifier, OUTPUT_PATH))
    if (
        not envelope_matches_manifest(output, manifest)
        or output.policy != PREPARATION_POLICY
        or reference.artifact_id != checkpoint_id(identifier)
        or checkpoint.source != output.source
        or checkpoint.code_revision != output.code_revision
    ):
        raise ValueError("prepare policy or provenance differs; restore verified evidence")
    imports = SQLiteTraceStore(trace_database_path(store.paths.root))
    if output.import_id not in imports.list_imports(store.paths.project_id):
        raise ValueError(
            "prepared import is not associated with this project; restore verified evidence"
        )
    imported = imports.read_import(output.import_id)
    files = {
        item.path: store.artifacts.read_bytes(identifier, item.path)
        for item in manifest.files
        if item.path != OUTPUT_PATH
    }
    return output, verify_payload(identifier, output, files, imported)


def load_prepared_corpus(store: ProjectStore, reference: ArtifactInput) -> PreparedCorpus:
    """Verify the canonical import and its complete request graph before returning metadata."""
    return load_preparation(store, reference)[0]


def load_prepared_evidence(store: ProjectStore, reference: ArtifactInput) -> PreparedEvidence:
    """Resolve an exact verified checkpoint to inspect requests and materialize model inputs."""
    return load_preparation(store, reference)[1]


def _existing(store: ProjectStore, prepared: _Prepared) -> ArtifactInput | None:
    """Verify a completed result against the newly parsed snapshot without any writes."""
    identifier = checkpoint_id(prepared.output_id)
    if prepared.output is None or not store.artifacts.exists(identifier):
        return None
    reference = artifact_input(store.artifacts.read(identifier).manifest)
    output = load_prepared_corpus(store, reference)
    if output != prepared.output.model_copy(update={"created_at": output.created_at}):
        raise ValueError("prepare result differs from exact replay; restore verified evidence")
    return reference


def checkpoint_id(output_id: str) -> str:
    """Derive the completed prepare marker from the exact output identity."""
    return stable_id("prepare-checkpoint", output_id)


@dataclass(frozen=True)
class PrepareStage:
    """Executable provider-free preparation stage with explicit file selection.

    Attributes:
        prepare_input: Explicit source file and format; absence is an actionable blocker.
    """

    name: ClassVar[BuildStage] = BuildStage.PREPARE
    purpose: ClassVar[str] = "Clean and normalize traces"
    prepare_input: PrepareInput | None = None

    def plan(
        self,
        store: ProjectStore,
        *,
        input_checkpoint: ArtifactInput | None = None,
        predecessor_scheduled: bool = False,
    ) -> StagePlan:
        """Parse locally and report preparation counts, exclusions, cost and verified reuse."""
        if self.prepare_input is None:
            return StagePlan(
                stage=self.name,
                purpose=self.purpose,
                prerequisite=None,
                estimated_cost_usd=0.0,
                blockers=(
                    "prepare requires --traces FILE and --source FORMAT; "
                    "use exp build prepare --help",
                ),
            )
        preview = plan_prepare(store, self.prepare_input)
        return PreparePlan(
            purpose=self.purpose,
            prerequisite=None,
            estimated_cost_usd=0.0,
            preview=preview,
            blockers=()
            if preview.report.accepted_traces
            else ("prepare has no accepted traces; fix the reported exclusions and export again",),
        )

    def execute(self, store: ProjectStore, plan: StagePlan) -> ArtifactInput:
        """Publish only the exact locally previewed and sanitized evidence."""
        if self.prepare_input is None or not isinstance(plan, PreparePlan):
            raise ValueError(
                "prepare requires explicit parsed source inputs; preview the source first"
            )
        return execute_prepare(store, self.prepare_input, plan.preview)
