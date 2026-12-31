"""Provider-free preparation and verification of one immutable evidence collection.

Select labeled exports, one scoped gateway snapshot or a saved project import.
Preview with plan_prepare, then pass the returned preview to execute_prepare.
The returned checkpoint pins both the canonical import and the request index.
"""

import hashlib
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import ClassVar

from exp.build.base.checkpoints import (
    CHECKPOINT_PATH,
    CHECKPOINT_TYPE,
    load_checkpoint,
    load_checkpoint_marker,
)
from exp.build.base.contracts import BuildStage, StageCheckpoint, StagePlan
from exp.build.prepare.collection import prepare_collection
from exp.build.prepare.contracts import (
    PreparationInput,
    PreparedCorpus,
    PrepareInput,
    PreparePlan,
    PreparePreview,
    PrepareReport,
)
from exp.build.prepare.evidence_io import decode_evidence, encode_evidence
from exp.build.prepare.evidence_records import EvidenceTrace, PreparedEvidence
from exp.build.prepare.redaction import RedactionPolicy
from exp.build.prepare.sources import resolve_source, source_digest
from exp.common.core.artifacts import (
    ArtifactInput,
    JsonObject,
    assert_secret_free,
    canonical_json_bytes,
    envelope_matches_manifest,
    sha256_bytes,
    stable_id,
)
from exp.common.project import ProjectConfig, ProjectPaths, ProjectStore, artifact_input
from exp.common.release_revision import installed_execution_revision
from exp.common.traces import Trace
from exp.common.traces.ingest.preparation import PREPARATION_POLICY
from exp.common.traces.sqlite import SQLiteTraceStore, TraceImportEvidence, TraceImportHeader
from exp.common.traces.sqlite_import import PreparedImport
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
    """Verified bytes and sanitized disk spool owned by one build execution.

    Attributes:
        report: Source membership and validation counts.
        staged: Bounded import batches, closed with the preparation workspace.
        metadata: Canonical provenance and exclusions.
        output_id: Identity fixed by all canonical bytes and the producer.
        output: Envelope absent when no evidence survived preparation.
        files: Domain files without the time-dependent output envelope.
    """

    report: PrepareReport
    staged: PreparedImport
    metadata: JsonObject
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


def _saved_import(
    store: ProjectStore, header: TraceImportHeader, redaction: RedactionPolicy | None
) -> PreparePreview:
    """Resolve a sanitized import only through its verified, pre-redaction evidence graph."""
    for key in store.artifacts.list_ids(artifact_type=CHECKPOINT_TYPE):
        if not key.startswith("prepare-checkpoint-"):
            continue
        marker = store.artifacts.read(key)
        if marker.manifest.source != header.source:
            continue
        reference = artifact_input(marker.manifest)
        checkpoint = load_checkpoint_marker(store.artifacts, reference, stage=BuildStage.PREPARE)
        identifier = checkpoint.output.artifact_id
        stored = store.artifacts.read(identifier)
        if stored.manifest.artifact_type != OUTPUT_TYPE or OUTPUT_PATH not in stored.payloads:
            raise ValueError("Invalid preparation output. Restore the verified checkpoint.")
        output = PreparedCorpus.model_validate_json(stored.payloads[OUTPUT_PATH])
        if output.import_id != header.import_id:
            continue
        load_prepared_corpus(store, reference)
        report = PrepareReport.model_validate_json(stored.payloads[REPORT_PATH])
        if redaction is not None and redaction != report.redaction:
            raise ValueError(
                "This import is already prepared with another redaction policy. "
                "Use its original settings or prepare the original source again."
            )
        return PreparePreview(
            report=report,
            output_id=identifier,
            checkpoint=reference,
            expected_saved_bytes=report.canonical_bytes
            + sum(f.size_bytes for f in stored.manifest.files),
        )
    raise ValueError(
        "This sanitized import needs its original Prepare checkpoint. "
        "Restore the preparation bundle or select the original source."
    )


def _prepare(
    store: ProjectStore, inputs: PreparationInput, stack: ExitStack
) -> _Prepared | PreparePreview:
    """Compute the exact source, import and artifact identities before any durable write."""
    with resolve_source(store, inputs) as resolved:
        if isinstance(resolved, TraceImportHeader):
            return _saved_import(store, resolved, inputs.redaction)
        data = prepare_collection(
            resolved,
            redaction=inputs.redaction or RedactionPolicy(),
            policy=PREPARATION_POLICY,
            transformations=_TRANSFORMATIONS,
            stack=stack,
        )
    report = data.report
    files = {
        REPORT_PATH: canonical_json_bytes(report),
        RECORDS_PATH: data.records,
        TRACES_PATH: data.mapping,
        EVIDENCE_PATH: encode_evidence(data.evidence),
    }
    revision = installed_execution_revision()
    digest = data.digest
    imported = data.staged
    output_id = _output_id(imported.import_id, PREPARATION_POLICY, revision, digest, files)
    output = None
    if imported.count:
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
            trace_count=imported.count,
        )
    return _Prepared(report, imported, data.metadata, output_id, output, files)


@dataclass
class _Session:
    """Private spool lifetime shared by the planning and execution of one build.

    Attributes:
        stack: Owns temporary resources even when another stage blocks preflight.
        paths: Project scope of any selected database snapshot.
        inputs: Exact source and policy declarations selected for the build.
        prepared: Resolved import, released before any downstream stage starts.
    """

    stack: ExitStack
    paths: ProjectPaths | None = None
    inputs: PreparationInput | None = None
    prepared: _Prepared | PreparePreview | None = None


_SESSION: ContextVar[_Session | None] = ContextVar("prepare_session", default=None)


@contextmanager
def preparation_session() -> Iterator[None]:
    """Scope the reusable private spool to one complete pipeline invocation."""
    with ExitStack() as stack:
        token = _SESSION.set(_Session(stack))
        try:
            yield
        finally:
            _SESSION.reset(token)


@contextmanager
def _snapshot(
    store: ProjectStore, inputs: PreparationInput, *, executing: bool
) -> Iterator[_Prepared | PreparePreview]:
    """Freeze database reads per build and verify mutable file inputs on reuse."""
    session = _SESSION.get()
    if session is None:
        with ExitStack() as stack:
            yield _prepare(store, inputs, stack)
        return
    if session.prepared is None:
        session.paths = store.paths
        session.inputs = inputs
        session.prepared = _prepare(store, inputs, session.stack)
    else:
        previous = session.prepared
        if (
            session.paths != store.paths
            or inputs != session.inputs
            or previous.report.policy != PREPARATION_POLICY
            or (
                isinstance(previous, _Prepared)
                and previous.output
                and previous.output.code_revision != installed_execution_revision()
            )
            or (
                isinstance(inputs, PrepareInput)
                and any(
                    source_digest(item) != report.source_sha256
                    for item, report in zip(inputs.sources, previous.report.sources, strict=True)
                )
            )
        ):
            phase = "after preview" if executing else "during preflight"
            raise ValueError(
                f"prepare source or policy changed {phase}; inspect a new dry run and retry"
            )
    try:
        yield session.prepared
    finally:
        if executing:
            session.prepared = None
            session.stack.close()


def plan_prepare(store: ProjectStore, inputs: PreparationInput) -> PreparePreview:
    """Parse locally and verify exact reuse without publishing artifacts or imports."""
    with _snapshot(store, inputs, executing=False) as prepared:
        if isinstance(prepared, PreparePreview):
            return prepared
        size = sum(map(len, prepared.files.values())) + prepared.report.canonical_bytes
        if prepared.output is not None:
            size += len(canonical_json_bytes(prepared.output))
        return PreparePreview(
            report=prepared.report,
            output_id=prepared.output_id,
            checkpoint=_existing(store, prepared),
            expected_saved_bytes=size,
        )


def execute_prepare(
    store: ProjectStore, inputs: PreparationInput, preview: PreparePreview
) -> ArtifactInput:
    """Recompute the preview, then publish import, artifact and completion marker in order.

    Unfinished writes do not constitute a checkpoint. A retry verifies and
    adopts any matching evidence that was already committed.
    """
    with _snapshot(store, inputs, executing=True) as prepared:
        if prepared.output_id != preview.output_id:
            raise ValueError(
                "prepare source or policy changed after preview; inspect a new dry run and retry"
            )
        if isinstance(prepared, PreparePreview):
            if prepared != preview or prepared.checkpoint is None:
                raise ValueError("Saved preparation changed. Preview the selected import again.")
            return prepared.checkpoint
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
    imports = SQLiteTraceStore(trace_database_path(store.paths.root))
    assert prepared.output.source is not None
    receipt = imports.publish_prepared(
        store.paths.project_id,
        prepared.report.source_format,
        prepared.output.source,
        prepared.metadata,
        prepared.staged,
    )
    if receipt.import_id != prepared.output.import_id:
        raise ValueError("prepared import identity changed; inspect source and retry preparation")
    verify_payload(prepared.output_id, prepared.output, prepared.files, imports)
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
    # The full stored import and the graph were verified together above. Recheck
    # the published manifest and payload digests against that exact output.
    if load_checkpoint(store.artifacts, reference, stage=BuildStage.PREPARE).output != output_ref:
        raise ValueError("prepare checkpoint output differs; restore verified evidence")
    return reference


def _verify_import(
    output: PreparedCorpus,
    report: PrepareReport,
    imported: TraceImportEvidence | SQLiteTraceStore,
    evidence: PreparedEvidence,
) -> None:
    """Require normalized bytes, source scopes and request evidence to describe one input."""
    expected = (s for s in report.sources for _ in range(s.accepted_traces))
    digest = hashlib.sha256()
    count = spans = size = 0

    def verify_trace(trace: Trace) -> None:
        """Check exact source assignment and the corresponding graph entry in one pass."""
        nonlocal count, spans, size
        source = next(expected, None)
        if source is None or trace.source.identity.sha256 != source.source_sha256:
            raise ValueError("prepare source membership changed; restore verified evidence")
        payload = canonical_json_bytes(trace)
        if count >= len(evidence.traces) or evidence.traces[count] != EvidenceTrace.bind(
            source.source_id, trace, digest=sha256_bytes(payload)
        ):
            raise ValueError(
                "evidence differs from its sanitized trace imports, prepare fresh evidence"
            )
        assert_secret_free(trace)
        digest.update(payload)
        digest.update(b"\n")
        count += 1
        size += len(payload) + 1
        spans += len(trace.spans)

    if isinstance(imported, SQLiteTraceStore):
        header, _ = imported.visit_import(output.import_id, verify_trace)
    else:
        header = imported
        for trace in imported.traces:
            verify_trace(trace)
    assert_secret_free(header.model_dump(mode="json", exclude={"metadata", "traces"}))
    assert_secret_free(header.metadata)
    if (
        header.source_format != output.source_format
        or header.source != output.source
        or header.import_id != output.import_id
        or header.metadata.get("preparation_policy") != output.policy
        or header.metadata.get("schema_version") != 1
        or count != output.trace_count
        or count != len(evidence.traces)
        or next(expected, None) is not None
        or digest.hexdigest() != output.corpus_sha256
    ):
        raise ValueError("prepared import differs from its checkpoint; restore verified evidence")
    if (
        output.source is None
        or report.policy != output.policy
        or report.source_format != output.source_format
        or report.source_sha256 != output.source.sha256
        or report.accepted_traces != output.trace_count
        or report.accepted_spans != spans
        or report.canonical_bytes != size
        or report.exclusion_diagnostics != len(report.issues)
        or [
            issue.model_dump(mode="json", exclude={"source_id", "reason"})
            for issue in report.issues
        ]
        != header.metadata.get("issues")
        or report.redaction.model_dump(mode="json") != header.metadata.get("redaction")
        or [s.model_dump(mode="json") for s in report.sources] != header.metadata.get("sources")
        or report.counts != evidence.counts
    ):
        raise ValueError(
            "prepare report differs from the canonical import; restore verified evidence"
        )


def verify_payload(
    output_id: str,
    output: PreparedCorpus,
    files: dict[str, bytes],
    imported: TraceImportEvidence | SQLiteTraceStore,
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
    evidence = decode_evidence(files[EVIDENCE_PATH])
    assert_secret_free(report)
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
    stored = store.artifacts.read(identifier)
    manifest = stored.manifest
    if manifest.artifact_type != OUTPUT_TYPE:
        raise ValueError("input is not a prepared corpus; select a prepare result")
    if OUTPUT_PATH not in stored.payloads:
        raise ValueError("Missing prepare header. Restore verified evidence.")
    output = PreparedCorpus.model_validate_json(stored.payloads[OUTPUT_PATH])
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
    files = {
        item.path: stored.payloads[item.path] for item in manifest.files if item.path != OUTPUT_PATH
    }
    return output, verify_payload(identifier, output, files, imports)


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
    """Provider-free preparation from one explicit input selection.

    Attributes:
        prepare_input: Selected file set, gateway snapshot or import receipt.
    """

    name: ClassVar[BuildStage] = BuildStage.PREPARE
    purpose: ClassVar[str] = "Clean and normalize traces"
    prepare_input: PreparationInput | None = None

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
                    "prepare requires --traces FILE and --source FORMAT, "
                    "--source gateway --identity ID, or --import-id ID",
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
