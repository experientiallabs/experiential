"""Provider-free preparation through canonical ingestion and immutable project artifacts.

Python callers use ``execute_build("support", root=Path(".exp"),
stage=BuildStage.PREPARE, prepare_input=PrepareInput(path=Path("traces.jsonl"),
source="chat-json"))``. The returned checkpoint is the only completed-stage selection.
Preparation leaves the existing project configuration intact.
"""

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import ClassVar

from exp.build.base.checkpoints import CHECKPOINT_PATH, CHECKPOINT_TYPE, load_checkpoint
from exp.build.base.contracts import BuildStage, StageCheckpoint, StagePlan
from exp.build.prepare.contracts import (
    PreparedCorpus,
    PrepareInput,
    PrepareIssue,
    PreparePlan,
    PreparePreview,
    PrepareReport,
)
from exp.common.core.artifacts import (
    ArtifactInput,
    JsonObject,
    assert_secret_free,
    canonical_json_bytes,
    envelope_matches_manifest,
    redact_recorded_json,
    sha256_bytes,
    stable_id,
)
from exp.common.project import ProjectConfig, ProjectStore, artifact_input
from exp.common.release_revision import installed_execution_revision
from exp.common.traces.ingest.persistence import persist_normalized_import
from exp.common.traces.ingest.preparation import PREPARATION_POLICY, PreparationInventory
from exp.common.traces.ingest.streaming import NormalizedSource, normalization_workspace
from exp.common.traces.sqlite import SQLiteTraceStore
from exp.common.traces.sqlite_import import prepare_import
from exp.common.traces.sqlite_schema import trace_database_path

OUTPUT_TYPE = "prepared-corpus"
OUTPUT_PATH = "prepared.json"
REPORT_PATH = "report.json"
RECORDS_PATH = "source-records.jsonl"
TRACES_PATH = "trace-map.jsonl"
_TRANSFORMATIONS = (
    "Canonical source adapter preserves conversations, ordering, tool pairing and failures.",
    "Only identical records with a declared source identity are removed as transport duplicates.",
    "Anonymous chat/capture records get positional identities; actions are not deduplicated.",
    "Credential names remain with [REDACTED] values. Secret-bearing keys get opaque labels.",
    "Embedded JSON uses the same redaction; known tokens and environment names are redacted.",
    "A string with a remaining credential assignment is fully redacted; no account/path rewriting.",
    "No tool schema is invented; observed tool names without declarations are listed separately.",
    "Incomplete canonical traces remain with unknown outcomes; adapter exclusions remain explicit.",
    "Records without an emitted canonical group remain explicitly unmapped in the inventory.",
)


@dataclass(frozen=True)
class _Prepared:
    """One private parsed snapshot held open through planning or execution.

    Attributes:
        normalized: Canonical sanitized records on temporary disk.
        metadata: Sanitized import metadata, including the explicit preparation policy.
        output: Typed immutable handoff for the prepared import.
        output_id: Content-addressed identity binding every published payload.
        files: Report and mapping payloads, excluding the timestamped output envelope.
        report: Typed deterministic report for the CLI and later consumers.
    """

    normalized: NormalizedSource
    metadata: JsonObject
    output: PreparedCorpus | None
    output_id: str
    files: dict[str, bytes]
    report: PrepareReport


def plan_prepare(store: ProjectStore, inputs: PrepareInput) -> PreparePreview:
    """Parse and validate locally, verify exact reuse, and create no durable state."""
    with _prepare(inputs) as prepared:
        reference = _existing(store, prepared)
        size = prepared.report.canonical_bytes + sum(map(len, prepared.files.values()))
        if prepared.output is not None:
            size += len(canonical_json_bytes(prepared.output))
        return PreparePreview(
            report=prepared.report,
            output_id=prepared.output_id,
            checkpoint=reference,
            expected_saved_bytes=size,
        )


def execute_prepare(
    store: ProjectStore, inputs: PrepareInput, preview: PreparePreview
) -> ArtifactInput:
    """Publish one sanitized import and complete handoff after an exact preview check.

    Import publication and artifact publication have distinct atomic boundaries. A later
    failure may leave a reusable sanitized import or output artifact, but never a completed
    checkpoint. Retry the same command to verify/reuse those immutable intermediate results.
    """
    with _prepare(inputs) as prepared:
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
        if store.exists():
            store.load_project()
        else:
            store.initialize(ProjectConfig(project_id=store.paths.project_id))
        _, receipt = persist_normalized_import(
            store.paths.project_id,
            root=store.paths.root,
            source_format=inputs.source,
            normalized=prepared.normalized,
            metadata=prepared.metadata,
        )
        if receipt is None or receipt.import_id != prepared.output.import_id:
            raise ValueError(
                "prepared import identity changed; inspect source and retry preparation"
            )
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
            artifact_id=_checkpoint_id(prepared.output_id),
            artifact_type=CHECKPOINT_TYPE,
            envelope=checkpoint,
            envelope_path=CHECKPOINT_PATH,
            envelope_type=StageCheckpoint,
            files={CHECKPOINT_PATH: canonical_json_bytes(checkpoint)},
        )
        reference = artifact_input(checkpoint_manifest)
        load_prepared_corpus(store, reference)
        return reference


def load_prepared_corpus(store: ProjectStore, reference: ArtifactInput) -> PreparedCorpus:
    """Verify a prepare checkpoint, mapped payloads and its exact canonical import.

    Analyze callers must use this loader so missing/corrupt canonical import content cannot
    masquerade as a complete handoff merely because the checkpoint manifest is present.
    """
    checkpoint = load_checkpoint(store.artifacts, reference, stage=BuildStage.PREPARE)
    stored = store.artifacts.read(checkpoint.output.artifact_id)
    if stored.manifest.artifact_type != OUTPUT_TYPE:
        raise ValueError(
            "prepare checkpoint output is not a prepared corpus; select a prepare result"
        )
    output = PreparedCorpus.model_validate_json(
        store.artifacts.read_bytes(checkpoint.output.artifact_id, OUTPUT_PATH)
    )
    if not envelope_matches_manifest(output, stored.manifest):
        raise ValueError("prepared corpus provenance differs from its immutable manifest")
    if output.policy != PREPARATION_POLICY:
        raise ValueError(
            "unsupported preparation policy; prepare the source with this release again"
        )
    for path, digest in (
        (REPORT_PATH, output.report_sha256),
        (RECORDS_PATH, output.records_sha256),
        (TRACES_PATH, output.traces_sha256),
    ):
        if sha256_bytes(store.artifacts.read_bytes(checkpoint.output.artifact_id, path)) != digest:
            raise ValueError("prepared corpus mapping or report changed; restore verified evidence")
    report = PrepareReport.model_validate_json(
        store.artifacts.read_bytes(checkpoint.output.artifact_id, REPORT_PATH)
    )
    imports = SQLiteTraceStore(trace_database_path(store.paths.root))
    if output.import_id not in imports.list_imports(store.paths.project_id):
        raise ValueError(
            "prepared import is not associated with this project; restore verified evidence "
            "or prepare the source in a fresh project"
        )
    imported = imports.read_import(output.import_id)
    if (
        imported.source_format != output.source_format
        or imported.metadata.get("preparation_policy") != output.policy
        or imported.metadata.get("schema_version") != 1
    ):
        raise ValueError("prepared import policy or source format differs from its output")
    digest = hashlib.sha256()
    byte_count = span_count = 0
    for trace in imported.traces:
        assert_secret_free(trace)
        payload = canonical_json_bytes(trace) + b"\n"
        digest.update(payload)
        byte_count += len(payload)
        span_count += len(trace.spans)
    if (
        imported.source != output.source
        or len(imported.traces) != output.trace_count
        or digest.hexdigest() != output.corpus_sha256
    ):
        raise ValueError("prepared import differs from its checkpoint; restore verified evidence")
    if (
        output.source is None
        or report.policy != output.policy
        or report.source_format != output.source_format
        or report.source_sha256 != output.source.sha256
        or report.accepted_traces != output.trace_count
        or report.accepted_spans != span_count
        or report.canonical_bytes != byte_count
        or report.exclusion_diagnostics != len(report.issues)
        or [issue.model_dump(mode="json") for issue in report.issues]
        != imported.metadata.get("issues")
    ):
        raise ValueError(
            "prepare report differs from the canonical import; restore verified evidence"
        )
    return output


def _existing(store: ProjectStore, prepared: _Prepared) -> ArtifactInput | None:
    """Verify a completed result against the newly parsed snapshot without any writes."""
    checkpoint_id = _checkpoint_id(prepared.output_id)
    if prepared.output is None or not store.artifacts.exists(checkpoint_id):
        return None
    reference = artifact_input(store.artifacts.read(checkpoint_id).manifest)
    output = load_prepared_corpus(store, reference)
    if output != prepared.output.model_copy(update={"created_at": output.created_at}):
        raise ValueError("prepare result differs from exact replay; restore verified evidence")
    checkpoint = load_checkpoint(store.artifacts, reference, stage=BuildStage.PREPARE)
    if checkpoint.output.artifact_id != prepared.output_id:
        raise ValueError("prepare checkpoint names an unexpected output; restore verified evidence")
    return reference


def _checkpoint_id(output_id: str) -> str:
    """Derive the completed prepare marker from its exact output identity."""
    return stable_id("prepare-checkpoint", output_id)


@contextmanager
def _prepare(inputs: PrepareInput) -> Iterator[_Prepared]:
    """Own stable temporary parsing, deterministic cleanup and sanitized publication bytes."""
    with normalization_workspace(inputs.source) as normalized:
        inventory = PreparationInventory(normalized)
        try:
            normalized.file(
                inputs.path,
                record_transform=inventory.record,
                record_observer=inventory.observe,
                content_identity=True,
            )
            inventory.sanitize()
        except ValueError as exc:
            safe, _ = redact_recorded_json(str(exc))
            raise ValueError(
                f"Cannot prepare source: {safe}. Review the declared format and export again."
            ) from None
        metadata, count = redact_recorded_json(normalized.metadata())
        assert isinstance(metadata, dict)
        metadata["preparation_policy"] = PREPARATION_POLICY
        assert_secret_free(metadata)
        inventory.redactions += count
        corpus_digest = hashlib.sha256()
        size = spans = 0
        for trace in normalized.traces():
            payload = canonical_json_bytes(trace) + b"\n"
            corpus_digest.update(payload)
            size += len(payload)
            spans += len(trace.spans)
        summary = normalized.summary()
        assert summary.source.sha256 is not None
        report = PrepareReport(
            policy=PREPARATION_POLICY,
            source_format=inputs.source,
            source_sha256=summary.source.sha256,
            source_bytes=(normalized.directory / "source").stat().st_size,
            source_records=inventory.records,
            unmapped_source_records=normalized.database.execute(
                "SELECT COUNT(*) FROM prepare_records WHERE CAST(source_trace AS TEXT)='[]'"
            ).fetchone()[0],
            duplicate_records=inventory.duplicates,
            synthetic_identities=inventory.synthetic_identities,
            accepted_traces=summary.trace_count,
            accepted_spans=spans,
            exclusion_diagnostics=len(summary.issues),
            redactions=inventory.redactions,
            canonical_bytes=size,
            issues=tuple(
                PrepareIssue(source_record=i.source_record, message=i.message)
                for i in summary.issues
            ),
            transformations=_TRANSFORMATIONS,
        )
        files = {
            REPORT_PATH: canonical_json_bytes(report),
            RECORDS_PATH: b"".join(
                canonical_json_bytes(row) + b"\n" for row in inventory.record_mapping()
            ),
            TRACES_PATH: b"".join(row + b"\n" for row in inventory.trace_mapping()),
        }
        assert_secret_free(report)
        revision = installed_execution_revision()
        with prepare_import(
            inputs.source, summary.source, normalized.traces(), metadata
        ) as imported:
            output_id = stable_id(
                "prepared",
                {
                    "import_id": imported.import_id,
                    "policy": PREPARATION_POLICY,
                    "code_revision": revision,
                    "corpus": corpus_digest.hexdigest(),
                    "files": {path: sha256_bytes(payload) for path, payload in files.items()},
                },
            )
            output = (
                None
                if not summary.trace_count
                else PreparedCorpus(
                    created_at=datetime.now(UTC),
                    code_revision=revision,
                    source=summary.source,
                    policy=PREPARATION_POLICY,
                    source_format=inputs.source,
                    import_id=imported.import_id,
                    corpus_sha256=corpus_digest.hexdigest(),
                    report_sha256=sha256_bytes(files[REPORT_PATH]),
                    records_sha256=sha256_bytes(files[RECORDS_PATH]),
                    traces_sha256=sha256_bytes(files[TRACES_PATH]),
                    trace_count=summary.trace_count,
                )
            )
            yield _Prepared(normalized, metadata, output, output_id, files, report)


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
