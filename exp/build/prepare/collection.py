"""Normalize a labeled collection once and bind the resulting source inventory."""

from __future__ import annotations

import hashlib
import multiprocessing
import os
import re
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import JsonValue, TypeAdapter

from exp.build.prepare.contracts import (
    PrepareInput,
    PrepareIssue,
    PrepareReport,
    PrepareSource,
    SourceReport,
)
from exp.build.prepare.evidence import EvidenceBuilder
from exp.build.prepare.evidence_records import PreparedEvidence
from exp.build.prepare.redaction import CorpusRedactor, RedactionPolicy
from exp.build.prepare.sources import Snapshot, file_snapshot, source_digest
from exp.common.core.artifacts import (
    JsonObject,
    SourceIdentity,
    assert_secret_free,
    canonical_json_bytes,
    sha256_json,
)
from exp.common.traces import Trace
from exp.common.traces.ingest.preparation import PreparationInventory
from exp.common.traces.ingest.trace_extensions import CAPTURE_HISTORY
from exp.common.traces.ingest.vendor_trace import SOURCE_SPAN_ATTRIBUTE
from exp.common.traces.sqlite_import import PreparedImport, prepare_import

_ROW = TypeAdapter(JsonObject)


@dataclass(frozen=True)
class Collection:
    """Private staging data for one verified, sanitized import.

    Attributes:
        source: Content identity of the source or collection.
        staged: Private disk spool in stable source and adapter order.
        digest: Ordered canonical trace digest, including original provenance.
        metadata: Trace-store metadata and scope for each source segment.
        report: Aggregate inventory and per-source diagnostics.
        evidence: Indexed histories, requests, model calls and leakage groups.
        records: Original occurrence inventory in JSONL.
        mapping: Trace and span mapping in JSONL.
    """

    source: SourceIdentity
    staged: PreparedImport
    digest: str
    metadata: JsonObject
    report: PrepareReport
    evidence: PreparedEvidence
    records: bytes
    mapping: bytes


def _issue_code(message: str) -> str:
    """Classify diagnostics without displaying arbitrary source strings."""
    lower = message.casefold()
    if "redact" in lower or "credential" in lower:
        return "redaction"
    if "json" in lower and ("invalid" in lower or "malformed" in lower or "decode" in lower):
        return "invalid-json"
    if "tool" in lower:
        return "tool-evidence"
    if "message" in lower or "conversation" in lower:
        return "conversation"
    return "normalization"


def _rows(
    source_id: str, inventory: PreparationInventory, diagnostics: list[str]
) -> tuple[bytes, bytes]:
    """Attach a nonsecret label to every mapping and derive safe verbose details."""
    records = bytearray()
    mapping = bytearray()
    for row in inventory.record_mapping():
        records.extend(canonical_json_bytes({"source_id": source_id, **row}) + b"\n")
        detail = f"{source_id} record {row['record']}: {row['mapping_status']}"
        if row["duplicate_of"] is not None:
            detail += f" of record {row['duplicate_of']}"
        if row["synthetic_identity"]:
            detail += " (assigned occurrence ID)"
        diagnostics.append(detail)
    for index, payload in enumerate(inventory.trace_mapping(), start=1):
        row = _ROW.validate_json(payload)
        mapping.extend(canonical_json_bytes({"source_id": source_id, **row}) + b"\n")
        if row["redactions"] or row["tool_calls_without_results"]:
            diagnostics.append(
                f"{source_id} trace {index}: {row['redactions']} redactions, "
                f"{row['tool_calls_without_results']} missing tool results"
            )
    return bytes(records), bytes(mapping)


@dataclass(frozen=True)
class _Job:
    """One independently normalized export in private temporary storage.

    Attributes:
        item: Declared label, format and file.
        digest: Source digest included in the corpus-wide scope.
        directory: Private directory unique to the export.
        redaction: Effective redaction policy.
        scope: Salt derived from all labeled inputs in canonical order.
    """

    item: PrepareSource
    digest: str
    directory: Path
    redaction: RedactionPolicy
    scope: str


@dataclass(frozen=True)
class _Segment:
    """Small inventory accompanying a disk-backed source segment.

    Attributes:
        directory: Private directory holding sanitized output and temporary matching data.
        source: Verified source provenance.
        report: Counts from the canonical reader.
        diagnostics: Content-free record dispositions.
        issues: Sanitized exclusions.
    """

    directory: Path
    source: SourceIdentity
    report: SourceReport
    diagnostics: list[str]
    issues: list[PrepareIssue]


def _stage(job: _Job) -> _Segment:
    """Normalize, redact and release one recording at a time in private storage."""
    with file_snapshot(job.item, job.digest) as snapshot:
        return _write_segment(job.directory, snapshot, CorpusRedactor(job.redaction, job.scope))


def _write_segment(directory: Path, snapshot: Snapshot, redact: CorpusRedactor) -> _Segment:
    """Apply one cleanup and evidence policy to every acquisition path."""
    directory.mkdir(mode=0o700)
    inventory = snapshot.inventory
    normalized = inventory.normalized
    assert normalized.source.sha256 is not None
    diagnostics: list[str] = []
    issues: list[PrepareIssue] = []
    spans = 0
    historical_calls = historical_actions = 0
    with (directory / "pairs").open("xb") as pairs:

        def stage_pair(original: Trace, sanitized: Trace) -> None:
            """Retain private matching data only until the ordered index consumes it."""
            nonlocal spans, historical_calls, historical_actions
            spans += len(sanitized.spans)
            if snapshot.source_format in {"gateway", "experiential"}:
                history = [s for s in original.spans if s.attributes.get(CAPTURE_HISTORY)]
                historical_calls += len({s.attributes[SOURCE_SPAN_ATTRIBUTE] for s in history})
                historical_actions += sum("gen_ai.tool.name" in s.attributes for s in history)
            pairs.write(original.model_dump_json().encode() + b"\n")
            pairs.write(canonical_json_bytes(sanitized) + b"\n")

        inventory.sanitize(redact=redact, on_accepted=stage_pair)
    summary = normalized.summary()
    if historical_calls:
        diagnostics.append(
            f"{snapshot.source_id} captured responses={summary.trace_count}, "
            f"model turns from submitted history={historical_calls}, "
            f"tool calls from submitted history={historical_actions}"
        )
    for i, issue in enumerate(summary.issues, start=1):
        issues.append(
            PrepareIssue(
                source_id=snapshot.source_id,
                reason=_issue_code(issue.message),
                source_record=issue.source_record,
                message=issue.message,
            )
        )
        locator = (
            issue.source_record
            if re.fullmatch(r"(line|record)-[0-9]+", issue.source_record)
            else f"exclusion {i}"
        )
        diagnostics.append(f"{snapshot.source_id} {locator}: {_issue_code(issue.message)}")
    records, mapping = _rows(snapshot.source_id, inventory, diagnostics)
    (directory / "records").write_bytes(records)
    (directory / "mapping").write_bytes(mapping)
    (directory / "metadata").write_bytes(canonical_json_bytes(normalized.metadata()))
    report = SourceReport(
        source_id=snapshot.source_id,
        namespace=snapshot.namespace,
        source_format=snapshot.source_format,
        source_sha256=normalized.source.sha256,
        source_bytes=snapshot.source_bytes,
        source_records=inventory.records,
        unmapped_source_records=inventory.unmapped_records,
        duplicate_records=inventory.duplicates,
        synthetic_identities=inventory.synthetic_identities,
        accepted_traces=summary.trace_count,
        accepted_spans=spans,
        exclusion_diagnostics=len(summary.issues),
        redactions=inventory.redactions,
    )
    return _Segment(directory, summary.source, report, diagnostics, issues)


def _segments(jobs: list[_Job]) -> list[_Segment]:
    """Bound concurrent parsers and return metadata in source order regardless of timing."""
    workers = min(12, os.cpu_count() or 1, len(jobs))
    if workers == 1 or sum(job.item.path.stat().st_size for job in jobs) < 16 * 1024**2:
        return list(map(_stage, jobs))
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        # Start large sources first to avoid one long tail. Report in label order.
        ordered = sorted(jobs, key=lambda job: job.item.path.stat().st_size, reverse=True)
        tasks = {job.directory: pool.submit(_stage, job) for job in ordered}
        return [tasks[job.directory].result() for job in jobs]


def _acquire(
    inputs: PrepareInput | Snapshot, directory: Path, redaction: RedactionPolicy
) -> tuple[list[_Segment], SourceIdentity, str]:
    """Apply a single redaction scope across all segments of the selected input."""
    if isinstance(inputs, Snapshot):
        source = inputs.inventory.normalized.source
        assert source.sha256 is not None
        segment = _write_segment(directory / "0", inputs, CorpusRedactor(redaction, source.sha256))
        return [segment], source, inputs.source_format
    sources = inputs.sources
    digests = [source_digest(item) for item in sources]
    scope = sha256_json(
        [[s.source_id, s.source, s.namespace, d] for s, d in zip(sources, digests, strict=True)]
    )
    jobs = [
        _Job(s, d, directory / str(i), redaction, scope)
        for i, (s, d) in enumerate(zip(sources, digests, strict=True))
    ]
    segments = _segments(jobs)
    if len(sources) == 1:
        return segments, segments[0].source, sources[0].source
    source = SourceIdentity(kind="file", source_id=f"collection:sha256:{scope}", sha256=scope)
    return segments, source, "collection"


def prepare_collection(
    inputs: PrepareInput | Snapshot,
    *,
    redaction: RedactionPolicy,
    policy: str,
    transformations: tuple[str, ...],
    stack: ExitStack,
) -> Collection:
    """Bind source identity, match original inputs, and spool sanitized traces in one pass.

    The corpus-wide index owns matching digests, request links and sanitized evidence.
    Raw and cleaned trace objects are released between recordings. All temporary
    exports and the import spool are removed on failure or context exit.
    """
    with TemporaryDirectory(prefix="exp-prepare-") as work:
        segments, source, source_format = _acquire(inputs, Path(work), redaction)
        reports = tuple(segment.report for segment in segments)
        diagnostics = [d for segment in segments for d in segment.diagnostics]
        issues = tuple(i for segment in segments for i in segment.issues)
        identities: list[JsonValue] | None = []
        for segment in segments:
            available = _ROW.validate_json((segment.directory / "metadata").read_bytes())[
                "identity_evidence"
            ]
            if not isinstance(available, list):
                identities = None
                break
            identities.extend(available)
        metadata: JsonObject = {
            "schema_version": 1,
            "issues": [x.model_dump(mode="json", exclude={"source_id", "reason"}) for x in issues],
            "identity_evidence": identities,
            "preparation_policy": policy,
            "redaction": redaction.model_dump(mode="json"),
            "sources": [s.model_dump(mode="json") for s in reports],
        }
        if isinstance(inputs, Snapshot) and inputs.import_id:
            metadata["source_import_id"] = inputs.import_id
        assert_secret_free(metadata)
        builder = EvidenceBuilder()
        digest = hashlib.sha256()
        size = 0

        def traces() -> Iterator[Trace]:
            """Consume each private pair exactly once and discard its source file promptly."""
            nonlocal size
            for segment in segments:
                report = segment.report
                builder.start_source(report.source_id, report.namespace)
                pairs = segment.directory / "pairs"
                with pairs.open("rb") as stream:
                    for _ in range(report.accepted_traces):
                        original = Trace.model_validate_json(stream.readline())
                        raw = stream.readline()
                        trace = Trace.model_validate_json(raw)
                        builder.append(original, trace)
                        digest.update(raw)
                        size += len(raw)
                        yield trace
                    if stream.read(1):
                        raise ValueError("Staged trace count changed. Retry preparation.")
                pairs.unlink()

        staged = stack.enter_context(prepare_import(source_format, source, traces(), metadata))
        evidence = builder.finish()
        for problem in evidence.issues:
            diagnostics.append(f"{problem.source_id} {problem.trace_ref}: {problem.code}")
        assert source.sha256 is not None
        report = PrepareReport(
            policy=policy,
            redaction=redaction,
            sources=reports,
            counts=evidence.counts,
            source_format=source_format,
            source_sha256=source.sha256,
            source_bytes=sum(s.source_bytes for s in reports),
            source_records=sum(s.source_records for s in reports),
            unmapped_source_records=sum(s.unmapped_source_records for s in reports),
            duplicate_records=sum(s.duplicate_records for s in reports),
            synthetic_identities=sum(s.synthetic_identities for s in reports),
            accepted_traces=staged.count,
            accepted_spans=sum(s.accepted_spans for s in reports),
            exclusion_diagnostics=len(issues),
            redactions=sum(s.redactions for s in reports),
            canonical_bytes=size,
            issues=issues,
            diagnostics=tuple(diagnostics),
            transformations=transformations,
        )
        assert_secret_free(report)
        return Collection(
            source,
            staged,
            digest.hexdigest(),
            metadata,
            report,
            evidence,
            b"".join((j.directory / "records").read_bytes() for j in segments),
            b"".join((j.directory / "mapping").read_bytes() for j in segments),
        )
