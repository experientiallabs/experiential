"""Normalize a labeled collection once and bind the resulting source inventory."""

from __future__ import annotations

import hashlib
import re
from contextlib import ExitStack
from dataclasses import dataclass

from pydantic import JsonValue, TypeAdapter

from exp.build.prepare.contracts import (
    PrepareInput,
    PrepareIssue,
    PrepareReport,
    PrepareSource,
    SourceReport,
)
from exp.build.prepare.evidence import prepare_evidence
from exp.build.prepare.evidence_records import EvidenceSource, PreparedEvidence
from exp.build.prepare.redaction import CorpusRedactor
from exp.common.core.artifacts import (
    JsonObject,
    SourceIdentity,
    assert_secret_free,
    canonical_json_bytes,
    sha256_json,
)
from exp.common.traces import Trace
from exp.common.traces.ingest.preparation import PreparationInventory
from exp.common.traces.ingest.streaming import normalization_workspace

_ROW = TypeAdapter(JsonObject)


@dataclass(frozen=True)
class Collection:
    """Private staging data for one verified, sanitized import.

    Attributes:
        source: Content identity of the source or collection.
        traces: Canonical records ordered by source label, then adapter order.
        metadata: Trace-store metadata and scope for each source segment.
        report: Aggregate inventory and per-source diagnostics.
        evidence: Indexed histories, requests, model calls and leakage groups.
        records: Original occurrence inventory in JSONL.
        mapping: Trace and span mapping in JSONL.
    """

    source: SourceIdentity
    traces: tuple[Trace, ...]
    metadata: JsonObject
    report: PrepareReport
    evidence: PreparedEvidence
    records: bytes
    mapping: bytes


def _read(stack: ExitStack, item: PrepareSource) -> PreparationInventory:
    """Snapshot and normalize one required source into the private workspace."""
    normalized = stack.enter_context(normalization_workspace(item.source))
    inventory = PreparationInventory(normalized)
    try:
        normalized.file(
            item.path,
            record_transform=inventory.record,
            record_observer=inventory.observe,
            content_identity=True,
        )
    except (ValueError, OSError) as exc:
        raise ValueError(
            f"Cannot prepare source {item.source_id}. Check its format, encoding and file access."
        ) from exc
    return inventory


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


def _source_identity(
    sources: tuple[PrepareSource, ...], inventories: list[PreparationInventory]
) -> tuple[SourceIdentity, str]:
    """Pin names, formats, content and explicitly shared request identity namespaces."""
    records: list[JsonValue] = []
    for item, inventory in zip(sources, inventories, strict=True):
        records.append(
            [item.source_id, item.source, item.namespace, inventory.normalized.source.sha256]
        )
    scope = sha256_json(records)
    if len(sources) == 1:
        return inventories[0].normalized.source, scope
    return SourceIdentity(kind="file", source_id=f"collection:sha256:{scope}", sha256=scope), scope


def _sanitize(
    inventory: PreparationInventory, scrub: CorpusRedactor
) -> tuple[tuple[Trace, ...], tuple[Trace, ...]]:
    """Keep private matching evidence aligned with the sanitized import."""
    accepted: list[Trace] = []
    cleaned: list[Trace] = []

    def remember(original: Trace, sanitized: Trace) -> None:
        """Record each valid pair exactly once in canonical order."""
        accepted.append(original)
        cleaned.append(sanitized)

    inventory.sanitize(redact=scrub, on_accepted=remember)
    return tuple(accepted), tuple(cleaned)


def prepare_collection(
    inputs: PrepareInput, *, policy: str, transformations: tuple[str, ...]
) -> Collection:
    """Build the typed evidence and the one trace-store import in stable source order.

    Args:
        inputs: Explicit declarations. File paths never enter durable provenance.
        policy: Active normalization policy revision.
        transformations: Public description of the transformations for the report.

    Returns:
        A sanitized collection ready for content-addressing and publication.
    """
    with ExitStack() as stack:
        sources = inputs.sources
        inventories = [_read(stack, item) for item in sources]
        source, scope = _source_identity(sources, inventories)
        scrub = CorpusRedactor(inputs.redaction, scope)
        reports: list[SourceReport] = []
        traces: list[Trace] = []
        originals: list[EvidenceSource] = []
        sanitized: list[EvidenceSource] = []
        record_rows: list[bytes] = []
        trace_rows: list[bytes] = []
        diagnostics: list[str] = []
        issues: list[PrepareIssue] = []
        identities: list[JsonValue] = []
        for item, inventory in zip(sources, inventories, strict=True):
            normalized = inventory.normalized
            accepted, segment = _sanitize(inventory, scrub)
            originals.append(
                EvidenceSource(source_id=item.source_id, namespace=item.namespace, traces=accepted)
            )
            sanitized.append(
                EvidenceSource(source_id=item.source_id, namespace=item.namespace, traces=segment)
            )
            traces.extend(segment)
            metadata = normalized.metadata()
            available = metadata.get("identity_evidence")
            if isinstance(available, list):
                identities.extend(available)
            summary = normalized.summary()
            for i, issue in enumerate(summary.issues, start=1):
                issues.append(
                    PrepareIssue(
                        source_id=item.source_id,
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
                diagnostics.append(f"{item.source_id} {locator}: {_issue_code(issue.message)}")
            records, mapping = _rows(item.source_id, inventory, diagnostics)
            record_rows.append(records)
            trace_rows.append(mapping)
            assert summary.source.sha256 is not None
            reports.append(
                SourceReport(
                    source_id=item.source_id,
                    namespace=item.namespace,
                    source_format=item.source,
                    source_sha256=summary.source.sha256,
                    source_bytes=(normalized.directory / "source").stat().st_size,
                    source_records=inventory.records,
                    unmapped_source_records=normalized.database.execute(
                        "SELECT COUNT(*) FROM prepare_records WHERE CAST(source_trace AS TEXT)='[]'"
                    ).fetchone()[0],
                    duplicate_records=inventory.duplicates,
                    synthetic_identities=inventory.synthetic_identities,
                    accepted_traces=len(segment),
                    accepted_spans=sum(len(t.spans) for t in segment),
                    exclusion_diagnostics=len(summary.issues),
                    redactions=inventory.redactions,
                )
            )
        evidence = prepare_evidence(originals, sanitize=scrub)
        evidence.verify_sources(sanitized)
        for problem in evidence.issues:
            diagnostics.append(f"{problem.source_id} {problem.trace_ref}: {problem.code}")
        metadata = {
            "schema_version": 1,
            "issues": [x.model_dump(mode="json", exclude={"source_id", "reason"}) for x in issues],
            "identity_evidence": identities
            if all(x.normalized.identity_available for x in inventories)
            else None,
            "preparation_policy": policy,
            "redaction": inputs.redaction.model_dump(mode="json"),
            "sources": [s.model_dump(mode="json") for s in reports],
        }
        assert_secret_free(metadata)
        assert source.sha256 is not None
        report = PrepareReport(
            policy=policy,
            redaction=inputs.redaction,
            sources=tuple(reports),
            counts=evidence.counts,
            source_format=sources[0].source if len(sources) == 1 else "collection",
            source_sha256=source.sha256,
            source_bytes=sum(s.source_bytes for s in reports),
            source_records=sum(s.source_records for s in reports),
            unmapped_source_records=sum(s.unmapped_source_records for s in reports),
            duplicate_records=sum(s.duplicate_records for s in reports),
            synthetic_identities=sum(s.synthetic_identities for s in reports),
            accepted_traces=len(traces),
            accepted_spans=sum(s.accepted_spans for s in reports),
            exclusion_diagnostics=len(issues),
            redactions=sum(s.redactions for s in reports),
            canonical_bytes=sum(len(canonical_json_bytes(t)) + 1 for t in traces),
            issues=tuple(issues),
            diagnostics=tuple(diagnostics),
            transformations=transformations,
        )
        assert_secret_free(report)
        return Collection(
            source,
            tuple(traces),
            metadata,
            report,
            evidence,
            b"".join(record_rows),
            b"".join(trace_rows),
        )


def trace_digest(traces: tuple[Trace, ...]) -> str:
    """Hash canonical records in import order without making a second JSONL copy."""
    digest = hashlib.sha256()
    for trace in traces:
        digest.update(canonical_json_bytes(trace) + b"\n")
    return digest.hexdigest()
