"""Typed local inputs, previews and immutable prepared-corpus handoffs."""

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator

from exp.build.base.contracts import BuildStage, StagePlan
from exp.common.core.artifacts import ArtifactEnvelope, ArtifactInput, ContractModel, Sha256
from exp.common.traces.ingest.sources import CANONICAL_TRACE_SOURCES


class PrepareInput(ContractModel):
    """An explicitly selected file source, with no provider configuration.

    Attributes:
        path: Local UTF-8 JSON or JSONL export, opened only during planning/execution.
        source: Canonical declared source format; format detection is never implicit.
    """

    path: Path
    source: str

    @field_validator("source")
    @classmethod
    def require_source(cls, value: str) -> str:
        """Normalize a supported explicit source name or explain the supported choices."""
        value = value.strip().casefold()
        if value not in CANONICAL_TRACE_SOURCES:
            raise ValueError(
                "unsupported trace source; choose: " + ", ".join(CANONICAL_TRACE_SOURCES)
            )
        return value


class PrepareReport(ContractModel):
    """Deterministic quality and transformation counts for one source snapshot.

    Counts of normalization exclusions refer to diagnostics, not inferred lost traces.
    Detailed source ordinals and per-trace quality live in the adjacent mapping files.

    Attributes:
        policy: Exact cleanup/redaction policy version.
        source_format: Explicit canonical source adapter.
        source_sha256: Digest of original file bytes, never an extra unsanitized copy.
        source_bytes: Size of that exact private snapshot.
        source_records: Decoded source records processed by the adapter.
        unmapped_source_records: Records producing no canonical group, including adapter
            bookkeeping omissions and malformed records; their digests remain inventoried.
        duplicate_records: Equal records removed only with a source-declared identity.
        synthetic_identities: Anonymous conversations assigned positional identities.
        accepted_traces: Usable canonical traces retained after redaction.
        accepted_spans: Total retained canonical spans, including failures.
        exclusion_diagnostics: Source/parser/redaction exclusions, each retained in issues.
        redactions: Replaced credential fields or text occurrences across published copies.
        canonical_bytes: Exact bytes in the canonical JSONL representation of the import.
        issues: Sanitized source locations and actionable exclusion messages.
        transformations: Fixed descriptions of deterministic normalization and redaction rules.
    """

    policy: str
    source_format: str
    source_sha256: Sha256
    source_bytes: int = Field(ge=0)
    source_records: int = Field(ge=0)
    unmapped_source_records: int = Field(ge=0)
    duplicate_records: int = Field(ge=0)
    synthetic_identities: int = Field(ge=0)
    accepted_traces: int = Field(ge=0)
    accepted_spans: int = Field(ge=0)
    exclusion_diagnostics: int = Field(ge=0)
    redactions: int = Field(ge=0)
    canonical_bytes: int = Field(ge=0)
    issues: tuple["PrepareIssue", ...]
    transformations: tuple[str, ...]


class PrepareIssue(ContractModel):
    """A sanitized diagnostic that never fabricates the number of lost traces.

    Attributes:
        source_record: Source locator supplied by the canonical parser.
        message: Validation reason and any available remediation.
    """

    source_record: str
    message: str


class PreparePreview(ContractModel):
    """A read-only local parse and exact-result reuse preview.

    Attributes:
        report: Source inventory, exclusions and transformation counts.
        output_id: Content identity for the prepared output including policy and producer.
        checkpoint: Verified completed checkpoint when this exact output already exists.
        expected_saved_bytes: Logical payload estimate, excluding SQLite/index/blob overhead.
    """

    report: PrepareReport
    output_id: str
    checkpoint: ArtifactInput | None = None
    expected_saved_bytes: int = Field(ge=0)


class PreparePlan(StagePlan):
    """A preparation plan with a parsed and content-addressed preview.

    Attributes:
        stage: Always preparation.
        preview: Typed local inventory and exact prospective output.
    """

    stage: Literal[BuildStage.PREPARE] = BuildStage.PREPARE
    preview: PreparePreview

    @property
    def planned_output_id(self) -> str:
        """Bind execution to the source, policy and producer observed during preflight."""
        return self.preview.output_id


class PreparedCorpus(ArtifactEnvelope):
    """Completed prepare output binding canonical import bytes and quality evidence.

    Attributes:
        schema_version: Prepared-corpus contract version, fixed at one.
        policy: Explicit normalization and redaction policy version.
        source_format: Declared canonical source adapter.
        import_id: Content-addressed sanitized canonical import in the shared trace store.
        corpus_sha256: Digest of ordered canonical trace JSONL, including provenance.
        report_sha256: Digest of the complete report payload.
        records_sha256: Digest of the original-record mapping payload.
        traces_sha256: Digest of the sanitized trace mapping and tool/quality inventory.
        trace_count: Number of canonical traces available to analyze.
    """

    schema_version: Literal[1] = 1
    policy: str
    source_format: str
    import_id: str
    corpus_sha256: Sha256
    report_sha256: Sha256
    records_sha256: Sha256
    traces_sha256: Sha256
    trace_count: int = Field(gt=0)
