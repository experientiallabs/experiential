"""Typed local inputs, previews and immutable prepared-corpus handoffs."""

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from exp.build.base.contracts import BuildStage, StagePlan
from exp.build.prepare.evidence_records import EvidenceCounts
from exp.build.prepare.redaction import RedactionPolicy
from exp.common.core.artifacts import (
    ArtifactEnvelope,
    ArtifactId,
    ArtifactInput,
    ContractModel,
    Sha256,
    assert_text_secret_free,
)
from exp.common.traces.ingest.sources import CANONICAL_TRACE_SOURCES


class PrepareSource(ContractModel):
    """An explicitly selected file source, with no provider configuration.

    Attributes:
        path: Local UTF-8 JSON or JSONL export, opened only during planning/execution.
        source: Canonical declared source format; format detection is never implicit.
        source_id: Unique nonsecret label within the prepared corpus.
        namespace: Optional shared authority for verifying copies of the same request.
    """

    path: Path
    source: str
    source_id: ArtifactId
    namespace: ArtifactId | None = None

    @field_validator("source_id", "namespace")
    @classmethod
    def _require_public_label(cls, value: str | None) -> str | None:
        """Prevent credential-bearing source labels reaching diagnostic output."""
        if value is not None:
            assert_text_secret_free(value)
        return value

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


class PrepareInput(PrepareSource):
    """A primary export with any other independently identified sources.

    Attributes:
        source_id: Label for the primary source, defaulting to source.
        additional_sources: Other files included in the same snapshot, empty by default.
        redaction: Shared policy, defaulting to mandatory credential scrubbing.
    """

    source_id: ArtifactId = "source"
    additional_sources: tuple[PrepareSource, ...] = ()
    redaction: RedactionPolicy = Field(default_factory=RedactionPolicy)

    @model_validator(mode="after")
    def _unique_sources(self) -> Self:
        """Require an unambiguous namespace for every original record."""
        if len({s.source_id for s in self.sources}) != len(self.sources):
            raise ValueError("supply a unique --source-id for each source")
        return self

    @property
    def sources(self) -> tuple[PrepareSource, ...]:
        """Return sources in stable label order, independent of file paths."""
        return tuple(sorted((self, *self.additional_sources), key=lambda item: item.source_id))


class GatewayInput(ContractModel):
    """Select one identity's retained native gateway traffic.

    Attributes:
        identity: Required gateway identity, independent of the project name.
        path: Capture database. Omit to use the current root's traffic database.
        redaction: Shared cleanup policy applied before publication.
    """

    identity: str = Field(min_length=1, max_length=512, pattern=r"\S")
    path: Path | None = None
    redaction: RedactionPolicy = Field(default_factory=RedactionPolicy)

    @field_validator("identity")
    @classmethod
    def _public_identity(cls, value: str) -> str:
        """Require an identity ID without embedded credentials."""
        assert_text_secret_free(value)
        return value


class ImportInput(ContractModel):
    """Select verified canonical evidence already associated with this project.

    Attributes:
        import_id: Immutable local import receipt, independent of its original path.
        redaction: Default to credential scrubbing for raw imports, or retain the
            exact policy of a completed preparation.
    """

    import_id: ArtifactId
    redaction: RedactionPolicy | None = None


type PreparationInput = PrepareInput | GatewayInput | ImportInput


class SourceReport(ContractModel):
    """Quality counts and origin of one contiguous segment in the combined import.

    Attributes:
        source_id: Caller-selected source label.
        namespace: Shared original identity namespace, absent for independent exports.
        source_format: Canonical source adapter.
        source_sha256: Content digest of the file, scoped capture or stored source.
        source_bytes: Source bytes, measured on canonical records for stored imports.
        source_records: Decoded source records before cleanup.
        unmapped_source_records: Records with no emitted trace group.
        duplicate_records: Verified transport duplicates within this source.
        synthetic_identities: Source occurrences with assigned identities.
        accepted_traces: Number of canonical traces in this segment.
        accepted_spans: Recorded events retained in these traces.
        exclusion_diagnostics: Count of issues reported for this source.
        redactions: Number of substitutions in the normalized evidence and diagnostics.
    """

    source_id: ArtifactId
    namespace: ArtifactId | None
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


class PrepareReport(ContractModel):
    """Deterministic quality and transformation counts for a source collection.

    Counts of normalization exclusions refer to diagnostics, not inferred lost traces.
    Detailed source ordinals and per-trace quality live in the adjacent mapping files.

    Attributes:
        policy: Exact cleanup/redaction policy version.
        redaction: Effective redaction policy for all sources.
        sources: Per-source counts in canonical source order.
        counts: Combined request, call and leakage inventory.
        source_format: Explicit canonical source adapter.
        source_sha256: Content digest of the original source or collection.
        source_bytes: Total source bytes across the selected segments.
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
        diagnostics: Content-free record dispositions for optional verbose rendering.
        transformations: Fixed descriptions of deterministic normalization and redaction rules.
    """

    policy: str
    redaction: RedactionPolicy
    sources: tuple[SourceReport, ...] = Field(min_length=1)
    counts: EvidenceCounts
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
    diagnostics: tuple[str, ...]
    transformations: tuple[str, ...]


class PrepareIssue(ContractModel):
    """A sanitized diagnostic that never fabricates the number of lost traces.

    Attributes:
        source_id: Opaque source label.
        reason: Safe classification for the source-level exclusion summary.
        source_record: Source locator supplied by the canonical parser.
        message: Validation reason and any available remediation.
    """

    source_id: ArtifactId
    reason: str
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
        schema_version: Prepared-corpus contract version, fixed at two.
        policy: Explicit normalization and redaction policy version.
        source_format: Declared canonical source adapter.
        import_id: Content-addressed sanitized canonical import in the shared trace store.
        corpus_sha256: Digest of ordered canonical trace JSONL, including provenance.
        report_sha256: Digest of the complete report payload.
        records_sha256: Digest of the original-record mapping payload.
        traces_sha256: Digest of the sanitized trace mapping and tool/quality inventory.
        evidence_sha256: Digest of the request, history, call and leakage evidence.
        trace_count: Number of canonical traces available to analyze.
    """

    schema_version: Literal[2] = 2
    policy: str
    source_format: str
    import_id: str
    corpus_sha256: Sha256
    report_sha256: Sha256
    records_sha256: Sha256
    traces_sha256: Sha256
    evidence_sha256: Sha256
    trace_count: int = Field(gt=0)
